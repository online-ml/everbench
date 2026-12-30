"""Supervised single-process task runtime for small Railway deployments."""

from __future__ import annotations

import json
import logging
import queue
import signal
import subprocess
import sys
import threading
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import FrameType

from sqlalchemy.orm import Session, sessionmaker

from everbench.archive import storage_configured
from everbench.collectors import collect_source, maintain_resolutions
from everbench.config import CONFIG
from everbench.db import release_sqlite_file_cache
from everbench.heartbeat import Heartbeat
from everbench.hotstore import HotStore
from everbench.learner import learner
from everbench.live_scores import LiveScores
from everbench.tasks import TaskDefinition


@dataclass(frozen=True, slots=True, kw_only=True)
class Failure:
    name: str
    error: BaseException


def _log_failure(*, context: str, name: str, error: BaseException) -> None:
    logging.error(
        "%s %s failed",
        context,
        name,
        exc_info=(type(error), error, error.__traceback__),
    )


def _run_archive_command(*, command: str, task: TaskDefinition, stop: threading.Event) -> int:
    if stop.is_set():
        return 0
    args = [sys.executable, "-m", "everbench.cli", command, task.__file__]
    with subprocess.Popen(args, stdout=subprocess.PIPE, text=True) as process:
        while not stop.is_set():
            try:
                output, _ = process.communicate(timeout=1)
            except subprocess.TimeoutExpired:
                continue
            if process.returncode:
                raise subprocess.CalledProcessError(process.returncode, args)
            return int(output.strip())
        process.terminate()
        try:
            process.communicate(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate()
        return 0


def _cgroup_memory() -> tuple[int, int, int, int] | None:
    """Read Linux container memory totals, separating anonymous and file pages."""
    try:
        total = int(Path("/sys/fs/cgroup/memory.current").read_text())
        stats = dict(line.split() for line in Path("/sys/fs/cgroup/memory.stat").read_text().splitlines())
        return total, int(stats["anon"]), int(stats["file"]), int(stats["inactive_file"])
    except (OSError, KeyError, ValueError):
        return None


def _supervised(
    *, stop: threading.Event, failures: queue.SimpleQueue[Failure], name: str, target: Callable[[], None]
) -> Callable[[], None]:
    """Turn an unexpected thread exit into a process-level failure."""

    def run() -> None:
        try:
            target()
            if not stop.is_set():
                raise RuntimeError(f"{name} stopped unexpectedly")
        except BaseException as error:
            failures.put(Failure(name=name, error=error))
            stop.set()

    return run


@contextmanager
def _shutdown_signals(*, stop: threading.Event, enabled: bool):
    if not enabled:
        yield
        return

    def request_stop(_: int, __: FrameType | None) -> None:  # noqa: PLR0917 -- external positional protocol
        logging.info("shutdown requested; draining in-memory batches")
        stop.set()

    previous_handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    for sig in previous_handlers:
        signal.signal(sig, request_stop)
    try:
        yield
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)


def _run_threads(
    *,
    stop: threading.Event,
    failures: queue.SimpleQueue[Failure],
    threads: list[threading.Thread],
    failure_context: str,
) -> None:
    """Start, monitor, and join a set of essential runtime threads."""
    try:
        for thread in threads:
            thread.start()
        while any(thread.is_alive() for thread in threads):
            try:
                failure = failures.get(timeout=0.2)
            except queue.Empty:
                continue
            _log_failure(context=failure_context, name=failure.name, error=failure.error)
            stop.set()
            raise failure.error
        try:
            failure = failures.get_nowait()
        except queue.Empty:
            pass
        else:
            _log_failure(context=failure_context, name=failure.name, error=failure.error)
            raise failure.error
    finally:
        stop.set()
        for thread in threads:
            thread.join(timeout=CONFIG.shutdown_flush_seconds + 2)

    alive = [thread.name for thread in threads if thread.is_alive()]
    if alive:
        raise RuntimeError(f"workers did not stop before the shutdown deadline: {', '.join(alive)}")


def run_task(
    *,
    sessions: sessionmaker[Session],
    task: TaskDefinition,
    stop: threading.Event | None = None,
    install_signal_handlers: bool = True,
) -> None:
    """Run collectors and learner under one failure-propagating supervisor.

    SIGINT and SIGTERM request an orderly stop: collector batches are drained
    and the learner completes its current transaction. An unexpected failure
    in an essential loop stops the process so Railway can restart it.
    """
    stop = stop or threading.Event()
    hot = HotStore(capacity=CONFIG.hot_event_capacity, max_event_bytes=CONFIG.hot_event_max_bytes)
    live_scores = LiveScores(task=task)
    failures: queue.SimpleQueue[Failure] = queue.SimpleQueue()

    def archive() -> None:
        """Periodically archive completed rows without interrupting live work."""
        if not storage_configured():
            logging.warning("archiver disabled: no durable archive target is configured")
            stop.wait()
            return
        while not stop.is_set():
            try:
                # Archiving a full week can allocate much more memory than the
                # live worker. Let the OS reclaim that memory when it finishes.
                count = _run_archive_command(command="archive-once", task=task, stop=stop)
                if count:
                    logging.info("archived one weekly file with %d %s events", count, task.TASK_NAME)
                    engine = sessions.kw.get("bind")
                    if engine is not None:
                        release_sqlite_file_cache(engine=engine)
                while not stop.is_set() and _run_archive_command(command="score-week-once", task=task, stop=stop):
                    pass
            except Exception:
                # Source rows remain in SQLite and a later cycle retries.
                logging.exception("archiver cycle failed")
            try:
                count = _run_archive_command(command="purge-archive-once", task=task, stop=stop)
                if count:
                    logging.info("purged %d archived SQLite rows for %s", count, task.TASK_NAME)
            except Exception:
                logging.exception("archive retention cycle failed")
            stop.wait(CONFIG.archive_interval_seconds)

    def reclaim_cache() -> None:
        # SQLite's database pages accumulate in Linux's file cache, which
        # Railway includes in billed memory even after queries finish.
        while not stop.wait(300):
            try:
                engine = sessions.kw.get("bind")
                if engine is not None:
                    before = _cgroup_memory()
                    release_sqlite_file_cache(engine=engine)
                    after = _cgroup_memory()
                    if before is not None and after is not None:
                        database = engine.url.database
                        wal_path = Path(database + "-wal") if database else None
                        try:
                            wal_bytes = wal_path.stat().st_size if wal_path is not None else 0
                        except FileNotFoundError:
                            wal_bytes = 0
                        logging.info(
                            "memory bytes before/after SQLite cache reclaim "
                            "(total, anon, file, inactive_file): %s / %s; wal=%d",
                            before,
                            after,
                            wal_bytes,
                        )
            except OSError:
                logging.exception("could not release SQLite file cache")

    threads = [
        threading.Thread(
            target=_supervised(
                stop=stop,
                failures=failures,
                name=source.name,
                target=lambda *, source=source: collect_source(
                    sessions=sessions, task=task, source=source, stop=stop, hot=hot
                ),
            ),
            name=source.name,
        )
        for source in task.sources
    ]
    threads.extend(
        [
            threading.Thread(
                target=_supervised(
                    stop=stop,
                    failures=failures,
                    name="resolutions",
                    target=lambda: maintain_resolutions(sessions=sessions, task=task, stop=stop, hot=hot),
                ),
                name="resolutions",
            ),
            threading.Thread(
                target=_supervised(
                    stop=stop,
                    failures=failures,
                    name="learner",
                    target=lambda: learner(sessions=sessions, task=task, stop=stop, hot=hot, heartbeat=False),
                ),
                name="learner",
            ),
            threading.Thread(
                target=_supervised(
                    stop=stop,
                    failures=failures,
                    name="live-scores",
                    target=lambda: live_scores.run(sessions=sessions, stop=stop),
                ),
                name="live-scores",
            ),
            threading.Thread(
                target=_supervised(stop=stop, failures=failures, name="archiver", target=archive), name="archiver"
            ),
            threading.Thread(
                target=_supervised(stop=stop, failures=failures, name="cache-reclaimer", target=reclaim_cache),
                name="cache-reclaimer",
            ),
        ]
    )

    def detail() -> str:
        return json.dumps({"hot_store": hot.stats(), "live_scores": live_scores.snapshot})

    with (
        _shutdown_signals(stop=stop, enabled=install_signal_handlers),
        Heartbeat(sessions=sessions, task_name=task.TASK_NAME, role="task-runtime", detail=detail),
    ):
        _run_threads(stop=stop, failures=failures, threads=threads, failure_context="task runtime")


def run_tasks(*, sessions: sessionmaker[Session], tasks: list[TaskDefinition]) -> None:
    """Run all task runtimes in one Railway worker process.

    One process lets each task keep its hot store in RAM, while the shared
    supervisor owns signal handling. A failure in any task ends the worker so
    Railway restarts it cleanly instead of silently leaving a task behind.
    """
    if not tasks:
        raise ValueError("at least one task is required")

    stop = threading.Event()
    failures: queue.SimpleQueue[Failure] = queue.SimpleQueue()

    def run(*, task: TaskDefinition) -> None:
        try:
            run_task(sessions=sessions, task=task, stop=stop, install_signal_handlers=False)
            if not stop.is_set():
                raise RuntimeError(f"task runtime {task.TASK_NAME!r} stopped unexpectedly")
        except BaseException as error:
            failures.put(Failure(name=task.TASK_NAME, error=error))
            stop.set()

    threads = [
        threading.Thread(target=run, kwargs={"task": task}, name=f"task-runtime-{task.TASK_NAME}") for task in tasks
    ]
    with _shutdown_signals(stop=stop, enabled=True):
        _run_threads(stop=stop, failures=failures, threads=threads, failure_context="task runtime")
