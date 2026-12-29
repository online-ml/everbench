from __future__ import annotations

from sqlalchemy.orm import Session

from everbench import artifacts, model_store
from everbench.weather_models import WEATHER_TASKS, make_model, names, roster


def register_weather_models(*, session: Session, task_name: str) -> None:
    if task_name not in WEATHER_TASKS:
        return
    model_store.lock_model_registrations(session=session, task_name=task_name)
    specs = roster(task_name=task_name)
    for name in names(task_name=task_name):
        identifier = f"river-{name}"
        if model_store.model_registration(session=session, task_name=task_name, model_id=identifier) is not None:
            continue
        model = make_model(task_name=task_name, name=name)
        payload = artifacts.dumps(model=model)
        mode = specs[name].mode if name in specs else None
        definition = (
            "from everbench.weather_models import make_model\n\n"
            f"model = make_model(task_name={task_name!r}, name={name!r}, mode={mode!r})\n"
        )
        artifact = model_store.store_artifact(
            session=session,
            payload=payload,
            signature=artifacts.sign(payload=payload),
            metadata={
                "class_name": name,
                "class_definition": definition,
                "source": "weather-reference",
                "reference": True,
            },
        )
        model_store.register_model(
            session=session, task_name=task_name, model_id=identifier, owner="River", artifact_id=artifact.artifact_id
        )
