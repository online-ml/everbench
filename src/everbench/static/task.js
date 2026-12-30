let updatedAt = Date.now();
const updated = document.querySelector('[data-updated]');
let modelDetailRequest;
let leaderboardScroll = 0;

function updateAge() {
  const seconds = Math.max(0, (Date.now() - updatedAt) / 1000);
  updated.textContent = `updated ${seconds.toFixed(1)}s ago`;
}

function updateRelativeTimes() {
  document.querySelectorAll('[data-relative-time]').forEach(time => {
    const seconds = Math.max(0, (Date.now() - Date.parse(time.dateTime)) / 1000);
    const units = seconds < 60
      ? [seconds, 's']
      : seconds < 3_600
        ? [seconds / 60, 'm']
        : seconds < 86_400
          ? [seconds / 3_600, 'h']
          : [seconds / 86_400, 'd'];
    time.textContent = `${Math.floor(units[0])}${units[1]} ago`;
    time.title = new Date(time.dateTime).toLocaleString();
  });
}

document.body.addEventListener('htmx:beforeSwap', event => {
  if (event.detail.target.id === 'weekly-leaderboard') {
    leaderboardScroll = event.detail.target.querySelector('.table-scroll')?.scrollLeft ?? 0;
  }
});

document.body.addEventListener('htmx:afterSwap', event => {
  if (event.detail.target.id === 'task-panel') {
    updatedAt = Date.now();
    updateAge();
  }
  if (event.detail.target.id === 'weekly-leaderboard') {
    const table = event.detail.target.querySelector('.table-scroll');
    if (table) table.scrollLeft = leaderboardScroll;
  }
  updateRelativeTimes();
});

document.addEventListener('click', async event => {
  if (event.target instanceof HTMLDialogElement && event.target.open) {
    const bounds = event.target.getBoundingClientRect();
    const clickedOutside = event.clientX < bounds.left
      || event.clientX > bounds.right
      || event.clientY < bounds.top
      || event.clientY > bounds.bottom;
    if (clickedOutside) {
      event.target.close();
      return;
    }
  }

  const trigger = event.target.closest('[data-model-dialog-url]');
  if (!trigger) return;

  const dialog = document.querySelector('[data-persistent-model-dialog]');
  dialog.querySelector('[data-model-dialog-heading]').textContent = trigger.dataset.modelDialogHeading;
  const content = dialog.querySelector('[data-model-dialog-content]');
  modelDetailRequest?.abort();
  modelDetailRequest = new AbortController();
  const request = modelDetailRequest;
  content.textContent = 'Loading…';
  if (!dialog.open) dialog.showModal();
  try {
    const response = await fetch(trigger.dataset.modelDialogUrl, { signal: request.signal });
    const markup = response.ok
      ? await response.text()
      : '<p class="muted">Model details are unavailable.</p>';
    if (modelDetailRequest !== request) return;
    content.innerHTML = markup;
  } catch (error) {
    if (error.name === 'AbortError' || modelDetailRequest !== request) return;
    content.textContent = 'Model details are unavailable.';
  }
  updateRelativeTimes();
});

updateAge();
updateRelativeTimes();
setInterval(updateAge, 100);
setInterval(updateRelativeTimes, 1000);
