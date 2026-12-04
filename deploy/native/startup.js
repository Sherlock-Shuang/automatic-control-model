// Inlined in each role's HTML so a visible tab works during a slow script download.
(() => {
  let selected;
  let status;
  let findRequested = false;
  function requestFind(requested) {
    const button = document.getElementById('quick-find');
    if (!button) return;
    findRequested = requested;
    const label = button.querySelector('span');
    if (label) label.textContent = requested ? '正在打开…' : '快速查找';
    button.setAttribute('aria-busy', String(requested));
  }
  function earlyShortcut(event) {
    if (event.key === 'Escape' && findRequested) requestFind(false);
    if ((event.ctrlKey || event.metaKey) && !event.altKey && !event.shiftKey && !event.isComposing &&
        event.key.toLowerCase() === 'k' && document.getElementById('quick-find')) {
      event.preventDefault();
      if (!event.repeat) requestFind(!findRequested);
    }
  }
  function selectEarly(event) {
    if (event.target.closest?.('#quick-find')) { requestFind(true); return; }
    const tab = event.target.closest?.('nav button[data-view], nav button[data-tab]');
    if (!tab) return;
    if (findRequested) requestFind(false);
    selected = tab.dataset.view || tab.dataset.tab;
    for (const other of tab.closest('nav').querySelectorAll('button')) {
      if (other === tab) other.setAttribute('aria-current', 'page');
      else other.removeAttribute('aria-current');
    }
    const heading = document.querySelector('main h1');
    if (!heading) return;
    heading.textContent = tab.textContent.trim();
    for (const section of document.querySelectorAll('main > section')) section.hidden = true;
    if (!status) {
      status = document.createElement('p');
      status.setAttribute('role', 'status');
      heading.closest('header').after(status);
    }
    status.textContent = '正在打开' + heading.textContent + '…';
  }
  document.addEventListener('click', selectEarly);
  document.addEventListener('keydown', earlyShortcut);
  window.takeStartupTab = () => {
    document.removeEventListener('click', selectEarly);
    document.removeEventListener('keydown', earlyShortcut);
    status?.remove();
    if (findRequested) {
      requestFind(false);
      queueMicrotask(() => document.getElementById('quick-find')?.click());
    }
    return selected;
  };
})();
