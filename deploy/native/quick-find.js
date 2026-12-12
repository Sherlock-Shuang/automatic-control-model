export function bindQuickFind({ placeholder, entries, changes, onError }) {
  const trigger = document.getElementById('quick-find');
  if (!trigger) return;
  const shortcut = trigger.querySelector('kbd');
  if (shortcut && /Mac|iPhone|iPad/.test(navigator.platform)) shortcut.textContent = '⌘ K';
  const dialog = document.createElement('dialog');
  dialog.className = 'quick-dialog';
  dialog.setAttribute('aria-label', '快速查找');
  dialog.innerHTML = `<div class="quick-bar"><svg aria-hidden="true" viewBox="0 0 24 24"><circle cx="10.5" cy="10.5" r="6.5"/><path d="m16 16 5 5"/></svg><input type="text" role="combobox" aria-label="查找栏目或记录" aria-autocomplete="list" aria-expanded="true" aria-controls="quick-options" autocomplete="off"><button type="button" class="quick-close" aria-label="关闭快速查找">取消</button></div><div class="quick-options" role="listbox" id="quick-options" aria-label="查找结果"></div><p class="quick-empty" role="status" hidden>没有找到，试试更短的关键词。</p>`;
  const input = dialog.querySelector('input'), list = dialog.querySelector('[role="listbox"]');
  const empty = dialog.querySelector('.quick-empty');
  input.placeholder = placeholder;
  let matches = [], active = 0;
  function highlight(index, scroll) {
    active = index;
    const rows = list.querySelectorAll('[role="option"]');
    for (const [i, row] of rows.entries()) {
      row.setAttribute('aria-selected', String(i === active));
    }
    const row = rows[active];
    if (row) {
      input.setAttribute('aria-activedescendant', row.id);
      if (scroll) row.scrollIntoView({block:'nearest'});
    } else input.removeAttribute('aria-activedescendant');
  }
  const normalize = text => String(text).normalize('NFKC').toLowerCase();
  function refresh() {
    const tabs = Array.from(document.querySelectorAll('nav button[data-tab], nav button[data-view]'),
      tab => ({label:tab.getAttribute('aria-label') || tab.textContent.trim(), group:'栏目', icon:tab.querySelector('svg'), select:() => tab.click()}));
    const terms = normalize(input.value.trim()).split(/\s+/);
    matches = [...tabs, ...entries()].filter(item => terms.every(term => normalize(item.label + ' ' + item.group).includes(term)));
    list.replaceChildren();
    let previousGroup;
    matches.forEach((item, index) => {
      if (item.group !== previousGroup) {
        const heading = document.createElement('div');
        heading.className = 'quick-group'; heading.textContent = item.group;
        heading.setAttribute('role','presentation'); list.append(heading);
        previousGroup = item.group;
      }
      const row = document.createElement('div');
      row.id = 'quick-option-' + index;
      row.dataset.index = String(index);
      row.setAttribute('role', 'option');
      row.setAttribute('aria-label', item.label + '，' + item.group);
      const label = document.createElement('span'), key = document.createElement('kbd');
      label.textContent = item.label; key.textContent = '↵'; key.setAttribute('aria-hidden','true');
      if (item.icon) row.append(item.icon.cloneNode(true));
      row.append(label, key); list.append(row);
    });
    empty.hidden = Boolean(matches.length);
    highlight(0, false);
    list.scrollTop = 0;
  }
  async function choose(index) {
    const item = matches[index];
    if (!item) return;
    dialog.close();
    try { await item.select(); }
    catch (error) { onError(error.message || '暂时无法打开，请重试。'); }
  }
  list.addEventListener('pointerdown', event => event.preventDefault());
  list.addEventListener('pointermove', event => {
    const row = event.target.closest('[role="option"]');
    if (event.pointerType === 'mouse' && row && Number(row.dataset.index) !== active) highlight(Number(row.dataset.index), false);
  });
  list.addEventListener('click', event => {
    const row = event.target.closest('[role="option"]');
    if (row) void choose(Number(row.dataset.index));
  });
  input.addEventListener('input', refresh);
  input.addEventListener('keydown', event => {
    if (event.isComposing || event.keyCode === 229 || !matches.length) return;
    if (event.key === 'Enter') { event.preventDefault(); void choose(active); }
    if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
      event.preventDefault();
      const next = active + (event.key === 'ArrowDown' ? 1 : -1);
      highlight((next + matches.length) % matches.length, true);
    }
  });
  const observer = new MutationObserver(() => { if (dialog.open) refresh(); });
  function open() {
    if (dialog.open || document.querySelector('dialog:modal')) return;
    input.value = ''; refresh(); dialog.showModal(); input.focus();
    if (changes) observer.observe(changes, {childList:true, subtree:true, characterData:true});
  }
  dialog.addEventListener('close', () => observer.disconnect());
  dialog.querySelector('.quick-close').onclick = () => dialog.close();
  dialog.addEventListener('click', event => {
    // Native dialogs send backdrop clicks to the dialog element.
    if (event.target === dialog) {
      const r = dialog.getBoundingClientRect();
      if (event.clientX < r.left || event.clientX > r.right || event.clientY < r.top || event.clientY > r.bottom) dialog.close();
    }
  });
  document.body.append(dialog);
  trigger.disabled = false;
  trigger.addEventListener('click', open);
  document.addEventListener('keydown', event => {
    if ((event.ctrlKey || event.metaKey) && !event.altKey && !event.shiftKey && !event.isComposing &&
        event.key.toLowerCase() === 'k' && (!document.querySelector('dialog:modal') || dialog.open)) {
      event.preventDefault();
      if (!event.repeat) { if (dialog.open) dialog.close(); else open(); }
    }
  });
}
