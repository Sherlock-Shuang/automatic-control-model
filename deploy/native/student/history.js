import {button, el, loadValue, saveValue} from './ui.js';

// A fresh message, a rename and a pin may come from three different tabs.
// Store each preference separately from the existing history record.
const prefix = 'ac.student.';
const pref = (field, token) => 'organize.' + field + '.' + token;

export function readHistory() {
  const entries = new Map();
  function add(row) {
    if (typeof row?.token === 'string' && row.token && typeof row.title === 'string') entries.set(row.token, row);
  }
  const legacy = loadValue('recents', []);
  if (Array.isArray(legacy)) legacy.forEach(add);
  let keys = [];
  try { keys = Object.keys(localStorage); } catch { /* private browsing */ }
  for (const key of keys) {
    if (key.startsWith(prefix + 'history.')) add(loadValue(key.slice(prefix.length)));
  }
  return [...entries.values()].map(({token,title,updated}) => {
    const name = loadValue(pref('name', token));
    return {
      token, title, updated: Number(updated) || 0,
      name: typeof name === 'string' ? name.trim() : '',
      pinned: loadValue(pref('pin', token)) === true,
      archived: loadValue(pref('archive', token)) === true
    };
  }).sort((a,b) => a.archived - b.archived || b.pinned - a.pinned || b.updated - a.updated);
}

function makeDialog(title, css) {
  const dialog = el('dialog', null, 'history-dialog ' + css);
  dialog.setAttribute('aria-label', title);
  const head = el('div', null, 'history-heading');
  const close = button('×', () => dialog.close(), 'history-close');
  close.setAttribute('aria-label', '关闭' + title);
  head.append(el('h2',title), close);
  dialog.append(head);
  dialog.addEventListener('click', event => {
    if (event.target !== dialog) return;
    const r = dialog.getBoundingClientRect();
    if (event.clientX < r.left || event.clientX > r.right || event.clientY < r.top || event.clientY > r.bottom) dialog.close();
  });
  document.body.append(dialog);
  return dialog;
}

export function bindHistory({list, openChat, refresh}) {
  let rows = [], archived = false;
  const manager = makeDialog('管理对话','history-manager');
  const search = el('input');
  search.type = 'search';
  search.placeholder = '搜索标题或最初的问题';
  search.setAttribute('aria-label',search.placeholder);
  const tabs = el('div', null, 'history-filters');
  const activeTab = button('对话', () => filter(false));
  const archiveTab = button('已归档', () => filter(true));
  tabs.append(activeTab,archiveTab);
  const results = el('div', null, 'history-results');
  manager.append(search, tabs, results);
  search.oninput = fillResults;
  function filter(showArchive) {
    archived = showArchive;
    activeTab.setAttribute('aria-pressed',String(!archived));
    archiveTab.setAttribute('aria-pressed',String(archived));
    fillResults(); results.scrollTop = 0;
  }
  function manage(showArchive) {
    search.value = '';
    filter(showArchive);
    manager.showModal();
    if (!matchMedia('(pointer: coarse)').matches) search.focus();
  }
  function fillResults() {
    const normalize = text => text.normalize('NFKC').toLowerCase();
    const terms = normalize(search.value.trim()).split(/\s+/);
    const found = rows.filter(row => row.archived === archived &&
      terms.every(term => normalize(row.name + ' ' + row.title).includes(term)));
    results.replaceChildren(...found.map(row => conversation(row, false)));
    if (!found.length) {
      const empty = search.value.trim() ? '没有匹配的对话。' : archived ? '还没有归档的对话。' : '最近的对话都已归档。';
      results.append(el('p', empty, 'history-empty'));
    }
  }

  const edit = makeDialog('整理对话', 'history-edit');
  const form = el('form'), label = el('label','对话标题'), name = el('input');
  name.maxLength = 120; name.autocomplete = 'off';
  label.append(name);
  const save = el('button','保存标题','history-save');
  save.type = 'submit';
  const actions = el('div', null, 'history-actions');
  const status = el('p', null, 'history-error');
  status.setAttribute('role','status');
  form.append(label,save);
  edit.append(form,actions,el('p','整理结果保存在当前浏览器。','history-storage'),status);
  function organize(row) {
    status.textContent = '';
    name.value = row.name || row.title.slice(0,name.maxLength);
    function set(field, value) {
      const key = pref(field,row.token);
      saveValue(key, value);
      if (loadValue(key,null) !== value) {
        status.textContent = '浏览器无法保存，请检查存储空间和权限。';
        return;
      }
      edit.close();
      refresh();
    }
    form.onsubmit = event => {
      event.preventDefault();
      const value = name.value.trim();
      if (!value) { status.textContent = '请填写对话标题。'; name.focus(); return; }
      set('name', value === row.title ? null : value);
    };
    actions.replaceChildren();
    if (!row.archived) actions.append(button(row.pinned ? '取消置顶' : '置顶', () => set('pin', !row.pinned)));
    actions.append(button(row.archived ? '恢复到对话列表' : '归档', () => set('archive', !row.archived)));
    if (row.name) actions.append(button('恢复原标题', () => set('name', null)));
    edit.showModal();
  }

  function conversation(row, inRail, current) {
    const item = el('div',null,'history-row');
    const title = row.name || row.title;
    const open = button(title, () => { if (manager.open) manager.close(); return openChat(row.token); }, 'history-title');
    open.title = title;
    open.toggleAttribute('selected',row.token === current);
    if (!inRail && row.name) open.append(el('span',row.title));
    if (row.pinned && !row.archived) {
      const pin = el('span',null,'history-pin');
      pin.setAttribute('aria-label','已置顶');
      pin.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="m14 3 7 7M15 4l-6 5-4 .5 9.5 9.5.5-4 5-6M10 14l-6 6"/></svg>';
      item.append(pin);
    }
    const options = button('···', () => organize(row), 'history-more');
    options.setAttribute('aria-label','整理对话 ' + title);
    options.setAttribute('aria-haspopup','dialog');
    item.append(open,options);
    return item;
  }
  function render(history, current) {
    rows = history;
    const recent = rows.filter(r => !r.archived).slice(0,12);
    list.replaceChildren(...recent.map(row => conversation(row, true, current)));
    if (rows.length) {
      const controls = el('div',null,'history-rail-head');
      const all = button(recent.length ? '全部' : '查看归档', () => manage(!recent.length));
      all.setAttribute('aria-label','管理对话');
      all.setAttribute('aria-haspopup','dialog');
      controls.append(el('span','最近对话'),all);
      list.append(controls);
    }
    if (manager.open) fillResults();
  }
  function entries() {
    if (!rows.length) return [];
    return [
      ...rows.filter(r => !r.archived).map(r => ({
        label:r.name || r.title, group:r.pinned ? '置顶对话' : '对话', select:() => openChat(r.token)
      })),
      {label:'管理对话',group:'整理',select:() => manage(false)},
      ...(rows.some(r => r.archived) ? [{label:'已归档对话',group:'整理',select:() => manage(true)}] : [])
    ];
  }
  window.addEventListener('storage', event => {
    if (event.key === null || event.key === prefix + 'recents' ||
        event.key.startsWith(prefix + 'history.') || event.key.startsWith(prefix + 'organize.')) refresh();
  });
  return {render, entries};
}
