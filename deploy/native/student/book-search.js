import {api, button, el, sourceTitle} from './ui.js';

// Both entry points use the literal textbook index. Opening a result keeps
// the search on screen so students can check several passages in succession.
export function bookSearch(open) {
  const section = el('div', null, 'book-search');
  const form = el('form', null, 'book-search-form'), input = el('input', null, 'field');
  input.type = 'search';
  input.enterKeyHint = 'search';
  input.placeholder = '在教材内搜索';
  input.setAttribute('aria-label', input.placeholder);
  input.maxLength = 300;
  input.required = true;
  const submit = el('button', '搜索'); submit.type = 'submit';
  const status = el('p', null, 'search-status'); status.setAttribute('role', 'status');
  const list = el('div', null, 'search-results');
  form.setAttribute('role', 'search');
  form.append(input, submit); section.append(form, status, list);
  let sequence = 0;
  input.oninput = () => { sequence++; list.replaceChildren(); status.textContent = ''; };
  form.onsubmit = async event => {
    event.preventDefault();
    const q = input.value.trim();
    if (!q) { input.focus(); return; }
    if (matchMedia('(pointer: coarse)').matches) input.blur();
    const current = ++sequence;
    list.replaceChildren(); status.textContent = '正在查找原文…';
    try {
      const hits = await api('/book/search?' + new URLSearchParams({q}));
      if (current !== sequence) return;
      status.textContent = hits.length ? '找到 ' + hits.length + ' 个相关页' : '没有找到这段原文，可以换个短一点的词。';
      if (hits.length === 80) status.textContent = '显示前 80 个相关页，可以缩小搜索范围。';
      let shown = 0;
      const more = button('查看更多结果', () => {
        const firstNew = shown;
        appendHits();
        list.children[firstNew]?.focus();
      }, 'search-more');
      function appendHits() {
        more.remove();
        const batch = hits.slice(shown, shown + 5);
        for (const source of batch) {
          const row = button('', () => open(source), 'search-hit');
          const excerpt = source.excerpt || '';
          const text = el('span', excerpt);
          const at = excerpt.toLocaleLowerCase().indexOf(q.toLocaleLowerCase());
          if (at !== -1) text.replaceChildren(excerpt.slice(0, at), el('mark', excerpt.slice(at, at + q.length)), excerpt.slice(at + q.length));
          row.append(el('strong', sourceTitle(source)), text);
          list.append(row);
        }
        shown += batch.length;
        if (shown < hits.length) list.append(more);
      }
      appendHits();
    } catch (error) {
      if (current === sequence) status.textContent = error.message || '搜索失败，请再试一次。';
    }
  };
  return section;
}
