import { courseFetch } from '/course-client.js';

export const $ = selector => document.querySelector(selector);
export function el(tag, text, cls) {
  const item = document.createElement(tag);
  if (text !== undefined && text !== null) item.textContent = text;
  if (cls) item.className = cls;
  return item;
}
export function button(label, action, cls) {
  const item = el('button', label, cls);
  item.type = 'button';
  item.addEventListener('click', () => run(action));
  return item;
}
let noticeTimer;
export function notice(message) {
  const node = $('#notice');
  node.textContent = message;
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => { node.textContent = ''; }, 6000);
}
export async function run(task) {
  try { return await task(); } catch (error) { notice(error.message || '操作未完成，请稍后重试。'); }
}
export async function response(path, options) {
  const result = await courseFetch('/student' + path, options);
  if (!result.ok) {
    let detail;
    try { detail = (await result.json()).detail; } catch { /* Non-JSON gateway response. */ }
    throw Error(typeof detail === 'string' ? detail : '请求未完成（' + result.status + '），请稍后重试。');
  }
  return result;
}
export async function api(path, method = 'GET', data) {
  return (await response(path, data === undefined ? {method} : {
    method, headers: {'Content-Type':'application/json'}, body: JSON.stringify(data)
  })).json();
}
export function loadValue(key, fallback) {
  try { return JSON.parse(localStorage.getItem('ac.student.' + key)) ?? fallback; } catch { return fallback; }
}
export function saveValue(key, value) {
  try {
    if (value == null) localStorage.removeItem('ac.student.' + key);
    else localStorage.setItem('ac.student.' + key, JSON.stringify(value));
  } catch { /* The page still works when browser storage is unavailable. */ }
}
function richParts(text) {
  return String(text || '').split(/(\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]|\\\([\s\S]+?\\\)|(?<!\\)\$(?!\$)[^$\n]+?\$|\[[SVP]\d+\]|\*\*[^*\n]+\*\*)/g).filter(Boolean);
}
// Keep the math engine out of the initial chat download. A slow connection can
// still show the formula's source while the first typeset equation is on its way.
let loadingMath;
function typeset(math, latex, displayMode) {
  function render() {
    try { window.katex.render(latex, math, {output:'mathml', displayMode, throwOnError:true, trust:false, strict:'ignore'}); }
    catch { /* The original formula is already visible. */ }
  }
  if (window.katex) { render(); return; }
  loadingMath ??= new Promise((resolve, reject) => {
    const script = document.createElement('script');
    script.src = new URL('./vendor/katex.min.js', import.meta.url).href;
    script.onload = resolve;
    script.onerror = () => { script.remove(); loadingMath = undefined; reject(new Error('KaTeX')); };
    document.head.append(script);
  });
  loadingMath.then(() => { if (math.isConnected) render(); }, () => {});
}
// All ordinary text is inserted as text nodes. KaTeX renders only delimited mathematics.
function richPart(part, cites, open) {
  const citation = cites?.find(s => '[' + s.id + ']' === part);
  if (citation) {
    const where = citation.kind === 'video' ? '课堂 ' + (citation.time_range || '字幕')
      : citation.kind === 'material' ? (citation.location || '课件第 ' + citation.unit + ' 页')
      : citation.page ? '教材 '+citation.page+' 页' : '教材摘录';
    const item = button(where, () => open(citation), 'cite');
    item.dataset.sourceId = citation.id;
    item.setAttribute('aria-label','打开' + (citation.kind === 'video' ? where : sourceTitle(citation) || where));
    item.title = [citation.title, (citation.excerpt || '').slice(0,120)].filter(Boolean).join('\n') || where;
    return item;
  }
  if (/^\[[SVP]\d+\]$/.test(part)) return document.createTextNode('');
  if (part.startsWith('**') && part.endsWith('**')) {
    const strong = el('strong');
    strong.append(...richParts(part.slice(2, -2)).map(value => richPart(value, cites, open)));
    return strong;
  }
  const block = part.startsWith('$$') || part.startsWith('\\[');
  const latex = block || part.startsWith('\\(') ? part.slice(2, -2)
    : part.startsWith('$') && part.endsWith('$') ? part.slice(1, -1) : null;
  if (latex !== null) {
    const math = el(block ? 'div' : 'span', part);
    typeset(math, latex, block);
    return math;
  }
  return document.createTextNode(part);
}
function tableCells(line) {
  const cells = [''];
  const text = line.trim().replace(/^\||(?<!\\)\|$/g, '');
  for (const part of richParts(text)) {
    const fragments = /^(?:\$|\\\(|\*\*)/.test(part) ? [part] :
      part.split(/(?<!\\)\|/).map(value => value.replace(/\\\|/g, '|'));
    cells[cells.length - 1] += fragments[0];
    cells.push(...fragments.slice(1));
  }
  return cells.map(cell => cell.trim());
}

function answerBlocks(text) {
  const lines = text.split(/(\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\])/g)
    .flatMap((part, i) => i % 2 ? [part] : part.split(/\r?\n/));
  const blocks = [];
  let paragraph = [];
  const flush = () => {
    if (paragraph.length) blocks.push({tag:'div', text:paragraph.join('\n')});
    paragraph = [];
  };
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    if (!line.trim()) { flush(); continue; }
    const heading = /^(#{1,6})\s+(.+)$/.exec(line);
    const list = /^\s*(?:(\d+)[.)]|[-*+])\s+(.+)$/.exec(line);
    if (heading) {
      flush(); blocks.push({tag:'h' + Math.min(6, heading[1].length + 2), text:heading[2]});
    } else if (line.includes('|') && /^\s*\|?[ :|-]*-{3,}[ :|-]*\|?\s*$/.test(lines[i + 1] || '')) {
      const headers = tableCells(line), alignment = tableCells(lines[i + 1]);
      if (alignment.length !== headers.length || !alignment.every(col => /^:?-{3,}:?$/.test(col))) {
        paragraph.push(line); continue;
      }
      flush();
      const rows = [headers]; i++;
      while (lines[i + 1]?.includes('|')) {
        const row = tableCells(lines[i + 1]);
        if (row.length !== headers.length) break;
        rows.push(row); i++;
      }
      blocks.push({tag:'table', rows, text:JSON.stringify(rows)});
    } else if (list) {
      flush();
      const tag = list[1] ? 'ol' : 'ul';
      const items = [list[2]];
      const nextItem = tag === 'ol' ? /^\s*\d+[.)]\s+(.+)$/ : /^\s*[-*+]\s+(.+)$/;
      let next;
      while ((next = nextItem.exec(lines[i + 1] || ''))) { items.push(next[1]); i++; }
      blocks.push({tag, items, start:list[1], text:JSON.stringify([list[1],items])});
    } else paragraph.push(line);
  }
  flush();
  return blocks;
}

// Reuse complete tokens in a growing paragraph so typeset formulas retain their DOM and selection.
function inlineRenderer(node, cites, open) {
  let rendered = [];
  return text => {
    const parts = richParts(text);
    let i = 0;
    while (i < rendered.length && rendered[i] === parts[i]) i++;
    if (i === rendered.length - 1 && node.lastChild?.nodeType === Node.TEXT_NODE &&
        node.lastChild.data === rendered[i] && parts[i]?.startsWith(rendered[i]) &&
        !/^(?:\$|\\[([]|\*\*|\[[SVP])/.test(parts[i])) {
      node.lastChild.appendData(parts[i].slice(rendered[i].length)); i++;
    }
    while (node.childNodes.length > i) node.lastChild.remove();
    node.append(...parts.slice(i).map(part => richPart(part, cites, open)));
    rendered = parts;
  };
}

export function streamRenderer(node, cites = [], open = () => {}) {
  let previous = [];
  return text => {
    const blocks = answerBlocks(text);
    const active = blocks.map((block, i) => {
      const old = previous[i];
      if (old?.tag === block.tag && old.text === block.text) return old;
      if (old?.tag === block.tag && old.paint) {
        old.paint(block.text); old.text = block.text; return old;
      }
      let element, paint;
      if (block.rows) {
        element = el('div', null, 'answer-table');
        const table = el('table'); element.append(table);
        const head = table.createTHead(), body = table.createTBody();
        block.rows.forEach((cells, n) => {
          const row = (n ? body : head).insertRow();
          for (const value of cells) {
            const cell = el(n ? 'td' : 'th'); if (!n) cell.scope = 'col';
            row.append(cell); inlineRenderer(cell, cites, open)(value);
          }
        });
      } else if (block.items) {
        element = el(block.tag);
        if (block.start) element.start = Number(block.start);
        for (const value of block.items) {
          const item = el('li'); element.append(item); inlineRenderer(item, cites, open)(value);
        }
      } else {
        element = el(block.tag, null, block.tag === 'div' ? 'answer-paragraph' : '');
        paint = inlineRenderer(element, cites, open); paint(block.text);
      }
      if (old) old.element.replaceWith(element); else node.append(element);
      return {tag:block.tag, text:block.text, element, paint};
    });
    for (const stale of previous.slice(active.length)) stale.element.remove();
    previous = active;
  };
}

export function rich(node, text, cites = [], open = () => {}) {
  node.replaceChildren();
  if (node.matches('.answer-body,.note-excerpt')) streamRenderer(node, cites, open)(text || '');
  else inlineRenderer(node, cites, open)(text || '');
}
export const sourceTitle = s => s.kind === 'video' ? (s.time_range || '课堂字幕')
  : s.kind === 'material' ? (s.location || s.title || '教师课件') : s.page ? '教材 PDF 第 ' + s.page + ' 页' : '教材摘录';
// References in a saved turn can use its source ID. Previews and review cards
// must still work without the original conversation being open.
export function standaloneSource(s) {
  if (!s) return false;
  if (s.kind === 'video') return !!(s.transcript && s.digest && Number.isFinite(s.start_ms) && Number.isFinite(s.end_ms));
  if (s.kind === 'material') return !!(s.material_id && Number.isInteger(s.unit) && s.unit > 0);
  return Number.isInteger(s.page) && s.page > 0;
}
export function refFor(s, turn) {
  if (turn && s.id) return {turn, id:s.id};
  if (s.kind === 'material') return {kind:'material', material_id:s.material_id, unit:s.unit};
  if (s.kind === 'video') return {kind:'video', transcript:s.transcript, digest:s.digest, start_ms:s.start_ms, end_ms:s.end_ms};
  return {kind:'book', page:s.page, ...(Number.isInteger(s.passage)?{passage:s.passage}:{}), ...(s.bbox?{bbox:s.bbox}:{}), ...(s.quote?{quote:s.quote}:{})};
}
export function download(blob, filename) {
  const addr = URL.createObjectURL(blob);
  const a = el('a'); a.href = addr; a.download = filename; a.click();
  setTimeout(() => URL.revokeObjectURL(addr), 30000);
}
