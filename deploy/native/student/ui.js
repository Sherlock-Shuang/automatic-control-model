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
  try { localStorage.setItem('ac.student.' + key, JSON.stringify(value)); } catch { /* URL remains usable. */ }
}
export function rich(node, text, cites = [], open = () => {}) {
  node.replaceChildren();
  // All ordinary text is inserted as text nodes. KaTeX renders only delimited mathematics.
  const parts = String(text || '').split(/(\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]|\\\([\s\S]+?\\\)|(?<!\\)\$(?!\$)[^$\n]+?\$|\[[SVP]\d+\]|\*\*[^*\n]+\*\*)/g);
  for (const part of parts) {
    if (!part) continue;
    const citation = cites.find(s => '[' + s.id + ']' === part);
    if (citation) { node.append(button(part, () => open(citation), 'cite')); continue; }
    if (part.startsWith('**') && part.endsWith('**')) { node.append(el('strong', part.slice(2, -2))); continue; }
    const block = part.startsWith('$$') || part.startsWith('\\[');
    const latex = block || part.startsWith('\\(') ? part.slice(2, -2)
      : part.startsWith('$') && part.endsWith('$') ? part.slice(1, -1) : null;
    if (latex !== null && window.katex) {
      const math = el(block ? 'div' : 'span');
      try { window.katex.render(latex, math, {output:'mathml', displayMode:block, throwOnError:true, trust:false, strict:'ignore'}); }
      catch { math.textContent = part; }
      node.append(math);
    } else node.append(document.createTextNode(part));
  }
}
export const sourceTitle = s => s.kind === 'video' ? (s.time_range || '课堂字幕')
  : s.kind === 'material' ? s.location : s.page ? '教材 PDF 第 ' + s.page + ' 页' : '教材摘录';
export function refFor(s, turn) {
  if (turn && s.id) return {turn, id:s.id};
  if (s.kind === 'material') return {kind:'material', material_id:s.material_id, unit:s.unit};
  if (s.kind === 'video') return {kind:'video', transcript:s.transcript, digest:s.digest, start_ms:s.start_ms, end_ms:s.end_ms};
  return {kind:'book', page:s.page, ...(Number.isInteger(s.passage)?{passage:s.passage}:{}), ...(s.bbox?{bbox:s.bbox}:{})};
}
export function download(blob, filename) {
  const addr = URL.createObjectURL(blob);
  const a = el('a'); a.href = addr; a.download = filename; a.click();
  setTimeout(() => URL.revokeObjectURL(addr), 30000);
}
