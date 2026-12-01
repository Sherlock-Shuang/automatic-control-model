import { courseFetch } from '/course-client.js';

export const el = id => document.getElementById(id);
export const enc = encodeURIComponent;
export function node(tag, text, css) {
  const item = document.createElement(tag);
  if (text != null) item.textContent = text;
  if (css) item.className = css;
  return item;
}
export function notice(text, error = false) {
  const box = el('status');
  box.hidden = !text;
  box.textContent = text;
  box.classList.toggle('error', error);
}
export async function run(button, work) {
  if (button.disabled) return;
  button.disabled = true;
  try { await work(); } catch (e) { notice(e.message || '操作失败，请重试。', true); }
  finally { button.disabled = false; }
}
export function bind(id, work) {
  const button = el(id);
  button.addEventListener('click', () => run(button, work));
}
export function action(label, work) {
  const button = node('button', label);
  button.type = 'button';
  button.addEventListener('click', () => run(button, work));
  return button;
}
export function field(label, input) {
  const item = node('label', label);
  item.append(input);
  return item;
}
export function choices(select, options, current) {
  select.replaceChildren(...options.map(([value, title]) => new Option(title, value)));
  if (options.some(([v]) => v === current)) select.value = current;
}
export async function request(path, options = {}) {
  const response = await courseFetch('/teacher' + path, options);
  if (!response.ok) {
    let message = '';
    try {
      const { detail } = await response.json();
      message = typeof detail === 'string' ? detail : detail?.[0]?.msg;
    } catch {}
    throw new Error(message || '服务暂时无法完成操作（' + response.status + '），请重试。');
  }
  return response;
}
export const read = async (path, options) => (await request(path, options)).json();
export function post(data, extra = {}) {
  return {method: 'POST', body: JSON.stringify(data), headers: {'Content-Type': 'application/json', ...extra}};
}
export function form(input, name = 'file') {
  if (!input.files[0]) throw new Error('请先选择文件。');
  const body = new FormData();
  body.append(name, input.files[0]);
  return body;
}
export function saveBlob(blob, name) {
  const url = URL.createObjectURL(blob);
  const link = node('a');
  link.href = url;
  link.download = name;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 30000);
}
export async function download(path, name, options) {
  saveBlob(await (await request(path, options)).blob(), name);
}
export const changed = (id, work) => el(id).addEventListener('change', () => Promise.resolve().then(work).catch(e => notice(e.message, true)));
