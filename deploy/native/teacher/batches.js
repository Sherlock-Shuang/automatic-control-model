import {el, enc, node, action, bind, choices, read} from './ui.js';
import {renewCourseLogin} from '/course-client.js';

const labels = {missing:'待上传', uploaded:'已上传', queued:'等待批改', running:'正在批改', done:'已完成', failed:'失败'};
const collection = task => '/grading/tasks/' + enc(task) + '/batches';
const endpoint = (task, id) => collection(task) + '/' + enc(id);
let task = '', chosen = '', generation = 0, timer, transferring = false;
let summaries = [], reportsChanged;
let unconfirmedPolls = 0;
const visible = () => !document.hidden && !el('grading').hidden;
const isActive = b => b.state === 'queued' || b.state === 'running';
const acceptedKey = b => 'course-batch-accepted-' + b.id;
const acknowledged = b => localStorage.getItem(acceptedKey(b)) === String(b.generation);

export function uploadingBatch() {return transferring;}
export async function hexDigest(data) {
  const bytes = new Uint8Array(await crypto.subtle.digest('SHA-256', data));
  return Array.from(bytes, b => b.toString(16).padStart(2,'0')).join('');
}
function message(id, text) {
  const box = el(id);
  box.textContent = text;
  box.hidden = !text;
}
function timestamp(b) {
  const raw = b.created_at;
  const date = new Date(typeof raw === 'number' && raw < 1e12 ? raw * 1000 : raw);
  return Number.isNaN(date.getTime()) ? '' : date.toLocaleString('zh-CN',{month:'numeric',day:'numeric',hour:'2-digit',minute:'2-digit'});
}
function batchState(b) {
  if (b.state === 'uploading') return acknowledged(b) ? '已交给后台，等待批改' : b.uploaded === b.total ? '等待提交批改' : '等待上传答卷';
  if (b.state === 'completed') {
    if (b.failed && acknowledged(b) && localStorage.getItem(acceptedKey(b) + '-retry') === String(b.generation)) return '失败答卷已提交重试';
    return b.failed ? '已结束，部分答卷需重试' : '批改完成';
  }
  return b.running || b.state === 'running' ? '后台批改中' : '等待后台批改';
}
function planNextPoll(receivedStatus) {
  clearTimeout(timer);
  if (!task || !visible() || transferring) return;
  const active = summaries.some(isActive);
  const awaitingWorker = summaries.some(b => (b.state === 'uploading' && acknowledged(b)) ||
    (b.state === 'completed' && b.failed && localStorage.getItem(acceptedKey(b) + '-retry') === String(b.generation)));
  if (!active && !awaitingWorker) return;
  if (receivedStatus && active) unconfirmedPolls = 0;
  else if (++unconfirmedPolls > 10) {
    const detail = el('batch-error').textContent;
    message('batch-error', (detail ? detail + ' ' : '') + '自动刷新已暂停，点“刷新进度”可查看最新结果。');
    return;
  }
  timer = setTimeout(pollBatches,8000);
}
export function resetBatches(nextTask) {
  task = nextTask; chosen = ''; summaries = []; generation++; clearTimeout(timer);
  el('batch-empty').hidden = false; el('batch-panel').hidden = true; el('batch-details').open = false;
  el('batch-items').replaceChildren(); message('batch-transfer',''); message('batch-error','');
}
async function fillItems() {
  const current = task, id = chosen, revision = generation;
  if (!id || !el('batch-details').open) return;
  try {
    const batch = await read(endpoint(current,id));
    if (current !== task || chosen !== id || generation !== revision || !el('batch-details').open) return;
    const rows = batch.items.map(item => {
      const row = node('li',item.name);
      row.append(node('span',labels[item.state] || item.state));
      if (item.error) row.append(node('p',item.error));
      return row;
    });
    el('batch-items').replaceChildren(...rows);
  } catch (error) {
    if (current === task && chosen === id) message('batch-error',error.message);
  }
}
function renderSummary() {
  const b = summaries.find(row => row.id === chosen);
  el('batch-empty').hidden = Boolean(b); el('batch-panel').hidden = !b;
  if (!b) return;
  const uploading = b.state === 'uploading';
  el('batch-state').textContent = batchState(b);
  el('batch-count').textContent = (uploading ? '已上传 ' + b.uploaded : '已处理 ' + (b.done + b.failed)) + ' / ' + b.total + ' 份';
  const bar = el('batch-progress');
  bar.max = b.total;
  bar.value = uploading ? b.uploaded : b.done + b.failed;
  bar.setAttribute('aria-label',uploading ? '上传进度' : '批改进度');
  el('batch-counts').textContent = uploading ? '' : '已完成 ' + b.done + ' 份 · 批改中 ' + b.running + ' 份 · 待批 ' + b.queued + ' 份 · 失败 ' + b.failed + ' 份';
  const buttons = el('batch-actions'); buttons.replaceChildren();
  if (uploading && b.uploaded < b.total) {
    const picker = node('input'); picker.type = 'file'; picker.multiple = true; picker.accept = '.pdf,.jpg,.jpeg,.png';
    const label = node('label','补传本批缺少的答卷','upload');
    picker.onchange = () => { if (picker.files.length) transfer(Array.from(picker.files),b).catch(e => message('batch-error',e.message)); };
    label.append(picker); buttons.append(label);
  } else if (uploading) {
    buttons.append(action(acknowledged(b) ? '再次发送批改请求' : '提交后台批改',() => resume(b,'submit')));
  } else if (b.state === 'completed' && b.failed) {
    buttons.append(action('重试失败的 ' + b.failed + ' 份',() => resume(b,'retry')));
  }
}
export function refreshBatches() {
  unconfirmedPolls = 0;
  return pollBatches();
}
async function pollBatches() {
  clearTimeout(timer);
  const current = task, revision = ++generation;
  if (!current) return;
  try {
    const {batches} = await read(collection(current));
    if (revision !== generation || current !== task) return;
    const before = summaries.reduce((sum,b) => sum + b.done, 0);
    const hadList = summaries.length > 0;
    summaries = batches;
    if (!summaries.some(b => b.id === chosen)) chosen = summaries[0]?.id || '';
    choices(el('batch-history'), summaries.map(b => [b.id,timestamp(b) + ' · ' + b.total + ' 份 · ' + batchState(b)]), chosen);
    renderSummary(); message('batch-error','');
    const after = summaries.reduce((sum,b) => sum + b.done, 0);
    await Promise.all([fillItems(),hadList && before !== after ? reportsChanged() : Promise.resolve()]);
    if (revision === generation) planNextPoll(true);
  } catch (error) {
    if (revision === generation) {
      message('batch-error','进度暂时没有更新。' + error.message);
      planNextPoll(false);
    }
  }
}
export function gradingVisibilityChanged() {
  clearTimeout(timer);
  if (task && visible() && !transferring) refreshBatches();
}
async function dispatch(b, command) {
  const body = JSON.stringify({task_id:b.task_id,batch_id:b.id,action:command,generation:command === 'submit' ? 0 : b.generation});
  const send = () => fetch('/course-batches',{method:'POST',body,credentials:'same-origin',cache:'no-store',
    headers:{'Content-Type':'application/json'}});
  let res;
  try { res = await send(); }
  catch { throw new Error('还未收到后台的接收确认。可以在下方提交记录中重新发送。'); }
  if (res.status === 401) {
    await renewCourseLogin();
    res = await send();
  }
  if (res.status !== 202) {
    let detail;
    try { const data = await res.json(); detail = data.error || data.detail; } catch {}
    throw new Error(typeof detail === 'string' ? detail : '后台还没有确认收件，请在提交记录中重试。');
  }
  localStorage.setItem(acceptedKey(b),String(b.generation));
  if (command === 'retry') localStorage.setItem(acceptedKey(b) + '-retry',String(b.generation));
}
async function resume(b, command) {
  const current = b.task_id;
  await dispatch(b,command);
  if (current !== task) return;
  message('batch-transfer','后台已接收' + (command === 'retry' ? '重试请求' : '本批答卷') + '，现在可以关闭网页。');
  await refreshBatches();
}
async function fileEntries(files) {
  if (!files.length || files.length > 1000) throw new Error('每批请选择 1 至 1000 份答卷。');
  const entries = [], seen = new Set();
  for (const file of files) {
    if (!file.size || file.size > 20 * 1024 ** 2 || !/\.(?:pdf|jpe?g|png)$/i.test(file.name))
      throw new Error(file.name + ' 不符合上传要求，请选择 20 MB 以内的 JPG、PNG 或 PDF。');
    const meta = {name:file.name,size:file.size,sha256:await hexDigest(await file.arrayBuffer())};
    const key = JSON.stringify([meta.name,meta.sha256]);
    if (seen.has(key)) throw new Error('重复选择了同一份答卷：' + file.name);
    seen.add(key); entries.push({file,meta,key});
  }
  return entries.sort((a,b) => a.key < b.key ? -1 : a.key > b.key ? 1 : 0);
}
async function transfer(files, existing) {
  if (!task || transferring) return;
  const current = task, redo = el('regrade').checked;
  const controls = ['tasks','new-task','reload-tasks','submissions','save-task','regrade','grade','batch-history','batches-refresh'];
  const disabled = controls.map(id => el(id).disabled);
  controls.forEach(id => {el(id).disabled = true;});
  el('batch-actions').inert = true;
  const warn = e => {e.preventDefault();e.returnValue = '';};
  window.addEventListener('beforeunload',warn); transferring = true;
  try {
    message('batch-transfer','正在核对答卷，请保持网页打开。');
    const entries = await fileEntries(files);
    let b, key;
    if (existing) {
      b = await read(endpoint(current,existing.id));
    } else {
      const data = {files:entries.map(entry => entry.meta),regrade:redo};
      const signature = await hexDigest(new TextEncoder().encode(JSON.stringify([current,data])));
      key = 'course-batch-upload-' + signature;
      const id = localStorage.getItem(key) || crypto.randomUUID();
      localStorage.setItem(key,id);
      b = await read(endpoint(current,id),{method:'PUT',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
    }
    chosen = b.id;
    if (b.state !== 'uploading') {
      message('batch-transfer','本批已经提交。可在下方查看进度和成绩。');
      if (redo && key) localStorage.removeItem(key);
      return;
    }
    const slots = new Map(b.items.map(i => [JSON.stringify([i.name,i.sha256]),i]));
    const jobs = [];
    for (const entry of entries) {
      const slot = slots.get(entry.key);
      if (!slot) throw new Error(entry.file.name + ' 和本批原件不匹配，请重新选择。');
      if (slot.state === 'missing') jobs.push({file:entry.file,index:slot.index});
    }
    let uploaded = b.uploaded, next = 0;
    const progress = () => message('batch-transfer','正在上传 ' + uploaded + ' / ' + b.total + ' 份，请保持网页打开。');
    progress();
    const failures = [];
    async function uploadNext() {
      while (next < jobs.length && !failures.length) {
        const job = jobs[next++], body = new FormData();
        body.append('file',job.file);
        try { await read(endpoint(current,b.id) + '/files/' + job.index,{method:'PUT',body}); uploaded++; progress(); }
        catch (error) { failures.push(job.file.name + '：' + error.message); }
      }
    }
    await Promise.all(Array.from({length:Math.min(3,jobs.length)},uploadNext));
    if (failures.length) throw new Error('部分答卷未传完。' + failures[0] + '。在下方这条记录中可以补传。');
    if (uploaded < b.total) {
      message('batch-transfer','已上传 ' + uploaded + ' / ' + b.total + ' 份。补齐剩余答卷后再开始批改。');
      return;
    }
    message('batch-transfer','答卷已传完，正在提交后台批改，请稍候。');
    await dispatch(b,'submit');
    if (redo && key) localStorage.removeItem(key);
    message('batch-transfer','后台已接收 ' + b.total + ' 份答卷，现在可以关闭网页。下次打开本次作业即可查看进度。');
    el('submissions').value = ''; el('regrade').checked = false;
  } catch (error) {
    message('batch-transfer',error.message || '提交未完成。请查看批次进度后重试。');
  } finally {
    window.removeEventListener('beforeunload',warn);
    transferring = false; controls.forEach((id,i) => {el(id).disabled = disabled[i];});
    el('batch-actions').inert = false;
    await refreshBatches();
  }
}
export function bindBatches(onReports) {
  reportsChanged = onReports;
  bind('grade',async () => {
    const files = Array.from(el('submissions').files);
    if (!files.length) throw new Error('请先选择学生答卷。');
    await transfer(files);
  });
  bind('batches-refresh',refreshBatches);
  el('batch-history').onchange = () => {
    chosen = el('batch-history').value; el('batch-items').replaceChildren();
    renderSummary(); fillItems();
  };
  el('batch-details').ontoggle = fillItems;
  document.addEventListener('visibilitychange',gradingVisibilityChanged);
}
