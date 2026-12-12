import {el, enc, node, action, bind, changed, choices, field, read, request, post, form, download, saveBlob, notice} from './ui.js';
import {mathText} from '/course-math.js';

import {bindBatches, hexDigest, refreshBatches, resetBatches, unfinishedBatchItems, uploadingBatch} from './batches.js';

import {allowFileDrop, fileProblem} from './grading-files.js';
import {commentLibrary, reviewDraft} from './review-tools.js';

const lastTask = 'course-teacher-last-assignment';
const api = '/grading';
const gradeStatus = {graded: 'AI 已评阅', needs_review: '待教师复核', reviewed: '教师已复核'};
let tasks = [], selected = '', draftId = '', activeReport = '';
let draftVersion = 0, dirtyDraft = false, listRequest = 0, suggestedTitle = '';
let confirmDraftTotal = false;
let reportsForTask = [], criteriaForTask = [];
let reportStatus = '', reportRequest = 0, detailRequest = 0;
const root = (id = selected) => api + '/tasks/' + enc(id);
const reportRoot = id => api + '/reports/' + enc(id);
const taskTitle = () => tasks.find(t => t.task_id === selected)?.title || '作业';
const scoreText = r => r.total_score == null ? '待定分' : r.total_score + ' / ' + r.max_score + ' 分';

function markWorkflow(step) {
  el('grading').dataset.stage = step;
  for (const button of document.querySelectorAll('[data-step]')) {
    button.disabled = button.dataset.step !== 'prepare' && el('grading-area').hidden;
    if (button.dataset.step === step) button.setAttribute('aria-current','step');
    else button.removeAttribute('aria-current');
  }
}
function updateRubricTotal() {
  const values = [...el('rubric').querySelectorAll('input[type=number]')];
  const total = values.reduce((sum,input) => sum + (Number(input.value) || 0),0);
  el('rubric-total').textContent = total > 0 ? '合计 ' + Number(total.toFixed(3)) + ' 分' : '';
}
function showOriginal(kind) {
  const input = el(kind + '-file'), file = input.files[0];
  const attachment = input.closest('label');
  const saved = selected && tasks.find(task => task.task_id === selected)?.originals?.[kind];
  const name = file?.name || saved;
  el(kind + '-preview').hidden = !file;
  el(kind + '-file-label').textContent = name || '选择文件或拖到这里';
  const size = attachment.querySelector('.file-size');
  if (!file) size.textContent = '';
  else if (file.size < 1024) size.textContent = file.size + ' B';
  else if (file.size < 1024 ** 2) size.textContent = Math.round(file.size / 1024) + ' KB';
  else size.textContent = Number((file.size / 1024 ** 2).toFixed(1)) + ' MB';
  attachment.classList.toggle('has-file', Boolean(name));
  attachment.querySelector('.attachment-act span').textContent = name ? '更换' : '添加';
  const count = document.querySelectorAll('.original.has-file').length;
  el('original-count').textContent = count ? '已添加 ' + count + ' / 2' : '';
}

function bindOriginalPreview() {
  const dialog = el('original-preview'), page = el('original-preview-page');
  let current, url;
  dialog.addEventListener('close', () => {
    if (dialog.open) return;
    current?.abort(); current = null;
    if (url) URL.revokeObjectURL(url);
    url = undefined; page.removeAttribute('src'); page.hidden = true;
  });
  el('close-original-preview').onclick = () => dialog.close();
  for (const kind of ['question', 'answer']) {
    bind(kind + '-preview', async () => {
      const input = el(kind + '-file'), file = input.files[0];
      if (!file) return;
      const attempt = new AbortController();
      current = attempt;
      el('original-preview-title').textContent = file.name;
      const status = el('original-preview-status');
      status.textContent = '正在读取首页…';
      dialog.showModal();
      try {
        const reply = await request(api + '/assignment/preview', {method:'POST', body:form(input), signal:attempt.signal});
        const blob = await reply.blob();
        if (current !== attempt || !dialog.open) return;
        url = URL.createObjectURL(blob); page.src = url; page.hidden = false;
        status.textContent = '请核对汉字、公式和配分。若有缺字，可重新导出嵌入字体的 PDF，或上传清晰截图。';
      } catch (error) {
        if (current === attempt && dialog.open) status.textContent = error.message;
      }
    });
  }
}

function matchingTasks() {
  const term = el('task-search').value.trim().toLocaleLowerCase();
  return tasks.filter(t => !term || t.title.toLocaleLowerCase().includes(term));
}
function showTasks(value = selected) {
  const search = el('task-search');
  search.hidden = tasks.length < 8;
  if (search.hidden) search.value = '';
  const matches = matchingTasks(), current = tasks.find(t => t.task_id === value);
  // Keep the current assignment selected while the teacher is typing the next title.
  const visible = current && !matches.includes(current) ? [current,...matches] : matches;
  choices(el('tasks'), [['','新作业草稿'], ...visible.map(t => [t.task_id,t.title])], value);
  el('task-name').textContent = el('tasks').selectedOptions[0].textContent;
  const note = el('task-search-note');
  note.hidden = !search.value.trim();
  note.textContent = note.hidden ? '' : matches.length ? '找到 ' + matches.length + ' 项。按回车打开第一项。' : '没有找到匹配的作业。';
}
function switchTask(id) {
  if (uploadingBatch()) return;
  el('task-search').value = ''; showTasks(id);
  return loadTask(id);
}
export function findableTasks() {
  return uploadingBatch() ? [] : tasks.map(t => ({label:t.title, select:() => switchTask(t.task_id)}));
}

function rubricItem(item = {}) {
  const line = node('div', null, 'rubric-row');
  const desc = node('input'), points = node('input');
  desc.placeholder = '得分要求';
  desc.value = item.description || '';
  desc.setAttribute('aria-label', '得分要求');
  points.type = 'number'; points.min = '0.01'; points.step = 'any';
  points.placeholder = '分值'; points.value = item.points ?? '';
  points.setAttribute('aria-label', '满分');
  line.dataset.step = String(item.step_id || '');
  line.append(desc, points, action('移除', () => {line.remove(); updateRubricTotal();}));
  if (item.evidence) line.append(node('small', item.evidence));
  el('rubric').append(line);
}
function showRubric(rows = [], evidence = {}, confirmTotal = false) {
  confirmDraftTotal = confirmTotal;
  el('rubric').replaceChildren();
  for (const row of rows.length ? rows : [{}]) rubricItem({...row, evidence:evidence[row.step_id]});
  updateRubricTotal();
}
function editedRubric() {
  const rows = [...el('rubric').children];
  let next = Math.max(0, ...rows.map(r => Number(r.dataset.step) || 0));
  const rubric = rows.map(row => {
    const [desc, points] = row.querySelectorAll('input');
    return {step_id: Number(row.dataset.step) || ++next, description: desc.value.trim(), points: Number(points.value)};
  });
  if (!rubric.length || rubric.some(r => !r.description || !(r.points > 0))) throw new Error('请给每个评分项填写得分要求和正分值。');
  return rubric;
}
function clearFiles() {
  for (const id of ['question-file','answer-file','submissions']) el(id).value = '';
  showOriginal('question'); showOriginal('answer');
  el('regrade').checked = false;
}
function resetDraft() {
  draftVersion++; dirtyDraft = false; suggestedTitle = '';
  el('assignment-editor').disabled = false; el('prepare').hidden = false; el('source-text').open = false;
  listStatus('');
  selected = ''; draftId = crypto.randomUUID(); activeReport = '';
  resetBatches('');
  clearFiles(); el('tasks').value = ''; el('task-name').textContent = '新作业草稿';
  for (const id of ['task-title','question','answer']) el(id).value = '';
  el('assignment-files').replaceChildren(); el('rubric-note').textContent = '';
  el('draft').hidden = true; el('prepare').open = true;
  el('grading-area').hidden = true; el('report-detail').hidden = true; el('review-needed').hidden = true;
  el('report-detail').replaceChildren();
  markWorkflow('prepare'); showRubric();
}
async function loadTask(id) {
  if (!id) { localStorage.removeItem(lastTask); resetDraft(); return; }
  const version = ++draftVersion;
  dirtyDraft = false; suggestedTitle = '';
  el('prepare').hidden = true; el('assignment-editor').disabled = false;
  listStatus('正在打开作业…');
  selected = id; activeReport = ''; resetBatches(id);
  el('reports').replaceChildren(); el('report-detail').hidden = true;
  reportStatus = ''; el('report-search').value = ''; el('report-tools').hidden = true; el('review-needed').hidden = true;
  reportsForTask = []; criteriaForTask = [];
  el('assignment-files').replaceChildren();
  el('grading-area').hidden = true; markWorkflow('prepare'); localStorage.setItem(lastTask,id);
  let data;
  try { data = await read(root(id)); }
  catch (error) {
    if (version !== draftVersion) return;
    listStatus('作业暂时没有打开，可以点“刷新”重试。');
    throw error;
  }
  if (version !== draftVersion || selected !== id) return;
  listStatus(''); el('prepare').hidden = false; el('source-text').open = false;
  draftId = id; clearFiles(); activeReport = '';
  el('task-title').value = data.title;
  el('question').value = data.question_text || '';
  el('answer').value = data.standard_answer || '';
  showRubric(data.rubric); el('rubric-note').textContent = '';
  el('draft').hidden = false; el('report-detail').hidden = true;
  el('prepare').open = !data.question_text; el('grading-area').hidden = !data.question_text;
  markWorkflow(data.question_text ? 'batch-upload' : 'prepare');
  const originals = tasks.find(t => t.task_id === id)?.originals || {};
  el('assignment-files').replaceChildren(...Object.entries(originals).map(([kind, name]) =>
    action(kind === 'question' ? '下载原题' : '下载答案', () => download(root(id) + '/originals/' + kind, name))));
  await Promise.all([loadReports(),refreshBatches()]);
}
function listStatus(text) {
  const status = el('task-list-status');
  status.textContent = text; status.hidden = !text;
}
export async function loadGrading(preferred) {
  if (uploadingBatch()) return;
  const request = ++listRequest, version = draftVersion;
  const old = preferred ?? (selected || localStorage.getItem(lastTask));
  listStatus('正在读取作业列表…');
  let response;
  try { response = await read(api + '/tasks'); }
  catch (error) {
    if (request !== listRequest) return;
    listStatus('列表暂时没有加载，可以点“刷新”重试。');
    throw error;
  }
  if (request !== listRequest) return;
  listStatus('');
  tasks = response.tasks;
  if (version !== draftVersion || (preferred === undefined && dirtyDraft) || uploadingBatch()) {
    showTasks();
    return;
  }
  const wanted = tasks.some(t => t.task_id === old) ? old : '';
  showTasks(wanted);
  if (wanted) await loadTask(wanted);
  else if (!draftId || preferred !== undefined) resetDraft();
}
function pair() {
  const question_text = el('question').value.trim(), standard_answer = el('answer').value.trim();
  if (!question_text || !standard_answer) throw new Error('请上传并识别原题与答案，或补全两栏文字。');
  return {question_text, standard_answer};
}
async function recognize() {
  const sources = [['question', 'assignment'], ['answer', 'standard_answer']];
  for (const [id] of sources) {
    if (!el(id).value.trim() && !el(id + '-file').files[0])
      throw new Error('请先选择' + (id === 'question' ? '作业原题' : '标准答案') + '，也可以点“手动填写”。');
  }
  const version = draftVersion;
  dirtyDraft = true;
  const jobs = sources.filter(([id]) => el(id + '-file').files[0] && !el(id).value.trim());
  el('assignment-editor').disabled = true;
  let done = 0;
  try {
    if (jobs.length) notice('正在识别原件（0 / ' + jobs.length + '）…');
    const results = await Promise.allSettled(jobs.map(async ([id, route]) => {
      const data = await read(api + '/' + route + '/transcribe', {method: 'POST', body: form(el(id + '-file'))});
      if (version !== draftVersion) return;
      el(id).value = data.draft;
      notice('已识别 ' + (++done) + ' / ' + jobs.length + ' 份原件。');
    }));
    if (version !== draftVersion) return;
    const failure = results.find(result => result.status === 'rejected');
    if (failure) throw failure.reason;
    notice('正在根据题干和答案生成评分细则…');
    const data = await read(api + '/assignment/rubric-draft', post(pair()));
    if (version !== draftVersion) return;
    showRubric(data.rubric, data.evidence, data.confirm_total ?? data.note?.includes('建议满分 100 分'));
    el('rubric-note').textContent = data.note || '';
    el('draft').hidden = false;
    notice('评分草稿已生成，核对后即可开始批改。');
    el('draft').scrollIntoView({block:'nearest'});
  } finally {
    if (version === draftVersion) el('assignment-editor').disabled = false;
  }
}
async function saveTask() {
  if (confirmDraftTotal) {
    const total = editedRubric().reduce((sum, row) => sum + row.points, 0);
    if (!confirm('请核对原件。确认以 ' + total + ' 分作为本次作业满分？')) return;
  }
  const version = draftVersion;
  el('assignment-editor').disabled = true;
  try {
    await persistDraft(version);
  } finally {
    if (version === draftVersion) el('assignment-editor').disabled = false;
  }
}
async function persistDraft(version) {
  const content = pair();
  const title = el('task-title').value.trim() || (el('question-file').files[0]?.name || '').replace(/\.[^.]+$/, '') || content.question_text.slice(0, 24);
  const body = new FormData();
  const taskJson = JSON.stringify({task_id: draftId, title, ...content, rubric: editedRubric()});
  notice('正在保存作业和评分细则…');
  body.append('task_json', taskJson);
  const identity = [taskJson];
  for (const kind of ['question','answer']) {
    const file = el(kind + '-file').files[0];
    if (file) {
      body.append(kind, file);
      identity.push([kind,file.name,await hexDigest(await file.arrayBuffer())]);
    }
  }
  const key = await hexDigest(new TextEncoder().encode(JSON.stringify(identity)));
  if (version !== draftVersion) return;
  const task = await read(api + '/upload_task_with_files', {method:'POST',body,headers:{'Idempotency-Key':key}});
  if (version !== draftVersion) return;
  await loadGrading(task.task_id);
  if (selected === task.task_id) {
    notice('作业已保存，可以上传学生答卷。');
    el('batch-upload').focus({preventScroll:true}); el('batch-upload').scrollIntoView({block:'nearest'});
  }
}
async function loadReports() {
  const task = selected;
  if (!task) return;
  const request = ++reportRequest;
  const [data, summary] = await Promise.all([read(api + '/reports'),read(root(task) + '/teaching-summary')]);
  if (task !== selected || request !== reportRequest) return;
  reportsForTask = data.reports.filter(r => r.task_id === task);
  criteriaForTask = summary.criteria || [];
  showReports();
}
function showReports() {
  const box = el('reports'); box.replaceChildren();
  el('report-tools').hidden = !reportsForTask.length;
  const counts = new Map();
  for (const report of reportsForTask) counts.set(report.status, (counts.get(report.status) || 0) + 1);
  const pending = counts.get('needs_review') || 0;
  const progress = el('review-progress');
  progress.hidden = !reportsForTask.length;
  const reviewed = counts.get('reviewed') || 0;
  progress.querySelector('span').textContent = '已复核 ' + reviewed + ' / ' + reportsForTask.length + ' 份';
  progress.querySelector('progress').max = reportsForTask.length || 1;
  progress.querySelector('progress').value = reviewed;
  const badge = el('review-needed');
  badge.hidden = !pending; badge.textContent = String(pending);
  badge.setAttribute('aria-label', pending + ' 份待教师复核');
  for (const button of document.querySelectorAll('[data-report-status]')) {
    const status = button.dataset.reportStatus;
    button.setAttribute('aria-pressed', String(status === reportStatus));
    button.querySelector('span').textContent = String(status ? counts.get(status) || 0 : reportsForTask.length);
  }
  const term = el('report-search').value.trim().toLocaleLowerCase();
  const reports = reportsForTask.filter(report => (!reportStatus || report.status === reportStatus)
    && (!term || (report.filename || '答卷').toLocaleLowerCase().includes(term)));
  if (!reports.length) {
    const message = term ? '当前筛选下找不到这份答卷。' : reportsForTask.length
      ? '没有符合这个状态的答卷。' : '批改完成后，可以在这里逐份核对成绩。';
    box.append(node('p',message,'report-empty'));
  }
  const list = node('div',null,'report-list');
  for (const r of reports) {
    const row = node('div', null,'row report-row');
    const status = node('span',gradeStatus[r.status] || '处理中','report-state');
    status.dataset.status = r.status;
    const open = action('查看与复核',() => openReport(r.report_id));
    open.setAttribute('aria-label','查看与复核 ' + (r.filename || '答卷'));
    open.dataset.reportId = r.report_id;
    row.append(node('strong',r.filename || '答卷'), status, node('span',scoreText(r),'report-score'), open);
    list.append(row);
  }
  box.append(list);
  if (criteriaForTask.length) {
    const details = node('details'); details.append(node('summary','查看已复核答卷的得分情况'));
    for (const c of criteriaForTask) details.append(node('p',c.criterion + ' · 平均 ' + c.average + ' / ' + c.maximum + ' 分，' + c.lost + ' / ' + c.count + ' 份有失分。'));
    box.append(details);
  }
}
async function openReport(id) {
  const request = ++detailRequest;
  const opening = activeReport !== id || el('report-detail').hidden;
  const task = selected;
  const data = await read(reportRoot(id));
  if (request !== detailRequest || selected !== task || selected !== data.task_id) return;
  activeReport = id;
  const box = el('report-detail'); box.replaceChildren(); box.hidden = false;
  markWorkflow('grade-review');
  const back = action('返回答卷列表', () => {
    detailRequest++; activeReport = ''; box.hidden = true;
    const open = [...document.querySelectorAll('[data-report-id]')].find(button => button.dataset.reportId === id);
    const target = el('report-tools').hidden ? el('reports-refresh') : document.querySelector('[data-report-status][aria-pressed=true]');
    (open || target).focus();
  });
  back.className = 'report-back';
  box.append(back,node('h3',data.filename || '评阅记录'),node('p',gradeStatus[data.status] + ' · ' + scoreText(data)));
  if (opening) { box.tabIndex = -1; box.focus({preventScroll:true}); box.scrollIntoView({block:'start'}); }
  if (data.source_available) box.append(action('下载答卷原件',() => download(reportRoot(id) + '/source',data.filename || '答卷')));
  box.append(action('导出完整评阅报告',() => download(reportRoot(id),(data.filename || '答卷') + '_评阅报告.json')));
  if (data.question_text || data.standard_answer) {
    const reference = node('details'); reference.append(node('summary','查看本次题干与标准答案'));
    if (data.question_text) reference.append(node('h3','题干'),mathText('p',data.question_text));
    if (data.standard_answer) reference.append(node('h3','标准答案'),mathText('p',data.standard_answer));
    box.append(reference);
  }
  for (const reason of [...data.review_reasons,...data.warnings]) box.append(node('p', reason, 'hint'));
  if (data.overall_feedback) box.append(mathText('p',data.overall_feedback));
  if (data.extracted_steps.length) {
    const text = node('details'); text.append(node('summary','查看识别出的学生作答'));
    data.extracted_steps.forEach(s => text.append(node('p','第 ' + s.page_number + ' 页 · ' + s.content)));
    box.append(text);
  }
  if (data.review_history?.length) {
    const history = node('details'); history.append(node('summary','复核记录（' + data.review_history.length + '）'));
    for (const h of data.review_history) {
      history.append(node('p',h.reviewer + ' · ' + new Date(h.reviewed_at).toLocaleString() + ' · ' + h.reason));
      for (const s of h.scores || []) history.append(node('p','评分点 ' + s.step_id + ' · ' + s.points_awarded + ' 分 ' + (s.feedback || ''),'hint'));
    }
    box.append(history);
  }
  function citations(card, detail) {
    for (const source of detail?.rag_sources || []) {
      const excerpt = node('details');
      excerpt.append(node('summary',[source.title || '教材',source.chapter,source.page ? '第 ' + source.page + ' 页' : ''].filter(Boolean).join(' · ')),
        mathText('p',source.excerpt || '没有保存摘录。'));
      card.append(excerpt);
    }
  }
  if (data.status === 'reviewed' && data.ai_details?.length) {
    const audit = node('details'); audit.append(node('summary','查看复核前的 AI 建议和教材依据'));
    for (const d of data.ai_details) {
      audit.append(node('p','评分点 ' + d.step_id + ' · ' + (data.ai_total_score == null ? '未给出建议分' : d.points_awarded + ' 分')),
        mathText('p',d.feedback || d.student_step_description)); citations(audit,d);
    }
    box.append(audit);
  }
  if (!data.rubric.length) return;
  const editor = node('fieldset', null, 'review-editor');
  editor.setAttribute('aria-label', '逐项复核');
  box.append(editor);
  const values = data.rubric.map(r => {
    const d = data.details.find(step => step.step_id === r.step_id);
    const card = node('div',null,'review-item'); card.append(node('b',r.description));
    for (const note of [d?.student_step_description,d?.review_reason,d?.rag_knowledge]) if (note) card.append(node('p', note, 'hint'));
    citations(card,d);
    const points = node('input'), feedback = node('textarea');
    feedback.rows = 2;
    points.type = 'number'; points.min='0'; points.max=r.points; points.step='any';
    points.value = d?.points_awarded ?? ''; feedback.value = d?.feedback || '';
    const fields = node('div',null,'review-scores');
    fields.append(field('得分（满分 ' + r.points + '）',points), field('反馈',feedback));
    card.append(fields,commentLibrary(feedback));
    editor.append(card); return {r,points,feedback};
  });
  const reviewer = node('input'), reason = node('input');
  reviewer.value = localStorage.getItem('course-reviewer') || ''; reviewer.placeholder = '教师姓名或署名';
  reason.placeholder = '选择常用说明，或自行填写';
  const options = node('datalist'); options.id = 'common-review-reasons';
  for (const label of ['已对照原卷和评分细则复核','根据原卷更正识别结果','按评分细则调整给分']) options.append(new Option(label,label));
  reason.setAttribute('list',options.id); box.append(options);
  const clearDraft = reviewDraft(data,editor,values,reviewer,reason);
  async function confirmReview(advance) {
    if (editor.disabled || activeReport !== id || selected !== data.task_id) return;
    if (!reviewer.value.trim() || !reason.value.trim()) throw new Error('请填写复核人和复核说明。');
    const scores = values.map(({r,points,feedback}) => {
      if (!points.value.trim() || !points.validity.valid) throw new Error('请确认每个评分项的得分及范围。');
      return {step_id:r.step_id,points_awarded:Number(points.value),feedback:feedback.value};
    });
    editor.disabled = true;
    try {
      await read(reportRoot(id) + '/review',post({reviewer:reviewer.value,reason:reason.value,scores}));
    } catch (error) { editor.disabled = false; throw error; }
    clearDraft();
    try { localStorage.setItem('course-reviewer',reviewer.value); } catch { /* Optional preference. */ }
    if (activeReport !== id || selected !== data.task_id || !editor.isConnected) return;
    try {
      await loadReports();
      if (activeReport !== id || selected !== data.task_id || !editor.isConnected) return;
      const next = advance && nextReport();
      await openReport(next ? next.report_id : id);
      notice(next ? '已保存，已打开下一份待复核答卷。' : '复核结果已保存，成绩表已更新。');
    } catch {
      notice('复核结果已保存。刷新失败，请返回列表重新打开答卷。',true);
    }
  }
  const save = action('确认复核成绩', () => confirmReview(false));
  save.className = 'primary';
  const actions = node('div',null,'actions');
  actions.append(save);
  function nextReport() {
    const index = reportsForTask.findIndex(item => item.report_id === id);
    const others = index < 0 ? reportsForTask : [...reportsForTask.slice(index + 1),...reportsForTask.slice(0,index)];
    return others.find(item => item.status === 'needs_review');
  }
  const next = nextReport();
  if (next && data.status === 'reviewed') actions.append(action('打开下一份待复核答卷',() => openReport(next.report_id)));
  if (next && data.status !== 'reviewed') actions.append(action('确认并复核下一份', () => confirmReview(true)));
  editor.append(actions);
}
export function bindGrading() {
  bindOriginalPreview();
  resetDraft(); bind('reload-tasks',() => loadGrading()); changed('tasks',() => switchTask(el('tasks').value));
  bind('new-task',() => switchTask(''));
  const search = el('task-search');
  search.addEventListener('input',() => showTasks());
  search.addEventListener('keydown',event => {
    if (event.isComposing || event.key !== 'Enter') return;
    const first = matchingTasks()[0];
    if (first) { event.preventDefault(); switchTask(first.task_id)?.catch(e => notice(e.message,true)); }
  });
  for (const button of document.querySelectorAll('[data-step]')) {
    button.addEventListener('click',() => {
      const step = button.dataset.step, target = el(step);
      if (step === 'prepare') target.open = true;
      markWorkflow(step);
      (step === 'prepare' ? target.querySelector('summary') : target).focus({preventScroll:true});
      if (target.getBoundingClientRect().top < 0) target.scrollIntoView({block:'start'});
    });
  }
  el('rubric').addEventListener('input',updateRubricTotal);
  function filterReports() {
    detailRequest++; activeReport = ''; el('report-detail').hidden = true; showReports();
  }
  for (const button of document.querySelectorAll('[data-report-status]')) {
    button.addEventListener('click',() => { reportStatus = button.dataset.reportStatus; filterReports(); });
  }
  el('report-search').addEventListener('input',filterReports);
  el('assignment-editor').addEventListener('input', () => { dirtyDraft = true; });
  for (const kind of ['question','answer']) {
    const input = el(kind + '-file');
    allowFileDrop(input, files => {
      const problem = files.length === 1 ? fileProblem(files[0]) : '请在这里放一份原件。';
      if (problem) { notice(problem,true); return; }
      const transfer = new DataTransfer(); transfer.items.add(files[0]); input.files = transfer.files;
      input.dispatchEvent(new Event('change'));
    });
    changed(input.id, () => {
      const file = input.files[0];
      if (!file) return;
      const problem = fileProblem(file);
      if (problem) { input.value = ''; showOriginal(kind); throw new Error(file.name + '：' + problem); }
      showOriginal(kind);
      dirtyDraft = true; notice('');
      el(kind).value = ''; el('rubric-note').textContent = ''; showRubric();
      if (kind === 'question' && (!el('task-title').value || el('task-title').value === suggestedTitle)) {
        suggestedTitle = file.name.replace(/\.[^.]+$/, ''); el('task-title').value = suggestedTitle;
      }
    });
  }
  bind('manual', () => {
    dirtyDraft = true; el('draft').hidden = false; el('source-text').open = true; el('task-title').focus();
  });
  bind('add-item',() => rubricItem()); bind('recognize',recognize); bind('save-task',saveTask);
  bindBatches(loadReports,openReport); bind('reports-refresh',loadReports);
  bind('grade-csv',async () => {
    const task = selected;
    const response = await request(root() + '/grades.csv');
    const file = await response.blob();
    if (task !== selected) return;
    const pending = response.headers.get('X-Course-Grade-Pending');
    if (pending === null) throw new Error('尚未取得导出时的批次进度，请刷新后重试。');
    const outstanding = Math.max(Number(pending), unfinishedBatchItems());
    const reports = response.headers.get('X-Course-Grade-Reports');
    if (outstanding && !confirm('本次成绩表含 ' + reports + ' 份报告，后台仍有答卷待处理。下载当前快照？')) return;
    const timestamp = new Date().toISOString().replace(/[:.]/g,'-');
    saveBlob(file,taskTitle() + (outstanding ? '_处理中_' : '_成绩表_') + timestamp + '.csv');
  });
}
