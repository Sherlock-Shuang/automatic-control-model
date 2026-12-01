import {el, enc, node, action, bind, changed, choices, field, read, post, form, download, notice} from './ui.js';

import {bindBatches, hexDigest, refreshBatches, resetBatches, uploadingBatch} from './batches.js';

const lastTask = 'course-teacher-last-assignment';
const api = '/grading';
const gradeStatus = {graded: 'AI 已评阅', needs_review: '待教师复核', reviewed: '教师已复核'};
let tasks = [], selected = '', draftId = '', activeReport = '';
const root = (id = selected) => api + '/tasks/' + enc(id);
const reportRoot = id => api + '/reports/' + enc(id);
const taskTitle = () => tasks.find(t => t.task_id === selected)?.title || '作业';
const scoreText = r => r.total_score == null ? '待定分' : r.total_score + ' / ' + r.max_score + ' 分';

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
  line.append(desc, points, action('移除', () => line.remove()));
  el('rubric').append(line);
}
function showRubric(rows = []) {
  el('rubric').replaceChildren();
  (rows.length ? rows : [{}]).forEach(rubricItem);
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
  el('regrade').checked = false;
}
function resetDraft() {
  selected = ''; draftId = crypto.randomUUID(); activeReport = '';
  resetBatches('');
  clearFiles(); el('tasks').value = '';
  for (const id of ['task-title','question','answer']) el(id).value = '';
  el('assignment-files').replaceChildren(); el('rubric-note').textContent = '';
  el('draft').hidden = true; el('prepare').open = true;
  el('grading-area').hidden = true; el('report-detail').hidden = true;
  el('report-detail').replaceChildren();
  showRubric();
}
async function loadTask(id) {
  if (!id) { localStorage.removeItem(lastTask); resetDraft(); return; }
  selected = id; activeReport = ''; resetBatches(id);
  el('reports').replaceChildren(); el('report-detail').hidden = true;
  el('assignment-files').replaceChildren();
  el('grading-area').hidden = true; localStorage.setItem(lastTask,id);
  const data = await read(root(id));
  if (selected !== id) return;
  draftId = id; clearFiles(); activeReport = '';
  el('task-title').value = data.title;
  el('question').value = data.question_text || '';
  el('answer').value = data.standard_answer || '';
  showRubric(data.rubric); el('rubric-note').textContent = '';
  el('draft').hidden = false; el('report-detail').hidden = true;
  el('prepare').open = !data.question_text; el('grading-area').hidden = !data.question_text;
  const originals = tasks.find(t => t.task_id === id)?.originals || {};
  el('assignment-files').replaceChildren(...Object.entries(originals).map(([kind, name]) =>
    action((kind === 'question' ? '作业原题 · ' : '标准答案 · ') + name, () => download(root(id) + '/originals/' + kind, name))));
  await Promise.all([loadReports(),refreshBatches()]);
}
export async function loadGrading(preferred) {
  if (uploadingBatch()) return;
  const previous = selected, old = preferred ?? (selected || localStorage.getItem(lastTask));
  const response = await read(api + '/tasks');
  if (selected !== previous || uploadingBatch()) return;
  tasks = response.tasks;
  const wanted = tasks.some(t => t.task_id === old) ? old : '';
  choices(el('tasks'), [['','新建作业'], ...tasks.map(t => [t.task_id, t.title])], wanted);
  if (wanted) await loadTask(wanted);
  else if (!draftId || preferred !== undefined) resetDraft();
}
function pair() {
  const question_text = el('question').value.trim(), standard_answer = el('answer').value.trim();
  if (!question_text || !standard_answer) throw new Error('请上传并识别原题与答案，或补全两栏文字。');
  return {question_text, standard_answer};
}
async function recognize() {
  el('draft').hidden = false;
  const jobs = [['question', 'assignment'], ['answer', 'standard_answer']].filter(([id]) =>
    el(id + '-file').files[0] && !el(id).value.trim());
  notice('正在识别原件并整理评分细则…');
  await Promise.all(jobs.map(async ([id, route]) => {
    const data = await read(api + '/' + route + '/transcribe', {method: 'POST', body: form(el(id + '-file'))});
    el(id).value = data.draft;
  }));
  const data = await read(api + '/assignment/rubric-draft', post(pair()));
  showRubric(data.rubric); el('rubric-note').textContent = data.note || '';
  notice('评分草稿已生成，核对后即可开始批改。');
}
async function saveTask() {
  const content = pair();
  const title = el('task-title').value.trim() || (el('question-file').files[0]?.name || '').replace(/\.[^.]+$/, '') || content.question_text.slice(0, 24);
  const body = new FormData();
  const taskJson = JSON.stringify({task_id: draftId, title, ...content, rubric: editedRubric()});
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
  const task = await read(api + '/upload_task_with_files', {method:'POST',body,headers:{'Idempotency-Key':key}});
  await loadGrading(task.task_id); notice('作业已保存，可以上传学生答卷。');
}
async function loadReports() {
  const task = selected;
  if (!task) return;
  const [data, summary] = await Promise.all([read(api + '/reports'),read(root(task) + '/teaching-summary')]);
  if (task !== selected) return;
  const reports = data.reports.filter(r => r.task_id === task);
  const box = el('reports'); box.replaceChildren();
  if (!reports.length) { box.append(node('p','这次作业还没有评阅记录。','hint')); return; }
  const list = node('div');
  for (const r of reports) {
    const row = node('div', null,'row report-row');
    row.append(node('span',r.filename || '答卷'), node('span',gradeStatus[r.status] + ' · ' + scoreText(r),'hint'),
      action('查看与复核',() => openReport(r.report_id)));
    list.append(row);
  }
  box.append(list);
  if (summary.criteria?.length) {
    const details = node('details'); details.append(node('summary','查看已复核答卷的得分情况'));
    for (const c of summary.criteria) details.append(node('p',c.criterion + ' · 平均 ' + c.average + ' / ' + c.maximum + ' 分，' + c.lost + ' / ' + c.count + ' 份有失分。'));
    box.append(details);
  }
}
async function openReport(id) {
  activeReport = id;
  const data = await read(reportRoot(id));
  if (activeReport !== id || selected !== data.task_id) return;
  const box = el('report-detail'); box.replaceChildren(); box.hidden = false;
  box.append(node('h3',data.filename || '评阅记录'),node('p',gradeStatus[data.status] + ' · ' + scoreText(data)));
  if (data.source_available) box.append(action('下载答卷原件',() => download(reportRoot(id) + '/source',data.filename || '答卷')));
  box.append(action('导出完整评阅报告',() => download(reportRoot(id),(data.filename || '答卷') + '_评阅报告.json')));
  if (data.question_text || data.standard_answer) {
    const reference = node('details'); reference.append(node('summary','查看本次题干与标准答案'));
    if (data.question_text) reference.append(node('h3','题干'),node('p',data.question_text,'pre'));
    if (data.standard_answer) reference.append(node('h3','标准答案'),node('p',data.standard_answer,'pre'));
    box.append(reference);
  }
  for (const reason of [...data.review_reasons,...data.warnings]) box.append(node('p', reason, 'hint'));
  if (data.overall_feedback) box.append(node('p',data.overall_feedback));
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
        node('p',source.excerpt || '没有保存摘录。','pre'));
      card.append(excerpt);
    }
  }
  if (data.status === 'reviewed' && data.ai_details?.length) {
    const audit = node('details'); audit.append(node('summary','查看复核前的 AI 建议和教材依据'));
    for (const d of data.ai_details) {
      audit.append(node('p','评分点 ' + d.step_id + ' · ' + (data.ai_total_score == null ? '未给出建议分' : d.points_awarded + ' 分')),
        node('p',d.feedback || d.student_step_description,'pre')); citations(audit,d);
    }
    box.append(audit);
  }
  const values = data.rubric.map(r => {
    const d = data.details.find(step => step.step_id === r.step_id);
    const card = node('div',null,'review-item'); card.append(node('b',r.description));
    for (const note of [d?.student_step_description,d?.review_reason,d?.rag_knowledge]) if (note) card.append(node('p', note, 'hint'));
    citations(card,d);
    const points = node('input'), feedback = node('input');
    points.type = 'number'; points.min='0'; points.max=r.points; points.step='any';
    points.value = d?.points_awarded ?? ''; feedback.value = d?.feedback || '';
    card.append(field('得分（满分 ' + r.points + '）',points), field('反馈',feedback));
    box.append(card); return {r,points,feedback};
  });
  if (!values.length) return;
  const reviewer = node('input'), reason = node('input');
  reviewer.value = localStorage.getItem('course-reviewer') || ''; reviewer.placeholder = '教师姓名或署名';
  reason.placeholder = '选择常用说明，或自行填写';
  const options = node('datalist'); options.id = 'common-review-reasons';
  for (const label of ['已对照原卷和评分细则复核','根据原卷更正识别结果','按评分细则调整给分']) options.append(new Option(label,label));
  reason.setAttribute('list',options.id); box.append(options);
  box.append(field('复核人',reviewer),field('复核说明',reason),action('确认复核成绩', async () => {
    if (!reviewer.value.trim() || !reason.value.trim()) throw new Error('请填写复核人和复核说明。');
    const scores = values.map(({r,points,feedback}) => {
      if (!points.value.trim() || !points.validity.valid) throw new Error('请确认每个评分项的得分及范围。');
      return {step_id:r.step_id,points_awarded:Number(points.value),feedback:feedback.value};
    });
    await read(reportRoot(id) + '/review',post({reviewer:reviewer.value,reason:reason.value,scores}));
    localStorage.setItem('course-reviewer',reviewer.value);
    await loadReports(); await openReport(id); notice('复核结果已保存，成绩表已更新。');
  }));
}
export function bindGrading() {
  resetDraft(); bind('reload-tasks',() => loadGrading()); changed('tasks',() => loadTask(el('tasks').value)); bind('new-task',() => {localStorage.removeItem(lastTask); resetDraft();});
  for (const kind of ['question','answer']) changed(kind + '-file', () => {
    el(kind).value = ''; el('rubric-note').textContent = ''; showRubric();
    if (kind === 'question' && !el('task-title').value) el('task-title').value = (el('question-file').files[0]?.name || '').replace(/\.[^.]+$/,'');
  });
  bind('manual', () => { el('draft').hidden = false; });
  bind('add-item',() => rubricItem()); bind('recognize',recognize); bind('save-task',saveTask);
  bindBatches(loadReports); bind('reports-refresh',loadReports);
  bind('grade-csv',() => download(root() + '/grades.csv',taskTitle() + '_成绩表.csv'));
}
