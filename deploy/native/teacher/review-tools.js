import {action, field, node, notice} from './ui.js';

const commentKey = 'course.teacher.comments.v1';
const examples = [
  '请补全中间推导，说明每一步使用的条件。',
  '检查反馈符号，再核对闭环传递函数的分母。',
  '结论正确，请补充判定依据。'
];

function comments() {
  try {
    const stored = JSON.parse(localStorage.getItem(commentKey));
    if (Array.isArray(stored)) return stored.filter(s => typeof s === 'string' && s.trim());
  } catch { /* The default list remains available even without storage. */ }
  return examples;
}

// Saving to this library is explicit. Never collect comments or marks from papers automatically.
export function commentLibrary(feedback) {
  const menu = node('details', null, 'comment-library');
  const list = node('div', null, 'comment-options');
  const input = node('input');
  input.placeholder = '添加可重复使用的评语';
  input.setAttribute('aria-label', '新常用评语');
  input.maxLength = 500;
  const add = action('存到本机', () => {
    const value = input.value.trim();
    if (!value) { input.focus(); return; }
    update([value, ...comments().filter(s => s !== value)]);
    input.value = '';
  });
  function update(items) {
    try { localStorage.setItem(commentKey, JSON.stringify(items)); }
    catch { throw new Error('浏览器无法保存常用评语。'); }
    draw();
  }
  function draw() {
    list.replaceChildren();
    for (const text of comments()) {
      const row = node('div', null, 'comment-line');
      const insert = action(text, () => {
        const existing = feedback.value.trimEnd();
        if (!existing.endsWith(text)) feedback.value = existing ? existing + ' ' + text : text;
        feedback.dispatchEvent(new Event('input', {bubbles:true}));
        menu.open = false;
        feedback.focus();
      });
      insert.title = '追加到本项反馈';
      const remove = action('移除', () => update(comments().filter(s => s !== text)));
      remove.setAttribute('aria-label', '从常用评语移除 ' + text);
      row.append(insert, remove);
      list.append(row);
    }
  }
  const controls = node('div', null, 'comment-create');
  controls.append(input, add);
  menu.append(node('summary','常用评语'), list, controls);
  menu.addEventListener('toggle', () => { if (menu.open) draw(); });
  return menu;
}

// The draft belongs to this tab and this exact report revision.
export function reviewDraft(report, form, items, reviewer, reason) {
  const key = 'course.teacher.review.' + JSON.stringify([report.task_id, report.report_id]);
  const version = JSON.stringify([report.created_at, report.status, report.review_history?.at(-1)?.reviewed_at,
    report.rubric.map(r => [r.step_id, r.points, r.description])]);
  const inputs = [...items.flatMap(item => [item.points, item.feedback]), reviewer, reason];
  const values = () => inputs.map(input => input.value);
  const initial = values();
  const total = node('output');
  total.setAttribute('aria-label', '本次复核总分');
  const status = node('span', '', 'hint');
  const discard = action('撤销本次修改', () => {
    inputs.forEach((input, i) => { input.value = initial[i]; });
    clear();
    calculate();
  });
  discard.hidden = true;
  const bar = node('div', null, 'review-summary');
  bar.append(total, status, discard);
  const details = node('div', null, 'columns review-fields');
  details.append(field('复核人', reviewer), field('复核说明', reason));
  form.append(details, bar);
  function calculate() {
    const valid = items.every(({points}) => points.value && points.validity.valid);
    const sum = items.reduce((acc, item) => acc + Number(item.points.value), 0);
    total.textContent = valid ? '合计 ' + Number(sum.toFixed(3)) + ' / ' + report.max_score + ' 分' : '请核对得分';
  }
  function clear() {
    try { sessionStorage.removeItem(key); } catch { /* Optional storage. */ }
    discard.hidden = true;
    status.textContent = '';
  }
  try {
    const saved = JSON.parse(sessionStorage.getItem(key));
    if (saved?.version === version && Array.isArray(saved.values) && saved.values.length === inputs.length
        && saved.values.every(value => typeof value === 'string')) {
      inputs.forEach((input, i) => { input.value = saved.values[i]; });
      status.textContent = '已恢复本标签页的草稿，待确认';
      discard.hidden = false;
    } else if (saved) {
      clear();
      notice('答卷已有新版，已载入最新评分。');
    }
  } catch { /* A fresh form works without a stored draft. */ }
  calculate();
  for (const input of inputs) {
    input.addEventListener('input', () => {
      calculate();
      const draft = values();
      if (draft.every((v,i) => initial[i] === v)) { clear(); return; }
      discard.hidden = false;
      try {
        sessionStorage.setItem(key, JSON.stringify({version, values:draft}));
        status.textContent = '已暂存于本标签页，待确认';
      } catch { status.textContent = '暂存失败，请在离开前确认成绩'; }
    });
  }
  return clear;
}
