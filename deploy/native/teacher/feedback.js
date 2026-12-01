import {el, node, action, bind, choices, read, post, download, notice} from './ui.js';

const stored = 'course-teacher-lessons';
function history() {
  try { return JSON.parse(localStorage.getItem(stored) || '[]'); } catch { return []; }
}
const link = new URL(location.href);
let owner = link.hash.startsWith('#feedback_manage=') ? link.hash.slice(17) : link.searchParams.get('feedback_manage') || '';
export const hasManagementLink = Boolean(owner);
if (!owner) owner = history()[0]?.owner || '';
const headers = (token = owner) => ({'X-Classroom-Owner':token});
async function copy(value) {
  await navigator.clipboard.writeText(value);
  notice('已复制。');
}
function showHistory() {
  const rows = history(), box = el('lesson-history'); box.replaceChildren();
  if (!rows.length) return;
  box.append(node('h3','这个浏览器管理的课堂'));
  rows.forEach(item => box.append(action(item.title,async () => {owner = item.owner; await loadFeedback();})));
}
export async function loadFeedback() {
  const token = owner;
  showHistory();
  if (!token) { el('lesson-detail').hidden = true; return; }
  const data = await read('/lesson',{headers:headers(token)});
  if (token !== owner) return;
  const lesson = data.lesson;
  localStorage.setItem(stored,JSON.stringify([{owner:token,title:lesson.title},...history().filter(r => r.owner !== token)].slice(0,70)));
  showHistory(); el('lesson-detail').hidden = false;
  el('lesson-name').textContent = lesson.title + (lesson.closed ? ' · 已结束' : ' · 收集中');
  el('lesson-code').textContent = lesson.code; el('close-lesson').hidden = Boolean(lesson.closed);
  choices(el('action'),data.actions.map(x => [x,x]),lesson.action);
  el('announcement').value = lesson.announcement || '';
  el('response-count').textContent = '学生反馈 · ' + data.entries.length + ' 条';
  const box = el('entries'); box.replaceChildren();
  if (!data.entries.length) box.append(node('p','学生在课堂反馈中输入课堂码后，提交的反馈会显示在这里。','hint'));
  for (const entry of data.entries) {
    const row = node('div',null,'row');
    row.append(node('b',entry.level),node('span',' · ' + entry.rating));
    for (const s of [entry.location,entry.note]) if (s) row.append(node('p',s,'pre'));
    if (entry.question) {
      const example = node('details'); example.append(node('summary','学生附上的问答'),node('p',entry.question,'pre'),node('p',entry.answer,'pre'));
      row.append(example);
    }
    row.append(action(entry.reviewed ? '已阅 · 撤销标记' : '标为已阅', async () => {
      await read('/lesson/mark',post({entry:entry.id,reviewed:!entry.reviewed},headers(token)));
      await loadFeedback();
    }));
    box.append(row);
  }
}
export function bindFeedback() {
  bind('open-lesson',async () => {
    const title = el('lesson-title').value.trim();
    if (!title) throw new Error('请填写本次课堂主题。');
    const result = await read('/lessons',post({title}));
    owner = result.owner;
    localStorage.setItem(stored,JSON.stringify([{owner,title},...history()].slice(0,70)));
    await loadFeedback(); notice('已开始收集，将课堂码发给学生即可。');
  });
  bind('copy-code',() => copy(el('lesson-code').textContent));
  bind('copy-owner',() => {
    const url = new URL(location.href); url.search = ''; url.hash = 'feedback_manage=' + owner;
    return copy(url.href);
  });
  bind('lesson-refresh',loadFeedback);
  bind('feedback-csv',() => download('/lesson/export','课堂反馈.csv',{headers:headers()}));
  bind('close-lesson',async () => {
    if (!confirm('结束本轮收集后，学生将无法再提交或修改反馈。确定结束？')) return;
    await read('/lesson/close',{method:'POST',headers:headers()});
    await loadFeedback(); notice('本轮反馈已结束。');
  });
  bind('publish-lesson',async () => {
    await read('/lesson/publish',post({action:el('action').value,announcement:el('announcement').value},headers()));
    notice('教学安排已发布，学生可以用本轮课堂码查看。');
  });
}
