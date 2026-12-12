import {el, node, action, bind, choices, read, post, download, notice} from './ui.js';
import {mathText} from '/course-math.js';

const stored = 'course-teacher-lessons';
function history() {
  try { return JSON.parse(localStorage.getItem(stored) || '[]'); } catch { return []; }
}
const link = new URL(location.href);
let owner = new URLSearchParams(link.hash.slice(1)).get('feedback_manage') || link.searchParams.get('feedback_manage') || '';
let openEvaluation;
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
function topicSummary(box, topics) {
  if (!topics?.length) return;
  const grouped=node('div',null,'class-topics');
  grouped.append(node('h3','学生希望再讲哪些内容'),node('p','只统计这节课主动标明知识点的反馈。','hint'));
  for (const item of topics) {
    const row=node('div',null,'class-topic');
    const info=node('div');
    info.append(node('strong',item.title),node('small','　教材 PDF 第 '+item.page+' 页'),
      node('p',item.total+' 条反馈　·　'+item.repeat+' 条想重听　·　'+item.examples+' 条想看例题','hint'));
    row.append(info);
    if (item.repeat || item.examples) row.append(action('起草安排',()=>{
      const field=el('announcement');
      const more=item.examples>item.repeat;
      const text='下节课我会'+(more?'补一道「'+item.title+'」的例题。':'再讲一次「'+item.title+'」。')+
        '课前可以先读教材 PDF 第 '+item.page+' 页，再到学习地图做一道自测。';
      if (field.value.trim() && field.value!==text && !confirm('用这条草稿替换现在的说明？点击发布后学生才能看到。')) return;
      el('action').value=more?'补充例题':'下节课补讲';
      field.value=text;field.focus();field.scrollIntoView({block:'center'});
      notice('已填入草稿，请确认后再发布。');
    }));
    grouped.append(row);
  }
  box.append(grouped);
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
  const count=data.entries.filter(x=>x.shared).length;
  if (count) {
    const group=node('div',null,'class-topic');
    group.append(node('p',count+' 条反馈同意用于问答评测。'+(lesson.closed?'重复导入会保留已有评价。':'学生仍可撤回，结束收集后可导入。')));
    if(lesson.closed)group.append(action('导入问答评测',async()=>{
      const result=await read('/lesson/evaluations',{method:'POST',headers:headers(token)});
      if(token===owner)await openEvaluation(result);
    }));
    box.append(group);
  }
  topicSummary(box,data.topics);
  if (!data.entries.length) box.append(node('p','学生在课堂反馈中输入课堂码后，提交的反馈会显示在这里。','hint'));
  for (const entry of data.entries) {
    const row = node('div',null,'row');
    row.append(node('b',entry.level),node('span',' · ' + entry.rating));
    for (const s of [entry.location,entry.note]) if (s) row.append(node('p',s,'pre'));
    if (entry.question) {
      const example = node('details'); example.append(node('summary','学生附上的问答'),mathText('p',entry.question),mathText('p',entry.answer));
      row.append(example);
    }
    row.append(action(entry.reviewed ? '已阅 · 撤销标记' : '标为已阅', async () => {
      await read('/lesson/mark',post({entry:entry.id,reviewed:!entry.reviewed},headers(token)));
      await loadFeedback();
    }));
    box.append(row);
  }
}
export function bindFeedback(show) {
  openEvaluation=show;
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
