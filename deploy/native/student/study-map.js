import {api, button, el, rich, run, loadValue, saveValue, sourceTitle, download, notice} from './ui.js';

let pending;
export function curriculum() {
  if (!pending) {
    pending = fetch(new URL('./study-topics.json', import.meta.url)).then(async res => {
      if (!res.ok) throw Error('课程目录加载失败，请重试。');
      const {topics, chapters, version} = await res.json();
      const byId = new Map(topics.map(topic => [topic.id, topic]));
      return {topics, chapters, byId, version};
    }).catch(e => { pending = undefined; throw e; });
  }
  return pending;
}

const key = topic => 'practice.v1.' + topic.id;
const lastKey = 'practice.last';
const goalKey = 'practice.goal';
const week = 7 * 86400000;
const states = {blank:'未练习', retry:'待回练', once:'再验一题', passed:'连对两题', later:'隔周回顾'};
const sessions = new Map();
const chapter = topic => Number(topic.section.split('.')[0]);

function attempts(topic) {
  const rows = loadValue(key(topic), []);
  if (!Array.isArray(rows)) return [];
  return rows.filter(row => row && Number.isInteger(row.q) && Number.isInteger(row.pick)
    && topic.checks[row.q]?.choices[row.pick] && Number.isFinite(row.at));
}

// Self-assessments and page views are deliberately not graded as right or wrong.
export function progress(topic, rows = attempts(topic), now = Date.now()) {
  const latest = new Map();
  for (const row of rows) latest.set(row.q, row);
  const wrong = [...latest.values()].filter(r => topic.checks[r.q].correct !== r.pick);
  const recent = rows.at(-1), previous = rows.at(-2);
  let state = 'blank';
  if (wrong.length) state = 'retry';
  else if (recent) {
    if (previous && previous.q !== recent.q && previous.pick === topic.checks[previous.q].correct)
      state = now - recent.at >= week ? 'later' : 'passed';
    else state = 'once';
  }
  const newQ = topic.checks.findIndex((_,i) => !latest.has(i));
  // After an error, try a different example before returning to the original.
  const repeat = wrong.find(r => r.q !== recent?.q);
  const next = repeat?.q ?? (newQ >= 0 ? newQ : ((recent?.q ?? -1) + 1) % topic.checks.length);
  return {state, next, recent, wrong, distinct:latest.size, total:rows.length,
    correct:rows.filter(r => topic.checks[r.q].correct === r.pick).length};
}

function formula(tag, value, css) {
  const item = el(tag, null, css);
  rich(item, value);
  return item;
}

export function routeTo(goal, byId) {
  const order=[], seen=new Set();
  function add(t) {
    if (!t || seen.has(t.id)) return;
    seen.add(t.id);
    for (const dep of t.needs) add(byId.get(dep));
    order.push(t);
  }
  add(goal);
  return order;
}

function recommend(topics, byId, stats, goal) {
  if (goal) {
    const path=routeTo(goal,byId);
    const next=path.find(t=>stats.get(t.id).state!=='passed');
    if (next) {
      const status=stats.get(next.id).state;
      const why={retry:'还有错题，先换个条件试一试。',once:'已答对一题，再用不同的题检验。',later:'上次练习已过一周，可以回顾了。'};
      return [next,why[status] || (next===goal ? '先修题已练完，回到你的目标。' : '这是学习「'+goal.title+'」需要的基础。')];
    }
    return [goal,'路径上每个知识点都已连续答对两道不同的题。可以换一个目标了。'];
  }
  const prior = topics.filter(t => stats.get(t.id).recent)
    .sort((a,b) => stats.get(b.id).recent.at - stats.get(a.id).recent.at);
  const missed = prior.find(t => stats.get(t.id).state === 'retry');
  if (missed) {
    const weak = missed.needs.map(id => byId.get(id)).find(p => ['blank','retry'].includes(stats.get(p.id).state));
    if (weak) return [weak, '上次「' + missed.title + '」有错题，先检查它的基础。'];
    return [missed, '这个知识点还有错题，换一种问法试试。'];
  }
  const confirm = prior.find(t => stats.get(t.id).state === 'once');
  if (confirm) return [confirm, '再做一道不同的题，检查能否换个条件也答对。'];
  const due = prior.find(t => stats.get(t.id).state === 'later');
  if (due) return [due, '距上次练习已过一周，再试一道。'];
  const ready = topics.filter(t => stats.get(t.id).state === 'blank'
    && t.needs.every(id => stats.get(id).state === 'passed'));
  const next = ready.find(t => t.needs.includes(prior[0]?.id)) || ready[0];
  if (next) return [next, prior.length ? '基础题已通过，可以接着往下学。' : '从判断反馈回路开始，也可以直接选正在上课的章节。'];
  return [prior.at(-1) || topics[0], '从最久没练的知识点开始回顾。'];
}

function statusTag(stat) {
  return el('span', states[stat.state], 'study-tag state-' + stat.state);
}

export async function mountMap(host, initialId, actions) {
  host.className = 'study-map';
  host.append(el('p','正在打开学习地图…','hint'));
  const {topics, chapters, byId} = await curriculum();
  if (!host.isConnected) return;
  let current = byId.get(initialId) || byId.get(loadValue(lastKey,'')) || byId.get('damping');
  let goal=byId.get(loadValue(goalKey,''));
  let records = false, chapterOpen = chapter(current);
  const header = el('div',null,'study-heading'), body = el('div',null,'study-body');
  host.replaceChildren(header, body);
  const reload = () => new Map(topics.map(t => [t.id,progress(t)]));
  let stats = reload();
  function select(topic, index) {
    if (!topic) return;
    if (index != null) sessions.set(topic.id, {index});
    current = topic; chapterOpen = chapter(topic); records = false;
    saveValue(lastKey,topic.id);
    stats = reload();
    render();
    if (host.getBoundingClientRect().top < 0) host.scrollIntoView({block:'start'});
    if(host.clientWidth<=760 && host.querySelector('.study-route').getBoundingClientRect().top>innerHeight*.46)
      host.querySelector('.study-route').scrollIntoView({block:'start'});
  }
  function setGoal(t) {
    goal=t;saveValue(goalKey,goal?.id||null);render();
    const panel=host.querySelector('.study-plan');
    if(panel)panel.open=true;
  }
  function plan(goalTopic) {
    const route=routeTo(goalTopic,byId);
    const done=route.filter(t=>stats.get(t.id).state==='passed').length;
    const wrap=el('details',null,'study-plan');
    const summary=el('summary','我的目标　'+goalTopic.title+'　'+done+' / '+route.length);
    const list=el('ol');
    for(const t of route){
      const row=el('li'),go=button('',()=>select(t));
      const text=el('span');
      text.append(el('b',t.title),el('small',t.needs.length ? '先修　'+t.needs.map(id=>byId.get(id).title).join('、') : '从这里开始'));
      go.append(text,statusTag(stats.get(t.id)));
      if(t===current)go.setAttribute('aria-current','step');
      row.append(go);list.append(row);
    }
    wrap.append(summary,el('p','按先修关系排序。每个知识点连续答对两道不同的题，就接着练下一项。','hint'),
      list,button('取消目标，保留答题记录',()=>setGoal(null),'study-clear'));
    return wrap;
  }
  function render() {
    const tried = topics.filter(t => stats.get(t.id).recent).length;
    const heading = el('div');
    heading.append(el('h2', records ? '学习诊断' : '学习地图'),
      el('p', chapters.length + ' 章　·　已练 ' + tried + ' / ' + topics.length + ' 个知识点'));
    const buttons = el('div',null,'study-switch');
    for (const [label, tab] of [['知识路径',false],['学习诊断',true]]) {
      const b = button(label, () => { records = tab; stats = reload(); render(); });
      b.setAttribute('aria-pressed', String(records === tab));
      buttons.append(b);
    }
    header.replaceChildren(heading, buttons);
    body.classList.toggle('is-records', records);
    if (records) { renderRecords(); return; }
    const browse = el('div',null,'study-browse');
    const detail = el('div',null,'study-detail');
    body.replaceChildren(browse, detail);
    renderBrowse(browse);
    const [target, reason] = recommend(topics, byId, stats, goal);
    if(goal)detail.append(plan(goal));
    const route = el('div',null,'study-route');
    const label = el('div',null,'study-line');
    label.append(el('span',current.section + '　' + chapters[chapter(current)-1]),statusTag(stats.get(current.id)));
    const headingLine=el('div',null,'study-line');
    headingLine.append(el('h3',current.title));
    if(goal!==current)headingLine.append(button('设为学习目标',()=>setGoal(current)));
    route.append(label,headingLine);
    const links = el('div',null,'study-relations');
    const linked = (title, group) => {
      if (!group.length) return;
      const row = el('div');
      row.append(el('small',title));
      group.forEach(t => row.append(button(t.title, () => select(t))));
      links.append(row);
    };
    linked('先修', current.needs.map(id => byId.get(id)));
    linked('接着学', topics.filter(t => t.needs.includes(current.id)));
    route.append(links);
    detail.append(route);
    const quiz = el('section',null,'study-quiz');
    const topic = current;
    const guide = el('details',null,'study-guide');
    const summary = el('summary','查看讲解与出处');
    const linksBox = el('div',null,'sources');
    const explanation = formula('p',topic.guide);
    guide.append(summary,explanation,linksBox);
    let loaded = false;
    guide.ontoggle = () => {
      if (guide.open && !loaded) { loaded = true; lookup(); }
    };
    async function lookup() {
      linksBox.replaceChildren(el('small','正在核对教材、字幕和课件…'));
      try {
        const data = await api('/topics/'+encodeURIComponent(topic.id)+'/resources');
        if (!linksBox.isConnected) return;
        linksBox.replaceChildren();
        if (data.teacher_guide) {
          summary.textContent='教师讲解与出处';
          explanation.replaceChildren();
          rich(explanation,data.teacher_guide);
        }
        for (const s of data.sources) {
          const title = s.kind === 'video' ? '课堂 ' + s.time_range : s.kind === 'material' ?
            s.title + ' · ' + sourceTitle(s) : sourceTitle(s);
          const b = button(title,()=>actions.open(s));
          b.title = s.title + '\n' + (s.excerpt || '').slice(0,110);
          linksBox.append(b);
        }
        if (!data.sources.length) linksBox.append(el('small','当前版本没有匹配的原文。'));
        if (data.partial) linksBox.append(button('重新查找课堂资料',lookup));
      } catch (e) {
        linksBox.replaceChildren(el('small', e.message),button('重新查找',lookup));
      }
    }
    detail.append(quiz, guide);
    renderQuiz(quiz,topic,guide);
    const tools = el('div',null,'study-tools');
    tools.append(button('带着问题问助教',()=>actions.ask(topic.ask)),
      button('反馈这个难点',()=>actions.feedback(topic)));
    if (['overshoot','damping','peak','stability'].includes(topic.id))
      tools.append(button('打开二阶实验 ↗',actions.lab));
    detail.append(tools);
    if (tried || goal) {
      const follow = button('',()=>select(target,stats.get(target.id).next),'study-recommend');
      follow.append(el('span','建议练习　' + target.title + ' ↗'),el('small', reason));
      detail.append(follow);
    }
  }
  function renderBrowse(browse) {
    const find = el('input');
    find.type = 'search'; find.placeholder = '查找知识点'; find.setAttribute('aria-label', find.placeholder);
    const tree = el('div',null,'study-chapters');
    const chapterPicker = el('select');
    chapterPicker.setAttribute('aria-label','选择章节');
    for (const [i,name] of chapters.entries()) chapterPicker.append(new Option('第 '+(i+1)+' 章　'+name, String(i+1)));
    chapterPicker.value=String(chapterOpen);
    chapterPicker.onchange = () => select(topics.find(t => chapter(t) === Number(chapterPicker.value)));
    browse.append(find,chapterPicker,tree);
    const search = () => {
      const text = find.value.replace(/\s/g,'').toLowerCase();
      tree.replaceChildren();
      browse.classList.toggle('searching', !!text);
      for (const [i,name] of chapters.entries()) {
        const subset = topics.filter(t => chapter(t) === i+1 && (!text ||
          [name,t.title,t.section,...t.terms].some(v => v.replace(/\s/g,'').toLowerCase().includes(text))));
        if (!subset.length) continue;
        const group = el('div', null, 'study-chapter');
        const toggle = button('',() => { chapterOpen = chapterOpen === i+1 ? 0 : i+1; search(); },'study-chapter-head');
        const expanded = Boolean(text || chapterOpen === i+1);
        toggle.setAttribute('aria-expanded',String(expanded));
        toggle.append(el('small',String(i+1).padStart(2,'0')),el('span',name),el('i',expanded?'−':'+'));
        if (!text) group.append(toggle);
        if (expanded) {
          for (const t of subset) {
            const b = button(t.title, () => select(t), 'study-node');
            if (t === current) b.setAttribute('aria-current','true');
            b.dataset.state = stats.get(t.id).state;
            b.title = t.section + ' ' + states[b.dataset.state];
            group.append(b);
          }
        }
        tree.append(group);
      }
      if (!tree.childElementCount) tree.append(el('p','试试章节号或另一个关键词。','hint'));
    };
    find.oninput = search;
    find.onkeydown = e => {
      if (e.key==='Enter' && !e.isComposing && find.value.trim()) tree.querySelector('.study-node')?.click();
    };
    search();
  }
  function renderQuiz(quiz,topic,guide) {
    const stat = stats.get(topic.id);
    const state = sessions.get(topic.id) || {index:stat.next};
    const item = topic.checks[state.index];
    const label = el('div',null,'study-line');
    const next = button('换一道',() => select(topic,(state.index+1)%topic.checks.length));
    label.append(el('span','自测　' + (state.index+1) + ' / ' + topic.checks.length),next);
    quiz.append(label,formula('h4',item.q));
    const result = el('div',null,'study-result');
    result.setAttribute('role','status');
    const options = item.choices.map((choice,i) => {
      const b = button('', () => {
        if (state.pick != null) return;
        const pick = {q:state.index,pick:i,at:Date.now()};
        const rows = [...attempts(topic),pick].slice(-120);
        saveValue(key(topic),rows);
        if (attempts(topic).at(-1)?.at !== pick.at) notice('浏览器未能保存这次自测。');
        state.pick = i;
        sessions.set(topic.id,state);
        stats = reload();
        // Keep the answer in view when the recommendation and counts change.
        const offset = quiz.getBoundingClientRect().top;
        const expanded=guide.open;
        render();
        if (expanded) host.querySelector('.study-guide').open=true;
        const delta = host.querySelector('.study-quiz').getBoundingClientRect().top - offset;
        if (offset < 0) window.scrollBy(0,delta);
        host.querySelector('.study-result').scrollIntoView({block:'nearest'});
      }, 'study-choice');
      const letter = el('span','ABC'[i],'study-letter');
      b.append(letter,formula('span',choice));
      quiz.append(b);
      return b;
    });
    quiz.append(result);
    if (state.pick == null) return;
    const good = state.pick === item.correct;
    options.forEach((b,i) => {
      b.disabled = true;
      if (i === item.correct) b.classList.add('is-correct');
      else if (i === state.pick) b.classList.add('is-wrong');
    });
    const explanation = formula('p',item.why);
    result.append(el('strong',good ? '答对了' : '选了 '+ 'ABC'[state.pick] +'，正确选项是 '+ 'ABC'[item.correct]),explanation);
    const suggested = topic.needs.map(id => byId.get(id)).find(t => stats.get(t.id).state !== 'passed');
    const group = el('div',null,'study-tools');
    group.append(button('再练一题', () => select(topic,stat.next),'primary'));
    if (!good && suggested) group.append(button('先补「' + suggested.title + '」', () => select(suggested)));
    group.append(button('对照原文', () => {guide.open = true; guide.scrollIntoView({block:'nearest'});}));
    result.append(group);
  }
  function renderRecords() {
    const ordered = topics.filter(t => stats.get(t.id).recent).sort((a,b) =>
      stats.get(b.id).recent.at - stats.get(a.id).recent.at);
    const retry = ordered.filter(t => stats.get(t.id).wrong.length);
    const summary = el('div',null,'study-overview');
    const [target,reason] = recommend(topics, byId, stats, goal);
    summary.append(el('div', '建议练习','study-kicker'), el('h3',target.title),
      el('p',reason), button('开始练习',()=>select(target,stats.get(target.id).next),'primary'));
    body.replaceChildren(summary);
    if (goal) {const steps=plan(goal); steps.open=true;body.append(steps);}
    if (ordered.length) {
      const top = el('div',null,'study-line');
      top.append(el('h3', '待回练 ' + retry.length + ' 项'),button('导出记录', () => {
        const data = ordered.map(t => ({topic:t.title,section:t.section,events:attempts(t).map(r =>
          ({time:new Date(r.at).toISOString(),question:t.checks[r.q].q,answer:t.checks[r.q].choices[r.pick],
            correct:r.pick===t.checks[r.q].correct}))}));
        download(new Blob([JSON.stringify({schema:'course.practice.v1',data},null,2)],{type:'application/json'}),'自测记录.json');
      }));
      body.append(top);
      for (const t of [...retry,...ordered.filter(t => !retry.includes(t))]) {
        const s = stats.get(t.id);
        const row = el('div',null,'study-record');
        const title = el('div');
        title.append(el('b', t.title), statusTag(s),
          el('small',s.distinct + ' 道不同的题，共答对 ' + s.correct + ' / ' + s.total + ' 次'));
        row.append(title,button(s.wrong.length?'回练错题':'换题练习',()=>select(t,s.wrong[0]?.q ?? s.next)));
        if (s.wrong.length) {
          for (const missed of s.wrong) {
            const question=t.checks[missed.q],why=el('details',null,'study-miss');
            why.append(formula('summary',question.q),formula('p','上次选了　'+question.choices[missed.pick]),
              formula('p','再看这一步　'+question.why),button('重做这道题',()=>select(t,missed.q)));
            row.append(why);
          }
        }
        body.append(row);
      }
      body.append(button('清除本机自测记录',()=>{
        if (!confirm('是否清除当前浏览器里的自测记录？此操作无法撤销。')) return;
        for (const t of topics) saveValue(key(t),null);
        saveValue(lastKey,null);sessions.clear(); stats = reload(); render();
      },'quiet'));
    }
    body.append(el('p','只统计这个浏览器里每个知识点最近 120 次自测。某题答错后，重新答对这道题才会从回练列表移除。连续答对两道不同的题后，一周后会提醒你再练。','hint'));
  }
  render();
}
