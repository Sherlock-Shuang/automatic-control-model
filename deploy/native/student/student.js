import { coursePageURL, prepareQuestionConnection } from '/course-client.js';
import { bindQuickFind } from '/quick-find.js';
import { bindHistory, readHistory } from './history.js';
import { $, api, button, download, el, icon, loadValue, notice, response, rich, run, saveValue, sourceTitle, standaloneSource, streamRenderer } from './ui.js';
import { courseLibrary } from './library.js';
import { bookSearch } from './book-search.js';
import { observeAnswer } from './answer-timing.js';
import { mountControlLab, previewStep } from './control-lab.js';
import {reviewButton, mountReview, reviewCounts} from './review-cards.js';
import {curriculum, mountMap} from './study-map.js';
import {openPilot} from './pilot.js';

const titles = {chat:'课程答疑',library:'课程资料',map:'学习地图',experiment:'控制实验',notes:'学习笔记',review:'复习卡',feedback:'课堂反馈'};
const initial = new URLSearchParams(location.search);
let token = initial.get('chat'), messages = [], view = 'chat', busy = false, attached, loading = false;
let recents = readHistory(), epoch = 0, toastImageUrls = [];
let pendingChat, chatScroll, imagePreviewURL, activeTiming;
const organizer = bindHistory({
  list:$('#recent-list'), openChat,
  refresh() { recents = readHistory(); recentList(); updateHeading(); }
});
function chatPath(suffix = '') { return '/chats/' + encodeURIComponent(token) + suffix; }
function draftKey(chat) { return chat ? 'draft.chat.' + chat : 'draft.new'; }
function saveDraft() {
  const text = $('#question').value;
  saveValue(draftKey(token), text || null);
}
let attemptedWarmup = false, warmupTimer;
function onQuestionEdited() {
  if (attemptedWarmup || warmupTimer) return;
  warmupTimer = setTimeout(() => {
    warmupTimer = undefined;
    if (busy || document.hidden || view !== 'chat' || $('#chat-view').dataset.studyMode === 'search' ||
        ($('#question').value.trim().length < 3 && !$('#question-image').files.length)) return;
    attemptedWarmup = true;
    prepareQuestionConnection();
  }, 220);
}
function updateSend() {
  const send = $('#send');
  send.disabled = busy || loading || (!$('#question').value.trim() && !$('#question-image').files.length);
  send.setAttribute('aria-busy', String(busy));
  send.setAttribute('aria-label', busy ? '正在回答' : '发送');
  send.title = send.getAttribute('aria-label');
}
function remember() {
  if (!token) return;
  saveValue('history.' + token, {token, title: messages.find(m => m.role === 'user')?.content || '新对话', updated: Date.now()});
  recents = readHistory();
  recentList();
}
function recentList() {
  organizer.render(recents,token);
}
function updateHeading() {
  const entry = recents.find(r => r.token === token);
  const question = view === 'chat' && (entry?.name || messages.find(m => m.role === 'user')?.content ||
    $('#messages .user p')?.textContent || entry?.title);
  const heading = question ? question.replace(/\s+/g, ' ').trim() : titles[view];
  $('#title').textContent = heading; $('#title').title = heading;
  document.title = heading.slice(0, 50) + ' · 自动控制原理';
}
function setUrl() {
  const url = new URL(location.href);
  if (token) url.searchParams.set('chat',token); else url.searchParams.delete('chat');
  history.replaceState(null,'',url);
  $('#copy-chat').hidden = !token || view !== 'chat';
}
async function ensureChat(firstPayload) {
  if (!token) {
    if (pendingChat) { await pendingChat; return; }
    if (firstPayload) firstPayload.set('first','true');
    let stream;
    pendingChat=response('/chats',{method:'POST',body:firstPayload}).then(async reply=>{
      // Older workers create an empty chat. Only those need another request for the first question.
      const streaming=reply.headers.get('Content-Type')?.startsWith('application/x-ndjson');
      const id=streaming ? reply.headers.get('X-Course-Chat') : (await reply.json()).token;
      if (!id) throw Error('新对话没有连接成功，请再试一次。');
      if (streaming) stream=reply;
      // A new follow-up may already have been typed while the conversation was being created.
      if (loadValue(draftKey(null), '') === $('#question').value) saveValue(draftKey(null), null);
      token=id;saveDraft();setUrl();remember();
    }).finally(()=>{pendingChat=null;});
    await pendingChat;
    return stream;
  }
}
async function openChat(next) {
  if (busy) { notice('等这次回答完成后再切换对话。'); return; }
  if (pendingChat) { notice('正在创建对话，请稍后再切换。'); return; }
  if ($('#reader').open) library.close();
  setStudyMode('ask');
  chatScroll=null;
  const field = $('#question');
  if (epoch) $('#question-image').value='';
  token = next; messages = []; attached = null;
  if (!epoch && field.value) saveDraft();
  else field.value = loadValue(draftKey(token), '');
  chips();
  const key=++epoch; loading=Boolean(next);setUrl();recentList();await show('chat');
  if (!next) return;
  try {
    const data=await api(chatPath()); if (key !== epoch) return;
    messages=data.messages;remember();
  } catch (e) {
    if (key !== epoch) return;
    $('#messages').replaceChildren(el('p',e.message,'status'),button('重新读取对话',()=>openChat(next)));
    return;
  } finally { if(key===epoch) {loading=false;updateSend();} }
  if (view === 'chat') {
    renderChat();
    if(messages.length)window.scrollTo(0,document.documentElement.scrollHeight);
  }
}
function chips() {
  if (imagePreviewURL) { URL.revokeObjectURL(imagePreviewURL); imagePreviewURL = undefined; }
  const wrap=$('#attachments');wrap.replaceChildren();
  const file=$('#question-image').files[0];
  function attachment(name, leading, remove, quote) {
    const chip = el('div', null, 'attachment'), clear = button('', () => {
      remove(); chips(); $('#question').focus();
    });
    clear.ariaLabel = '移除' + name;
    clear.title = clear.ariaLabel;
    clear.append(icon('close'));
    const caption = el('span', name);
    if (quote) {
      chip.classList.add('passage-attachment');
      caption.append(el('q',quote)); caption.title = quote;
    }
    chip.append(leading, caption, clear);
    wrap.append(chip);
  }
  if (file) {
    const thumbnail = el('img');
    thumbnail.alt = ''; thumbnail.onerror = () => { thumbnail.hidden = true; };
    imagePreviewURL = URL.createObjectURL(file); thumbnail.src = imagePreviewURL;
    attachment(file.name, thumbnail, () => { $('#question-image').value = ''; });
  }
  if(attached)attachment(attached.ref.quote?'教材 · 第 '+attached.ref.page+' 页':attached.label,
    icon('book'),()=>{attached=null;},attached.ref.quote);
  updateSend();
}
async function saveNote(data) {
  await ensureChat();
  const result=await api(chatPath('/notes'),'POST',data);
  if (view === 'notes') await show('notes');
  notice(result.added?'已存入这条对话的学习笔记。':'这条笔记已经保存。');
}
const library = courseLibrary((ref,label,file)=>{
  if (file) { const files=new DataTransfer();files.items.add(file);$('#question-image').files=files.files; }
  setStudyMode('ask');
  attached={ref,label};show('chat');chips();$('#question').focus();
},saveNote);
const homeSearch = $('#home-book-search');
homeSearch.append(bookSearch(source => library.open(source)));
function setStudyMode(mode, focus = false) {
  const search = mode === 'search';
  $('#chat-view').dataset.studyMode = mode;
  $('#mode-ask').setAttribute('aria-pressed', String(!search));
  $('#mode-search').setAttribute('aria-pressed', String(search));
  homeSearch.hidden = !search;
  if (focus) (search ? homeSearch.querySelector('input') : $('#question')).focus();
}
$('#mode-ask').onclick = () => setStudyMode('ask', true);
$('#mode-search').onclick = () => setStudyMode('search', true);
function askExample(q, preserve=false) {
  const field = $('#question');
  if (preserve && field.value.trim()) {
    if (!field.value.trimEnd().endsWith(q)) field.value=field.value.trimEnd()+'\n'+q;
    field.setSelectionRange(field.value.length,field.value.length);
    saveDraft();updateSend();field.focus();onQuestionEdited();return;
  }
  const previousSample = [...document.querySelectorAll('[data-question]')].some(item=>item.dataset.question===field.value);
  if (!field.value || previousSample) field.value=q;
  else if (field.selectionStart!==field.selectionEnd) field.setRangeText(q,field.selectionStart,field.selectionEnd,'end');
  else field.value=field.value.trimEnd()+'\n'+q;
  saveDraft();updateSend();field.focus();onQuestionEdited();
}
function latestInView() {
  return view==='chat' && document.documentElement.scrollHeight - window.innerHeight - window.scrollY < 90 &&
    !$('#reader').matches(':modal') && !window.getSelection()?.toString();
}
function setQuestionImage(file) {
  const files = new DataTransfer();
  if (file) files.items.add(file);
  $('#question-image').files = files.files;
}
function acceptImage(file) {
  if (!['image/png','image/jpeg','image/webp'].includes(file.type)) {
    notice('请选择 PNG、JPG 或 WebP 格式的题图。'); return false;
  }
  if (file.size > 20*1024*1024) { notice('请选择 20 MB 以内的题图。'); return false; }
  setQuestionImage(file); chips(); notice(''); onQuestionEdited(); return true;
}
function assistantLabel(target, extractive) {
  const mark = el('img', null, 'assistant-mark');
  mark.src = '/course-mark.svg'; mark.alt = '';
  target.className='meta';target.replaceChildren(mark,extractive?'课程资料摘答':'课程助教');
}
function assistant(container, data, turn) {
  const label=el('div');assistantLabel(label,data.extractive);container.replaceChildren(label);
  if (data.guide) label.lastChild.textContent=data.teacher_guide?'教师讲解':'课程知识点讲解';
  if (data.calculated) label.lastChild.textContent='公式计算';
  const content=el('div',null,'answer-body');
  rich(content,data.content,data.sources || [], s=>library.open(s,turn));container.append(content);
  if(data.error)container.append(el('p',data.image_error || data.error_hint || '回答暂未完成，可以重新提问。','hint'));
  if(data.sources?.length){
    const extra=el('div',null,'sources');
    const identifiers=new Set((data.content || '').match(/\[[SVP]\d+\]/g) || []);
    const related=data.sources.filter(s=>!identifiers.has('['+s.id+']'));
    for(const s of related) {
      const location=s.kind==='video' && s.time_range?'课堂讲解 '+s.time_range:sourceTitle(s);
      const item=button(location,()=>library.open(s,turn));
      item.prepend(icon(s.kind==='video'?'audio':s.kind==='material'?'note':'book'));
      item.title=[s.title,location].filter(Boolean).join(' · ');
      extra.append(item);
    }
    if(extra.childElementCount) {
      const more=el('details',null,'more-sources');
      more.append(el('summary','相关资料（'+extra.childElementCount+'）'),extra);
      container.append(more);
    }
  }
  if (data.topic_ids?.length) {
    const related=el('div',null,'study-from-answer');
    container.append(related);
    curriculum().then(({byId}) => {
      if (!related.isConnected) return;
      const matches=data.topic_ids.map(id => byId.get(id)).filter(Boolean);
      if (matches.length) related.append(el('span','相关自测'));
      for (const t of matches) related.append(button(t.title+' ↗',()=>show('map',t.id)));
    }).catch(()=>related.remove());
  }
  if(data.show_review_times && Array.isArray(data.review_times) && data.review_times.length) {
    for(const [name, interval] of data.review_times) container.append(el('p', name + ' · 约 ' + interval, 'hint'));
    container.append(el('p','来源为旧版课程记录中的复习推荐。','meta'));
  }
  if(turn){
    const actions=el('div',null,'actions');
    if(data.content && !data.error) {
      const copy = button('', async () => {
        await navigator.clipboard.writeText(data.content);
        copy.replaceChildren(icon('check')); notice('已复制这条回答。');
        setTimeout(() => copy.replaceChildren(icon('copy')), 1600);
      });
      copy.ariaLabel = '复制回答'; copy.title = '复制回答'; copy.append(icon('copy'));
      const save = button('存入笔记',()=>saveNote({turn})); save.prepend(icon('note'));
      actions.append(copy, save, reviewButton({
        token, turn, question:messages[(turn-1)*2]?.content, answer:data.content, sources:data.sources || []
      }));
    }
    const fork = button('', async () => {
      const result = await api(chatPath('/fork'),'POST',{turn});
      await openChat(result.token);
    }, 'answer-fork');
    fork.title = fork.ariaLabel = '从这里继续';
    fork.append(icon('fork'), el('span','从这里继续'));
    actions.append(fork);
    if (data.measurement) {
      const exportSample = button('', () => {
        const allowed=['id','kind','title','chapter','excerpt','location','page','unit','time_range'];
        const sources=(data.sources || []).map(s=>Object.fromEntries(allowed.filter(k=>s[k]!==undefined).map(k=>[k,s[k]])));
        const sample={...data.measurement,status:data.error?'error':'ok',question:messages[(turn-1)*2].content,
          answer:data.content,sources:sources.slice(0,3),answer_sources:sources};
        const timing = data.browser_timing || loadValue('timing.' + data.measurement.id);
        if (timing) sample.browser_timing = timing;
        const json=JSON.stringify({schema:'course.qa-evaluation.v1',samples:[sample]},null,2)
          .replace(/([?#&](?:amp;)?(?:chat|feedback_manage|pilot_manage|invite)=)[A-Za-z0-9_.-]+/g,'$1…');
        download(new Blob([json],{type:'application/json'}),'课程问答评测.json');
      }, 'answer-export');
      exportSample.title = exportSample.ariaLabel = '导出本题评测样本';
      exportSample.append(icon('download'));
      actions.append(exportSample);
    }
    if(data.error)actions.append(button('重新提问',()=>askExample(messages[(turn-1)*2]?.content || '')));
    container.append(actions);
  }
}
function userMessage(msg, turn) {
  const node=el('article',null,'message user');
  const selection=messages[turn*2-1]?.reading_source;
  if (selection?.quote) node.append(quotedPassage(selection));
  node.append(el('p',msg.content));
  if(msg.image)node.append(button('查看题图 · '+msg.image.name,async()=>{
    const res=await response(chatPath('/images/'+turn));const url=URL.createObjectURL(await res.blob());toastImageUrls.push(url);
    const img=el('img');img.src=url;img.alt=msg.image.name;
    node.replaceChildren(...(selection?.quote ? [quotedPassage(selection)] : []), el('p',msg.content),img);
    if(msg.image.transcript){const d=el('details');d.append(el('summary','识图文字'),el('p',msg.image.transcript));node.append(d);}
  }));
  return node;
}
// Until the turn is saved only independently addressable resources can be opened.
function sourcePreview(sources) {
  const shelf = el('div', null, 'sources live-sources');
  const kinds = new Set();
  for (const s of sources) {
    if (!standaloneSource(s)) continue;
    const video = s.kind === 'video', slide = s.kind === 'material';
    const kind = video ? 'audio' : slide ? 'note' : 'book';
    if (kinds.has(kind)) continue;
    kinds.add(kind);
    const label = video && s.time_range ? '课堂讲解 ' + s.time_range : sourceTitle(s);
    const link = button(label, () => library.open(s));
    link.prepend(icon(kind));
    link.title = s.excerpt || s.title || label;
    shelf.append(link);
  }
  if (!kinds.size) return;
  shelf.prepend(el('small', '先看相关资料'));
  return shelf;
}

function quotedPassage(source) {
  const item=button('教材 · 第 '+source.page+' 页',()=>library.open(source),'asked-passage');
  item.append(el('q',source.quote)); item.title='回到所选原文';
  return item;
}
function renderChat() {
  const box=$('#messages');box.replaceChildren();for(const url of toastImageUrls)URL.revokeObjectURL(url);toastImageUrls=[];
  const empty=!loading && !messages.length;
  $('#chat-view').classList.toggle('is-empty',empty);
  $('#question').placeholder=empty?'输入问题，或粘贴题目截图…':'继续提问…';
  updateHeading();
  updateSend();
  if(loading){box.append(el('p','正在读取对话…','status'));return;}
  messages.forEach((m,i)=>{
    const turn=Math.floor(i/2)+1;
    if(m.role==='user')box.append(userMessage(m,turn));
    else {const node=el('article',null,'message');assistant(node,m,turn);box.append(node);}
  });
}
async function consume(stream, receive) {
  const reader=stream.getReader(), decoder=new TextDecoder();let pending='';
  try {
    for(;;){
      const {value,done}=await reader.read();
      pending+=done?decoder.decode():decoder.decode(value,{stream:true});
      const lines=pending.split('\n');pending=lines.pop();
      for(const line of lines){if(line.trim())receive(JSON.parse(line));}
      if(done){if(pending.trim())receive(JSON.parse(pending));break;}
    }
  } finally {reader.releaseLock();}
}
async function send(e) {
  e.preventDefault();
  if(busy||loading)return;
  const field=$('#question'), image=$('#question-image').files[0], q=field.value.trim() || (image?'请帮我分析这道题。':'');
  if(!q){field.focus();return;}
  if(image?.size>20*1024*1024){notice('请选择 20 MB 以内的题图。');return;}
  const timing = observeAnswer(); activeTiming = timing;
  clearTimeout(warmupTimer); warmupTimer=undefined; attemptedWarmup=false;
  const old=attached, draft=field.value, before=messages.length;
  busy=true;$('#chat-view').classList.remove('is-empty');
  field.placeholder='继续提问…';
  field.value='';saveDraft();$('#question-image').value='';attached=null;chips();
  const box=$('#messages');if(!messages.length)box.replaceChildren();
  const user=el('article',null,'message user');
  if(old?.ref.quote)user.append(quotedPassage(old.ref));
  user.append(el('p',q));if(image)user.append(el('small',image.name));box.append(user);
  updateHeading();
  const node=el('article',null,'message'), status=el('div','正在连接课程助教…','status awaiting'), text=el('div',null,'answer-body');
  status.setAttribute('role','status');
  node.append(status,text);box.append(node);
  window.scrollTo(0,document.documentElement.scrollHeight);
  const paint=streamRenderer(text);
  let frame, current='', saved=false;
  try {
    const payload=new FormData();payload.set('question',q);if(image)payload.set('image',image);if(old)payload.set('reference',JSON.stringify(old.ref));
    const result=await ensureChat(payload) || await response(chatPath('/answer'),{method:'POST',body:payload});
    await consume(result.body,event=>{
      if(event.type==='status'){
        const follow=latestInView();
        status.textContent=event.text;
        if(Array.isArray(event.sources)) {
          node.querySelector('.live-sources')?.remove();
          const preview=sourcePreview(event.sources);
          if(preview)text.before(preview);
        }
        if(follow)window.scrollTo(0,document.documentElement.scrollHeight);
      }
      if(event.type==='delta'){
        current+=event.text;
        if(!frame)frame=requestAnimationFrame(()=>{
          frame=null;
          const follow=latestInView();
          if(status.className!=='meta')assistantLabel(status,false);
          paint(current);
          if(follow)window.scrollTo(0,document.documentElement.scrollHeight);
          timing.paintedChunk(text);
        });
      }
      if(event.type==='error')throw Error(event.text);
      if(event.type==='result'){
        if(frame){cancelAnimationFrame(frame);frame=null;}
        const follow=latestInView();
        saved=true;
        const asked={role:'user',content:q,...(image?{image:{name:image.name}}:{})};
        messages.push(asked,event.answer);
        user.replaceWith(userMessage(asked,messages.length/2));assistant(node,event.answer,messages.length/2);remember();
        if(follow)window.scrollTo(0,document.documentElement.scrollHeight);
        if (event.answer.measurement?.id && !event.answer.error) {
          timing.finish(node.querySelector('.answer-body'), observed => {
            event.answer.browser_timing = observed;
            saveValue('timing.' + event.answer.measurement.id, observed);
          });
        } else timing.interrupt();
      }
    });
    if(!saved)throw Error('这次连接中断了。');
  } catch(error) {
    if (!saved) timing.interrupt();
    if(frame)cancelAnimationFrame(frame);
    let synchronized=saved;
    if(token && !saved) {
      try {const latest=await api(chatPath());
        if(latest.messages.length>before && latest.messages.slice(before).some(m=>m.role==='user' && m.content===q)) {
          messages=latest.messages;remember();renderChat();synchronized=true;
        }
      } catch { /* Keep the question and any partial answer available. */ }
    }
    if(!synchronized){
      const restoreIfEmpty = () => {
        if(field.value || $('#question-image').files.length || attached) return false;
        field.value=draft;saveDraft();if(image)setQuestionImage(image);attached=old;chips();return true;
      };
      status.className='status';
      const restored=restoreIfEmpty();
      status.textContent=error.message+(restored?' 已恢复本次提问，可以修改后重试。':'');
      rich(text,current);
      if(!restored)
        node.append(button('恢复本次提问',()=>{if(!restoreIfEmpty())notice('请先处理输入框中的草稿。');}));
      if(token)node.append(button('重新读取已保存的对话',async()=>{messages=(await api(chatPath())).messages;remember();renderChat();}));
    }
  } finally {if(frame)cancelAnimationFrame(frame);busy=false;updateSend();}
}

function studyStart(kind, title, hint) {
  const panel = el('section', null, 'study-start');
  const art = icon(kind, 'art-');
  const ask = button(messages.length ? '回到当前对话' : '去提问', async () => {
    setStudyMode('ask');
    await show('chat');
    if (!messages.length) $('#question').focus();
  }, 'primary');
  const actions = el('div', null, 'actions');
  actions.append(ask);
  if (kind === 'notes') actions.append(button('打开教材', () => library.openBook()));
  panel.append(art, el('h2', title), el('p', hint), actions);
  return panel;
}
async function renderNotes(target) {
  const empty = () => target.append(studyStart('notes', token ? '这条对话还没有笔记' : '记下第一条笔记',
    '点「存入笔记」收藏回答或教材摘录，再到这里补充自己的理解。'));
  if (!token) return empty();
  target.replaceChildren(el('p', '正在加载学习笔记…', 'hint'));
  const list=await api(chatPath('/notes')); target.replaceChildren();
  if (!list.length) return empty();
  target.append(button('导出 Markdown',async()=>download(await (await response(chatPath('/notes/export'))).blob(),'自动控制原理-学习笔记.md')));
  for(const n of list){
    const wrap=el('article',null,'card'),title=el('input'),comment=el('textarea'),excerpt=el('div',null,'excerpt note-excerpt');
    title.value=n.title;title.className='field';title.maxLength=150;title.setAttribute('aria-label','笔记标题');
    comment.value=n.comment;comment.className='field';comment.placeholder='写下自己的理解…';comment.setAttribute('aria-label','笔记心得');
    rich(excerpt,n.excerpt);const actions=el('div',null,'actions');
    actions.append(button('保存修改',async()=>{await api(chatPath('/notes/'+n.id),'PATCH',{title:title.value,comment:comment.value});notice('笔记已保存。');}),
      button('删除',async()=>{if(confirm('删除这条学习笔记？')){await api(chatPath('/notes/'+n.id),'DELETE');await show('notes');}}));
    for(const s of n.sources || [])actions.append(button(sourceTitle(s),()=>library.open(s)));
    wrap.append(title,excerpt,comment,actions);target.append(wrap);
  }
}
function feedback(target, topic) {
  const form=el('form',null,'row'), code=el('input'), output=el('div');
  code.placeholder='请输入老师提供的课堂码或试点码';code.setAttribute('aria-label','课堂码');code.required=true;code.maxLength=30;
  code.value=initial.get('feedback') || (!topic && initial.get('pilot')) || loadValue('class','');
  const entry = el('div', null, 'lesson-entry');
  const heading = el('div', null, 'lesson-invite');
  heading.append(icon('feedback', 'art-'), el('h2', '加入课堂'));
  form.append(code, el('button', '进入课堂', 'primary'));
  entry.append(heading, form);
  output.className = 'lesson-response';
  target.append(entry, output);
  const pilot=loadValue('pilot.last','');
  const tip=el('div',null,'pilot-entry');
  tip.append(el('span','输入课堂码，向老师反馈学习情况。参加前后测请用 P- 开头的试点码。','hint'));
  if(pilot && !topic)tip.append(button('回到试点 '+pilot,()=>openPilot(pilot,id=>show('map',id))));
  entry.append(tip);
  form.onsubmit=e=>{e.preventDefault();run(async()=>{
    const value=code.value.trim().toUpperCase().replace(/[\s－—–-]+/g,'-');
    if(/^P-/.test(value)) {
      initial.delete('pilot');
      const url=new URL(location.href);url.searchParams.delete('pilot');history.replaceState(null,'',url);
      return openPilot(value,id=>show('map',id));
    }
    const path='/feedback/'+encodeURIComponent(value);
    output.replaceChildren();const lesson=await api(path);if(!lesson){output.append(el('p','找不到这节课堂，请核对课堂码。'));return;}
    saveValue('class',value);output.append(el('h2',lesson.title));
    if(lesson.announcement) {
      const update=el('div',null,'cue');
      update.append(el('p',[lesson.action,lesson.announcement].filter(Boolean).join(' · ')));
      output.append(update);
      const title=lesson.announcement.match(/「([^」]+)」/)?.[1];
      if(title)curriculum().then(({topics})=>{
        const match=topics.find(t=>t.title===title);
        if(match&&update.isConnected)update.append(button('去练「'+title+'」',()=>show('map',match.id)));
      }).catch(()=>{});
    }
    if(lesson.closed){output.append(el('p','这节课已结束反馈。','hint'));return;}
    const edit=el('form',null,'card');const select=(label,options)=>{const l=el('label',label),s=el('select',null,'field');
      for(const o of options)s.append(el('option',o));l.append(s);edit.append(l);return s;};
    const level=select('这部分掌握得怎么样？',['理解了','想再看一个例题','需要重新讲解']);
    const rating=select('评价助教回答',['未评价','回答有帮助','解释不清楚','答案可能有误','引用没有对上']);
    const note=el('textarea',null,'field');note.placeholder='希望老师讲解什么？（选填）';note.maxLength=500;note.setAttribute('aria-label','给老师的留言');
    edit.append(note);
    const option=el('label','附上本条对话中的一组问答'),include=el('input'),choice=el('select',null,'field'),
      preview=el('div',null,'cue'), locationField=el('input',null,'field');
    locationField.maxLength=180;locationField.placeholder='教材页码、视频时间或课件位置（选填）';
    locationField.setAttribute('aria-label','反馈对应的课程位置');edit.append(locationField);
    if (topic) {
      level.value='想再看一个例题';
      locationField.value='知识点 '+topic.section+' '+topic.title+' · 教材 PDF 第 '+topic.page+' 页';
    }
    const excerpts=[], candidates=[];
    const clean=v=>String(v || '').replace(/([?#&](?:amp;)?(?:chat|feedback_manage|pilot_manage|invite)=)[A-Za-z0-9_.-]+/g,'$1…').slice(0,1200);
    for(let i=1;i<messages.length;i+=2){
      if(messages[i].role!=='assistant' || messages[i].error || !messages[i].content)continue;
      const opt=el('option',messages[i-1].content.slice(0,65));opt.value=excerpts.length;
      const q=messages[i-1].content, a=messages[i], measure=a.measurement;
      excerpts.push([clean(q),clean(a.content)]);choice.append(opt);
      const eligible=token && measure?.status==='ok' && q===clean(q) && a.content===clean(a.content);
      candidates.push(eligible?{consent:true,chat:token,turn:(i+1)/2,measurement:measure.id,
        browser_timing:a.browser_timing || loadValue('timing.'+measure.id)}:null);
    }
    include.type='checkbox';choice.hidden=preview.hidden=true;choice.setAttribute('aria-label','选择附上的问答');
    const share=el('input'),consent=el('div',null,'sample-consent');
    share.type='checkbox';consent.hidden=true;
    const label=el('label','同意把这道题用于问答评测');label.prepend(share);
    consent.append(label,el('p','老师结束收集后可导入这条问答、课程出处和耗时。不会附上题图、其他对话或聊天链接。请先确认正文没有个人信息。','hint'));
    function showExample(){
      choice.hidden=preview.hidden=!include.checked;
      share.checked=false;consent.hidden=!include.checked||!candidates[Number(choice.value)];
      if(include.checked){const [q,a]=excerpts[Number(choice.value)];preview.textContent='提问：'+q+'\n回答：'+a;}}
    include.onchange=choice.onchange=showExample;option.prepend(include);
    if(excerpts.length)edit.append(option,choice,preview,consent);
    const received=el('p',null,'hint');received.setAttribute('role','status');edit.append(received);
    const submit=el('button','提交反馈','primary');edit.append(submit);output.append(edit);
    edit.onsubmit=evt=>{evt.preventDefault();run(async()=>{submit.disabled=true;try{
      const k='feedback.'+value;let receipt=loadValue(k,null);if(!receipt){receipt=crypto.randomUUID();saveValue(k,receipt);}
      const evaluation=include.checked&&share.checked?candidates[Number(choice.value)]:null;
      await api(path,'POST',{receipt,level:level.value,rating:rating.value,note:note.value,location:locationField.value,
        example:include.checked?excerpts[Number(choice.value)]:null,evaluation});notice('课堂反馈已提交。');
      received.textContent=evaluation?'已同意本题评测。结束收集前，取消勾选并再次提交就能撤回授权。':
        '本次反馈未授权用于问答评测。结束收集前可以再次提交，更新这份反馈。';
    } finally{submit.disabled=false;}});};
  });};
  if(code.value)form.requestSubmit();
}
function updateReviewCount() {
  const {due} = reviewCounts();
  const badge = $('#due-count');
  badge.hidden = !due;
  badge.textContent = due ? String(due) : '';
  badge.parentElement.title = due ? `今天还有 ${due} 张卡待复习` : '复习卡';
}
updateReviewCount();
window.addEventListener('review-counts-change', updateReviewCount);
window.addEventListener('focus', updateReviewCount);
async function show(next, argument) {
  if (view==='map' && next!=='map' && initial.has('topic')) {
    const url=new URL(location.href); url.searchParams.delete('topic'); history.replaceState(null,'',url);
  }
  if (view === 'experiment' && next !== 'experiment') {
    const url = new URL(location.href);
    if (url.searchParams.has('lab')) {
      url.searchParams.delete('lab');
      history.replaceState(null, '', url);
    }
  }
  if (next !== 'chat') activeTiming?.interrupt();
  const changed=view!==next;
  if(changed && view==='chat')chatScroll={top:window.scrollY, atEnd:latestInView()};
  view=next;updateHeading();
  for(const n of document.querySelectorAll('[data-view]')) {if(n.dataset.view===next)n.setAttribute('aria-current','page');else n.removeAttribute('aria-current');}
  const space=$('#workspace');space.dataset.section=next;$('#chat-view').hidden=next!=='chat';space.hidden=next==='chat';$('#copy-chat').hidden=!token||next!=='chat';
  if(next==='chat'){
    if(!busy)renderChat();
    if(changed)window.scrollTo(0,chatScroll?.atEnd?document.documentElement.scrollHeight:chatScroll?.top || 0);
    return;
  }
  const page=el('div');space.replaceChildren(page);
  window.scrollTo(0,0);
  try {
    if (next === 'library') await library.library(page, argument || '教材');
    else if (next === 'map') await mountMap(page,argument,{
      open:s=>library.open(s),
      ask:async q => {setStudyMode('ask'); await show('chat'); askExample(q,true);},
      lab:()=>show('experiment'), feedback:t=>show('feedback',t)
    });
    else if (next === 'experiment') {
      mountControlLab(page, async question => {
        setStudyMode('ask');
        await show('chat');
        const field = $('#question');
        const combined = field.value ? field.value + '\n' + question : question;
        if (combined.length > field.maxLength) {
          notice('草稿空间不足，缩短当前草稿后可再次带入实验参数。');
          return;
        }
        field.value = combined;
        field.setSelectionRange(combined.length, combined.length);
        saveDraft(); updateSend(); field.focus();
      });
    } else if (next === 'review') {
      mountReview(page, {
        empty: () => studyStart('review', '制作第一张复习卡', '在助教回答下点「制成复习卡」，再到这里核对答案，安排下次复习。'),
        openChat: async (chat, turn) => {
          await openChat(chat);
          if (view === 'chat' && token === chat)
            document.querySelectorAll('#messages .message.user')[turn - 1]?.scrollIntoView({block:'start'});
        },
        openSource:source => library.open(source)
      });
    } else if (next === 'notes') await renderNotes(page);
    else feedback(page,argument);
  }
  catch (e){page.replaceChildren(el('p',e.message,'hint'),button('重试',()=>show(next,argument)));}
}
for(const n of document.querySelectorAll('[data-view]'))n.onclick=()=>run(()=>show(n.dataset.view));
for(const sample of document.querySelectorAll('[data-question]')) {
  sample.disabled=false;
  sample.onclick=()=>askExample(sample.dataset.question);
}
$('#composer').onsubmit=e=>run(()=>send(e));
// Some phone browsers leave the layout viewport behind the on-screen keyboard.
// Offset the sticky composer only by the part the visual viewport actually covers.
function fitKeyboard() {
  const viewport = window.visualViewport, section = $('#chat-view');
  const typing = document.activeElement === $('#question') && innerWidth <= 760;
  const overlap = typing && viewport?.scale === 1 ?
    Math.max(0, document.documentElement.clientHeight - viewport.height - viewport.offsetTop) : 0;
  section.toggleAttribute('data-keyboard', overlap > 100);
  section.style.setProperty('--keyboard-overlap', overlap + 'px');
}
window.visualViewport?.addEventListener('resize', fitKeyboard);
window.visualViewport?.addEventListener('scroll', fitKeyboard);
$('#question').addEventListener('focus', fitKeyboard);
$('#question').addEventListener('blur', () => requestAnimationFrame(fitKeyboard));
$('#question').oninput=event=>{saveDraft();updateSend();if(!event.isComposing)onQuestionEdited();};
$('#question').onkeydown=e=>{
  const desktop=matchMedia('(hover: hover) and (pointer: fine)').matches;
  if(e.key==='Enter' && !e.shiftKey && !e.altKey && !e.isComposing && e.keyCode!==229 &&
      (desktop || e.ctrlKey || e.metaKey)){
    e.preventDefault();if(!e.repeat)$('#composer').requestSubmit();
  }
};
$('#question').addEventListener('paste',event=>{
  const file=Array.from(event.clipboardData?.files || []).find(f=>['image/png','image/jpeg','image/webp'].includes(f.type));
  if(!file) return;
  event.preventDefault();
  acceptImage(file);
});
const composer = $('#composer');
composer.addEventListener('dragover', event => {
  if (!event.dataTransfer.types.includes('Files')) return;
  event.preventDefault(); event.dataTransfer.dropEffect = 'copy'; composer.dataset.dragging = '';
});
composer.addEventListener('dragleave', event => {
  if (!composer.contains(event.relatedTarget)) delete composer.dataset.dragging;
});
composer.addEventListener('drop', event => {
  delete composer.dataset.dragging;
  if (!event.dataTransfer.files.length) return;
  event.preventDefault();
  if (event.dataTransfer.files.length > 1) { notice('一次可以添加一张题图。'); return; }
  if (acceptImage(event.dataTransfer.files[0])) $('#question').focus();
});
$('#question-image').onchange=event=>{
  const file=event.target.files[0];
  if (!file || !acceptImage(file)) { event.target.value=''; chips(); }
};
function updateReadingPosition() {
  const page = loadValue('book.page', null);
  $('#desk-book-position').textContent = Number.isInteger(page) && page > 0 ? '继续读第 ' + page + ' 页' : '从第 1 页读起';
}
updateReadingPosition();
window.addEventListener('course-book-page', updateReadingPosition);
for (const item of document.querySelectorAll('[data-library-type]')) item.onclick=()=>run(()=>show('library',item.dataset.libraryType));
$('#composer-book').onclick=$('#desk-book').onclick=()=>run(()=>library.openBook());
previewStep($('#lab-preview > svg'));
$('#lab-preview').onclick=()=>run(()=>show('experiment'));
$('#new-chat').onclick=()=>run(()=>openChat(null));
$('#copy-chat').onclick=()=>run(async()=>{await navigator.clipboard.writeText(coursePageURL().href);notice('已复制本条对话的专属链接。');});
recentList();
bindQuickFind({
  placeholder:'查找课程栏目或最近对话…',
  entries:organizer.entries,
  changes:$('#recent-list'), onError:notice
});
const earlyTab=window.takeStartupTab?.();
const opening=openChat(token || null);
if(earlyTab) void run(()=>show(earlyTab));
await opening;
updateSend();
if(!earlyTab && view==='chat' && (initial.has('feedback') || initial.has('pilot')))await show('feedback');
else if(!earlyTab && view==='chat' && initial.has('topic') && !initial.has('chat'))await show('map',initial.get('topic'));
else if(!earlyTab && view==='chat' && initial.get('lab')==='step' && !initial.has('chat'))await show('experiment');
