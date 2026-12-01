import { $, api, button, download, el, loadValue, notice, response, rich, run, saveValue, sourceTitle } from './ui.js';
import { courseLibrary } from './library.js';

const titles = {chat:'课程答疑',library:'课程资料',notes:'学习笔记',feedback:'课堂反馈'};
const suggestions = ['闭环极点为什么决定系统稳定性？','什么是稳态误差？','老师在哪段视频讲过奈奎斯特判据？'];
const initial = new URLSearchParams(location.search);
let token = initial.get('chat'), messages = [], view = 'chat', busy = false, attached, loading = false;
let recents = loadValue('recents', []), epoch = 0, toastImageUrls = [];
if (!Array.isArray(recents)) recents = [];
function chatPath(suffix = '') { return '/chats/' + encodeURIComponent(token) + suffix; }
function remember() {
  if (!token) return;
  recents = [{token,title:messages.find(m => m.role === 'user')?.content?.slice(0,38) || '新对话'},
    ...recents.filter(row => row.token !== token)].slice(0,12);
  saveValue('recents', recents); recentList();
}
function recentList() {
  const list = $('#recent-list'); list.replaceChildren();
  for (const r of recents) {
    const b = button(r.title, () => openChat(r.token)); b.toggleAttribute('selected', r.token === token); list.append(b);
  }
}
function setUrl() {
  const url = new URL(location.href);
  if (token) url.searchParams.set('chat',token); else url.searchParams.delete('chat');
  history.replaceState(null,'',url);
  $('#copy-chat').hidden = !token || view !== 'chat';
}
async function ensureChat() {
  if (!token) { token=(await api('/chats','POST')).token;setUrl();remember(); }
  return token;
}
async function openChat(next) {
  if (busy) { notice('等这次回答完成后再切换对话。'); return; }
  token = next; messages = []; attached = null; $('#question').value='';$('#question-image').value='';chips();
  const key=++epoch; loading=Boolean(next);setUrl();recentList();await show('chat');
  if (!next) return;
  try {
    const data=await api(chatPath()); if (key !== epoch) return;
    messages=data.messages;remember();
  } catch (e) {
    if (key !== epoch) return;
    $('#messages').replaceChildren(el('p',e.message,'status'),button('重新读取对话',()=>openChat(next)));
    return;
  } finally { if(key===epoch) loading=false; }
  if (view === 'chat') renderChat();
}
function chips() {
  const wrap=$('#attachments');wrap.replaceChildren();
  const file=$('#question-image').files[0];
  if(file)wrap.append(button(file.name+' ×',()=>{$('#question-image').value='';chips();}));
  if(attached)wrap.append(button(attached.label+' ×',()=>{attached=null;chips();}));
}
async function saveNote(data) {
  await ensureChat();
  const result=await api(chatPath('/notes'),'POST',data);
  notice(result.added?'已存入这条对话的学习笔记。':'这条笔记已经保存。');
}
const library = courseLibrary((ref,label,file)=>{
  if (file) { const files=new DataTransfer();files.items.add(file);$('#question-image').files=files.files; }
  attached={ref,label};show('chat');chips();$('#question').focus();
},saveNote);
function askExample(q) { $('#question').value=q;$('#question').focus(); }
function assistant(container, data, turn) {
  container.replaceChildren(el('div',data.extractive?'课程资料摘答':'课程助教','meta'));
  const content=el('div',null,'answer-body');
  rich(content,data.content,data.sources || [], s=>library.open(s,turn));container.append(content);
  if(data.error)container.append(el('p',data.image_error || data.error_hint || '回答暂未完成，可以重新提问。','hint'));
  if(data.sources?.length){
    const row=el('div',null,'sources');
    for(const s of data.sources)row.append(button('['+s.id+'] '+sourceTitle(s),()=>library.open(s,turn)));
    container.append(row);
  }
  if(data.show_review_times && Array.isArray(data.review_times) && data.review_times.length) {
    for(const [name, interval] of data.review_times) container.append(el('p', name + ' · 约 ' + interval, 'hint'));
    container.append(el('p','来源为旧版课程记录中的复习推荐。','meta'));
  }
  if(turn){
    const actions=el('div',null,'actions');
    if(data.content && !data.error)actions.append(button('存入笔记',()=>saveNote({turn})));
    if(data.measurement)actions.append(button('导出本题评测样本',()=>{
      const allowed=['id','kind','title','chapter','excerpt','location','page','unit','time_range'];
      const sources=(data.sources || []).map(s=>Object.fromEntries(allowed.filter(k=>s[k]!==undefined).map(k=>[k,s[k]])));
      const sample={...data.measurement,status:data.error?'error':'ok',question:messages[(turn-1)*2].content,
        answer:data.content,sources:sources.slice(0,3),answer_sources:sources};
      const json=JSON.stringify({schema:'course.qa-evaluation.v1',samples:[sample]},null,2)
        .replace(/([?&](?:amp;)?(?:chat|feedback_manage)=)[A-Za-z0-9_-]{43}(?![A-Za-z0-9_-])/g,'$1…');
      download(new Blob([json],{type:'application/json'}),'课程问答评测.json');
    }));
    actions.append(button('从这里继续',async()=>{ const r=await api(chatPath('/fork'),'POST',{turn});await openChat(r.token); }));
    if(data.error)actions.append(button('重新提问',()=>askExample(messages[(turn-1)*2]?.content || '')));
    container.append(actions);
  }
}
function userMessage(msg, turn) {
  const node=el('article',null,'message user');node.append(el('p',msg.content));
  if(msg.image)node.append(button('查看题图 · '+msg.image.name,async()=>{
    const res=await response(chatPath('/images/'+turn));const url=URL.createObjectURL(await res.blob());toastImageUrls.push(url);
    const img=el('img');img.src=url;img.alt=msg.image.name;
    node.replaceChildren(el('p',msg.content),img);
    if(msg.image.transcript){const d=el('details');d.append(el('summary','识图文字'),el('p',msg.image.transcript));node.append(d);}
  }));
  return node;
}
function renderChat() {
  const box=$('#messages');box.replaceChildren();for(const url of toastImageUrls)URL.revokeObjectURL(url);toastImageUrls=[];
  if(loading){box.append(el('p','正在读取对话…','status'));return;}
  if(!messages.length) {
    const welcome=el('div',null,'welcome'), samples=el('div',null,'samples');
    welcome.append(el('h2','今天想弄懂哪个问题？'),el('p','从一个概念、一道题或一段课堂讲解开始。点击回答里的引用，可以翻看教材原页或找到老师讲过的那一分钟。'));
    for(const q of suggestions)samples.append(button(q,()=>askExample(q)));
    welcome.append(samples);box.append(welcome);return;
  }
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
  busy=true;$('#send').disabled=true;
  const box=$('#messages');if(!messages.length)box.replaceChildren();
  const user=el('article',null,'message user');user.append(el('p',q));if(image)user.append(el('small',image.name));box.append(user);
  const node=el('article',null,'message'), status=el('div','正在连接课程助教…','status'), text=el('div',null,'answer-body');
  node.append(status,text);box.append(node);
  const before=messages.length, old=attached;let frame, current='', saved=false;
  try {
    await ensureChat();
    const payload=new FormData();payload.set('question',q);if(image)payload.set('image',image);if(old)payload.set('reference',JSON.stringify(old.ref));
    const result=await response(chatPath('/answer'),{method:'POST',body:payload});
    await consume(result.body,event=>{
      if(event.type==='status')status.textContent=event.text;
      if(event.type==='delta'){
        current+=event.text;
        if(!frame)frame=requestAnimationFrame(()=>{frame=null;rich(text,current);});
      }
      if(event.type==='error')throw Error(event.text);
      if(event.type==='result'){
        saved=true;messages.push({role:'user',content:q,...(image?{image:{name:image.name}}:{})},event.answer);
        assistant(node,event.answer,messages.length/2);remember();
      }
    });
    if(!saved)throw Error('这次连接中断了。');
    field.value='';$('#question-image').value='';attached=null;chips();renderChat();
  } catch(error) {
    if(frame)cancelAnimationFrame(frame);
    let synchronized=false;
    if(token && !saved) {
      try {const latest=await api(chatPath());
        if(latest.messages.length>before && latest.messages.slice(before).some(m=>m.role==='user' && m.content===q)) {
          messages=latest.messages;remember();renderChat();synchronized=true;
          field.value='';$('#question-image').value='';attached=null;chips();
        }
      } catch { /* Keep the question and any partial answer available. */ }
    }
    if(!synchronized){status.textContent=error.message+' 问题已留在输入框，可核对历史后重试。';rich(text,current);
      node.append(button('重新读取已保存的对话',async()=>{if(token){messages=(await api(chatPath())).messages;remember();renderChat();}}));}
  } finally {if(frame)cancelAnimationFrame(frame);busy=false;$('#send').disabled=false;}
}

async function renderNotes(target) {
  if(!token){target.append(el('p','在回答或教材摘录旁点「存入笔记」，就能在这里回看。','hint'));return;}
  const list=await api(chatPath('/notes')); target.replaceChildren();
  if(!list.length){target.append(el('p','这条对话还没有学习笔记。打开一条回答或课程资料，即可收藏。','hint'));return;}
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
function feedback(target) {
  const form=el('form',null,'row'), code=el('input'), output=el('div');
  code.placeholder='请输入老师提供的课堂码';code.setAttribute('aria-label','课堂码');code.required=true;code.maxLength=30;code.value=initial.get('feedback') || loadValue('class','');
  form.append(code,el('button','进入课堂'));target.append(form,output);
  form.onsubmit=e=>{e.preventDefault();run(async()=>{
    const value=code.value.trim().toUpperCase();const path='/feedback/'+encodeURIComponent(value);
    output.replaceChildren();const lesson=await api(path);if(!lesson){output.append(el('p','找不到这节课堂，请核对课堂码。'));return;}
    saveValue('class',value);output.append(el('h2',lesson.title));
    if(lesson.announcement)output.append(el('p',[lesson.action,lesson.announcement].filter(Boolean).join(' · '),'cue'));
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
    const excerpts=[];
    const clean=v=>String(v || '').replace(/([?&](?:chat|feedback_manage)=)[A-Za-z0-9_-]+/g,'$1…').slice(0,1200);
    for(let i=1;i<messages.length;i+=2){
      if(messages[i].role!=='assistant' || messages[i].error || !messages[i].content)continue;
      const opt=el('option',messages[i-1].content.slice(0,65));opt.value=excerpts.length;
      excerpts.push([clean(messages[i-1].content),clean(messages[i].content)]);choice.append(opt);
    }
    include.type='checkbox';choice.hidden=preview.hidden=true;choice.setAttribute('aria-label','选择附上的问答');
    function showExample(){choice.hidden=preview.hidden=!include.checked;
      if(include.checked){const [q,a]=excerpts[Number(choice.value)];preview.textContent='提问：'+q+'\n回答：'+a;}}
    include.onchange=choice.onchange=showExample;option.prepend(include);
    if(excerpts.length)edit.append(option,choice,preview);
    const submit=el('button','提交反馈','primary');edit.append(submit);output.append(edit);
    edit.onsubmit=evt=>{evt.preventDefault();run(async()=>{submit.disabled=true;try{
      const k='feedback.'+value;let receipt=loadValue(k,null);if(!receipt){receipt=crypto.randomUUID();saveValue(k,receipt);}
      await api(path,'POST',{receipt,level:level.value,rating:rating.value,note:note.value,location:locationField.value,
        example:include.checked?excerpts[Number(choice.value)]:null});notice('课堂反馈已提交。');
    } finally{submit.disabled=false;}});};
  });};
  if(code.value)form.requestSubmit();
}
async function show(next) {
  if(busy && next!=='chat'){notice('等这次回答完成后再切换。');return;}
  view=next;$('#title').textContent=titles[next];document.title=titles[next]+' · 自动控制原理';
  for(const n of document.querySelectorAll('[data-view]')) {if(n.dataset.view===next)n.setAttribute('aria-current','page');else n.removeAttribute('aria-current');}
  const space=$('#workspace');$('#chat-view').hidden=next!=='chat';space.hidden=next==='chat';$('#copy-chat').hidden=!token||next!=='chat';
  if(next==='chat'){if(!busy)renderChat();return;}
  const page=el('div');space.replaceChildren(page);
  try {if(next==='library')await library.library(page); else if(next==='notes')await renderNotes(page); else feedback(page);}
  catch (e){page.replaceChildren(el('p',e.message,'hint'),button('重试',()=>show(next)));}
}
for(const n of document.querySelectorAll('[data-view]'))n.onclick=()=>run(()=>show(n.dataset.view));
$('#composer').onsubmit=e=>run(()=>send(e));
$('#question').onkeydown=e=>{if(e.key==='Enter' && (e.ctrlKey || e.metaKey) && !e.isComposing){e.preventDefault();$('#composer').requestSubmit();}};
$('#question-image').onchange=chips;
$('#new-chat').onclick=()=>run(()=>openChat(null));
$('#copy-chat').onclick=()=>run(async()=>{await navigator.clipboard.writeText(location.href);notice('已复制本条对话的专属链接。');});
recentList();
await openChat(token || null);
if(initial.has('feedback'))await show('feedback');
