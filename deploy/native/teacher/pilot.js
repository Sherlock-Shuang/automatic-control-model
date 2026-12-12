import {el, node, action, field, notice, read, post, download} from './ui.js';
import {mathText} from '/course-math.js';

const storage='course-teacher-pilots.v1';
const incoming=new URLSearchParams(location.hash.slice(1)).get('pilot_manage') || '';
const linked=/^(P-[A-Z2-9]{8})\.([A-Za-z0-9_-]{32,96})$/.exec(incoming);
export const startPilot=Boolean(linked || new URLSearchParams(location.search).has('pilot'));
const stages={pre:'前测',practice:'对照练习',post:'后测',review:'匿名阅卷',done:'试点结果'};
const next={pre:'随机分组，开始练习',practice:'开始后测',post:'收卷，匿名评分',review:'确认成绩，生成报告'};
const headers=key=>({'X-Classroom-Owner':key});
const group=(css,...nodes)=>{const box=node('div',null,css);box.append(...nodes);return box;};
const hint=text=>node('p',text,'hint');
const primary=(label,work)=>{const control=action(label,work);control.className='primary';return control;};
const endpoint=record=>'/pilots/'+record.code;
const localKey=record=>storage+'.notes.'+record.code;
const params=pair=>pair.map((p,i)=>(i?'B':'A')+'　ζ = '+p.z+'，ωₙ = '+p.w+' rad/s').join('\n');
const moment=seconds=>new Date(seconds*1000).toLocaleTimeString('zh-CN',{hour:'2-digit',minute:'2-digit',second:'2-digit',hour12:false});
let epoch=0, interval;
function records() {
  try {const items=JSON.parse(localStorage.getItem(storage)||'[]');return Array.isArray(items)?items:[];}catch{return [];}
}
function remember(record) {
  localStorage.setItem(storage,JSON.stringify([record,...records().filter(x=>x.code!==record.code)]));
}
async function copy(text, message) {
  await navigator.clipboard.writeText(text);notice(message);
}
function reset() {
  const host=el('pilot'); ++epoch;clearInterval(interval);host.replaceChildren();notice('');
  return host;
}
function steps(active) {
  const box=node('ol',null,'pilot-steps');
  for(const [k,title] of Object.entries(stages)) {
    const item=node('li',title);
    if(k===active)item.setAttribute('aria-current','step');
    box.append(item);
  }
  return box;
}
function setupDetails(data) {
  const box=node('details',null,'pilot-guide');
  box.append(node('summary','查看试题、参考解法和评分标准'),node('p',data.model));
  for(const key of ['pre','post'])box.append(node('p',stages[key]+'　'+params(data.info[key]),'pilot-formula'));
  data.prompts.forEach((text,i)=>{
    box.append(node('h3',(i+1)+'. '+text),node('p','前测　'+data.references.pre[i]),
      node('p','后测　'+data.references.post[i]),hint(data.rubric[i].map((r,j)=>j+' 分 · '+r).join('　')));
  });
  box.append(node('h3','练习使用相同的两条曲线'),node('p',params(data.practice)));
  return box;
}

async function setup() {
  const host=reset(), generation=epoch;
  const title=group('head',node('h2','新建课堂试点'));
  if(records().length)title.append(action('回到我的试点',()=>show(records()[0])));
  const box=node('article');
  host.append(title,box);box.append(hint('正在读取题目…'));
  const data=await read('/pilots/template');
  if(generation!==epoch)return;
  box.replaceChildren();box.append(steps(''),node('h2','调节参数后，学生能独立解释新曲线吗？'),
    node('p','全班先做同一套短题，再随机分成两组。阅读组看固定曲线，实验组可以调节参数。两组同时结束练习，用另一套题检验理解。'),
    hint('每份答卷按超调量、峰值时间和极点解释评分，满分 6 分。学生自愿参加，无需学号。'));
  const info=structuredClone(data.info);
  const edit=node('details',null,'pilot-guide');
  edit.append(node('summary','调整课次与前后测参数（选填）'));
  const fields=node('div',null,'pilot-config');
  const preview=node('div');
  preview.append(setupDetails(data));
  let changed=false, requestKey;
  function dirty() {
    changed=true;preview.replaceChildren(hint('改过参数后，请更新预览，确认试题与参考解法。'));
    start.disabled=true;requestKey=null;
  }
  for(const [key,name,length] of [['title','课次名称',80],['material','教材版次与页码',140],['version','系统版本或提交号',60]]) {
    const item=node('input');item.value=info[key];item.maxLength=length;
    item.oninput=()=>{info[key]=item.value.trim();requestKey=null;};
    fields.append(field(name,item));
  }
  for(const key of ['pre','post']) {
    const row=group('pilot-inputs',node('h3',stages[key]));
    info[key].forEach((p,i)=>{
      for(const [name,title,min,max,step] of [['z','ζ',.1,.9,.05],['w','ωₙ',.5,5,.1]]) {
        const control=node('input');
        Object.assign(control,{type:'number',min,max,step,value:p[name],inputMode:'decimal'});
        control.setAttribute('aria-label',stages[key]+(i?' B ':' A ')+title);
        control.oninput=()=>{p[name]=control.valueAsNumber;dirty();};
        row.append(field((i?'B · ':'A · ')+title,control));
      }
    });
    fields.append(row);
  }
  function check() {
    if(!info.title||!info.material)throw Error('请保留课次名称和教材信息。');
    for(const p of [...info.pre,...info.post])
      if(!(p.z>=.1&&p.z<=.9&&p.w>=.5&&p.w<=5))throw Error('阻尼比取 0.1 至 0.9，自然频率取 0.5 至 5 rad/s。');
  }
  edit.append(fields,hint('试点开始后会锁定题目。请先核对本班进度，保证后测用的是没有讲过的参数。'),
    action('更新预览',async()=>{
      check();const before=JSON.stringify(info);
      const fresh=await read('/pilots/preview',post(info));
      if(before!==JSON.stringify(info))return;
      changed=false;start.disabled=false;notice('');
      const details=setupDetails(fresh);details.open=true;preview.replaceChildren(details);
    }));
  const start=primary('生成试点码',async()=>{
    check();if(changed)return;
    requestKey ||= crypto.randomUUID();
    const key=requestKey;
    const pending={owner:key,info};
    localStorage.setItem(storage+'.pending',JSON.stringify(pending));
    const created=await read('/pilots',post(info,headers(key)));
    const record={code:created.code,owner:key,title:created.info.title};
    remember(record);localStorage.removeItem(storage+'.pending');
    if(generation===epoch)await show(record,created);
  });
  box.append(preview,edit,group('pilot-actions',start,hint('学生端在「课堂反馈」中输入试点码。')));
}

function historyPicker(record) {
  const select=node('select');select.setAttribute('aria-label','我的课堂试点');
  for(const r of records())select.append(new Option(r.title+' · '+r.code,r.code));
  select.value=record.code;
  select.onchange=()=>show(records().find(r=>r.code===select.value)).catch(e=>notice(e.message,true));
  return group('pilot-choose',select,action('新建试点',setup));
}

function numbers(host,data) {
  const counts=data.counts;
  const labels=data.stage==='review'||data.stage==='done'
    ? [['已评分',counts.graded],['待评分',counts.submitted-counts.graded],['收到答卷',counts.submitted]]
    : [['已报名',counts.registered],['前测交卷',counts.pre],['确认练习',counts.practice],['后测交卷',counts.post]];
  host.replaceChildren(...labels.map(([title,value])=>group('',node('span',title),node('strong',value))));
}

function table(headers, values) {
  const wrap=group('pilot-scroll'), table=node('table'),head=node('tr'),body=node('tbody');
  for(const header of headers)head.append(node('th',header));
  const thead=node('thead');thead.append(head);
  for(const row of values) {
    const tr=node('tr');
    row.forEach((v,i)=>{const cell=node(i?'td':'th',String(v));cell.dataset.label=headers[i];tr.append(cell);});body.append(tr);
  }
  if(headers.length>5)wrap.classList.add('pilot-comparison');
  table.append(thead,body);wrap.append(table);return wrap;
}

function report(host,data,record) {
  const results=data.results, f=v=>v==null?'—':v.toFixed(2), delta=v=>v==null?'—':(v>0?'+':'')+v.toFixed(2);
  const downloadFile=(kind,name)=>download(endpoint(record)+'/export/'+kind,data.code+'-'+name,{headers:headers(record.owner)});
  const box=node('article');
  box.append(node('h2','前后测配对结果'),
    table(['组别','登记','练习确认','配对','缺前测','缺后测','前测','后测','变化'],results.groups.map(row=>[
      row.group,row.registered,row.practice,row.paired,row.missing_pre,row.missing_post,f(row.pre),f(row.post),delta(row.change)])),
    hint('均分只计入前后测都齐全的同一批人。缺测不记零分。已撤回 '+data.withdrawn+' 人。'),
    node('p',results.difference==null?'至少每组有一份配对成绩，才能比较两组的变化。':
      '实验组的平均变化减去阅读组的平均变化为 '+delta(results.difference)+' 分。','pilot-callout'));
  const dims=results.groups.flatMap(row=>row.dimensions.map(d=>[row.group,d.name,f(d.pre),f(d.post),delta(d.change)]));
  if(dims.length)box.append(node('h3','分项表现 · 每项满分 2 分'),table(['组别','评分项','前测','后测','变化'],dims));
  box.append(hint('只描述这次课堂观察。解释时还需核对两组起点、题目难度、掉线、补讲等情况。'),
    group('pilot-actions',primary('下载试点报告',()=>downloadFile('report','试点报告.md')),
      action('导出配对成绩',()=>downloadFile('csv','配对成绩.csv')),action('导出分项成绩',()=>downloadFile('detail','分项成绩.csv'))));
  host.append(box);
}

async function grading(host,data,record,update) {
  const list=await read(endpoint(record)+'/papers',{headers:headers(record.owner)});
  if(!host.isConnected || !list.length)return;
  data.counts.graded=list.filter(p=>p.scores).length;
  data.counts.revisions=list.reduce((n,p)=>n+p.version,0);
  update();
  const open=list.findIndex(row=>!row.scores);
  let current=Math.max(0,open);
  const picker=node('select');picker.setAttribute('aria-label','选择匿名答卷');
  const work=group('pilot-work');
  const filter=node('input');filter.type='checkbox';
  const todo=field('只看待评',filter);todo.className='inline';
  const summary=group('pilot-switch',picker,todo);
  host.append(summary,work);
  function populate() {
    picker.replaceChildren();
    const remaining=list.filter(x=>!x.scores);
    filter.disabled=!remaining.length;
    if(!remaining.length)filter.checked=false;
    if(filter.checked && list[current].scores)current=list.indexOf(remaining[0]);
    list.forEach((row,i)=>{
      if(filter.checked&&row.scores)return;
      const label=row.scores ? row.scores.reduce((a,b)=>a+b,0)+' 分' : '待评';
      picker.append(new Option('答卷 '+(i+1)+' · '+label,i));
    });
    picker.value=String(current);
  }
  let dirty=false;
  function render() {
    populate();work.replaceChildren();
    const row=list[current], scores=row.scores?[...row.scores]:[null,null,null];
    work.append(node('p',data.model),node('p',params(data.info[row.stage]),'pilot-formula'));
    data.prompts.forEach((prompt,i)=>{
      const box=group('pilot-item',node('h3',prompt),mathText('p',row.answers[i]||'本题未答','pilot-student-answer'),
        hint('参考　'+data.references[row.stage][i]));
      const options=group('pilot-rubric');
      options.setAttribute('role','group');options.setAttribute('aria-label',data.dimensions[i]+'评分');
      data.rubric[i].forEach((label,j)=>{
        const item=node('button');item.type='button';
        item.append(node('b',j+' 分'),node('span',label));
        item.setAttribute('aria-pressed',String(scores[i]===j));
        item.onclick=()=>{scores[i]=j;[...options.children].forEach((o,index)=>o.setAttribute('aria-pressed',String(index===j)));sum();};
        options.append(item);
      });
      box.append(options);work.append(box);
    });
    const total=node('span');
    const save=primary('保存并继续',async()=>{
      if(scores.includes(null))throw Error('请先完成三个维度的评分。');
      let result;
      work.inert=true;summary.inert=true;
      try {
        result=await read(endpoint(record)+'/papers/'+row.id,{...post({scores,version:row.version},headers(record.owner)),method:'PUT'});
      } finally {work.inert=false;summary.inert=false;}
      if(!host.isConnected)return;
      if(!row.scores)data.counts.graded++;
      data.counts.revisions++;
      Object.assign(row,result);update();
      let index=list.findIndex((r,i)=>i>current&&!r.scores);
      if(index<0)index=list.findIndex(r=>!r.scores);
      if(index>=0)current=index;
      render();
      if(index<0)notice('所有答卷均已评分。复核后可以生成报告。');
      else notice('');
      host.scrollIntoView({block:'start'});
    });
    function sum() {
      dirty=scores.some((s,i)=>s!==(row.scores?.[i]??null));
      update(dirty);
      save.disabled=scores.includes(null);
      total.textContent=save.disabled ? '还需评 '+scores.filter(s=>s==null).length+' 项' :
        '合计 '+scores.reduce((a,b)=>a+b,0)+' / 6 分'+(dirty?'　未保存':'');
    }
    sum();work.append(group('pilot-save',total,save));
  }
  const canLeave=()=>!dirty||confirm('本卷评分还没有保存，放弃更改并切换答卷？');
  picker.onchange=()=>{if(!canLeave()){picker.value=String(current);return;}current=Number(picker.value);render();};
  filter.onchange=()=>{if(canLeave())render();else filter.checked=!filter.checked;};
  render();
}

async function show(record, fresh) {
  const host=reset(), generation=epoch;
  host.append(historyPicker(record),hint('正在读取试点…'));
  let data;
  try {data=fresh||await read(endpoint(record),{headers:headers(record.owner)});}
  catch(e) {
    if(epoch!==generation)return;
    host.lastChild.remove();
    host.append(node('p',e.message),group('pilot-actions',action('重试',()=>show(record)),action('从本机列表移除',async()=>{
      if(!confirm('这只会移除本机的管理入口。请先保留管理链接。确定移除？'))return;
      localStorage.setItem(storage,JSON.stringify(records().filter(r=>r.code!==record.code)));await loadPilot();
    })));return;
  }
  if(epoch!==generation)return;
  remember({...record,title:data.info.title});host.replaceChildren(historyPicker(record));
  if(linked && location.hash.includes('pilot_manage='))history.replaceState(null,'',location.pathname+location.search);
  const status=node('article'), counts=group('pilot-counts'), stamp=hint('');
  const working=['pre','practice','post'].includes(data.stage), reviewing=data.stage==='review';
  host.append(status);
  status.append(steps(data.stage),node('h2',data.info.title));
  if(working){
    const instructions={pre:'请学生在「课堂反馈」输入试点码。前测结束后停止报名，系统随机分组。',
      practice:'两组同时练习，提醒学生记录观察。开始后测时，所有人都应收起教材和工具。',
      post:'全班独立作答，收卷后不再接受提交。请在结束前提醒还没交卷的学生。'};
    status.append(group('pilot-code',node('strong',data.code),action('复制试点码',()=>copy(data.code,'试点码已复制。'))),
      node('p',instructions[data.stage]));
  } else if(reviewing) {
    status.append(hint('前后测答卷已打乱。阅卷时不显示编号或组别，可以在确认成绩前反复复核。'));
  }
  status.append(counts);
  const note=node('textarea');note.rows=2;note.maxLength=600;
  note.placeholder='掉线、补讲、换组等情况。请勿记录个人身份信息。';
  note.value=localStorage.getItem(localKey(record))??data.notes;
  note.oninput=()=>localStorage.setItem(localKey(record),note.value);
  let advancing=false;
  async function advance() {
    const pending=data.counts.registered-data.counts[data.stage];
    const warn=pending>0?'还有 '+pending+' 人未'+(data.stage==='practice'?'确认练习':'交卷')+'。':'';
    const prompt=reviewing?'确认后不能再改分，学生可以查看自己的结果。':
      warn+'切换后不能退回，未交卷将记为缺测。';
    if(!confirm(prompt+'确认'+next[data.stage]+'？'))return;
    advancing=true;
    try {
      const result=await read(endpoint(record)+'/advance',post({current:data.stage,expected:data.counts,notes:note.value},headers(record.owner)));
      localStorage.removeItem(localKey(record));
      if(epoch===generation){await show(record,result);window.scrollTo(0,0);}
    } finally {advancing=false;}
  }
  const proceed=primary(next[data.stage]||'',advance);
  let checked=Date.now(), refreshed=checked, unavailable=false;
  function updateTime() {
    if(!working)return;
    const seconds=Math.max(0,data.server_time-data.times[data.stage]+Math.floor((Date.now()-refreshed)/1000));
    const statusText=unavailable?'连接中断，请刷新进度':Date.now()-checked>=180000?'自动刷新已暂停，请刷新进度':moment(data.server_time)+' 更新';
    stamp.textContent=stages[data.stage]+'已用 '+Math.floor(seconds/60)+' 分 '+String(seconds%60).padStart(2,'0')+' 秒　·　'+statusText;
  }
  function update(unsaved=false) {
    numbers(counts,data);
    proceed.disabled=advancing || unsaved || (data.stage==='pre'&&!data.counts.registered) ||
      (reviewing&&data.counts.graded!==data.counts.submitted);
    updateTime();
  }
  update();
  let checking=false;
  async function refresh(auto=false) {
    if(checking || advancing || epoch!==generation)return;
    checking=true;
    try {
      const fresh=await read(endpoint(record),{headers:headers(record.owner)});
      if(advancing||epoch!==generation)return;
      if(fresh.stage!==data.stage || reviewing)return await show(record,fresh);
      data=fresh;refreshed=Date.now();unavailable=false;update();
      if(!auto)notice('');
    } finally {checking=false;}
  }
  if(working) {
    status.append(group('pilot-progress',stamp,action('刷新进度',()=>{checked=Date.now();return refresh();})));
    const engage=()=>{checked=Date.now();};
    status.onpointerdown=engage;status.onkeydown=engage;
    let ticks=0;
    interval=setInterval(()=>{
      if(host.hidden || document.hidden || advancing || epoch!==generation)return;
      updateTime();
      if(++ticks%12===0 && Date.now()-checked<180000)refresh(true).catch(()=>{unavailable=true;updateTime();});
    },1000);
  }
  if(reviewing) {
    const review=node('article');review.className='pilot-review';
    review.append(group('head',node('h2','逐卷评分'),action('刷新答卷',()=>refresh())));
    host.append(review);
    if(data.counts.submitted)await grading(review,data,record,update);
    else review.append(hint('这次没有收到答卷，报告只记录缺测情况。'));
  }
  if(data.stage==='done'){
    report(host,data,record);
    if(data.notes)host.append(node('p','课堂记录　'+data.notes,'hint'));
  } else {
    const wrap=reviewing ? node('article') : status;
    const memo=node('details',null,'pilot-guide');
    memo.append(node('summary','课堂记录（选填）'),field('切换阶段时写进报告',note));
    wrap.append(memo,group('pilot-progress',proceed));
    if(reviewing)host.append(wrap);
  }
  const management=node('details',null,'pilot-guide pilot-admin');
  management.append(node('summary','试题与管理选项'),hint(data.info.material),setupDetails(data),
    hint('教师管理链接可以查看答卷、操作评分和删除试点。请自己保留，给学生只发试点码。'),
    group('pilot-actions',action('复制教师管理链接',()=>{
      const url=new URL(location.href);url.search='';url.hash='pilot_manage='+record.code+'.'+record.owner;
      return copy(url.href,'管理链接已复制，请妥善保管。');
    }),action('删除本次试点',async()=>{
      const entered=prompt('删除后将无法恢复本次试点的答卷与成绩。如需删除，请输入试点码 '+record.code);
      if(entered!==record.code)return;
      await read(endpoint(record),{method:'DELETE',headers:headers(record.owner)});
      localStorage.setItem(storage,JSON.stringify(records().filter(r=>r.code!==record.code)));
      localStorage.removeItem(localKey(record));
      await loadPilot();
    })));
  host.append(management);
}

let usedLink=false;
export async function loadPilot() {
  if(linked && !usedLink){
    usedLink=true;
    return show({code:linked[1],owner:linked[2]});
  }
  const saved=localStorage.getItem(storage+'.pending');
  if(saved) {
    const {info,owner}=JSON.parse(saved);
    const host=reset();
    host.append(node('h2','上次创建时没有收到确认'),hint('恢复时会沿用上次的教师凭证，不会重复创建同一个试点。'),
      group('pilot-actions',primary('恢复试点',async()=>{
        const data=await read('/pilots',post(info,headers(owner)));
        localStorage.removeItem(storage+'.pending');return show({owner,code:data.code,title:info.title},data);
      }),action('忽略并继续',()=>{localStorage.removeItem(storage+'.pending');return loadPilot();})));
    return;
  }
  return records().length ? show(records()[0]) : setup();
}
