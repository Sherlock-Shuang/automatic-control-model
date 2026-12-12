import {el, button, response, saveValue, loadValue, notice} from './ui.js';
import {diagram} from './control-lab.js';

const labels = {pre:'前测', practice:'对照练习', post:'后测', review:'老师阅卷中', done:'我的结果'};
const ids = ['overshoot', 'peak', 'damping'];
const params = (p, i) => (i ? 'B' : 'A') + '　ζ = ' + p.z + '，ωₙ = ' + p.w + ' rad/s';
const span = (text, cls) => el('span', text, cls);

function parameters(pair) {
  const box = el('div',null,'trial-pair');
  pair.forEach((p,i) => box.append(span(params(p,i))));
  return box;
}

function practice(host, data) {
  const [a,b] = data.pair, current={...a};
  host.append(el('p',data.model),el('h3','比较两条响应曲线'),
    el('p','两条曲线的自然频率相同。哪条曲线超过稳态值更多？先看峰值的高度，再比较峰值出现的时间。'));
  const chart=el('div',null,'lab-plot'), caption=el('div',null,'lab-legend');
  const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');
  svg.setAttribute('viewBox','0 0 605 258'); svg.setAttribute('role','img');
  svg.setAttribute('aria-label','单位阶跃响应，实线代表 A，虚线代表 B');
  const label=span(''); caption.append(label,span(params(b,1)));
  chart.append(svg,caption);host.append(chart);
  const draw=()=>{ label.textContent=params(current,0);diagram(svg,current,b,10); };
  draw();
  if(data.interactive) {
    host.append(el('p','试着只调一个参数，观察实线 A 怎样变化。虚线 B 保持不动。','hint'));
    const bars=el('div',null,'lab-controls');
    const resets=[];
    for(const [key,title,min,max,step] of [['z','阻尼比 ζ',.1,.9,.05],['w','自然频率 ωₙ',.5,5,.1]]) {
      const control=el('label',title), slider=el('input'),out=el('output',current[key]);
      Object.assign(slider,{type:'range',min,max,step,value:current[key]});
      slider.setAttribute('aria-label',title);
      slider.oninput=()=>{current[key]=Number(slider.value);out.textContent=current[key];draw();};
      resets.push(()=>{slider.value=a[key];slider.oninput();});
      control.append(out,slider);bars.append(control);
    }
    host.append(bars,button('恢复初始曲线',()=>resets.forEach(fn=>fn())));
  }
  const note=el('label','记下你的观察（选填，仅留在本机）','trial-field');
  const input=el('textarea'), key='pilot.notes.'+data.code;
  input.rows=2;input.maxLength=600;input.value=loadValue(key,'');input.oninput=()=>saveValue(key,input.value);
  note.append(input);host.append(note);
}

function results(host, data, open) {
  const scores=el('div',null,'trial-scores');
  const value=s=>s ? s.scores.reduce((a,b)=>a+b,0)+' / 6' : '缺测';
  const {pre,post}=data.papers;
  for(const [label,paper] of [['前测',pre],['后测',post]]) {
    const col=el('div');col.append(span(label),el('strong',value(paper)));scores.append(col);
  }
  host.append(scores);
  if(!pre || !post) host.append(el('p','缺测不计零分，也不参与班级的配对比较。','hint'));
  if(!pre && !post) return;
  host.append(el('p',data.model));
  const latest=post||pre;
  data.dimensions.forEach((title,i)=>{
    const card=el('details',null,'trial-recap');
    const summary=el('summary');
    const grade=paper=>paper ? paper.scores[i]+' 分' : '缺测';
    summary.append(span(title),span(grade(pre)+' → '+grade(post)));
    card.append(summary,el('p',data.prompts[i]));
    for(const p of ['pre','post']) {
      const answer=data.papers[p];if(!answer)continue;
      card.append(el('h4',labels[p]),parameters(answer.pair),el('p','我的回答　'+(answer.answers[i]||'未答')),
        el('p','参考解法　'+answer.reference[i],'trial-reference'));
    }
    card.append(button('回到学习地图练习「'+title+'」',()=>open(ids[i])));
    card.open=latest.scores[i]<2;
    host.append(card);
  });
}

export async function openPilot(code, openMap) {
  if(!/^P-[A-Z2-9]{8}$/.test(code))throw Error('试点码由 P- 和后面 8 位字母或数字组成。');
  if(document.querySelector('.trial-dialog[open]'))return;
  const dialog=el('dialog',null,'trial-dialog');
  dialog.setAttribute('aria-labelledby','trial-title');
  const bar=el('div',null,'trial-top'), tag=span('课堂试点 · '+code);
  const close=()=>dialog.close();
  bar.append(tag,button('返回课程',close));
  const body=el('div',null,'trial-body'), info=el('p','正在核对试点码…','trial-info');
  info.setAttribute('role','status');
  const foot=el('div',null,'trial-foot');
  dialog.append(bar,body,info,foot);document.body.append(dialog);dialog.showModal();
  let active=null, timer, busy=false, lastClick=Date.now();
  const receipt='pilot.token.'+code, draft=stage=>'pilot.draft.'+code+'.'+stage;
  let token=loadValue(receipt,'');
  function clearDrafts() {
    for(const stage of ['pre','post'])saveValue(draft(stage),null);
  }
  dialog.addEventListener('close',()=>{clearTimeout(timer);dialog.remove();},{once:true});
  for(const event of ['click','input'])dialog.addEventListener(event,()=>{lastClick=Date.now();});
  async function request(suffix='', json, method) {
    const headers=token ? {'X-Classroom-Owner':token} : {};
    if(json)headers['Content-Type']='application/json';
    const res=await response('/pilots/'+code+suffix,{headers,method:method || (json?'POST':'GET'),body:json&&JSON.stringify(json)});
    return res.json();
  }
  function schedule() {
    clearTimeout(timer);
    // Background or abandoned tabs must not keep a classroom server awake.
    if(!dialog.open || !active?.joined || ['done','review'].includes(active.stage))return;
    if(Date.now()-lastClick>180000) {
      info.textContent='自动刷新已暂停。老师切换阶段后，请点「刷新进度」。';
      return;
    }
    timer=setTimeout(()=>{if(!document.hidden)refresh(true);else schedule();},12000);
  }
  async function run(work) {
    if(busy || !dialog.open)return;
    busy=true;clearTimeout(timer);
    dialog.setAttribute('aria-busy','true');
    try { await work(); } catch(e) {info.textContent=e.message || '暂时连不上课堂，请重试。';}
    finally {dialog.removeAttribute('aria-busy');busy=false;schedule();}
  }
  const task=(name,work,cls)=>button(name,()=>run(work),cls);
  const refresh=(auto=false)=>run(async()=>{
    const data=await request();
    if(active && active.stage===data.stage && active.submitted===data.submitted && active.joined===data.joined) {
      if(!auto)info.textContent='已是最新进度。';
      return;
    }
    const moved=active && active.stage!==data.stage && active.joined && !active.submitted && ['pre','post'].includes(active.stage);
    render(data);
    if(moved)info.textContent='老师已切换阶段。上一阶段没有交卷，记为缺测。';
  });
  const reload=button('刷新进度',()=>refresh());
  foot.append(reload);

  async function join() {
    token=token||crypto.randomUUID();saveValue(receipt,token);
    if(loadValue(receipt,null)!==token)throw Error('浏览器无法保存匿名凭证。请允许本站使用本地存储后再参加，以便重新连接。');
    render(await request('/join',{consent:true}));
    saveValue('pilot.last',code);
  }
  async function withdraw() {
    if(!confirm('撤回后会删除你在本次试点中的作答和报名记录。前测结束后无法再加入。确定撤回？'))return;
    await request('/participation',undefined,'DELETE');
    clearDrafts();saveValue(receipt,null);saveValue('pilot.notes.'+code,null);
    if(loadValue('pilot.last','')===code)saveValue('pilot.last',null);
    close();notice('已撤回本次试点记录。');
  }
  function render(data) {
    if(!dialog.open)return;
    active=data;body.replaceChildren();foot.replaceChildren();info.textContent='';
    tag.textContent='课堂试点 · '+code+(data.sid?'　'+data.sid:'');
    const title=el('h2',data.joined ? labels[data.stage] : data.title);title.id='trial-title';title.tabIndex=-1;
    body.append(title,el('p',data.joined ? data.title : data.material,'trial-subtitle'));
    dialog.scrollTop=0;title.focus({preventScroll:true});
    if(!data.joined) {
      if(data.stage!=='pre'){
        body.append(el('p','报名已结束。参加过这次试点的话，请回到报名时使用的浏览器。'));return;
      }
      body.append(el('p','先独立回答三道短题，再随机分组看图或调节参数，最后独立完成一套新题。练习中请关闭其他资料和助教。'),
        el('p','自愿参加。系统随机生成编号，保存分组、作答、练习确认和教师评分，用于本次教学研究。请勿填写姓名、学号。老师开始阅卷前可撤回并删除记录。'),
        el('p','请始终用同一台设备和浏览器。清除站点数据后无法找回你的试点记录。','hint'));
      foot.append(task('同意并参加前测',join,'primary'));return;
    }
    if(data.stage==='done'){
      clearDrafts();
      results(body,data,id=>{close();return openMap(id);});
      return;
    }
    if(data.stage==='review') {
      clearDrafts();
      body.append(el('p','老师确认分数后，用这次的试点码回来，就能看到自己的答卷、分项成绩和练习建议。'));
      foot.append(reload);return;
    }
    foot.append(reload,task('撤回参与',withdraw,'trial-quiet'));
    if(data.submitted && data.stage!=='practice') {
      saveValue(draft(data.stage),null);
      body.append(el('p',labels[data.stage]+'已提交。请等老师切换到下一阶段。','trial-saved'),
        el('p','可以暂时返回课程。需要继续时，用同一个试点码重新进入。','hint'));
      return;
    }
    if(data.stage==='practice') {
      practice(body,data);
      if(data.submitted)body.append(el('p','已确认练习。老师切换阶段前，你还可以继续观察。','trial-saved'));
      else foot.append(task('我已完成练习',async()=>{
        const next=await request('/submit',{stage:'practice',answers:[]});
        active=next;foot.lastElementChild.remove();info.textContent='已确认练习。老师切换阶段前，你还可以继续观察。';
      },'primary'));
      return;
    }
    const previous=loadValue(draft(data.stage),[]);
    body.append(el('p',data.model),parameters(data.pair),el('p','独立作答，不写姓名和学号。作答草稿只保存在这台设备上。','hint'));
    const values=()=>inputs.map(input=>input.value.trim());
    const inputs=data.prompts.map((prompt,i)=>{
      const field=el('label',(i+1)+'. '+prompt,'trial-field'),input=el('textarea');
      input.rows=2;input.maxLength=600;input.value=previous?.[i] || '';
      input.oninput=()=>saveValue(draft(data.stage),inputs.map(item=>item.value));
      field.append(input);body.append(field);return input;
    });
    foot.append(task('提交'+labels[data.stage],async()=>{
      const answers=values();
      if(!answers.some(Boolean)){inputs[0].focus();throw Error('请至少回答一道题。');}
      const left=answers.filter(v=>!v).length;
      if(!confirm((left?'还有 '+left+' 题未答，未答题按评分表计分。':'')+'交卷后不能修改。确认提交'+labels[data.stage]+'？'))return;
      render(await request('/submit',{stage:data.stage,answers}));
    },'primary'));
  }
  await refresh();
}
