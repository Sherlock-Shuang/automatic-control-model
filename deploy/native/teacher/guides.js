import {el, node, field, choices, action, read, post, enc, notice} from './ui.js';
import {mathText} from '/course-math.js';

const labels = {active:'已发布', stale:'需重核', draft:'草稿'};
const hint = text => node('p',text,'hint');
const brief = entry => entry.section+'　'+entry.title+' · '+labels[entry.state];

// The editor only reads the catalog, the installed textbook and approved explanations.
// No imported sample, feedback, conversation or grading record is used to seed this form.
export function bindGuides() {
  const panel=el('teacher-guides'), box=el('guide-editor');
  const drafts=new Map(), picker=node('select'), editor=node('div');
  let started=false, entries=new Map(), current, busy=false;
  panel.ontoggle=()=>{
    if (panel.open && !started) {
      started=true;
      load();
    }
  };
  function optionList(id) {
    choices(picker,Array.from(entries,([id,item])=>[id,brief(item)]),id);
  }
  const refresh=action('重新读取',async ()=>{
    if (busy) return;
    if (drafts.size && !confirm('重新读取会丢弃本页尚未发布的修改，继续吗？')) return;
    await load(current?.id);
  });
  async function load(id) {
    const first=!entries.size;
    if(first) box.replaceChildren(hint('正在核对教材版本…'));
    busy=picker.disabled=true;
    try {
      const rows=await read('/guides');
      if(!rows.length) throw Error('当前版本没有可核对的知识点。');
      entries=new Map(rows.map(row=>[row.id,row]));
      drafts.clear();
      const bar=node('div',null,'guide-bar');
      bar.append(field('选择要核对的知识点',picker),refresh);
      box.replaceChildren(bar,editor);
      optionList(id || rows.find(r=>r.state==='stale')?.id || rows[0].id);
      display(entries.get(picker.value));
    } catch(e) {
      if(first) box.replaceChildren(hint(e.message),refresh);
      else notice(e.message,true);
    } finally {busy=picker.disabled=false;}
  }
  picker.onchange=()=>display(entries.get(picker.value));
  function display(row) {
    current=row;
    const draft=drafts.get(row.id), answer=node('textarea'), aliases=node('textarea');
    answer.rows=5;answer.maxLength=1800;answer.value=draft?.text ?? row.answer;
    aliases.rows=2;aliases.maxLength=563;aliases.value=draft?.aliases ?? row.aliases.join('\n');
    aliases.placeholder='另写与上面问题完全同义的问法，每行一个，最多四个。';
    const state=hint({draft:'课程组草稿。学生端会在老师确认发布后标注「教师讲解」。',
      stale:'教材依据已变。旧讲解已暂停，请核对新段落和原公式后再发布。',
      active:'已发布。修改后需再次确认，学生才能看到新版。'}[row.state]);
    const evidence=node('details',null,'guide-evidence');
    evidence.append(node('summary','核对教材 PDF 第 '+row.page+' 页的依据'),
      mathText('p',row.excerpt || '当前教材未匹配到该段。请先检查教材版本和页码。'));
    const actions=node('div',null,'actions'), preview=node('div'), errors=node('p');
    errors.setAttribute('role','alert');
    function changed() {
      const value={text:answer.value,aliases:aliases.value};
      if (value.text===row.answer && value.aliases===row.aliases.join('\n')) drafts.delete(row.id);
      else drafts.set(row.id,value);
      preview.replaceChildren();errors.textContent='';
    }
    answer.oninput=aliases.oninput=changed;
    async function update(path,body,message) {
      if(busy) return;
      busy=picker.disabled=refresh.disabled=answer.disabled=aliases.disabled=true;
      for(const b of editor.querySelectorAll('button')) b.disabled=true;
      errors.textContent='';
      try {
        const item=await read('/guides/'+enc(row.id)+path,post({version:row.version,...body}));
        entries.set(item.id,item);
        drafts.delete(item.id);optionList(item.id);display(item);
        const status=node('p',message,'guide-state');status.setAttribute('role','status');
        editor.prepend(status);status.scrollIntoView({block:'nearest'});
        notice(message);
      } catch (e) {
        errors.textContent=e.message;
        errors.scrollIntoView({block:'nearest'});
        for(const b of editor.querySelectorAll('button')) b.disabled=false;
        review.disabled=!row.evidence;
      } finally {busy=picker.disabled=refresh.disabled=answer.disabled=aliases.disabled=false;}
    }
    const review=action('预览讲解',()=>{
      const more=aliases.value.split(/\r?\n/).map(q=>q.trim()).filter(Boolean);
      const text=answer.value.trim();
      if(Array.from(text).length<5 || more.length>4 || more.some(q=>Array.from(q).length>140)) {
        errors.textContent='请写至少 5 字的讲解，另列不超过四个问法，每条最多 140 字。';return;
      }
      errors.textContent='';
      evidence.open=true;
      const example=node('div',null,'guide-preview');
      example.append(mathText('h3',row.question),mathText('p',text),hint('教材 PDF 第 '+row.page+' 页'));
      if(more.length)example.append(hint('以下问法也直接使用这段讲解'),...more.map(q=>mathText('p',q)));
      const publish=action('已核对，发布给学生',()=>update('',{
        answer:text,aliases:more,evidence:row.evidence,confirmed:true
      },'教师讲解已发布。学生可在学习地图或新对话中查看。'));
      publish.className='primary';
      preview.replaceChildren(node('h3','学生将看到'),example,
        hint('请确认教材出处、公式和适用条件一致。只发布课程内容，去掉姓名、学号、私人链接和学生原话。'),publish);
      example.scrollIntoView({block:'nearest'});
    });
    review.disabled=!row.evidence;
    actions.append(review,action('还原课程草稿',()=>{ answer.value=row.base;aliases.value='';changed(); }));
    if(row.version) actions.append(action('撤下讲解',()=>{
      if(confirm('撤下后，新对话和学习地图将恢复课程草稿，原有对话不变。确定撤下吗？'))
        return update('/withdraw',{},'已撤下。新对话和学习地图已恢复课程草稿。');
    }));
    editor.replaceChildren(state,mathText('h3',row.question),evidence,field('教师讲解',answer),
      field('相同问题的其他问法（选填）',aliases),
      hint('题设、数值、单位或符号有变化时，请留给助教单独解答。教材页和可用字幕由系统附上。'),
      actions,preview,errors);
  }
}
