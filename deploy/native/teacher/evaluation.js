import {el, enc, node, action, bind, changed, choices, field, read, post, saveBlob, notice} from './ui.js';
import {displayNotation, mathText} from '/course-math.js';
import {bindGuides} from './guides.js';

let current, requestId = 0;

function percent(count, total) {
  return total > 0 ? new Intl.NumberFormat('zh-CN', {style:'percent', maximumFractionDigits:1}).format(count / total) : null;
}

const seconds = value => value == null ? null : (value / 1000).toFixed(2) + ' 秒';

function timingNotes(m) {
  const first = seconds(m.mean_browser_first_ms), server = seconds(m.mean_complete_ms);
  return [
    `首段呈现平均用时：${first ?? '待采样'}（${m.browser_first_count ?? 0} 道有前台读数）。`,
    `服务端生成平均用时：${server ?? '待采样'}（${m.completed ?? 0} 道完成）。`,
    '完整呈现按最终正文渲染且至少部分位于视口记录。历史样本或切到后台可能缺测。'
  ];
}

function indicators(m) {
  const bySlot = el('eval-basis').value === 'precision';
  return [
    {name:'前三条检索相关性', value:bySlot ? percent(m.relevant_slots, m.slots) : percent(m.hits, m.reviewed), target:'≥ 90%', empty:'待核对',
      detail:bySlot ? `按片段计，${m.slots ?? 0} 个检索位置中有 ${m.relevant_slots ?? 0} 条相关出处，每题计三个位置。`
        : `按题计，${m.reviewed ?? 0} 道已核对问题中有 ${m.hits ?? 0} 道至少命中一条相关出处。`},
    {name:'完整回答呈现平均用时', value:seconds(m.mean_browser_complete_ms), target:'≤ 3 秒', empty:'待采样',
      detail:`从学生提交到最终正文呈现，${m.completed ?? 0} 道已完成问答中有 ${m.browser_complete_count ?? 0} 道有前台读数。样本中另有 ${m.failed ?? 0} 道未完成。`},
    {name:'含无依据断言的回答', value:percent(m.unsupported, m.substantive), target:'≤ 5%', empty:'待核对',
      detail:`人工核对的 ${m.substantive ?? 0} 道实质回答中有 ${m.unsupported ?? 0} 道含无依据断言。另有 ${m.abstained ?? 0} 道未给出实质回答。`}
  ];
}

function sampleCounts(m) {
  return `共 ${m.samples ?? 0} 道问答，已核对 ${m.reviewed ?? 0} 道，还有 ${m.pending ?? 0} 道待核对。`;
}

function routeNote(rows) {
  const models=rows.filter(r=>r.mode==='model' && r.status==='ok');
  if(!models.length)return '';
  const groups=[['regular','常规问答'],['qwen-flash','简短问答（Qwen-Flash）'],[undefined,'未记录模型路径']];
  return groups.map(([value,label])=>{
    const batch=models.filter(r=>r.model_route===value);
    if(!batch.length)return '';
    const times=batch.map(r=>r.browser_timing?.complete_visible_ms).filter(Number.isFinite);
    const mean=times.length?seconds(times.reduce((a,b)=>a+b,0)/times.length):'待采样';
    return label+' '+batch.length+' 道，完整呈现平均用时 '+mean+'（'+times.length+' 道有读数）。';
  }).filter(Boolean).join('　');
}

function qualityText(stats) {
  if (!stats) return '';
  const value = percent(stats.correct,stats.assessed) || '待核对';
  return '答案正确率　'+value+'。已判正误的 '+stats.assessed+' 道实质回答中，正确 '+stats.correct+
    ' 道，部分正确 '+stats.partial+' 道，错误 '+stats.incorrect+' 道。另有 '+stats.unassessed+
    ' 道已核对出处的实质回答待判正误。只把完全正确计入分子。';
}

function alternateBasis(m) {
  if (el('eval-basis').value === 'precision') {
    const hits = percent(m.hits, m.reviewed);
    return hits === null ? '按题计的命中率，待核对。' : `按题计的命中率为 ${hits}（${m.hits} / ${m.reviewed} 道）。`;
  }
  const result = percent(m.relevant_slots, m.slots);
  return result === null ? '按片段计的前三条相关率，待核对。' :
    `按片段计的前三条相关率为 ${result}（${m.relevant_slots} / ${m.slots} 个位置，每题计三个位置）。`;
}

function renderMetrics(m) {
  const grid = node('div', null, 'eval-grid');
  for (const item of indicators(m)) {
    const card = node('div', null, 'eval-indicator');
    card.append(node('h3', item.name), node('strong', item.value ?? item.empty, item.value == null ? 'eval-empty' : 'eval-value'),
      node('span', '立项目标 ' + item.target), node('p', item.detail));
    grid.append(card);
  }
  const timing = node('details', null, 'eval-timing');
  timing.append(node('summary','查看首段、完整回答与服务端计时口径'), ...timingNotes(m).map(s => node('p',s,'hint')));
  const usage=routeNote(current.rows);
  if(usage)timing.append(node('p',usage,'hint'));
  el('metrics').replaceChildren(node('p', sampleCounts(m), 'eval-counts'), grid, node('p', alternateBasis(m), 'hint'),timing);
  if (current.answer_quality) el('metrics').insertBefore(node('p',qualityText(current.answer_quality),'eval-quality'),timing);
}

function nextPending(rows, id) {
  const index = rows.findIndex(row => row.id === id);
  return [...rows.slice(index + 1), ...rows.slice(0, index)].find(row => row.status === 'ok' && !row.review);
}
function sourceText(s) {
  const location = s.time_range || s.location || (s.page ? '教材第 ' + s.page + ' 页' : s.unit ? '第 ' + s.unit + ' 页或段' : s.chapter || '');
  return [s.title,location,s.excerpt].filter(Boolean).join(' · ');
}
function sampleReview() {
  const row = current?.rows.find(s => s.id === el('sample-list').value), box = el('sample-review');
  box.replaceChildren();
  if (!row) { box.append(node('p','当前筛选下没有问答样本。','hint')); return; }
  const heading = node('div',null,'eval-review-heading');
  heading.append(mathText('h3',row.question,''));
  const next = nextPending(current.rows, row.id);
  if (next) heading.append(action('下一条待核对', () => {
    el('sample-list').value = next.id; sampleReview(); el('sample-list').focus();
  }));
  box.append(heading,mathText('p',displayNotation(row.answer || '本次问答未完成。')));
  if (row.status !== 'ok') return;
  if (row.answer_sources.length) {
    const cited = node('details'); cited.append(node('summary','查看本次回答提供的依据'));
    row.answer_sources.forEach(s => cited.append(mathText('p',sourceText(s)))); box.append(cited);
  }
  box.append(node('h3','核对检索相关性'));
  const selects = row.sources.map((s,index) => {
    const select = node('select');
    choices(select,[['','请选择'],['yes','与问题相关'],['no','与问题无关']],
      row.review ? (row.review.relevance[index] ? 'yes' : 'no') : '');
    const evidence=node('label');
    evidence.append(mathText('span',sourceText(s)),select);
    box.append(evidence);return select;
  });
  if (!selects.length) box.append(node('p','本题没有返回检索片段。','hint'));
  const judgement = node('select'); choices(judgement,[['','请选择'],...Object.entries(current.judgements)],row.review?.judgement);
  const correctness=node('select'), comment=node('textarea');
  choices(correctness,[['','暂不判断'],...Object.entries(current.correctness || {})],row.review?.correctness || '');
  comment.rows=2;comment.maxLength=500;comment.value=row.review?.comment || '';
  comment.placeholder='例如：漏写了零初始条件，或把振荡频率当作自然频率。';
  const checks=node('div',null,'eval-filters');
  const toggle=()=>{correctness.disabled=judgement.value==='abstained';};
  judgement.onchange=toggle;toggle();
  checks.append(field('回答是否有据',judgement));
  if(current.correctness)checks.append(field('对照参考解法判正误',correctness));
  box.append(checks);
  if(current.correctness)box.append(field('核对说明（选填）',comment));
  box.append(action('保存本题评价',async () => {
    if (!judgement.value || selects.some(s => !s.value)) throw new Error('请核对每条片段的相关性并评价回答。');
    const atSave = requestId;
    const extra=current.correctness?{correctness:correctness.disabled?'':correctness.value,comment:comment.value.trim()}:{};
    await read('/evaluations/' + enc(row.id) + '/review',post({revision:row.revision,relevance:selects.map(s => s.value === 'yes'),judgement:judgement.value,...extra}));
    if (atSave === requestId) await loadEvaluations(undefined, el('sample-list').value);
    notice('本题评价已保存。');
  }));
}
export async function loadEvaluations(preferred, sample) {
  const request = ++requestId;
  const group = preferred ?? el('eval-group').value, mode = el('eval-mode').value || 'model';
  const selected = sample ?? el('sample-list').value;
  const params = new URLSearchParams({mode}); if (group) params.set('group',group);
  current = null;
  el('eval-summary').disabled = el('eval-export').disabled = true;
  el('metrics').replaceChildren(node('p','正在读取评测记录…','hint'));
  el('sample-list').replaceChildren(); el('sample-review').replaceChildren();
  let result;
  try { result = await read('/evaluations?' + params); }
  catch (error) {
    if (request !== requestId) return;
    el('metrics').replaceChildren(node('p','评测记录读取失败，可点“刷新”重试。','hint'));
    throw error;
  }
  if (request !== requestId) return;
  current = result;
  choices(el('eval-group'),[['','全部批次'],...Object.entries(result.groups)],group);
  choices(el('eval-mode'),Object.entries(result.modes),mode);
  renderMetrics(result.metrics);
  const firstPending = result.rows.find(row => row.status === 'ok' && !row.review);
  const active = result.rows.some(row => row.id === selected) ? selected : firstPending?.id;
  choices(el('sample-list'),result.rows.map(r => [r.id,(r.review ? '已核对' : r.status === 'ok' ? '待核对' : '未完成') + ' · ' + r.question.slice(0,80)]),active);
  el('eval-summary').disabled = el('eval-export').disabled = !result.rows.length;
  sampleReview();
}
async function sampleBatch(files, title) {
  if (!files.length) throw new Error('请选择学生端导出的评测文件。');
  const limit = 8 * 1024 ** 2;
  if (files.reduce((total, f) => total + f.size, 0) > limit) throw new Error('每批最多 8 MB，请分批导入。');
  const samples = [];
  for (const file of files) {
    let data;
    try { data = JSON.parse((await file.text()).replace(/^\uFEFF/, '')); }
    catch { throw new Error('无法读取文件：' + file.name); }
    if (data?.schema !== 'course.qa-evaluation.v1' || !Array.isArray(data.samples) || !data.samples.length)
      throw new Error('请使用学生端导出的评测文件：' + file.name);
    if (samples.length + data.samples.length > 500) throw new Error('每批最多 500 道问答，请分批导入。');
    samples.push(...data.samples);
  }
  const stamp = new Date().toLocaleString('sv-SE').slice(0, 16).replace(':', '时') + '分';
  const name = title.trim() || `课堂问答 ${stamp}（${samples.length} 题）`;
  const form = new FormData();
  const blob = new Blob([JSON.stringify({schema:'course.qa-evaluation.v1', samples})], {type:'application/json'});
  if (blob.size > limit) throw new Error('每批最多 8 MB，请分批导入。');
  form.append('file', blob, name.replace(/[\\/]/g, '-') + '.json');
  return form;
}

export function bindEvaluations() {
  bindGuides();
  changed('eval-basis', () => { if (current) renderMetrics(current.metrics); });
  changed('sample-list',sampleReview); changed('eval-group',() => loadEvaluations()); changed('eval-mode',() => loadEvaluations());
  bind('eval-refresh',() => loadEvaluations());
  bind('import-samples',async () => {
    const body = await sampleBatch([...el('samples').files], el('eval-batch-name').value);
    const result = await read('/evaluations',{method:'POST',body});
    el('samples').value = ''; el('eval-batch-name').value = '';
    await loadEvaluations(result.group); notice('本批样本已导入，可按回答模式核对。');
  });
  bind('eval-export',() => {
    if (!current) throw new Error('请先加载评测记录。');
    saveBlob(new Blob([JSON.stringify({group:el('eval-group').value || null,mode:el('eval-mode').value, retrieval_basis:el('eval-basis').value, metrics:current.metrics, answer_quality:current.answer_quality, rows:current.rows},null,2)],{type:'application/json'}),'问答评测明细.json');
  });
  bind('eval-summary',() => {
    if (!current) throw new Error('请先加载评测记录。');
    const m = current.metrics;
    const summary = ['# 课堂问答评测','',el('eval-group').selectedOptions[0]?.text + ' · ' + el('eval-mode').selectedOptions[0]?.text,'',sampleCounts(m),'',
      '| 项目 | 本批结果 | 立项目标 | 统计口径 |','| --- | --- | --- | --- |',
      ...indicators(m).map(i => `| ${i.name} | ${i.value ?? i.empty} | ${i.target} | ${i.detail} |`),'',alternateBasis(m),'',...timingNotes(m)];
    const usage=routeNote(current.rows);
    if(usage)summary.push('',usage);
    if(current.answer_quality)summary.push('',qualityText(current.answer_quality),
      '正误由教师对照参考解法判断。未判正误的回答、未实质作答和失败记录均不计入这个比例。');
    saveBlob(new Blob([summary.join('\n')],{type:'text/markdown;charset=utf-8'}),'课堂问答评测.md');
  });
}
