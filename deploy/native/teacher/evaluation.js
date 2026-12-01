import {el, enc, node, action, bind, changed, choices, field, read, post, form, saveBlob, notice} from './ui.js';

let current;
function metricLines(m) {
  return ['完成问答 ' + m.completed + ' / ' + m.samples,'失败 ' + m.failed + ' 题','人工核对 ' + m.reviewed + ' 题','待核对 ' + m.pending + ' 题',
    '前三条中至少一条相关 ' + m.hits + ' / ' + m.reviewed,'相关检索片段 ' + m.relevant_slots + ' / ' + m.slots,
    '含无依据断言 ' + m.unsupported + ' / ' + m.substantive + ' 道实质回答','未给出实质回答 ' + m.abstained + ' 题',
    '完整回答平均用时 ' + (m.mean_complete_ms == null ? '暂无' : (m.mean_complete_ms / 1000).toFixed(2) + ' 秒')];
}
function sourceText(s) {
  const location = s.time_range || s.location || (s.page ? '教材第 ' + s.page + ' 页' : s.unit ? '第 ' + s.unit + ' 页或段' : s.chapter || '');
  return [s.title,location,s.excerpt].filter(Boolean).join(' · ');
}
function sampleReview() {
  const row = current?.rows.find(s => s.id === el('sample-list').value), box = el('sample-review');
  box.replaceChildren();
  if (!row) { box.append(node('p','当前筛选下没有问答样本。','hint')); return; }
  box.append(node('h3',row.question),node('p',row.answer || '本次问答未完成。','pre'));
  if (row.status !== 'ok') return;
  if (row.answer_sources.length) {
    const cited = node('details'); cited.append(node('summary','查看本次回答提供的依据'));
    row.answer_sources.forEach(s => cited.append(node('p',sourceText(s),'pre'))); box.append(cited);
  }
  box.append(node('h3','核对检索相关性'));
  const selects = row.sources.map((s,index) => {
    const select = node('select');
    choices(select,[['','请选择'],['yes','与问题相关'],['no','与问题无关']],
      row.review ? (row.review.relevance[index] ? 'yes' : 'no') : '');
    box.append(field(sourceText(s),select)); return select;
  });
  if (!selects.length) box.append(node('p','本题没有返回检索片段。','hint'));
  const judgement = node('select'); choices(judgement,[['','请选择'],...Object.entries(current.judgements)],row.review?.judgement);
  box.append(field('回答是否有据',judgement), action('保存本题评价',async () => {
    if (!judgement.value || selects.some(s => !s.value)) throw new Error('请核对每条片段的相关性并评价回答。');
    await read('/evaluations/' + enc(row.id) + '/review',post({revision:row.revision,relevance:selects.map(s => s.value === 'yes'),judgement:judgement.value}));
    await loadEvaluations(undefined,row.id); notice('本题评价已保存。');
  }));
}
export async function loadEvaluations(preferred, sample) {
  const group = preferred ?? el('eval-group').value, mode = el('eval-mode').value || 'model';
  const params = new URLSearchParams({mode}); if (group) params.set('group',group);
  const result = await read('/evaluations?' + params);
  current = result;
  choices(el('eval-group'),[['','全部批次'],...Object.entries(result.groups)],group);
  choices(el('eval-mode'),Object.entries(result.modes),mode);
  const metrics = node('div',null,'metric-list');
  metricLines(result.metrics).forEach(line => metrics.append(node('span',line)));
  el('metrics').replaceChildren(metrics);
  choices(el('sample-list'),result.rows.map(r => [r.id,(r.review ? '已核对' : r.status === 'ok' ? '待核对' : '未完成') + ' · ' + r.question.slice(0,80)]),sample);
  sampleReview();
}
export function bindEvaluations() {
  changed('sample-list',sampleReview); changed('eval-group',() => loadEvaluations()); changed('eval-mode',() => loadEvaluations());
  bind('eval-refresh',() => loadEvaluations());
  bind('import-samples',async () => {
    const result = await read('/evaluations',{method:'POST',body:form(el('samples'))});
    el('samples').value = ''; await loadEvaluations(result.group); notice('样本已导入，可按回答模式核对。');
  });
  bind('eval-export',() => {
    if (!current) throw new Error('请先加载评测记录。');
    saveBlob(new Blob([JSON.stringify({group:el('eval-group').value || null,mode:el('eval-mode').value, metrics:current.metrics, rows:current.rows},null,2)],{type:'application/json'}),'问答评测明细.json');
  });
  bind('eval-summary',() => {
    if (!current) throw new Error('请先加载评测记录。');
    const summary = ['# 课堂问答评测','',el('eval-group').selectedOptions[0]?.text + ' · ' + el('eval-mode').selectedOptions[0]?.text,'',...metricLines(current.metrics).map(s => '- ' + s)];
    saveBlob(new Blob([summary.join('\n')],{type:'text/markdown;charset=utf-8'}),'课堂问答评测.md');
  });
}
