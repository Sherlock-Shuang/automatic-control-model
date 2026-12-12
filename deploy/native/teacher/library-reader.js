import {el, enc, node, action, field, read, request, post, download, notice} from './ui.js';

let generation = 0;
let objectUrl = '';

function releaseUrl() {
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  objectUrl = '';
}

function clearReader() {
  el('asset-body').querySelector('audio')?.pause();
  releaseUrl();
  el('asset-heading').replaceChildren();
  el('asset-body').replaceChildren();
  return ++generation;
}

export function emptyPreview() {
  clearReader();
  el('asset-body').append(node('p', '从目录选择一份资料。', 'reader-empty'));
}

export const materialUnit = item => item.ext === '.pptx' ? '张' : item.ext === '.pdf' ? '页' : '段';
export const displayTitle = item => item.type === 'material' && item.title.toLowerCase().endsWith(item.ext)
  ? item.title.slice(0, -item.ext.length) || item.title : item.title;

export function openPreview(item, focus = 0) {
  const revision = clearReader();
  const current = () => revision === generation;
  const head = el('asset-heading'), body = el('asset-body');
  head.append(node('span', item.type === 'recording' ? '录音与字幕' : item.ext.slice(1).toUpperCase(), 'resource-type'),
    node('h3', displayTitle(item)));
  if (item.type === 'material') documentReader(item, head, body, current);
  else transcriptReader(item, body, current, focus);
}

function documentReader(item, head, body, current) {
  const path = '/materials/' + enc(item.id);
  head.append(action('下载原件', () => download(path + '/original', item.title)));
  const controls = node('div', null, 'reading-controls');
  const unit = materialUnit(item), at = node('span'), text = node('div', null, 'material-page');
  const previous = node('button', '上一' + unit), next = node('button', '下一' + unit);
  const retry = node('button', '重新加载');
  let page = 1, sequence = 0, showingPdf = false;
  const frame = node('iframe');
  frame.title = item.title + ' PDF 原版'; frame.className = 'material-pdf'; frame.hidden = true;
  const flip = n => {
    page = n;
    at.textContent = '第 ' + n + ' / ' + item.pages + ' ' + unit;
    previous.disabled = n === 1; next.disabled = n === item.pages;
    if (showingPdf) frame.src = objectUrl + '#page=' + page;
    const call = ++sequence;
    retry.hidden = true; text.textContent = '正在读取…';
    read(path + '/units/' + n).then(data => {
      if (!current() || sequence !== call) return;
      text.textContent = data.excerpt || '本页没有可提取的文字，可查看原件。';
    }).catch(error => {
      if (!current() || sequence !== call) return;
      text.textContent = error.message; retry.hidden = false;
    });
  };
  previous.onclick = () => flip(page - 1); next.onclick = () => flip(page + 1);
  retry.hidden = true; retry.onclick = () => flip(page);
  controls.append(previous, at, next);
  if (item.ext === '.pdf') {
    const toggle = action('看原版 PDF', async () => {
      if (!showingPdf && !objectUrl) {
        const data = await (await request(path + '/original')).blob();
        if (!current()) return;
        objectUrl = URL.createObjectURL(new Blob([data], {type:'application/pdf'}));
      }
      showingPdf = !showingPdf;
      frame.hidden = !showingPdf; text.hidden = showingPdf;
      toggle.textContent = showingPdf ? '看提取文字' : '看原版 PDF';
      if (showingPdf) frame.src = objectUrl + '#page=' + page;
    });
    head.append(toggle);
  }
  body.append(controls, text, retry, frame);
  if (item.pages > 0) flip(page);
  else { controls.hidden = true; text.textContent = '这份资料暂无可预览的正文。'; }
}

async function transcriptReader(item, body, current, focus) {
  const base = '/recordings/' + enc(item.name);
  body.append(node('p','正在读取字幕…','hint'));
  let recording;
  try { recording = await read(base + '/cues'); }
  catch (error) {
    if (current()) body.replaceChildren(node('p',error.message,'hint'), action('重新加载', () => openPreview(item, focus)));
    return;
  }
  if (!current()) return;
  body.replaceChildren();
  const cues = recording.cues;
  if (!cues.length) { body.append(node('p','这份资料暂无字幕片段。','reader-empty')); return; }
  let active = Math.min(Math.max(focus,0),cues.length-1);
  const search = node('input'); search.type = 'search'; search.placeholder = '查找字幕文字或时间'; search.setAttribute('aria-label','查找字幕文字或时间');
  const list = node('div',null,'cue-list'), more = node('button', '显示更多片段');
  const detail = node('div',null,'cue-detail'), time = node('strong'), excerpt = node('p',null,'pre');
  const tools = node('div',null,'cue-tools'), audio = node('audio');
  audio.controls = true; audio.hidden = true;
  const editor = node('details'), line = node('textarea'); line.rows = 3; line.maxLength = 3000;
  const original = node('small',null,'hint');
  const restore = action('填入原转写',()=>{line.value=cues[active].original;line.focus();});
  let shown = 0, matches = [], stopAt = null;
  function select(index) {
    audio.pause(); stopAt = null;
    active = index;
    list.querySelector('[aria-pressed=true]')?.setAttribute('aria-pressed','false');
    list.querySelector('[data-index="' + active + '"]')?.setAttribute('aria-pressed','true');
    const cue = cues[active];
    if (audio.src && !audio.hidden) {
      audio.currentTime = cue.start_ms / 1000;
      stopAt = cue.end_ms > cue.start_ms ? cue.end_ms / 1000 : null;
    }
    time.textContent = cue.time_range; excerpt.textContent = cue.excerpt; line.value = cue.excerpt;
    original.textContent = cue.original ? '原转写　'+cue.original : '校订只更新文字，保留原始文件、时间和旧问答的引用。';
    restore.hidden = !cue.original;
    editor.open = false;
  }
  function appendRows() {
    const chunk = matches.slice(shown,shown + 35);
    const fragment = document.createDocumentFragment();
    for (const index of chunk) {
      const cue = cues[index], row = node('button',null,'cue-row');
      row.type = 'button'; row.dataset.index = index;
      row.setAttribute('aria-pressed', String(index === active));
      row.append(node('time',cue.time_range),node('span',cue.excerpt));
      row.addEventListener('click', () => select(index)); fragment.append(row);
    }
    list.append(fragment); shown += chunk.length; more.hidden = shown >= matches.length;
  }
  function filter() {
    const query = search.value.trim().toLocaleLowerCase();
    matches = [];
    cues.forEach((cue,index) => {
      if (!query || (cue.excerpt + ' ' + cue.time_range+' '+(cue.original||'')).toLocaleLowerCase().includes(query)) matches.push(index);
    });
    shown = 0; list.replaceChildren(); list.scrollTop = 0;
    if (!matches.length) {
      audio.pause(); stopAt = null;
      list.append(node('p','没有找到匹配的字幕。','hint'));
    }
    appendRows();
    if (matches.length && !matches.includes(active)) select(matches[0]);
    detail.hidden = !matches.length;
  }
  search.addEventListener('input', filter); more.onclick = appendRows;
  if (recording.playable) {
    tools.append(action('播放选中片段', async () => {
      const index = active;
      if (!objectUrl) {
        const data = await (await request(base + '/media')).blob();
        if (!current()) return;
        objectUrl = URL.createObjectURL(data);
        audio.src = objectUrl;
      }
      if (index !== active || el('library').hidden) return;
      const cue = cues[index]; audio.hidden = false;
      stopAt = cue.end_ms > cue.start_ms ? cue.end_ms / 1000 : null;
      audio.currentTime = cue.start_ms / 1000; await audio.play();
    }));
    audio.addEventListener('timeupdate', () => {
      if (stopAt !== null && audio.currentTime >= stopAt) { audio.pause(); stopAt = null; }
    });
  }
  if (recording.editable) {
    editor.append(node('summary','校订本句字幕'), original, field('字幕文字',line), restore, action('保存本句校订', async () => {
      const index = active;
      const value = line.value.trim();
      if (!value) throw new Error('请填写字幕文字。');
      await read(base + '/correct', post({digest:recording.digest,index,text:value}));
      if (!current()) return;
      openPreview(item, active); notice('字幕已更新。');
    }));
  }
  detail.append(time, excerpt, tools, audio);
  if (recording.editable) detail.append(editor);
  body.append(search, detail, list, more);
  select(active); filter();
}
