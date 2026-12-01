import {el, enc, node, action, bind, changed, choices, field, read, request, post, form, download, notice} from './ui.js';

const kinds = {
  materials: {title:'选择课件或讲义',accept:'.pptx,.pdf,.md,.txt',button:'发布课件',help:'支持 PPTX、PDF、TXT 和 Markdown，每份最多 50 MB。'},
  audio: {title:'选择课堂录音或视频',accept:'.wav,.mp3,.m4a,.mp4,.aac,.ogg,.opus,.flac,.webm,.mov,.m4v',button:'上传并转写',help:'每份最多 256 MB。转写可能需要几分钟，完成后即可按时间查看和校订字幕。'},
  subtitles: {title:'选择带时间戳的字幕',accept:'.srt,.vtt,.json,.md',button:'导入字幕',help:'支持 SRT、VTT、Whisper JSON 和带时间戳的课堂转写 Markdown，每份最多 12 MB。'}
};
let kind = 'materials', mediaUrl = '';
function changeKind(value) {
  kind = value;
  document.querySelectorAll('[data-kind]').forEach(b => b.setAttribute('aria-pressed',String(b.dataset.kind === kind)));
  const config = kinds[kind]; el('library-file').value = ''; el('library-file').accept = config.accept;
  el('library-file-label').textContent = config.title; el('library-publish').textContent = config.button;
  el('upload-help').textContent = config.help; el('ocr-label').hidden = kind !== 'materials';
}
function clearPlayer() {
  if (mediaUrl) URL.revokeObjectURL(mediaUrl);
  mediaUrl = '';
}
async function loadCues(focus = 0) {
  clearPlayer();
  const name = el('recordings').value, box = el('cues'); box.replaceChildren();
  if (!name) return;
  const base = '/recordings/' + enc(name), data = await read(base + '/cues');
  if (name !== el('recordings').value) return;
  const select = node('select'), text = node('p',null,'pre');
  choices(select,data.cues.map((c,i) => [String(i),c.time_range + ' · ' + c.excerpt.slice(0,48)]),String(focus));
  box.append(field('选择字幕片段',select),text);
  const audio = node('audio'); audio.controls = true; audio.hidden = true;
  if (data.playable) box.append(action('播放所选片段',async () => {
    if (!mediaUrl) {
      const blob = await (await request(base + '/media')).blob();
      if (name !== el('recordings').value) return;
      mediaUrl = URL.createObjectURL(blob);
      audio.src = mediaUrl;
    }
    audio.hidden = false; audio.currentTime = data.cues[Number(select.value)].start_ms / 1000;
    await audio.play();
  }),audio);
  const edit = node('textarea'); edit.rows = 3; edit.maxLength = 3000;
  if (data.editable) box.append(field('校订本句字幕',edit),action('保存本句校订',async () => {
    const index = Number(select.value);
    await read(base + '/correct',post({digest:data.digest,index,text:edit.value}));
    await loadCues(index); notice('字幕已更新。');
  }));
  function render() {
    const cue = data.cues[Number(select.value)];
    text.textContent = cue?.excerpt || ''; edit.value = cue?.excerpt || '';
    if (!audio.paused) audio.pause();
  }
  select.addEventListener('change',render); render();
}
export async function loadLibrary(preferred = el('recordings').value) {
  const data = await read('/materials'), box = el('materials');
  box.replaceChildren();
  if (!data.materials.length) box.append(node('p','还没有发布课件。','hint'));
  for (const m of data.materials) {
    const row = node('div',null,'row file-row');
    row.append(node('span',m.title + ' · ' + m.pages + (['.pdf','.pptx'].includes(m.ext) ? ' 页' : ' 段')),
      action('下载原件',() => download('/materials/' + enc(m.id) + '/original',m.title)));
    box.append(row);
  }
  choices(el('recordings'),[['','选择录音或字幕（' + data.recordings.length + ' 份）'],...data.recordings.map(r => [r.name,r.title + ' · ' + r.count + ' 段'])],preferred);
  el('index-count').textContent = '课程资料索引已收录 ' + data.indexed + ' 个片段';
  await loadCues();
}
export function bindLibrary() {
  changeKind('materials');
  document.querySelectorAll('[data-kind]').forEach(b => b.addEventListener('click',() => changeKind(b.dataset.kind)));
  changed('recordings',() => loadCues()); bind('library-refresh',() => loadLibrary());
  bind('index',async () => {
    notice('正在更新课件检索索引…');
    const result = await read('/materials/index',{method:'POST'}); await loadLibrary();
    notice('索引已更新，共 ' + result.total + ' 个片段。');
  });
  bind('library-publish', async () => {
    const type = kind, file = el('library-file').files[0], body = form(el('library-file'));
    if (type === 'materials') body.append('ocr', String(el('ocr').checked));
    notice(type === 'audio' ? '正在上传并转写录音，请保持页面打开。' : '正在导入课程资料…');
    const result = await read('/' + type, {method:'POST',body});
    if (el('library-file').files[0] === file) el('library-file').value = '';
    await loadLibrary(type === 'audio' ? result.subtitle : type === 'subtitles' ? file.name : undefined);
    if (type === 'materials') notice('已发布 ' + result.pages + ' 页或段落。' + (result.blank ? '其中 ' + result.blank + ' 页没有可检索的文字。' : ''));
    else notice((type === 'audio' ? '录音转写已就绪，' : '字幕已导入，') + '共 ' + result.count + ' 个片段。');
  });
}
