import {el, node, bind, read, form, notice} from './ui.js';
import {displayTitle, emptyPreview, materialUnit, openPreview} from './library-reader.js';

const kinds = {
  materials: {title:'选择课件或讲义',accept:'.pptx,.pdf,.md,.txt',button:'发布课件',help:'支持 PPTX、PDF、TXT 和 Markdown，每份最多 50 MB。'},
  audio: {title:'选择课堂录音或视频',accept:'.wav,.mp3,.m4a,.mp4,.aac,.ogg,.opus,.flac,.webm,.mov,.m4v',button:'上传并转写',help:'每份最多 256 MB。转写完成后可以按时间查看和校订字幕。'},
  subtitles: {title:'选择带时间戳的字幕',accept:'.srt,.vtt,.json,.md',button:'导入字幕',help:'支持 SRT、VTT、Whisper JSON 和带时间戳的 Markdown，每份最多 12 MB。'}
};
const compact = matchMedia('(max-width: 900px)');
let kind = 'materials', filter = 'all', rows = [], selected = '', previewed = '', requestNumber = 0;
const key = item => item.type + ':' + (item.id || item.name);

function changeKind(value) {
  kind = value;
  document.querySelectorAll('[data-kind]').forEach(b => b.setAttribute('aria-pressed',String(b.dataset.kind === kind)));
  const config = kinds[kind];
  el('library-file').value = ''; el('library-file').accept = config.accept;
  el('library-file-label').textContent = config.title; el('library-publish').textContent = config.button;
  el('upload-help').textContent = config.help; el('ocr-label').hidden = kind !== 'materials';
  el('upload-state').hidden = true;
}

function visibleRows() {
  const query = el('asset-search').value.trim().toLocaleLowerCase();
  return rows.filter(item => (filter === 'all' || filter === item.type) &&
    (!query || (item.title + ' ' + (item.name || '')).toLocaleLowerCase().includes(query)));
}

function choose(item, openOnMobile = false, refresh = false) {
  selected = key(item);
  for (const row of el('library-list').querySelectorAll('button')) {
    row.setAttribute('aria-pressed', String(row.dataset.key === selected));
  }
  if (openOnMobile) {
    el('library').classList.add('reading');
    if (compact.matches) {
      el('catalog-back').focus({preventScroll:true});
      el('library').scrollIntoView({block:'start'});
    }
  }
  if (!compact.matches || el('library').classList.contains('reading')) {
    if (previewed !== selected || refresh) openPreview(item);
    previewed = selected;
  }
}

function renderCatalog(preferred = '', openOnMobile = false) {
  const box = el('library-list'), shown = visibleRows(), fragment = document.createDocumentFragment();
  for (const item of shown) {
    const recording = item.type === 'recording';
    const row = node('button',null,'catalog-row');
    row.dataset.key = key(item); row.type = 'button';
    row.setAttribute('aria-pressed',String(row.dataset.key === selected));
    const tag = node('span',recording ? '字幕' : item.ext.slice(1).toUpperCase(),'catalog-tag');
    const info = node('span',null,'catalog-label');
    info.append(node('strong',displayTitle(item)),node('small',recording ? item.count + ' 个片段' : item.pages + ' ' + materialUnit(item)));
    row.append(tag,info); row.addEventListener('click',() => choose(item,true));
    fragment.append(row);
  }
  box.replaceChildren(fragment);
  if (!shown.length) {
    box.append(node('p',rows.length ? '没有匹配的资料。' : '还没有课程资料。可以从上方添加课件或字幕。','catalog-empty'));
    selected = ''; previewed = ''; el('library').classList.remove('reading'); emptyPreview(); return;
  }
  const item = shown.find(item => key(item) === (preferred || selected)) || shown[0];
  choose(item,openOnMobile,Boolean(preferred));
}

export async function loadLibrary(preferred = '', show = false) {
  const sequence = ++requestNumber;
  const data = await read('/materials');
  if (sequence !== requestNumber) return;
  rows = [...data.materials.map(item => ({...item,type:'material'})),
    ...data.recordings.map(item => ({...item,type:'recording'}))];
  el('index-count').textContent = '检索索引已收录 ' + data.indexed + ' 个片段';
  if (preferred) { el('asset-search').value = ''; setFilter('all'); }
  renderCatalog(preferred, show);
}

function setFilter(value) {
  filter = value;
  document.querySelectorAll('[data-filter]').forEach(button => button.setAttribute('aria-pressed',String(button.dataset.filter === filter)));
}

async function publish() {
  const dialog = el('library-dialog'), type = kind, file = el('library-file').files[0], state = el('upload-state');
  state.hidden = false;
  if (!file) { state.textContent = '请选择要添加的文件。'; el('library-file').focus(); return; }
  const body = form(el('library-file'));
  if (type === 'materials') body.append('ocr', String(el('ocr').checked));
  state.textContent = type === 'audio' ? '正在转写，请保持页面打开。' : '正在导入课程资料…';
  const fields = [el('library-file'),el('ocr'),...dialog.querySelectorAll('[data-kind]')];
  fields.forEach(input => { input.disabled = true; });
  try {
    const result = await read('/' + type, {method:'POST',body});
    el('library-file').value = ''; dialog.close();
    const target = type === 'materials' ? 'material:' + result.id : 'recording:' + (result.subtitle || file.name);
    const note = type === 'materials' ? '课件已发布。' + (result.blank ? '其中 ' + result.blank + ' 页没有可检索的文字。' : '') :
      (type === 'audio' ? '转写完成，' : '字幕已导入，') + '共 ' + result.count + ' 个片段。';
    notice(note);
    await loadLibrary(target,true);
  } catch (error) {
    state.textContent = error.message;
    if (!dialog.open) notice(error.message, true);
  } finally { fields.forEach(input => { input.disabled = false; }); }
}

export function bindLibrary() {
  changeKind('materials');
  const dialog = el('library-dialog');
  el('library-add').onclick = () => {
    dialog.showModal();
    if (el('library-file').disabled) return;
    el('upload-state').hidden = true; el('library-file').focus();
  };
  el('library-close').onclick = () => dialog.close();
  document.querySelectorAll('[data-kind]').forEach(b => b.addEventListener('click',() => changeKind(b.dataset.kind)));
  document.querySelectorAll('[data-filter]').forEach(b => b.addEventListener('click',() => {setFilter(b.dataset.filter); renderCatalog();}));
  el('asset-search').addEventListener('input',() => renderCatalog());
  el('catalog-back').onclick = () => {
    el('library').classList.remove('reading');
    el('library-preview').querySelector('audio')?.pause();
    (el('library-list').querySelector('[aria-pressed=true]') || el('asset-search')).focus({preventScroll:true});
  };
  compact.addEventListener('change', () => {
    const item = rows.find(row => key(row) === selected);
    if (item && !compact.matches) choose(item);
    else if (!el('library').classList.contains('reading')) el('library-preview').querySelector('audio')?.pause();
  });
  new MutationObserver(() => {
    if (el('library').hidden) el('library-preview').querySelector('audio')?.pause();
  }).observe(el('library'), {attributes:true, attributeFilter:['hidden']});
  bind('library-refresh',() => loadLibrary());
  bind('index',async () => {
    notice('正在更新课件检索索引…');
    const result = await read('/materials/index',{method:'POST'}); await loadLibrary();
    notice('索引已更新，共 ' + result.total + ' 个片段。');
  });
  bind('library-publish', publish);
}
