import { $, api, button, download, el, loadValue, notice, refFor, response, rich, run, saveValue, sourceTitle } from './ui.js';
import { bookSelection, passageReader } from './page-selection.js';

export function courseLibrary(attach, save) {
  const panel = $('#reader'), body = $('#reader-body');
  const wide = matchMedia('(min-width: 1080px)');
  const closeButton = $('#close-reader');
  let version = 0, scope = 0, urls = [];
  let opener;
  let activeTranscript;
  let currentPagePath;
  let pageCount = 0, stopSelecting;
  let returnToComposer = false;
  const recentPages = new Map();
  function cues(queryString) {
    if (activeTranscript?.query !== queryString) {
      const request = api('/recordings/cues' + queryString);
      activeTranscript = {query:queryString, request};
      request.catch(() => { if (activeTranscript?.request === request) activeTranscript = undefined; });
    }
    return activeTranscript.request;
  }
  async function readImage(path) {
    let page = recentPages.get(path);
    if (page) {
      recentPages.delete(path);
    } else {
      const res = await response(path);
      const total = Number(res.headers.get('X-Course-Pages')) || (await api('/book')).pages;
      page = {total, blob:await res.blob()};
    }
    recentPages.set(path, page);
    if (recentPages.size > 3) recentPages.delete(recentPages.keys().next().value);
    return page;
  }
  function rememberPageScroll() {
    if (currentPagePath && recentPages.has(currentPagePath)) {
      recentPages.get(currentPagePath).scrollTop = body.scrollTop;
    }
    currentPagePath = undefined;
  }
  function cleanup() {
    version++;
    rememberPageScroll();
    stopSelecting?.(); stopSelecting = undefined;
    for (const url of urls) URL.revokeObjectURL(url);
    urls = [];
    body.replaceChildren();
  }
  function present() {
    document.body.classList.toggle('reader-docked', wide.matches);
    if (wide.matches) panel.show(); else panel.showModal();
  }
  function anchorTop() {
    if (!opener?.isConnected) return;
    const y = opener.getBoundingClientRect().top;
    if (y >= 0 && y < innerHeight) return y;
  }
  function restoreAnchor(previous) {
    if (previous !== undefined && opener?.isConnected)
      window.scrollBy({top:opener.getBoundingClientRect().top - previous, behavior:'instant'});
  }
  // Top-layer dialogs must close before switching between modal and modeless modes.
  wide.addEventListener('change', () => {
    if (!panel.open) return;
    const focus = document.activeElement;
    const scroll = body.scrollTop;
    panel.close();
    present();
    body.scrollTop = scroll;
    if (panel.contains(focus) || wide.matches) focus?.focus({preventScroll:true});
  });
  function closeReader() {
    const previous = anchorTop();
    rememberPageScroll();
    panel.close();
    document.body.classList.remove('reader-docked');
    restoreAnchor(previous);
  }
  closeButton.onclick = closeReader;
  panel.addEventListener('cancel', event => {event.preventDefault(); closeReader();});
  panel.addEventListener('close', () => {
    if (panel.open) return;
    cleanup();
    document.body.classList.remove('reader-docked');
    if (!returnToComposer && opener?.isConnected) opener.focus({preventScroll:true});
    returnToComposer = false;
    opener = undefined;
  });
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape' && !event.isComposing && !event.defaultPrevented && wide.matches && panel.open) {
      if (document.querySelector('dialog:modal') || !panel.contains(document.activeElement)) return;
      event.preventDefault();
      closeReader();
    }
  });
  function useForQuestion(ref, label, file) {
    if (!wide.matches) { returnToComposer = true; closeReader(); }
    attach(ref, label, file);
  }
  function start(kind, title) {
    if (!panel.open || document.querySelector('main')?.contains(document.activeElement)) opener = document.activeElement;
    if (body.contains(document.activeElement)) closeButton.focus({preventScroll:true});
    cleanup();
    $('#reader-kind').textContent = kind; $('#reader-title').textContent = title;
    panel.dataset.kind = kind;
    if (!panel.open) {
      const previous = anchorTop();
      present();
      restoreAnchor(previous);
    }
    body.scrollTop = 0;
    body.append(el('p', '正在打开资料…', 'status'));
    return version;
  }
  function tools(s, ref) {
    const row = el('div', null, 'actions');
    row.append(button('引用这段提问', () => useForQuestion(ref, sourceTitle(s))),
      button('存入学习笔记', () => save({source:ref})));
    return row;
  }
  function query(name, digest) { return '?' + new URLSearchParams({name, digest}); }
  async function open(s, turn, citation, initialMode = s.quote ? 'text' : 'scan') {
    const key = start(s.kind === 'video' ? '课堂字幕' : s.kind === 'material' ? '教师课件' : '课程教材',
      s.title || s.chapter || '自动控制原理');
    try {
      const ref = refFor(s, turn);
      if (s.kind === 'video') {
        const q = query(s.transcript, s.digest);
        const play = button('播放这段录音或视频', async () => {
          try {
            const res = await response('/recordings/media' + q);
            const type = res.headers.get('content-type') || '';
            const data = await res.blob(); if (key !== version) return;
            const media = el(type.startsWith('audio') ? 'audio' : 'video');
            const url = URL.createObjectURL(data); urls.push(url);
            media.controls = true; media.src = url;
            media.onloadedmetadata = () => { media.currentTime = s.start_ms / 1000; };
            play.replaceWith(media); await media.play().catch(() => {});
          } catch (e) { play.replaceWith(el('p', e.message, 'hint')); }
        });
        const actions = tools(s, ref);
        const subtitleOnly = () => el('span', '仅有字幕', 'meta');
        actions.append(s.playable === false ? subtitleOnly() : play);
        body.replaceChildren(el('strong', s.time_range, 'cue-time'), el('p', s.excerpt, 'cue'), actions);
        let copies;
        try { copies = await cues(q); } catch { return; }
        if (key !== version || !copies.length) return;
        if (copies[0].playable === false) play.replaceWith(subtitleOnly());
        const list = el('div', null, 'list cue-list');
        const selected = Math.max(0, copies.findIndex(c => c.end_ms > s.start_ms));
        for (const c of copies.slice(Math.max(0, selected - 4), selected + 7)) {
          const row = sourceRow(c.time_range, c.excerpt, () => open(c));
          if (c === copies[selected]) row.setAttribute('aria-current', 'time');
          list.append(row);
        }
        body.append(el('h3', '附近的字幕'), list);
      } else if (s.kind === 'material') {
        const [source, all] = await Promise.all([api('/materials/' + encodeURIComponent(s.material_id) + '/units/' + s.unit), api('/materials')]);
        if (key !== version) return;
        const m = all.find(row => row.id === s.material_id);
        const paragraph = el('div', null, 'excerpt'); rich(paragraph, source.excerpt);
        body.replaceChildren(stepper(source.unit, m?.units || source.unit, n => open({...source, unit:n})),
          el('p', source.location, 'meta'), paragraph, tools(source, ref), button('下载课件原件', async () => {
            const r = await response('/materials/' + encodeURIComponent(s.material_id) + '/original');
            const name = m?.title || source.title; const ext = m?.ext || '';
            download(await r.blob(), name.endsWith(ext) ? name : name + ext);
          }));
      } else if (s.page) {
        await bookPage(s, turn, citation, key, initialMode);
      } else {
        const p = el('div', null, 'excerpt'); rich(p, s.excerpt);
        body.replaceChildren(p, tools(s, ref));
      }
    } catch (error) { if (key === version) body.replaceChildren(el('p', error.message, 'hint'), button('重新打开', () => open(s, turn, citation))); }
  }
  async function bookPage(source, turn, citation, key, initialMode) {
    const number = source.page, base = '/book/pages/' + number;
    const path = base + (source.bbox?.length === 4 ? '?bbox=' + source.bbox.join(',') : '');
    const origin = citation || (turn ? {source, turn} : null);
    const head = el('div', null, 'book-toolbar'), modes = el('div', null, 'reading-modes');
    const nav = el('div', null, 'book-navigation'), sheet = el('div', null, 'book-sheet');
    modes.setAttribute('role','group'); modes.ariaLabel = '教材阅读方式';
    const scan = button('教材原页', () => { if (mode !== 'scan') return display('scan'); });
    const text = button('段落精读', () => { if (mode !== 'text') return display('text'); });
    text.title = '选取原文或公式';
    modes.append(scan, text); head.append(modes, nav); body.replaceChildren(head, sheet);
    let serial = 0, mode, textRequest, scanView, textScroll = 0;
    function navigation() {
      const pages = stepper(number, pageCount, n => open({page:n,title:'自动控制原理'}, undefined, origin, mode));
      if (origin && !turn) pages.append(button('回到引用页', () => open(origin.source, origin.turn)));
      nav.replaceChildren(pages);
    }
    async function display(next) {
      const request = ++serial, active = () => panel.open && request === serial && key === version;
      if (mode === 'scan') rememberPageScroll();
      if (mode === 'text') textScroll = body.scrollTop;
      stopSelecting?.(); stopSelecting = undefined;
      mode = next; scan.setAttribute('aria-pressed', String(mode === 'scan')); text.setAttribute('aria-pressed', String(mode === 'text'));
      sheet.replaceChildren(el('p', mode === 'scan' ? '正在读取教材原页…' : '正在读取本页文字…', 'status'));
      body.scrollTop = 0;
      try {
        if (mode === 'scan') {
          const page = await readImage(path);
          if (!active()) return;
          pageCount = page.total;
          if (!scanView) {
            const img = el('img', null, 'page-image'), url = URL.createObjectURL(page.blob);
            urls.push(url); img.src = url; img.alt = '教材 PDF 第 ' + number + ' 页';
            scanView = bookSelection(img, number, useForQuestion, tools(source, refFor(source, turn)));
          }
          sheet.replaceChildren(scanView); currentPagePath = path;
          if (page.scrollTop > 0) {
            await scanView.querySelector('img').decode().catch(() => {});
            if (!active()) return;
          }
        } else {
          textRequest ??= api(base + '/text').catch(error => { textRequest = undefined; throw error; });
          const [page, total] = await Promise.all([textRequest, pageCount || api('/book').then(book => book.pages)]);
          if (!active()) return;
          pageCount = total;
          stopSelecting = passageReader(sheet, $('#reader-selection'), page, source, useForQuestion, save);
        }
        navigation();
        if (mode === 'scan') body.scrollTop = recentPages.get(path)?.scrollTop || 0;
        else if (textScroll) body.scrollTop = textScroll;
        if (loadValue('book.page', null) !== number) {
          saveValue('book.page', number); window.dispatchEvent(new Event('course-book-page'));
        }
      } catch (error) {
        if (active()) sheet.replaceChildren(el('p', error.message, 'hint'), button('重试', () => display(next)));
      }
    }
    await display(initialMode);
  }
  function openBook() {
    const last = loadValue('book.page', null);
    return open({page: Number.isInteger(last) && last > 0 ? last : 1, title: '自动控制原理'});
  }
  function stepper(n, max, change) {
    const row = el('form', null, 'row reader-pages');
    const prev = button('上一页', () => change(n-1)), next = button('下一页', () => change(n+1));
    prev.className='page-prev'; next.className='page-next';
    prev.disabled = n <= 1; next.disabled = n >= max;
    const input = el('input'); input.type='number';input.min=1;input.max=max;input.required=true;input.value=n;input.setAttribute('aria-label','页码');
    row.onsubmit = e => { e.preventDefault(); if (input.reportValidity()) run(() => change(Number(input.value))); };
    row.append(prev,el('span','第','meta'),input,el('span','/ ' + max + ' 页','meta'),next); return row;
  }
  function sourceRow(title, sub, action) {
    const item = button(title, action, 'source-row'); if(sub) item.append(el('small', sub)); return item;
  }
  async function library(target, initialType = '教材') {
    const tabs = el('div', null, 'tabs'), result = el('div');
    target.replaceChildren(tabs, result);
    async function select(type) {
      const serial = ++scope;
      for (const item of tabs.children) item.setAttribute('aria-current', String(item.dataset.type === type));
      result.replaceChildren(el('p','正在读取课程资料…','hint'));
      try {
        if (type === '教材') {
          const data = await api('/book'); if (serial !== scope) return;
          const form = el('form', null, 'row'), input = el('input'), hits = el('div', null, 'list');
          input.placeholder = '在教材内搜索'; input.setAttribute('aria-label', input.placeholder);
          const search = el('button','搜索');
          form.append(input,search); form.onsubmit = e => { e.preventDefault(); run(async () => {
            const q = input.value.trim(); if(!q)return;
            const found = await api('/book/search?' + new URLSearchParams({q}));
            hits.replaceChildren(...found.map(s => sourceRow(sourceTitle(s), s.excerpt, () => open(s))));
            if(!found.length) hits.append(el('p','没有找到相关页。','hint'));
          }); };
          result.replaceChildren(form, hits);
          if (!data.pages) { result.append(el('p','教材原件尚未发布。','hint')); return; }
          result.append(sourceRow('打开《自动控制原理》', 'PDF · ' + data.pages + ' 页', openBook));
          const outline = el('div', null, 'list');
          for (const ch of data.outline) {
            const d = el('details'); d.append(el('summary', ch.label),
              ...[ch, ...ch.sections].map(s => sourceRow(s.label, 'PDF 第 ' + s.page + ' 页', () => open(s))));
            outline.append(d);
          }
          result.append(outline);
        } else if (type === '课堂字幕') {
          const list = await api('/recordings'); if (serial !== scope) return;
          result.replaceChildren(...list.map(r => sourceRow(r.title, r.count + ' 段字幕', async () => {
            const key = start('字幕目录', r.title);
            let rows;
            try { rows = await cues(query(r.name, r.digest)); }
            catch (error) {
              if (key === version) body.replaceChildren(el('p',error.message,'hint'));
              return;
            }
            if (key !== version) return;
            const items = el('div'), search = el('input'); search.className='field';search.placeholder='在本节字幕中查找';search.setAttribute('aria-label', search.placeholder);
            const render=()=> {
              const needle=search.value.trim().toLowerCase();
              const matches=rows.filter(c=>(c.time_range+' '+c.excerpt).toLowerCase().includes(needle));
              items.replaceChildren(...matches.map(c=>sourceRow(c.time_range,c.excerpt,()=>open(c))));
              if(!matches.length)items.append(el('p','没有匹配的字幕。','hint'));
            };
            search.oninput=render; render(); body.replaceChildren(search,items);
          })));
          if(!list.length) result.append(el('p','老师还没有发布课堂字幕。','hint'));
        } else {
          const list=await api('/materials'); if(serial!==scope)return;
          result.replaceChildren(...list.map(m=>sourceRow(m.title,m.ext.toUpperCase()+' · '+m.units+' 页／段',
            ()=>open({kind:'material',material_id:m.id,unit:1,title:m.title}))));
          if(!list.length)result.append(el('p','老师还没有发布课件。','hint'));
        }
      } catch (e) { if(serial===scope)result.replaceChildren(el('p',e.message,'hint'),button('重试',()=>select(type))); }
    }
    for(const type of ['教材','课堂字幕','教师课件']){const b=button(type,()=>select(type));b.dataset.type=type;tabs.append(b);}
    await select(['教材','课堂字幕','教师课件'].includes(initialType) ? initialType : '教材');
  }
  return {library,open,openBook,close:() => {if (panel.open) { opener = undefined; closeReader(); }}};
}
