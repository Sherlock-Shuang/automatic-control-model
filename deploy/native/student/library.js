import { $, api, button, download, el, notice, refFor, response, rich, run, sourceTitle } from './ui.js';
import { bookSelection } from './page-selection.js';

export function courseLibrary(attach, save) {
  const panel = $('#reader'), body = $('#reader-body');
  let version = 0, scope = 0, urls = [];
  function cleanup() {
    version++;
    for (const url of urls) URL.revokeObjectURL(url);
    urls = [];
    body.replaceChildren();
  }
  $('#close-reader').onclick = () => panel.close();
  panel.addEventListener('close', cleanup);
  function start(kind, title) {
    cleanup();
    $('#reader-kind').textContent = kind; $('#reader-title').textContent = title;
    if (!panel.open) panel.showModal();
    body.append(el('p', '正在打开资料…', 'status'));
    return version;
  }
  function tools(s, ref) {
    const row = el('div', null, 'actions');
    row.append(button('引用这段提问', () => { panel.close(); attach(ref, sourceTitle(s)); }),
      button('存入学习笔记', () => save({source:ref})));
    return row;
  }
  function query(name, digest) { return '?' + new URLSearchParams({name, digest}); }
  async function open(s, turn) {
    const key = start(s.kind === 'video' ? '课堂字幕' : s.kind === 'material' ? '教师课件' : '教材原页',
      s.title || s.chapter || '自动控制原理');
    try {
      const ref = refFor(s, turn);
      if (s.kind === 'video') {
        const q = query(s.transcript, s.digest);
        let copies;
        try { copies = await api('/recordings/cues' + q); } catch { copies = []; }
        if (key !== version) return;
        const list = el('div', null, 'list');
        let selected = copies.findIndex(c => c.start_ms >= s.start_ms);
        if (selected < 0) selected = 0;
        for (const c of copies.slice(Math.max(0, selected - 4), selected + 7)) {
          list.append(sourceRow(c.time_range, c.excerpt, () => open(c)));
        }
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
        body.replaceChildren(el('strong', s.time_range), el('p', s.excerpt, 'cue'), tools(s, ref), play);
        if (list.childElementCount) body.append(el('h3', '附近的字幕'), list);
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
        const base = '/book/pages/' + s.page;
        const highlight = s.bbox?.length === 4 ? '?bbox=' + s.bbox.join(',') : '';
        const [page, res] = await Promise.all([api(base + '/text'), response(base + highlight)]);
        const total = Number(res.headers.get('X-Course-Pages')) || (await api('/book')).pages;
        const blob = await res.blob(); if (key !== version) return;
        const img = el('img', null, 'page-image');
        const url = URL.createObjectURL(blob); urls.push(url); img.src = url; img.alt = '教材 PDF 第 ' + s.page + ' 页';
        const excerpt = el('div', null, 'excerpt'); rich(excerpt, s.excerpt || page.excerpt);
        const capture=bookSelection(img,s.page,(reference,label,file)=>{panel.close();attach(reference,label,file);});
        body.replaceChildren(stepper(s.page, total, n => open({page:n,title:'自动控制原理'})), tools(page, ref), capture);
        if (page.passages?.length) {
          const d=el('details'),list=el('div',null,'list');d.append(el('summary','选取原文或公式'),list);
          page.passages.forEach((p,i)=>{
            const clip={...p,passage:i}, row=el('div',null,'card'),quote=el('div',null,'excerpt');
            rich(quote,p.excerpt);row.append(quote,tools(clip,refFor(clip)));list.append(row);
          });
          body.append(d);
        } else if(excerpt.textContent) { const d = el('details'); d.append(el('summary','查看本页文字'), excerpt); body.append(d); }
      } else {
        const p = el('div', null, 'excerpt'); rich(p, s.excerpt);
        body.replaceChildren(p, tools(s, ref));
      }
    } catch (error) { if (key === version) body.replaceChildren(el('p', error.message, 'hint'), button('重新打开', () => open(s, turn))); }
  }
  function stepper(n, max, change) {
    const row = el('form', null, 'row');
    const prev = button('上一页', () => change(n-1)), next = button('下一页', () => change(n+1));
    prev.disabled = n <= 1; next.disabled = n >= max;
    const input = el('input'); input.type='number';input.min=1;input.max=max;input.value=n;input.style.maxWidth='80px';input.setAttribute('aria-label','页码');
    row.onsubmit = e => { e.preventDefault(); if (input.reportValidity()) run(() => change(Number(input.value))); };
    row.append(prev,input,el('span','／ ' + max,'meta'),next); return row;
  }
  function sourceRow(title, sub, action) {
    const item = button(title, action, 'source-row'); if(sub) item.append(el('small', sub)); return item;
  }
  async function library(target) {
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
          result.append(sourceRow('打开《自动控制原理》', 'PDF · ' + data.pages + ' 页', () => open({page:1})));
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
            const rows = await api('/recordings/cues' + query(r.name, r.digest));
            if (serial !== scope || !rows.length) return;
            start('字幕目录', r.title);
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
    await select('教材');
  }
  return {library,open};
}
