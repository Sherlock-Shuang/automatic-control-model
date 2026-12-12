import { button, el, notice, rich } from './ui.js';

// Keep the source of each rendered formula so selections can be matched against
// the published OCR paragraph, including the original TeX delimiters.
function passageText(node, text) {
  const formulas = /\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]|\\\([\s\S]+?\\\)|(?<!\\)\$(?!\$)[^$\n]+?\$/g;
  let offset = 0;
  for (const match of text.matchAll(formulas)) {
    node.append(text.slice(offset, match.index));
    const formula = el('span', null, 'passage-math');
    if (match[0].startsWith('$$') || match[0].startsWith('\\[')) {
      formula.classList.add('display-formula'); formula.tabIndex = 0;
    }
    formula.dataset.latex = match[0]; rich(formula, match[0]); node.append(formula);
    offset = match.index + match[0].length;
  }
  node.append(text.slice(offset));
}

export function passageReader(sheet, bar, page, source, attach, save) {
  const article = el('article', null, 'reading-paper');
  const number = source.page, sections = page.passages || [];
  const location = '教材 PDF 第 ' + number + ' 页';
  const folio = el('header', null, 'paper-folio');
  folio.append(el('span', '自动控制原理'), el('span', page.printed != null ? '书页 ' + page.printed : 'PDF ' + number));
  article.append(folio);
  if (sections.some(s => s.checked_math))
    article.append(el('p','式（3-38）已对照教材原图校正。可切回原页核对符号。','hint'));
  const caption = el('span', null, 'selection-caption');
  caption.setAttribute('role', 'status');
  const actions = el('div', null, 'selection-actions');
  let selected;
  const ask = button('带入提问', () => { if (selected) attach(selected.ref, selected.label); });
  const note = button('存为笔记', async () => {
    const entry = selected;
    if (!entry) return;
    note.disabled = true;
    try {
      await save({source:entry.ref});
      if (selected === entry) caption.textContent = '已存入学习笔记';
    } catch (error) {
      if (selected === entry) { caption.textContent = error.message || '笔记未能保存，请再试一次。'; note.disabled = false; }
    }
  });
  actions.append(ask, note); bar.replaceChildren(caption, actions);

  function select(row, quote) {
    const index = Number(row.dataset.index), whole = quote === undefined;
    const raw = whole ? row.querySelector('.reading-passage').dataset.raw : quote;
    const length = Array.from(raw).length;
    const ref = {kind:'book', page:number};
    if (sections.length) ref.passage = index;
    if (!whole) ref.quote = raw;
    selected = {ref, label:location + ' · ' + (whole ? '第 ' + (index + 1) + ' 段' : '“' + Array.from(raw).slice(0, 22).join('') + (length > 22 ? '…' : '') + '”')};
    for (const other of article.querySelectorAll('[data-index]')) {
      other.classList.toggle('selected', other === row);
      other.querySelector('button').setAttribute('aria-pressed', String(other === row && whole));
    }
    caption.textContent = whole ? '已选第 ' + (index + 1) + ' 段' : '已选 ' + length + ' 字';
    ask.disabled = note.disabled = false; bar.hidden = false;
  }
  function clear(message) {
    selected = null;
    for (const row of article.querySelectorAll('.selected')) {
      row.classList.remove('selected'); row.querySelector('button').setAttribute('aria-pressed','false');
    }
    caption.textContent = message || ''; ask.disabled = note.disabled = true; bar.hidden = !message;
  }
  actions.addEventListener('pointerdown', event => {
    if (event.pointerType === 'mouse') event.preventDefault();
  });
  function selectionChanged() {
    const selection = document.getSelection();
    if (!selection?.rangeCount || selection.isCollapsed) return;
    const range = selection.getRangeAt(0).cloneRange();
    const elem = node => node.nodeType === Node.ELEMENT_NODE ? node : node.parentElement;
    const start = elem(range.startContainer), end = elem(range.endContainer);
    const first = start?.closest('.reading-passage'), last = end?.closest('.reading-passage');
    if (!article.contains(first) && !article.contains(last)) return;
    if (!first || first !== last) { clear('请在同一段内选取文字。'); return; }
    const leading = start.closest('[data-latex]'), trailing = end.closest('[data-latex]');
    if (leading) range.setStartBefore(leading);
    if (trailing) range.setEndAfter(trailing);
    const part = range.cloneContents();
    for (const formula of part.querySelectorAll('[data-latex]')) formula.replaceWith(document.createTextNode(formula.dataset.latex));
    const quote = part.textContent.trim();
    if (!quote) return;
    if (Array.from(quote).length > 300) { clear('请选取 300 字以内，或点击段号选整段。'); return; }
    if (!first.dataset.raw.includes(quote)) { clear('请点击段号引用完整段落。'); return; }
    select(first.closest('[data-index]'), quote);
  }
  const paragraphs = sections.length ? sections.map(p => p.excerpt) : [page.excerpt || source.excerpt || ''];
  paragraphs.forEach((text, i) => {
    if (!text) return;
    const row = el('section', null, 'passage-row'); row.dataset.index = String(i);
    const mark = button('§' + (i + 1), () => {
      document.getSelection()?.removeAllRanges(); select(row);
    }, 'passage-number');
    mark.ariaLabel = '选择第 ' + (i + 1) + ' 段'; mark.title = '选择整段'; mark.setAttribute('aria-pressed','false');
    const quote = el('div', null, 'reading-passage'); quote.dataset.raw = text;
    const linked = source.passage === i || (source.bbox && sections[i]?.bbox?.join(',') === source.bbox.join(','));
    const hit = (linked || !sections.length) && source.quote ? text.indexOf(source.quote) : -1;
    if (hit >= 0) {
      const highlight = el('mark', null, 'linked-text');
      passageText(quote, text.slice(0, hit)); passageText(highlight, source.quote);
      quote.append(highlight); passageText(quote, text.slice(hit + source.quote.length));
    } else passageText(quote, text);
    row.append(mark, quote); article.append(row);
    if (linked) row.classList.add('linked-passage');
  });
  if (article.querySelector('.reading-passage')) {
    folio.after(el('p','划选原文可提问或记笔记。点段号可选整段。','paper-guide'));
  } else article.append(el('p', '本页没有可选文字，可切回原页框选题图。','hint'));
  sheet.replaceChildren(article);
  const linked = article.querySelector('.linked-passage');
  if (linked) requestAnimationFrame(() => {
    if (!linked.isConnected) return;
    const container = sheet.closest('#reader-body');
    const delta = linked.getBoundingClientRect().top - container.getBoundingClientRect().top;
    if (!container.scrollTop && delta > container.clientHeight * .65) container.scrollTop += delta - container.clientHeight * .3;
  });
  document.addEventListener('selectionchange', selectionChanged);
  article.addEventListener('pointerdown', event => {
    if (!event.target.closest('.passage-number')) clear();
  });
  return () => {
    document.removeEventListener('selectionchange', selectionChanged);
    bar.hidden = true; bar.replaceChildren();
  };
}

export function bookSelection(image, page, attach, actions) {
  const wrap=el('div',null,'book-canvas'), viewport=el('div',null,'page-viewport');
  const frame=el('div',null,'crop-frame'), box=el('div',null,'crop-box');
  let enabled=false, start, end, pointer;
  function point(event) {
    const rect=image.getBoundingClientRect();
    return {x: Math.max(0,Math.min(1,(event.clientX-rect.left)/rect.width)),
            y: Math.max(0,Math.min(1,(event.clientY-rect.top)/rect.height))};
  }
  function bounds() {
    return [Math.min(start.x,end.x),Math.min(start.y,end.y),Math.max(start.x,end.x),Math.max(start.y,end.y)];
  }
  function paint() {
    if(!start || !end){box.hidden=true;return;}
    const [l,t,r,b]=bounds();box.hidden=false;
    Object.assign(box.style,{left:l*100+'%',top:t*100+'%',width:(r-l)*100+'%',height:(b-t)*100+'%'});
  }
  const toggle=button('框选题图',()=>{
    enabled=!enabled;frame.classList.toggle('selecting',enabled);
    toggle.setAttribute('aria-pressed',String(enabled));
    toggle.textContent=enabled?'取消框选':'框选题图'; add.hidden=!enabled;
    if(!enabled){start=end=undefined;paint();add.disabled=true;}
  });
  toggle.setAttribute('aria-pressed','false');
  const add=button('把选区加入提问',async()=>{
    if(!start || !end)return;
    const [l,t,r,b]=bounds(), w=image.naturalWidth,h=image.naturalHeight;
    const width=Math.round((r-l)*w),height=Math.round((b-t)*h);
    if(width<8 || height<8){notice('请框选稍大一点的区域。');return;}
    const canvas=document.createElement('canvas');canvas.width=width;canvas.height=height;
    canvas.getContext('2d').drawImage(image,l*w,t*h,(r-l)*w,(b-t)*h,0,0,width,height);
    const blob=await new Promise(resolve=>canvas.toBlob(resolve,'image/png'));
    if(!wrap.isConnected || !enabled)return;
    if(!blob)throw Error('截取图片失败，请重新框选。');
    const ref={kind:'book',page,bbox:[l,t,r,b].map(v=>Math.round(v*1000))};
    attach(ref,'教材第 '+page+' 页选区',new File([blob],'教材第'+page+'页选区.png',{type:'image/png'}));
  });
  box.hidden=true;add.hidden=true;add.disabled=true;image.draggable=false;
  frame.onpointerdown=event=>{
    if(!enabled || !image.complete || !image.naturalWidth || event.button!==0 || pointer!==undefined)return;
    event.preventDefault();pointer=event.pointerId;frame.setPointerCapture(pointer);
    start=end=point(event);add.disabled=true;paint();
  };
  frame.onpointermove=event=>{if(event.pointerId===pointer){end=point(event);paint();}};
  frame.onpointerup=event=>{
    if(event.pointerId!==pointer)return;
    end=point(event);paint();frame.releasePointerCapture(pointer);pointer=undefined;
    add.disabled=Math.abs(start.x-end.x)*image.naturalWidth<8 || Math.abs(start.y-end.y)*image.naturalHeight<8;
  };
  frame.onpointercancel=()=>{pointer=undefined;start=end=undefined;add.disabled=true;paint();};
  const zoom=button('放大原页',()=>{
    const larger=viewport.classList.toggle('magnified');
    zoom.setAttribute('aria-pressed',String(larger));
    zoom.textContent=larger?'适应宽度':'放大原页';
  });
  zoom.setAttribute('aria-pressed','false');
  frame.append(image,box);viewport.append(frame);
  actions.classList.add('page-tools');actions.append(toggle,zoom,add);
  wrap.append(actions,viewport);return wrap;
}
