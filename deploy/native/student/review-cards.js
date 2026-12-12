import {button, el, icon, notice, rich, sourceTitle, standaloneSource} from './ui.js';

// The source conversation and turn identify a card. Separate keys let tabs
// save different cards without overwriting the rest of the collection.
const prefix = 'ac.student.review.v1.';
const cardKey = card => prefix + card.token + '.' + card.turn;
let refreshPage;
let nextDueTimer;

function read(key) {
  try {
    const card = JSON.parse(localStorage.getItem(key));
    if (card && cardKey(card) === key && typeof card.token === 'string' && card.token &&
        Number.isInteger(card.turn) && card.turn > 0 && typeof card.question === 'string' &&
        typeof card.answer === 'string' && Number.isFinite(card.due)) return card;
  } catch { /* Ignore one damaged record without hiding other cards. */ }
  return null;
}

function collection() {
  let keys;
  try { keys = Object.keys(localStorage); } catch { return []; }
  return keys.filter(key => key.startsWith(prefix)).map(read).filter(Boolean).sort((a,b) => a.due - b.due);
}

export function reviewCounts() {
  const cards = collection(), now = Date.now();
  return {due:cards.filter(card => card.due <= now).length, total:cards.length};
}

function refresh() {
  clearTimeout(nextDueTimer);
  const now = Date.now(), cards = collection();
  const next = cards.find(card => card.due > now);
  if (next) nextDueTimer = setTimeout(refresh, Math.min(86400000, next.due - now + 20));
  if (refreshPage && !refreshPage.host.isConnected) refreshPage = undefined;
  refreshPage?.render(cards);
  window.dispatchEvent(new Event('review-counts-change'));
}
window.addEventListener('storage', e => { if (!e.key || e.key.startsWith(prefix)) refresh(); });
document.addEventListener('visibilitychange', () => { if (!document.hidden) refresh(); });
queueMicrotask(refresh);

function write(previous, next) {
  const key = cardKey(previous || next);
  if (read(key)?.revision !== previous?.revision) {
    refresh();
    throw Error('另一页已更改这张卡，请重新打开。');
  }
  try {
    if (next) {
      // The local HTTP classroom may not expose crypto.randomUUID.
      next.revision = Math.max(Date.now(), (Number(previous?.revision) || 0) + 1);
      localStorage.setItem(key, JSON.stringify(next));
    } else localStorage.removeItem(key);
  } catch { throw Error('无法保存复习卡，请检查浏览器的存储权限和剩余空间。'); }
  refresh();
}

function editor(initial, onSave) {
  const existing = read(cardKey(initial)), card = existing || initial;
  const modal = el('dialog', null, 'review-editor');
  const name = existing ? '编辑复习卡' : '制成复习卡';
  modal.setAttribute('aria-label', name);
  const form = el('form'), error = el('div', null, 'review-error');
  error.setAttribute('role','alert');
  const question = el('textarea'), answer = el('textarea');
  question.rows = 3; answer.rows = 8;
  question.value = card.question || ''; answer.value = card.answer;
  const front = el('label','问题'), back = el('label','答案');
  front.append(question); back.append(answer);
  const controls = el('div', null, 'review-tools');
  const submit = el('button','保存复习卡','review-primary');
  submit.type = 'submit';
  controls.append(button('取消', () => modal.close()), submit);
  form.append(el('h2',name), front, back, el('p','仅保存在当前浏览器。','review-muted'), error, controls);
  form.onsubmit = event => {
    event.preventDefault();
    if (!question.value.trim() || !answer.value.trim()) {
      error.textContent = '请填写问题和答案。';
      (!question.value.trim() ? question : answer).focus();
      return;
    }
    try {
      write(existing, {...card, question:question.value.trim(), answer:answer.value.trim()});
    } catch (e) { error.textContent = e.message; return; }
    modal.close();
    onSave?.();
    notice(existing ? '已保存修改。' : '已加入今日复习。');
  };
  modal.append(form);
  document.body.append(modal);
  modal.onclose = () => modal.remove();
  modal.showModal();
}

export function reviewButton({token,turn,question,answer,sources}) {
  const source = {token,turn};
  const item = button('', () => {
    if (!token || !turn) return notice('等对话保存后再制卡。');
    editor({...source, question, answer, sources, due:Date.now(), days:0}, update);
  });
  const label = el('span');
  item.append(icon('review'), label);
  function update() { label.textContent = read(cardKey(source)) ? '编辑复习卡' : '制成复习卡'; }
  update();
  return item;
}

function when(time) {
  if (time <= Date.now()) return '待复习';
  return new Date(time).toLocaleString('zh-CN', {month:'short',day:'numeric',hour:'2-digit',minute:'2-digit'});
}

function later(days) {
  if (!days) return Date.now() + 10 * 60000;
  const date = new Date();
  date.setDate(date.getDate() + days);
  date.setHours(0,0,0,0);
  return date.getTime();
}

export function mountReview(host, {openChat, openSource, empty}) {
  host.className = 'review-page';
  let all = false, selected, revealed = false, last;

  function render(cards = collection()) {
    const now = Date.now(), due = cards.filter(card => card.due <= now);
    const current = (all ? cards : due).find(card => cardKey(card) === selected) || (all ? null : due[0]);
    if (selected !== (current && cardKey(current))) revealed = false;
    selected = current && cardKey(current);
    const heading = el('div',null,'review-head');
    heading.append(el('h2', all ? '全部复习卡' : '今日复习'));
    if (cards.length) heading.append(button(all ? '今日复习 · ' + due.length : '全部卡片 · ' + cards.length, () => {
      all = !all; selected = null; render();
    }));
    host.replaceChildren(heading);
    if (last && last.after.due > now && read(cardKey(last.after))?.revision === last.after.revision) {
      const row = el('div', null, 'review-receipt');
      row.append(el('span','下次复习这张卡 · ' + when(last.after.due)), button('撤销', () => {
        const previous = last;
        last = null; selected = cardKey(previous.before); all = false;
        write(previous.after, previous.before);
      }));
      host.append(row);
    }
    if (current) study(current, due.length);
    else if (!cards.length) {
      const start = empty();
      start.classList.add('review-empty');
      host.replaceChildren(start);
    }
    else if (!all) host.append(el('p','今天的卡片已复习完。下一次复习在 ' + when(cards[0].due) + '。','review-empty'));
    if (all && !current) {
      const list = el('div',null,'review-list');
      for (const card of cards) {
        const row = button('', () => { selected = cardKey(card); render(); });
        row.append(el('span',card.question), el('small',when(card.due)));
        list.append(row);
      }
      host.append(list);
    }
    if (cards.length) host.append(el('p','复习进度保存在当前浏览器。','review-muted'));
  }

  function study(card, count) {
    const panel = el('article',null,'review-sheet');
    const header = el('div', null, 'review-tools');
    if (all) header.append(button('返回列表', () => { selected = null; render(); }));
    else header.append(el('span','还剩 ' + count + ' 张','review-remaining'));
    header.append(button('编辑', () => editor(card)), button('删除', () => {
      if (confirm('从本浏览器删除这张复习卡？')) {
        last = null;
        write(card, null);
      }
    }));
    const prompt = el('div',null,'answer-body review-prompt');
    rich(prompt, card.question);
    panel.append(header,prompt);
    const reviewable = card.due <= Date.now();
    const reveal = button('显示答案', () => {
      revealed = true; render();
      host.querySelector('.review-result').focus({preventScroll:true});
    }, 'review-primary');
    if (!revealed) panel.append(reveal);
    else {
      const answer = el('div',null,'answer-body review-result');
      answer.tabIndex = -1;
      const sources = Array.isArray(card.sources) ? card.sources.filter(standaloneSource) : [];
      rich(answer, card.answer, sources, openSource);
      panel.append(answer);
      const links = el('div',null,'review-links');
      for (const source of sources) {
        if (!card.answer.includes('[' + source.id + ']'))
          links.append(button(sourceTitle(source), () => openSource(source)));
      }
      links.append(button('回到原对话', () => openChat(card.token, card.turn)));
      panel.append(links);
      if (reviewable) {
        const choices = el('div',null,'review-ratings');
        const familiar = Math.min(180, Math.max(3, (card.days || 0) * 2));
        for (const [label, days] of [['忘了',0],['不太熟',1],['记住了',familiar]]) {
          const rate = button(label, () => {
            const after = {...card, days, due:later(days)};
            last = {before:card, after};
            if (all) selected = null;
            try { write(card, after); }
            catch (e) { last = null; render(); throw e; }
            host.scrollIntoView({block:'start'});
          });
          rate.append(el('small', !days ? '10 分钟后' : days === 1 ? '明天' : days + ' 天后'));
          choices.append(rate);
        }
        panel.append(choices);
      } else panel.append(el('p','下次复习在 ' + when(card.due) + '。','review-muted'));
    }
    host.append(panel);
  }
  refreshPage = {render,host};
  render();
}
