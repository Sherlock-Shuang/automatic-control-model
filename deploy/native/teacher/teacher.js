import {el, notice} from './ui.js';
import {bindGrading, findableTasks, loadGrading} from './grading.js';
import {bindQuickFind} from '/quick-find.js';
import {gradingVisibilityChanged} from './batches.js';
import {bindLibrary, loadLibrary} from './library.js';
import {bindFeedback, hasManagementLink, loadFeedback} from './feedback.js';
import {bindEvaluations, loadEvaluations} from './evaluation.js';
import {loadPilot, startPilot} from './pilot.js';

bindGrading(); bindLibrary(); bindEvaluations();
bindFeedback(async ({group,mode,total})=>{
  await select('evaluation');
  el('eval-mode').value=mode;
  await loadEvaluations(group);
  notice('已导入 '+total+' 道自愿分享的问答。可切换回答模式分别核对。');
});
const pages = {grading:loadGrading, library:loadLibrary, feedback:loadFeedback, evaluation:loadEvaluations, pilot:loadPilot};
const tabs = [...document.querySelectorAll('[data-tab]')];
const opened = new Map();
const positions = new Map();
let current;
async function select(name) {
  if (!Object.hasOwn(pages,name)) return;
  const changed = name !== current;
  if (changed && current) positions.set(current, window.scrollY);
  current = name;
  tabs.forEach(tab => {
    const active = tab.dataset.tab === name;
    if (active) {
      tab.setAttribute('aria-current','page');
      el('page-title').replaceChildren(tab.querySelector('svg').cloneNode(true), tab.textContent);
    }
    else tab.removeAttribute('aria-current');
    el(tab.dataset.tab).hidden = !active;
  });
  if (changed) window.scrollTo(0, positions.get(name) || 0);
  notice('');
  if (changed && opened.has('grading')) gradingVisibilityChanged();
  if (!opened.has(name)) {
    opened.set(name, pages[name]().catch(error => {
      opened.delete(name);
      if (current === name) notice(error.message,true);
    }));
  }
  await opened.get(name);
}
tabs.forEach(tab => tab.addEventListener('click',() => select(tab.dataset.tab)));
bindQuickFind({
  placeholder:'查找教学栏目或已有作业…',
  entries:() => findableTasks().map(task => ({label:task.label, group:'作业',
    select:async () => { await select('grading'); await task.select(); }})),
  changes:el('tasks'), onError:message => notice(message,true)
});
select(window.takeStartupTab?.() || (startPilot ? 'pilot' : hasManagementLink ? 'feedback' : 'grading'));
