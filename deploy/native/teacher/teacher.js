import {el, notice} from './ui.js';
import {bindGrading, loadGrading} from './grading.js';
import {gradingVisibilityChanged} from './batches.js';
import {bindLibrary, loadLibrary} from './library.js';
import {bindFeedback, hasManagementLink, loadFeedback} from './feedback.js';
import {bindEvaluations, loadEvaluations} from './evaluation.js';

bindGrading(); bindLibrary(); bindFeedback(); bindEvaluations();
const pages = {grading:loadGrading, library:loadLibrary, feedback:loadFeedback, evaluation:loadEvaluations};
const tabs = [...document.querySelectorAll('[data-tab]')];
const opened = new Set();
async function select(name) {
  if (!Object.hasOwn(pages,name)) return;
  tabs.forEach(tab => {
    const active = tab.dataset.tab === name;
    if (active) { tab.setAttribute('aria-current','page'); el('page-title').textContent = tab.textContent; }
    else tab.removeAttribute('aria-current');
    el(tab.dataset.tab).hidden = !active;
  });
  notice('');
  if (opened.has('grading')) gradingVisibilityChanged();
  if (!opened.has(name)) {
    try { await pages[name](); opened.add(name); }
    catch (error) { notice(error.message,true); }
  }
}
tabs.forEach(tab => tab.addEventListener('click',() => select(tab.dataset.tab)));
select(hasManagementLink ? 'feedback' : 'grading');
