// Browser measurements belong to the browser that submitted the question.
// A frame after a rendered update is a visibility estimate, not GPU telemetry.
export function observeAnswer() {
  const start = performance.now();
  let first = null, stopped = false, chunkFrame = 0, resultFrame = 0, save;

  function visible(element) {
    if (document.hidden || document.querySelector('dialog:modal') || !element?.textContent.trim()) return false;
    const rect = element.getBoundingClientRect();
    return rect.width > 0 && rect.height > 0 && rect.bottom > 0 && rect.top < innerHeight &&
      rect.right > 0 && rect.left < innerWidth;
  }
  function stop(complete = null) {
    stopped = true;
    cancelAnimationFrame(chunkFrame);
    cancelAnimationFrame(resultFrame);
    document.removeEventListener('visibilitychange', visibility);
    window.removeEventListener('pagehide', interrupt);
    if (save && (first !== null || complete !== null)) {
      save({scope:'submit-to-visible-v1', first_visible_ms:first, complete_visible_ms:complete});
      save = null;
    }
  }
  function interrupt() { stop(); }
  function visibility() { if (document.hidden) interrupt(); }
  document.addEventListener('visibilitychange', visibility);
  window.addEventListener('pagehide', interrupt);
  visibility();
  return {
    interrupt,
    // Called from the same animation frame in which streaming text is rendered.
    paintedChunk(element) {
      if (stopped || first !== null || chunkFrame || !visible(element)) return;
      chunkFrame = requestAnimationFrame(() => {
        chunkFrame = 0;
        if (visible(element)) first = Math.round(performance.now() - start);
      });
    },
    finish(element, persist) {
      save = persist;
      if (stopped || !visible(element)) { stop(); return; }
      // The final answer is built in a network callback. Give the browser a
      // rendering opportunity, then sample only if the answer is still shown.
      resultFrame = requestAnimationFrame(() => {
        if (!visible(element)) { stop(); return; }
        resultFrame = requestAnimationFrame(() => {
          if (!visible(element)) { stop(); return; }
          const complete = Math.round(performance.now() - start);
          first ??= complete; // Single-packet answers first appear as a whole.
          stop(complete);
        });
      });
    }
  };
}
