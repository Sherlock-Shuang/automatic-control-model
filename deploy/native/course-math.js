// Keep TeX readable as plain text until the local renderer is available.
let loadingMath;
export function typeset(math, latex, displayMode) {
  function render() {
    try {
      window.katex.render(latex, math, {output:'mathml', displayMode, throwOnError:true,
        trust:false, strict:'ignore', maxExpand:750, maxSize:40});
    } catch { /* The original formula is already visible. */ }
  }
  if (window.katex) { render(); return; }
  loadingMath ??= new Promise((resolve, reject) => {
    const script = document.createElement('script');
    const role = document.querySelector('meta[name="course-role"]')?.content === 'teacher' ? 'teacher' : 'student';
    script.src = new URL('./' + role + '/vendor/katex.min.js', import.meta.url).href;
    script.onload = resolve;
    script.onerror = () => { script.remove(); loadingMath = undefined; reject(new Error('KaTeX')); };
    document.head.append(script);
  });
  loadingMath.then(() => { if (math.isConnected) render(); }, () => {});
}

// Some past answers lost delimiters in Markdown, or mixed Unicode and TeX.
// This is for display only. Do not infer a missing sign or factor, change the
// saved response or apply repairs to citations, source excerpts or code.
const protectedText = /(\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]|\\\([\s\S]+?\\\)|(?<!\\)\$(?!\$)[^$\n]+?\$|\x60{3}[\s\S]*?\x60{3}|\x60[^\n\x60]*\x60|https?:\/\/[^\s<>]+|\[[SVP]\d+\])/g;
const notation = /(?<![a-zA-Z0-9_\\])(?:ω_[ndc]|M_p|t_p|σ_p%?|ζ|ω|π|(?<=超调量)Mp)(?![a-zA-Z0-9_])/g;
const unicodeExponent = /(?<![\w\\])(?:exp\(\s*[-−]πζ\s*\/\s*√\s*\(\s*1\s*[-−]\s*ζ²\s*\)\s*\)|e\^\{\s*[-−]πζ\s*\/\s*√\s*\(\s*1\s*[-−]\s*ζ²\s*\)\s*\})/g;
const legacyBrackets = /(?<![a-zA-Z0-9_\\])(?:\[([^\[\]\n$\u3400-\u9fff]{1,300})\]|\(((?:[^()\n$\u3400-\u9fff]|\([^()\n$\u3400-\u9fff]*\)){1,160})\))(?![\[(])/g;
const symbols = {ω:'\\omega', ζ:'\\zeta', π:'\\pi', σ:'\\sigma', '%':'\\%'};

export function displayNotation(value) {
  return String(value || '').split(protectedText).map((text, index) => {
    if (index % 2 || !/[ωζπσ_^\\]|超调量Mp|\([A-Z]\([sz]\)\)/.test(text)) return text;
    // Delimit plain expressions first. Re-split so added TeX cannot be wrapped twice.
    const prepared = text.replace(legacyBrackets, (original, square, round) => {
      const math = (square || round).trim();
      return /\\(?:frac|sqrt|cdot|Re|Im|pi|omega|zeta)\b|(?<!\w)[a-zA-Z][_^](?:\{|[a-zA-Z0-9](?!\w))|^[A-Z]\([sz]\)$/.test(math)
        ? '$' + math + '$' : original;
    }).replace(unicodeExponent, match => match.startsWith('exp')
      ? '$\\exp(-\\frac{\\pi\\zeta}{\\sqrt{1-\\zeta^2}})$'
      : '$e^{-\\frac{\\pi\\zeta}{\\sqrt{1-\\zeta^2}}}$');
    return prepared.split(protectedText).map((part, i) => i%2 ? part : part.replace(notation, token =>
      '$' + token.replace('Mp','M_p').replace(/[ωζπσ%]/g, char => symbols[char]) + '$')).join('');
  }).join('');
}

// Preserve source IDs, student text and line breaks when evaluating an answer.
// No raw HTML or Markdown from an imported file is executed.
export function mathText(tag, value, css = 'pre') {
  const box = document.createElement(tag);
  box.className = 'course-math ' + css;
  for (const text of String(value || '').split(/(\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]|\\\([\s\S]+?\\\)|(?<!\\)\$(?!\$)[^$\n]+?\$)/g)) {
    const block = (text.startsWith('$$') && text.endsWith('$$')) || (text.startsWith('\\[') && text.endsWith('\\]'));
    const wrap = block || (text.startsWith('\\(') && text.endsWith('\\)')) ? 2 :
      text.startsWith('$') && text.endsWith('$') ? 1 : 0;
    if (!wrap || text.length <= wrap*2) { box.append(text); continue; }
    const span = document.createElement('span');
    span.textContent = text;
    if (block) span.className = 'formula-block';
    box.append(span);
    typeset(span, text.slice(wrap, -wrap), block);
  }
  return box;
}
