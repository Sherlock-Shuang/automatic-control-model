import {download, loadValue, saveValue} from './ui.js';

const initial = {z: 0.35, w: 2};
const reference = {z: 1, w: 2};
const stateKey = 'lab.second-order.v1';

// Unit DC gain, no zeros, zero initial conditions and a unit step at t = 0.
export function responseAt({z, w}, t) {
  const x = w * t;
  if (z === 1) return 1 - Math.exp(-x) * (1 + x);
  if (z < 1) {
    const d = Math.sqrt(1 - z * z);
    return 1 - Math.exp(-z * x) * (Math.cos(d * x) + z / d * Math.sin(d * x));
  }
  const d = Math.sqrt(z * z - 1), slow = -1 / (z + d), fast = -(z + d);
  return 1 + (fast * Math.exp(slow * x) - slow * Math.exp(fast * x)) / (slow - fast);
}

// A stack of actual unit step responses. Each trace has the same time scale
// and natural frequency, with damping increasing towards the back of the stack.
export function previewStep(svg) {
  const button = svg.parentElement;
  const caption = button.querySelector('output');
  const add = (name, attrs) => {
    const e = document.createElementNS(svg.namespaceURI, name);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    svg.append(e);
    return e;
  };
  const count = 35;
  const traces = [];
  const project = (i, t) => {
    const z = .08 + .015 * i;
    return [8 + t * 57 + i * 2.7, 154 - i * 1.9 - responseAt({z, w: 2}, t) * 72];
  };
  for (let i = count - 1; i >= 0; --i) {
    const path = [];
    for (let j = 0; j <= 158; j++) {
      const [x, y] = project(i, j / 20);
      path.push(x.toFixed(1) + ',' + y.toFixed(1));
    }
    traces[i] = add('polyline', {points: path.join(' '), stroke: 'url(#response-ink)',
      opacity: (.94 - i * .016).toFixed(2), 'stroke-width': i ? 1.05 : 1.8});
  }
  const marker = add('circle', {r: 4.5, fill: 'currentColor', stroke: 'white', 'stroke-width': 2});
  let active;
  function highlight(i) {
    if (active === i) return;
    traces[active]?.classList.remove('preview-trace');
    active = i;
    const z = .08 + .015 * i;
    const [x, y] = project(i, Math.PI / (2 * Math.sqrt(1 - z * z)));
    traces[i].classList.add('preview-trace');
    marker.setAttribute('cx', x);
    marker.setAttribute('cy', y);
    caption.textContent = 'ζ = ' + z.toFixed(3).replace(/(\.\d\d)0$/, '$1');
  }
  // The preview is a quick comparison only. Entering the lab keeps any
  // parameters the student has already chosen there.
  const reset = () => highlight(18);
  button.addEventListener('pointermove', event => {
    if (event.pointerType === 'touch') return;
    const box = svg.getBoundingClientRect();
    highlight(Math.round((count - 1) * Math.max(0, Math.min(1, (event.clientX - box.left) / box.width))));
  });
  button.addEventListener('pointerleave', reset);
  reset();
}

function readings({z, w}) {
  const d = Math.sqrt(Math.abs(1 - z * z));
  return {
    overshoot: z < 1 ? 100 * Math.exp(-Math.PI * z / d) : 0,
    peak: z < 1 ? Math.PI / (w * d) : null,
    poles: z < 1 ? `${(-z*w).toFixed(2)} ± ${(w*d).toFixed(2)}j` : z === 1 ? `${(-w).toFixed(2)}（重根）` :
      `${(-w/(z+d)).toFixed(2)}，${(-w*(z+d)).toFixed(2)}`
  };
}

function valid(p) {
  return p && Number.isFinite(p.z) && p.z >= .1 && p.z <= 2 && Number.isFinite(p.w) && p.w >= .5 && p.w <= 5;
}

const plotX = (t, seconds) => 48 + 534 * t / seconds;
const plotY = value => 205 - value * 89;
export function diagram(svg, model, base, seconds) {
  const ns = 'http://www.w3.org/2000/svg';
  function add(name, attrs, text) {
    const e = document.createElementNS(ns, name);
    Object.entries(attrs).forEach(([k,v]) => e.setAttribute(k, v));
    if (text != null) e.textContent = text;
    svg.append(e);
  }
  const x = t => plotX(t, seconds), y = plotY;
  svg.replaceChildren();
  for (const value of [0, .5, 1, 1.5, 2]) {
    add('line',{x1:48,y1:y(value),x2:582,y2:y(value),class:value === 1 ? 'lab-target' : 'lab-grid'});
    add('text',{x:39,y:y(value)+4,'text-anchor':'end'},value);
  }
  for (let i = 0; i <= 5; i++) {
    const t = seconds * i / 5;
    add('text',{x:x(t),y:225,'text-anchor':'middle'},Number(t.toFixed(1)));
  }
  add('text',{x:48,y:20},'输出 y(t)');
  add('text',{x:582,y:249,'text-anchor':'end'},'时间 t / s');
  for (const [p, cls] of [[base,'lab-base'],[model,'lab-current']]) {
    const points = Array.from({length: 501}, (_, i) => {
      const t = seconds * i / 500;
      return x(t).toFixed(2) + ',' + y(responseAt(p, t)).toFixed(2);
    });
    add('polyline',{points:points.join(' '),class:cls,fill:'none','vector-effect':'non-scaling-stroke'});
  }
}

export function mountControlLab(host, ask) {
  const previous = loadValue(stateKey, {});
  let model = valid(previous?.model) ? {...previous.model} : {...initial};
  let base = valid(previous?.base) ? {...previous.base} : {...reference};
  host.className = 'control-lab';
  host.innerHTML = `
    <header class="lab-heading"><div><h2>二阶系统的阶跃响应</h2>
      <p class="lab-lead">保持自然频率不变，逐渐增大阻尼。超调量会怎么变？</p></div>
      <math class="lab-equation" aria-label="闭环传递函数">
        <mrow><mi>G</mi><mo stretchy="false">(</mo><mi>s</mi><mo stretchy="false">)</mo></mrow><mo>=</mo>
        <mfrac><msubsup><mi>ω</mi><mi>n</mi><mn>2</mn></msubsup>
          <mrow><msup><mi>s</mi><mn>2</mn></msup><mo>+</mo><mn>2</mn><mi>ζ</mi><msub><mi>ω</mi><mi>n</mi></msub><mi>s</mi><mo>+</mo><msubsup><mi>ω</mi><mi>n</mi><mn>2</mn></msubsup></mrow>
        </mfrac>
      </math>
    </header>
    <div class="lab-bench"><section class="lab-plot"><div class="lab-plot-head"><h3>单位阶跃响应</h3><label>观察时长 <select data-horizon><option value="5">5 秒</option><option value="10">10 秒</option><option value="20">20 秒</option><option value="40">40 秒</option></select></label></div>
      <div class="lab-chart">
        <svg data-plot viewBox="0 0 605 258" role="img" aria-label="单位阶跃响应对照图，可拖动时间线对比读数"></svg>
        <input type="range" data-probe aria-label="对比时刻（秒）" min="0" max="10" value="1.68" step=".01">
      </div>
      <div class="lab-sample">
        <output data-time></output>
        <div class="lab-legend"><span>当前 <b data-current></b></span><span>对照 <b data-reference></b></span></div>
      </div>
    <div class="lab-controls"><label>阻尼比 ζ <output data-z-value></output><input data-z type="range" min="0.1" max="2" step="0.05" aria-label="阻尼比"></label>
      <label>自然频率 ωₙ <output data-w-value></output><input data-w type="range" min="0.5" max="5" step="0.1" aria-label="自然频率"></label></div>
    <p class="lab-tip">拖动图上的竖线，比较同一时刻的输出。</p></section>
    <section class="lab-comparison"><table class="lab-readings"><caption>解析解读数</caption><thead><tr><th scope="col">观测量</th><th scope="col">当前</th><th scope="col">对照</th></tr></thead><tbody></tbody></table>
    <div class="lab-buttons"><button type="button" data-pin>将当前曲线设为对照</button><button type="button" data-reset>恢复初始参数</button></div>
    <p class="hint">从静止状态施加单位阶跃，稳态输出为 1。无振荡的曲线没有有限峰值时间。</p></section></div>
    <label class="lab-note">我的预测与观察<textarea rows="2" maxlength="800" placeholder="先记预测，调节后写下实际变化。"></textarea></label>
    <div class="lab-buttons"><button type="button" data-ask>带着参数问助教</button><button type="button" data-export>导出实验记录</button></div>`;
  const find = selector => host.querySelector(selector);
  const z = find('[data-z]'), w = find('[data-w]'), horizon = find('[data-horizon]'), note = find('textarea');
  horizon.value = [5,10,20,40].includes(previous?.seconds) ? previous.seconds : 10;
  note.value = typeof previous?.note === 'string' ? previous.note.slice(0,800) : '';
  function persist() { saveValue(stateKey,{model, base, seconds:Number(horizon.value), note:note.value}); }
  const params = p => `ζ = ${p.z.toFixed(2)}，ωₙ = ${p.w.toFixed(1)} rad/s`;
  function rows() {
    const a = readings(model), b = readings(base);
    const peak = n => n === null ? '无有限峰值' : n.toFixed(2) + ' 秒';
    const regime = z => z < 1 ? '欠阻尼' : z === 1 ? '临界阻尼' : '过阻尼';
    return [['模型参数',params(model),params(base)],['阻尼状态',regime(model.z),regime(base.z)],['超调量',a.overshoot.toFixed(1)+'%',b.overshoot.toFixed(1)+'%'],
      ['峰值时间',peak(a.peak),peak(b.peak)],['闭环极点',a.poles,b.poles]];
  }
  const probe = find('[data-probe]');
  const plot = find('[data-plot]');
  const cursor = document.createElementNS(plot.namespaceURI, 'g');
  const marker = (name, cls) => {
    const part = document.createElementNS(plot.namespaceURI, name);
    part.setAttribute('class', cls);
    cursor.append(part);
    return part;
  };
  const line = marker('line', 'lab-hairline');
  line.setAttribute('y1', 27);
  line.setAttribute('y2', 205);
  const pinned = marker('circle', 'lab-dot pinned');
  const current = marker('circle', 'lab-dot');
  const at = key => find('[data-' + key + ']');
  function compare() {
    const t = Number(probe.value);
    const a = responseAt(model, t), b = responseAt(base, t);
    cursor.setAttribute('transform', 'translate(' + plotX(t, Number(horizon.value)) + ' 0)');
    pinned.setAttribute('cy', plotY(b)); current.setAttribute('cy', plotY(a));
    at('time').textContent = t.toFixed(2) + ' s';
    at('current').textContent = a.toFixed(3);
    at('reference').textContent = b.toFixed(3);
    probe.setAttribute('aria-valuetext', t.toFixed(2) + ' 秒，当前 ' + a.toFixed(3) + '，对照 ' + b.toFixed(3));
  }
  probe.addEventListener('input', compare);
  function draw() {
    z.value = model.z; w.value = model.w;
    find('[data-z-value]').textContent = model.z.toFixed(2);
    find('[data-w-value]').textContent = model.w.toFixed(1) + ' rad/s';
    diagram(plot, model, base, Number(horizon.value));
    plot.append(cursor);
    probe.max = horizon.value;
    compare();
    find('tbody').replaceChildren(...rows().map(values => {
      const tr = document.createElement('tr');
      values.forEach((v,i) => {
        const td = document.createElement(i ? 'td' : 'th');
        if (!i) td.scope = 'row';
        td.textContent = v; tr.append(td);
      });
      return tr;
    }));
  }
  for (const input of [z,w,horizon]) input.addEventListener('input', () => {
    model = {z:Number(z.value), w:Number(w.value)}; draw(); persist();
  });
  find('[data-pin]').onclick = () => { base = {...model}; draw(); persist(); };
  find('[data-reset]').onclick = () => { model = {...initial}; base = {...reference}; horizon.value = 10; probe.value = '1.68'; draw(); persist(); };
  note.oninput = persist;
  find('[data-ask]').onclick = () => ask(`对于标准二阶系统的单位阶跃响应，当前参数为 ${params(model)}，对照参数为 ${params(base)}。请结合极点解释两条曲线的超调量和峰值时间。` +
    (note.value.trim() ? '\n我的观察：' + note.value.trim() : ''));
  find('[data-export]').onclick = () => {
    const md = ['# 二阶系统阶跃响应实验','',new Date().toLocaleString('zh-CN'),'',
      `标准二阶系统，零初始条件，单位阶跃。图示区间 0–${horizon.value} 秒。读数按解析解计算。`,'',
      '| 观测量 | 当前 | 对照 |','| --- | --- | --- |',...rows().map(row => '| '+row.join(' | ')+' |'),'',
      '## 我的预测与观察','',note.value.trim() || '（未填写）'];
    download(new Blob([md.join('\n')],{type:'text/markdown;charset=utf-8'}),'二阶系统实验记录.md');
  };
  draw();
}
