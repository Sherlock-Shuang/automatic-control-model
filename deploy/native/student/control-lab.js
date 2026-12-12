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

// The entry to the lab shows the same step model, at a range of damping ratios.
export function previewStep(svg) {
  const add = (name, attrs) => {
    const e = document.createElementNS(svg.namespaceURI, name);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    svg.append(e);
  };
  const y = (z, x) => 81 - responseAt({z, w:2}, x / 29) * 46;
  add('path', {d:'M2 35H242', 'stroke-dasharray':'2 4', 'stroke-width':1, opacity:'.35'});
  for (let i = 12; i >= 0; --i) {
    const z = .13 + .074 * i;
    const points = Array.from({length:121}, (_, j) => (2+j*2) + ',' + y(z, j*2).toFixed(2));
    add('polyline', {points:points.join(' '), opacity:i ? .55-i*.027 : 1, 'stroke-width':i ? 1.1 : 1.85});
  }
  const peak = Math.PI * 29 / (2 * Math.sqrt(1 - .13**2));
  add('circle', {cx:peak+2, cy:y(.13,peak), r:3.7, fill:'currentColor', stroke:'white', 'stroke-width':1.4});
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

export function diagram(svg, model, base, seconds) {
  const ns = 'http://www.w3.org/2000/svg';
  function add(name, attrs, text) {
    const e = document.createElementNS(ns, name);
    Object.entries(attrs).forEach(([k,v]) => e.setAttribute(k, v));
    if (text != null) e.textContent = text;
    svg.append(e);
  }
  const x = t => 48 + 534 * t / seconds, y = value => 205 - value * 89;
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
    <h2>二阶系统的阶跃响应</h2>
    <p class="lab-lead">保持自然频率不变，逐渐增大阻尼。观察超调量怎样变化，再试试只改变自然频率。</p>
    <div class="lab-equation" aria-label="闭环传递函数">G(s) = ωₙ² / (s² + 2ζωₙs + ωₙ²)</div>
    <section class="lab-plot"><div class="lab-plot-head"><h3>单位阶跃响应</h3><label>观察时长 <select data-horizon><option value="5">5 秒</option><option value="10">10 秒</option><option value="20">20 秒</option><option value="40">40 秒</option></select></label></div>
      <svg data-plot viewBox="0 0 605 258" role="img" aria-label="单位阶跃响应对照图，曲线对应的读数列在图下方"></svg>
      <div class="lab-legend"><span>当前曲线</span><span>对照曲线</span></div>
    </section>
    <div class="lab-controls"><label>阻尼比 ζ <output data-z-value></output><input data-z type="range" min="0.1" max="2" step="0.05" aria-label="阻尼比"></label>
      <label>自然频率 ωₙ <output data-w-value></output><input data-w type="range" min="0.5" max="5" step="0.1" aria-label="自然频率"></label></div>
    <table class="lab-readings"><caption>解析解读数</caption><thead><tr><th scope="col">观测量</th><th scope="col">当前</th><th scope="col">对照</th></tr></thead><tbody></tbody></table>
    <div class="lab-buttons"><button type="button" data-pin>将当前曲线设为对照</button><button type="button" data-reset>恢复初始参数</button></div>
    <p class="hint">从静止状态施加单位阶跃，稳态输出为 1。无振荡的曲线没有有限峰值时间。</p>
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
  function draw() {
    z.value = model.z; w.value = model.w;
    find('[data-z-value]').textContent = model.z.toFixed(2);
    find('[data-w-value]').textContent = model.w.toFixed(1) + ' rad/s';
    diagram(find('[data-plot]'), model, base, Number(horizon.value));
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
  find('[data-reset]').onclick = () => { model = {...initial}; base = {...reference}; horizon.value = 10; draw(); persist(); };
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
