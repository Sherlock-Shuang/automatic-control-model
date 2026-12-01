// The page and drafts live in the browser. Each operation obtains the current private worker.
const role = document.querySelector('meta[name="course-role"]').content;
let access;
let connecting;
const delay = ms => new Promise(resolve => setTimeout(resolve, ms));

function passwordPrompt(message) {
  return new Promise((resolve, reject) => {
    const dialog = document.createElement('dialog');
    dialog.style.cssText = 'padding:32px;border:1px solid #d9d5cc;border-radius:16px;background:#fffcf6;color:#343631;max-width:340px;width:85%;box-shadow:0 12px 60px #242c332a';
    dialog.innerHTML = '<form><h2 style="margin:0;font:600 24px Georgia,serif"></h2><label style="display:block;margin:24px 0 8px">课程密码</label><input required aria-label="课程密码" type="password" autocomplete="current-password" style="box-sizing:border-box;width:100%;padding:12px;border:1px solid #bbc3c6;border-radius:7px;font-size:16px"><p role="alert" style="font-size:14px"></p><button style="padding:10px 20px;background:#365468;color:white;border:0;border-radius:7px;font-size:15px">登录</button></form>';
    dialog.querySelector('h2').textContent = role === 'student' ? '学生登录' : '教师登录';
    dialog.querySelector('p').textContent = message;
    document.body.append(dialog);
    const close = () => { dialog.close(); dialog.remove(); };
    dialog.addEventListener('cancel', event => {
      event.preventDefault();
      close();
      reject(new Error('登录后可以使用课程服务。'));
    });
    dialog.querySelector('form').onsubmit = event => {
      event.preventDefault();
      const value = dialog.querySelector('input').value;
      close();
      resolve(value);
    };
    dialog.showModal();
    dialog.querySelector('input').focus();
  });
}

async function requestTicket(basic) {
  const headers = basic ? {Authorization: basic} : {};
  for (let attempt = 0; attempt < 4; attempt++) {
    try {
      const reply = await fetch('/course-entry', {method:'POST', credentials:'same-origin', cache:'no-store', headers});
      if (![502,503,504].includes(reply.status)) {
        return {reply, item: reply.ok ? await reply.json() : null};
      }
    } catch (error) {
      if (!(error instanceof TypeError)) throw error;
    }
    if (attempt < 3) await delay(1500 * (attempt + 1));
  }
  throw new Error('暂时连接不上课程服务，请稍后重试。');
}

async function obtainAccess() {
  let basic;
  while (true) {
    const {reply, item} = await requestTicket(basic);
    if (reply.status === 401) {
      const password = await passwordPrompt(basic ? '密码不对，请重新输入。' : '');
      const bytes = new TextEncoder().encode(role + ':' + password);
      basic = 'Basic ' + btoa(Array.from(bytes, b => String.fromCharCode(b)).join(''));
      continue;
    }
    if (!reply.ok) throw new Error('暂时连接不上课程服务，请稍后重试。');
    const target = new URL(item.url);
    if (target.protocol !== 'https:' || !target.hostname.endsWith('.vercel.run') ||
        target.pathname !== '/course-native' || !item.token) throw new Error('课程服务地址无效。');
    return item;
  }
}

function connect(force=false) {
  if (!force && access && access.expires > Date.now()/1000 + 12) return Promise.resolve(access);
  connecting ??= obtainAccess().then(item => access = item).finally(() => { connecting = undefined; });
  return connecting;
}

export async function renewCourseLogin() {
  await connect(true);
}

export async function courseFetch(path, options={}) {
  if (typeof path !== 'string' || !path.startsWith('/' + role + '/') || path.includes('\\') ||
      new URL(path, location.origin).pathname.split('/')[1] !== role) throw new Error('课程接口路径无效。');
  const method = (options.method || 'GET').toUpperCase();
  const headers = new Headers(options.headers);
  const canReplay = ['GET','HEAD'].includes(method) ||
    (method === 'PUT' && /^\/teacher\/grading\/tasks\/[^/]+\/batches\/[\da-f-]{36}(?:\/files\/\d+)?$/i.test(path)) ||
    (method === 'POST' && headers.has('Idempotency-Key') &&
      /^\/teacher\/grading\/(grade_homework(_batch)?|upload_task(_with_files)?)(\?|$)/.test(path));
  let ticket = await connect(!canReplay);
  for (let attempt=0; attempt<2; attempt++) {
    headers.set('Authorization', 'Bearer ' + ticket.token);
    try {
      const response = await fetch(ticket.url + path, {...options, headers, mode:'cors', redirect:'error', credentials:'omit',
        cache:'no-store', referrerPolicy:'no-referrer'});
      // fetch resolves when headers arrive. A worker can stop in the middle of a
      // JSON grade or lookup; keep the read inside the same bounded retry.
      if (canReplay && response.ok && response.body && response.headers.get('Content-Type')?.startsWith('application/json')) {
        return new Response(await response.arrayBuffer(), response);
      }
      // Both signals are produced before the application accepts the operation.
      const refused = response.status === 401 ||
        (response.status === 503 && response.headers.get('X-Course-Draining') === '1');
      if (attempt || (!refused && !(canReplay && [502,503,504].includes(response.status)))) return response;
    } catch (error) {
      access = undefined;
      if (options.signal?.aborted || attempt || !canReplay) throw error;
    }
    access = undefined;
    ticket = await connect(true);
  }
}
