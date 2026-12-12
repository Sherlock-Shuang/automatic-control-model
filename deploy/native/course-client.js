// The page and drafts live in the browser. Each operation obtains the current private worker.
const role = document.querySelector('meta[name="course-role"]').content;
let access;
let connecting;
let connectedAt = -Infinity;
let pendingInvite;
let questionOrigin;
const questionWindow = 75000;
const delay = ms => new Promise(resolve => setTimeout(resolve, ms));
const inviteMessage = '请从项目组分享的' + (role === 'student' ? '学生' : '教师') + '试用链接进入。';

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

async function requestTicket(authorization, redeem = false, attempts = 4) {
  const headers = authorization ? {Authorization: authorization} : {};
  if (redeem) headers['X-Course-Session'] = 'redeem';
  for (let attempt = 0; attempt < attempts; attempt++) {
    try {
      const reply = await fetch('/course-entry', {method:'POST', credentials:'same-origin', cache:'no-store',
        redirect:'error', referrerPolicy:'no-referrer', keepalive:redeem, headers});
      if (![502,503,504].includes(reply.status)) {
        const item = reply.ok ? await reply.json() : reply.status === 401 ? await reply.json().catch(() => null) : null;
        return {reply, item};
      }
    } catch (error) {
      if (!(error instanceof TypeError)) throw error;
    }
    if (attempt + 1 < attempts) await delay(1500 * (attempt + 1));
  }
  throw new Error('暂时连接不上课程服务，请稍后重试。');
}

function containsInvite(hash) {
  return new URLSearchParams(hash?.slice(1)).has('invite');
}

export function coursePageURL() {
  const url = new URL(location.href);
  url.hash = url.hash.slice(1).split('&').filter(field => !new URLSearchParams(field).has('invite')).join('&');
  return url;
}

async function redeemInviteLink() {
  if (!containsInvite(location.hash)) return;
  const parts = new URLSearchParams(location.hash.slice(1));
  const invites = parts.getAll('invite');
  try {
    if (invites.length !== 1 || !/^[A-Za-z0-9_-]{43}$/.test(invites[0])) return;
    // Keeping the original invitation until exchange finishes lets an early reload resume it.
    pendingInvite = 'CourseInvite ' + invites[0];
    const {reply} = await requestTicket(pendingInvite, true);
    if (reply.ok || reply.status === 401) pendingInvite = undefined;
  } catch {
    // A temporary connection failure can be retried in memory on the first actual operation.
  } finally {
    if (new URLSearchParams(location.hash.slice(1)).get('invite') === invites[0]) {
      history.replaceState(history.state, '', coursePageURL());
    }
  }
}

const inviteReady = redeemInviteLink();
globalThis.addEventListener?.('hashchange', () => {
  if (containsInvite(location.hash)) location.reload();
});

async function obtainAccess(interactive = true) {
  await inviteReady;
  let authorization = pendingInvite;
  while (true) {
    const {reply, item} = await requestTicket(authorization, false, interactive ? 4 : 1);
    if (reply.status === 401) {
      if (!interactive) return undefined;
      if (item?.access === 'invite' || pendingInvite) {
        pendingInvite = undefined;
        throw new Error(inviteMessage);
      }
      const password = await passwordPrompt(authorization ? '密码不对，请重新输入。' : '');
      const bytes = new TextEncoder().encode(role + ':' + password);
      authorization = 'Basic ' + btoa(Array.from(bytes, b => String.fromCharCode(b)).join(''));
      continue;
    }
    if (!reply.ok) throw new Error('暂时连接不上课程服务，请稍后重试。');
    pendingInvite = undefined;
    const target = new URL(item.url);
    if (target.protocol !== 'https:' || !target.hostname.endsWith('.vercel.run') ||
        target.pathname !== '/course-native' || !item.token) throw new Error('课程服务地址无效。');
    return item;
  }
}

function rememberAccess(item) {
  if (item) { connectedAt = performance.now(); access = item; }
  return item;
}

function prepareTransport(item) {
  if (!item || !document.head || document.hidden) return item;
  // Only let the browser establish transport to the validated worker origin.
  // Neither the chat id, token nor draft content belongs in a resource hint.
  const origin = new URL(item.url).origin;
  if (questionOrigin?.href !== origin + '/') {
    questionOrigin?.remove();
    questionOrigin = document.createElement('link');
    questionOrigin.rel = 'preconnect';
    questionOrigin.crossOrigin = 'anonymous';
    questionOrigin.href = origin + '/';
    document.head.append(questionOrigin);
  }
  return item;
}

// Once per deliberate draft. Opening an empty page or leaving it idle never
// schedules a model request, sends a draft or installs a recurring keepalive.
export function prepareQuestionConnection() {
  if (role !== 'student' || connecting || document.hidden) return;
  if (access && access.expires > Date.now()/1000 + 12 && performance.now()-connectedAt < questionWindow) {
    prepareTransport(access);
    return;
  }
  connecting = obtainAccess(false).then(rememberAccess).then(prepareTransport).catch(() => undefined)
    .finally(() => { connecting = undefined; });
}

async function connect(force=false) {
  if (!force && access && access.expires > Date.now()/1000 + 12) return access;
  if (connecting) {
    const ticket = await connecting;
    if (ticket) return ticket;
  }
  connecting ??= obtainAccess().then(rememberAccess).finally(() => { connecting = undefined; });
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
  // A single user action can create a chat then post a question, or read an
  // assignment then upload. Use the connection we just established for that action.
  const question = method === 'POST' && /^\/student\/chats(?:\/[^/]+\/answer)?$/.test(path);
  const freshConnection = performance.now() - connectedAt < (question ? questionWindow : 15000);
  let ticket = await connect(!canReplay && !freshConnection);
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
