import assert from 'node:assert/strict';
import { test } from 'node:test';
import {displayNotation} from './native/course-math.js';

test('saved expressions render without editing the question, sources or code', () => {
  const legacy = '传递函数 [G_{cl}(s) = \\frac{N(s)}{D(s)}] 的 (D(s)) 与 (p_i) [S1]';
  assert.equal(displayNotation(legacy), '传递函数 $G_{cl}(s) = \\frac{N(s)}{D(s)}$ 的 $D(s)$ 与 $p_i$ [S1]');
  const line = '超调量Mp减小，M_p = exp(−πζ/√(1−ζ²)) [S1][V1]';
  const pretty = displayNotation(line);
  assert.equal(pretty,'超调量$M_p$减小，$M_p$ = $\\exp(-\\frac{\\pi\\zeta}{\\sqrt{1-\\zeta^2}})$ [S1][V1]');
  assert.equal(displayNotation(pretty),pretty);
  assert.match(displayNotation('σ_p% = exp(-πζ/√(1-ζ²)) × 100%'),/\\sigma_p\\%.*× 100%$/);
  assert.equal(displayNotation('ω_d、ω_n 和 t_p'), '$\\omega_d$、$\\omega_n$ 和 $t_p$');
  for (const plain of ['[S1] [V2] [P3] (LTI) (user_id) file_t_p.txt', 'https://test.local/t_p',
      '$$M_p = 1$$ 和 \\(ω_n\\)', '$M_p$ 和 \\[\\frac{1}{ζ}\\]', '\x60t_p\x60', '\x60\x60\x60js\nt_p\n\x60\x60\x60']) {
    assert.equal(displayNotation(plain),plain);
  }
  assert.doesNotMatch(displayNotation('exp(+πζ/√(1−ζ²))'),/\\frac/);
});

let moduleIndex = 0;
const teacher = 'https://teacher.example.edu';
const replacement = number => ({
  url: 'https://worker-' + number + '.vercel.run/course-native',
  token: 'test-ticket-' + number,
  expires: Math.floor(Date.now() / 1000) + 180,
});

async function browser(t, dispatch, passwords = [], initialUrl = teacher, existingCookie, role = 'teacher') {
  const prompts = [];
  const location = new URL(initialUrl);
  const history = {state: {tab:'grading'}, replaceState(state, _title, url) {
    assert.equal(state, this.state);
    location.href = url.href;
  }};
  const document = {
    querySelector: () => ({content: role}),
    body: {append() {}},
    createElement(tag) {
      assert.equal(tag, 'dialog');
      const input = {focus() {}}, title = {}, message = {}, form = {};
      return {
        style: {}, close() {}, remove() {}, addEventListener() {},
        querySelector: name => ({input, h2: title, p: message, form})[name],
        showModal() {
          assert.ok(passwords.length, 'unexpected password dialog');
          prompts.push([title.textContent, message.textContent]);
          input.value = passwords.shift();
          queueMicrotask(() => form.onsubmit({preventDefault() {}}));
        },
      };
    },
  };
  for (const [name, value] of Object.entries({document, location, history})) {
    const previous = Object.getOwnPropertyDescriptor(globalThis, name);
    Object.defineProperty(globalThis, name, {configurable: true, value});
    t.after(() => previous ? Object.defineProperty(globalThis, name, previous) : delete globalThis[name]);
  }
  let cookie = existingCookie;
  t.mock.method(globalThis, 'fetch', async (url, init) => {
    const entry = url === '/course-entry';
    assert.equal(init.credentials, entry ? 'same-origin' : 'omit');
    const headers = new Headers(init.headers);
    if (entry && cookie) headers.set('Cookie', cookie);
    const response = await dispatch({entry, url, init, headers});
    if (entry && response.headers.has('Set-Cookie')) cookie = response.headers.get('Set-Cookie').split(';')[0];
    return response;
  });
  const {courseFetch, coursePageURL, prepareQuestionConnection} = await import('./native/course-client.js?test=' + ++moduleIndex);
  return {courseFetch, coursePageURL, prepareQuestionConnection, prompts, location};
}

test('drafting and sending share one connection; a draft never reaches the worker', async t => {
  let release, entries=0, writes=0;
  const b=await browser(t, ({entry,init}) => {
    if (!entry) { writes++; assert.equal(init.method,'POST'); return Response.json({ok:true}); }
    entries++;
    return new Promise(resolve => { release=() => resolve(Response.json(replacement(1))); });
  }, [], 'https://student.example.edu', 'class=test', 'student');
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(entries,0);
  b.prepareQuestionConnection(); b.prepareQuestionConnection();
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(entries,1); assert.equal(writes,0);
  const sending=b.courseFetch('/student/chats',{method:'POST'});
  release();
  assert.ok((await sending).ok); assert.equal(entries,1); assert.equal(writes,1);
});

test('a failed silent connection leaves normal classroom access available', async t => {
  let entries=0;
  const b=await browser(t, ({entry}) => {
    if (!entry) return Response.json({});
    return ++entries===1 ? Response.json({}, {status:401}) : Response.json(replacement(2));
  }, [], 'https://student.example.edu', undefined, 'student');
  b.prepareQuestionConnection();
  assert.ok((await b.courseFetch('/student/chats',{method:'POST'})).ok);
  assert.equal(entries,2); assert.deepEqual(b.prompts,[]);
});

test('one active student draft reuses its ticket and prepares only the worker origin', async t => {
  let entries=0, now=0;
  const hints=[],writes=[];
  t.mock.method(performance, 'now', () => now);
  const b=await browser(t, ({entry,url}) => {
    if (entry) return Response.json(replacement(++entries));
    writes.push(url);
    return Response.json({ok:true});
  }, [], 'https://student.example.edu/?chat=private', 'class=test', 'student');
  globalThis.document.head={append:link=>hints.push([link.rel,link.href,link.crossOrigin])};
  globalThis.document.createElement=tag=>{assert.equal(tag,'link');return {remove(){}};};
  globalThis.document.hidden=true;
  b.prepareQuestionConnection();
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(entries,0);
  globalThis.document.hidden=false;
  b.prepareQuestionConnection();
  await new Promise(resolve=>setImmediate(resolve));
  b.prepareQuestionConnection();
  assert.deepEqual(hints,[['preconnect','https://worker-1.vercel.run/','anonymous']]);
  assert.deepEqual(writes,[]);
  now=42000;
  await b.courseFetch('/student/chats',{method:'POST'});
  assert.equal(entries,1);
  now=91000;
  b.prepareQuestionConnection();
  await new Promise(resolve=>setImmediate(resolve));
  await b.courseFetch('/student/chats/private/answer',{method:'POST'});
  assert.equal(entries,2);
  assert.equal(hints[1][1],'https://worker-2.vercel.run/');
  assert.equal(writes.length,2);
});

test('opening an invite establishes a cookie without waking a VM or exposing it in the share URL', async t => {
  const invite = 'x'.repeat(43);
  const calls = [];
  const {courseFetch, prompts, location} = await browser(t, ({entry, headers, init}) => {
    if (!entry) {
      assert.equal(headers.get('Authorization'), 'Bearer test-ticket-1');
      return Response.json({items:[]});
    }
    calls.push(headers.get('X-Course-Session'));
    if (headers.has('X-Course-Session')) {
      assert.equal(headers.get('Authorization'), 'CourseInvite ' + invite);
      assert.equal(init.redirect, 'error');
      return Response.json({authenticated:true}, {headers:{'Set-Cookie':'class=test; HttpOnly'}});
    }
    assert.equal(headers.get('Cookie'), 'class=test');
    assert.equal(headers.get('Authorization'), null);
    return Response.json(replacement(1));
  }, [], teacher + '/teacher/?chat=saved#invite=' + invite + '&feedback_manage=lesson');
  assert.deepEqual(calls, ['redeem']);
  assert.equal(location.href, teacher + '/teacher/?chat=saved#feedback_manage=lesson');
  assert.deepEqual(await (await courseFetch('/teacher/materials')).json(), {items:[]});
  assert.deepEqual(calls, ['redeem', null]);
  assert.deepEqual(prompts, []);
});

test('an uninvited or mistaken trial link receives role-specific guidance without a password form', async t => {
  const {courseFetch, prompts, location} = await browser(t, ({entry}) => {
    assert.ok(entry);
    return Response.json({access:'invite'}, {status:401});
  }, [], teacher + '/teacher/?chat=saved#invite=' + 'w'.repeat(43));
  assert.equal(location.href, teacher + '/teacher/?chat=saved');
  await assert.rejects(courseFetch('/teacher/materials'), /教师试用链接/);
  assert.deepEqual(prompts, []);
});

test('a slow invitation leaves navigation interactive while protected requests wait for its cookie', async t => {
  const gate = Promise.withResolvers();
  let protectedTickets = 0;
  const cleanURL = teacher + '/?chat=saved#feedback_manage=lesson';
  const {courseFetch, coursePageURL, location} = await browser(t, async ({entry, headers}) => {
    if (!entry) return Response.json({loaded:true});
    if (headers.has('X-Course-Session')) {
      await gate.promise;
      return Response.json({authenticated:true}, {headers:{'Set-Cookie':'class=test; HttpOnly'}});
    }
    protectedTickets++;
    assert.equal(headers.get('Cookie'), 'class=test');
    return Response.json(replacement(1));
  }, [], cleanURL+'&invite='+'q'.repeat(43));
  assert.equal(coursePageURL().href, cleanURL);
  const operation = courseFetch('/teacher/materials');
  assert.equal(protectedTickets, 0);
  gate.resolve();
  assert.equal((await operation).status, 200);
  assert.equal(location.href, cleanURL);
  assert.equal(protectedTickets, 1);
});

test('reopening the plain site with a cookie needs neither an invite nor a password', async t => {
  let calls = 0;
  const {courseFetch, prompts} = await browser(t, ({entry, headers}) => {
    calls++;
    if (!entry) return Response.json({ready:true});
    assert.equal(headers.get('Authorization'), null);
    assert.equal(headers.get('Cookie'), 'class=saved');
    return Response.json(replacement(1));
  }, [], teacher, 'class=saved');
  assert.equal(calls, 0);
  assert.deepEqual(await (await courseFetch('/teacher/materials')).json(), {ready:true});
  assert.deepEqual(prompts, []);
});

test('course password is sent only to the page origin; the cookie renews the next ticket', async t => {
  let issued = 0;
  const workers = [];
  const {courseFetch, prompts} = await browser(t, ({entry, headers}) => {
    if (!entry) {
      workers.push(headers.get('Authorization'));
      assert.equal(headers.get('Cookie'), null);
      return Response.json({});
    }
    if (!issued && !headers.has('Authorization')) return new Response(null, {status: 401});
    if (!issued) {
      assert.equal(headers.get('Authorization'), 'Basic ' + Buffer.from('teacher:课堂演示').toString('base64'));
      return Response.json({...replacement(++issued), expires: 1}, {headers:{'Set-Cookie':'class=test; HttpOnly'}});
    }
    assert.equal(headers.get('Cookie'), 'class=test');
    assert.equal(headers.get('Authorization'), null);
    return Response.json(replacement(++issued));
  }, ['课堂演示']);
  await courseFetch('/teacher/materials');
  await courseFetch('/teacher/materials');
  assert.deepEqual(prompts, [['教师登录', '']]);
  assert.deepEqual(workers, ['Bearer test-ticket-1', 'Bearer test-ticket-2']);
});

test('a read reconnects after worker loss even when ticket renewal briefly drops', async t => {
  let tickets = 0;
  const workers = [];
  t.mock.method(globalThis, 'setTimeout', callback => queueMicrotask(callback));
  const {courseFetch} = await browser(t, ({entry, url, headers}) => {
    if (entry) {
      if (++tickets === 2) throw new TypeError('entry connection reset');
      return Response.json(replacement(tickets));
    }
    workers.push(url);
    if (workers.length === 1) throw new TypeError('worker stopped');
    assert.equal(headers.get('Authorization'), 'Bearer test-ticket-3');
    return Response.json({ok:true});
  });
  assert.deepEqual(await (await courseFetch('/teacher/materials')).json(), {ok:true});
  assert.deepEqual(workers, [replacement(1).url + '/teacher/materials', replacement(3).url + '/teacher/materials']);
});

test('a 200 with an interrupted JSON body recovers through a fresh ticket', async t => {
  let issued = 0, reads = 0;
  const {courseFetch} = await browser(t, ({entry}) => {
    if (entry) return Response.json(replacement(++issued));
    if (++reads === 1) {
      const interrupted = new ReadableStream({start(controller) {controller.error(new TypeError('socket closed'));}});
      return new Response(interrupted, {status:200, headers:{'Content-Type':'application/json; charset=utf-8'}});
    }
    return Response.json({reports:['latest']});
  });
  assert.deepEqual(await (await courseFetch('/teacher/grading/reports')).json(), {reports:['latest']});
  assert.equal(reads, 2);
  assert.equal(issued, 2);
});

test('an expired worker ticket is renewed once; explicit abort never replays', async t => {
  let issued = 0, reads = 0;
  const aborted = new AbortController();
  const {courseFetch} = await browser(t, ({entry, init}) => {
    if (entry) return Response.json(replacement(++issued));
    if (++reads === 1) return new Response(null, {status:401});
    if (init.signal) {
      aborted.abort();
      throw new DOMException('Request cancelled', 'AbortError');
    }
    return Response.json({ok:true});
  });
  assert.deepEqual(await (await courseFetch('/teacher/materials')).json(), {ok:true});
  await assert.rejects(courseFetch('/teacher/materials', {signal:aborted.signal}), {name:'AbortError'});
  assert.equal(issued, 2);
  assert.equal(reads, 3);
});

test('losing the reply to a classroom mutation does not submit it twice', async t => {
  let issued = 0, writes = 0;
  const {courseFetch} = await browser(t, ({entry, init}) => {
    if (entry) return Response.json(replacement(++issued));
    writes++;
    assert.equal(init.body, '{"lesson_id":"sample"}');
    throw new TypeError('connection closed after accepting the write');
  });
  await assert.rejects(courseFetch('/teacher/lesson/close', {method:'POST', body:'{"lesson_id":"sample"}',
    headers:{'Idempotency-Key':'a-header-alone-cannot-make-this-safe'}}), /connection closed/);
  assert.equal(writes, 1);
});

test('consecutive writes can share a fresh connection; later writes renew before submission', async t => {
  let now = 0, issued = 0;
  const received = [];
  t.mock.method(performance, 'now', () => now);
  const {courseFetch} = await browser(t, ({entry, headers}) => {
    if (entry) return Response.json(replacement(++issued));
    received.push(headers.get('Authorization'));
    return Response.json({ok: true});
  });
  await courseFetch('/teacher/lesson/close', {method:'POST'});
  now += 1000;
  await courseFetch('/teacher/lesson/close', {method:'POST'});
  now += 16000;
  await courseFetch('/teacher/lesson/close', {method:'POST'});
  assert.deepEqual(received, ['Bearer test-ticket-1', 'Bearer test-ticket-1', 'Bearer test-ticket-2']);
});

test('a confirmed idle gate rejection reconnects a write that never reached the app', async t => {
  let issued = 0, accepted = 0;
  const {courseFetch} = await browser(t, ({entry, headers}) => {
    if (entry) return Response.json(replacement(++issued));
    if (headers.get('Authorization') === 'Bearer test-ticket-1') {
      return new Response(null, {status: 503, headers: {'X-Course-Draining': '1'}});
    }
    accepted++;
    return Response.json({accepted: true});
  });
  assert.deepEqual(await (await courseFetch('/teacher/lesson/close', {method: 'POST'})).json(), {accepted: true});
  assert.equal(accepted, 1);
  assert.equal(issued, 2);
});

test('replacement worker receives exactly the same grading key, file and task', async t => {
  let issued = 0;
  const keys = [];
  const {courseFetch} = await browser(t, async ({entry, url, init, headers}) => {
    if (entry) return Response.json(replacement(++issued));
    keys.push(headers.get('Idempotency-Key'));
    const form = await new Request(url, init).formData();
    assert.equal(form.get('task_id'), 'quiz');
    assert.equal(form.get('files').name, 'quiz.png');
    assert.equal(await form.get('files').text(), 'sample');
    if (keys.length === 1) throw new TypeError('worker reset');
    return Response.json({report_id:'same-report'});
  });
  const body = new FormData();
  body.set('task_id', 'quiz');
  body.set('files', new Blob(['sample']), 'quiz.png');
  const response = await courseFetch('/teacher/grading/grade_homework_batch', {method:'POST', body,
    headers:{'Idempotency-Key':'quiz-file-retry'}});
  assert.deepEqual(await response.json(), {report_id:'same-report'});
  assert.deepEqual(keys, ['quiz-file-retry', 'quiz-file-retry']);
  assert.equal(issued, 2);
});
