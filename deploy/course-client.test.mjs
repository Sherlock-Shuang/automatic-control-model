import assert from 'node:assert/strict';
import { test } from 'node:test';

let moduleIndex = 0;
const teacher = 'https://teacher.example.edu';
const replacement = number => ({
  url: 'https://worker-' + number + '.vercel.run/course-native',
  token: 'test-ticket-' + number,
  expires: Math.floor(Date.now() / 1000) + 180,
});

async function browser(t, dispatch, passwords = []) {
  const prompts = [];
  const document = {
    querySelector: () => ({content: 'teacher'}),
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
  for (const [name, value] of Object.entries({document, location: {origin: teacher}})) {
    const previous = Object.getOwnPropertyDescriptor(globalThis, name);
    Object.defineProperty(globalThis, name, {configurable: true, value});
    t.after(() => previous ? Object.defineProperty(globalThis, name, previous) : delete globalThis[name]);
  }
  let cookie;
  t.mock.method(globalThis, 'fetch', async (url, init) => {
    const entry = url === '/course-entry';
    assert.equal(init.credentials, entry ? 'same-origin' : 'omit');
    const headers = new Headers(init.headers);
    if (entry && cookie) headers.set('Cookie', cookie);
    const response = await dispatch({entry, url, init, headers});
    if (entry && response.headers.has('Set-Cookie')) cookie = response.headers.get('Set-Cookie').split(';')[0];
    return response;
  });
  const {courseFetch} = await import('./native/course-client.js?test=' + ++moduleIndex);
  return {courseFetch, prompts};
}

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
