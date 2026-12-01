import assert from 'node:assert/strict';
import { test } from 'node:test';
import { checkIdle } from './vercel/lib/idle-worker.mjs';
import { idleCommand } from './vercel/lib/worker-request.mjs';

const release = 'a'.repeat(24);
const target = {name: 'course-' + release, sessionId: 'sbx_original'};
const origin = 'https://sandbox-fixture.vercel.run';
const secret = 'private-test-value';
const claim = {state: 'draining', token: 'fixture-token-at-least-16', retry_after: 60};

function fixture() {
  const actions = [];
  const session = {sessionId: target.sessionId, status: 'running',
    domain: port => { assert.equal(port, 8080); return origin; },
    stop: async ({signal}) => { assert.ok(signal instanceof AbortSignal); actions.push('stop'); }
  };
  const sandbox = {persistent: false, tags: {release}, mounts: {'/mnt/course-data': {drive: 'class', mode: 'read-write'}},
    currentSession: () => session};
  const options = {
    sdk: {get: async ({name, resume, signal}) => {
      assert.equal(name, target.name);
      assert.equal(resume, false);
      assert.ok(signal instanceof AbortSignal);
      return sandbox;
    }},
    config: {drive: 'class', appEnv: {COURSE_QUEUE_SECRET: secret}},
    command: async (url, body, key) => {
      assert.equal(url, origin);
      assert.equal(key, secret);
      assert.equal(body.sessionId, target.sessionId);
      actions.push(body.action);
      if (body.action === 'cancel') assert.equal(body.token, claim.token);
      return claim;
    }
  };
  return {session, sandbox, options, actions};
}

test('expired or replaced sessions never start a VM or disturb the current one', async () => {
  for (const status of [404, 410]) {
    const {options, actions} = fixture();
    options.sdk.get = async ({resume}) => {
      assert.equal(resume, false);
      throw Object.assign(Error('missing'), {response: {status}});
    };
    assert.deepEqual(await checkIdle(target, options), {done: true});
    assert.deepEqual(actions, []);
  }
  for (const change of [
    f => { f.sandbox.currentSession = () => { throw Error('No active session. Run a command or call resume first.'); }; },
    f => { f.session.sessionId = 'sbx_other'; },
    f => { f.session.status = 'stopped'; }
  ]) {
    const f = fixture();
    change(f);
    assert.deepEqual(await checkIdle(target, f.options), {done: true});
    assert.deepEqual(f.actions, []);
  }
});

test('a booting VM and a busy classroom defer; a valid drain claim stops only the exact session', async () => {
  const f = fixture();
  f.session.status = 'pending';
  assert.deepEqual(await checkIdle(target, f.options), {done: false, retryAfter: 30});
  assert.deepEqual(f.actions, []);
  f.session.status = 'running';
  assert.deepEqual(await checkIdle(target, {...f.options, command: () => ({state: 'busy', retry_after: 73})}),
    {done: false, retryAfter: 73});
  assert.deepEqual(f.actions, []);
  assert.deepEqual(await checkIdle(target, f.options), {done: true});
  assert.deepEqual(f.actions, ['claim', 'stop']);
});

test('mismatched ownership or invalid drain claims cannot stop any VM', async () => {
  for (const change of [
    f => { f.sandbox.persistent = true; },
    f => { f.sandbox.tags.release = 'other'; },
    f => { f.sandbox.mounts['/mnt/course-data'].drive = 'other'; },
    f => { f.sandbox.mounts['/mnt/course-data'].mode = 'read-only'; }
  ]) {
    const f = fixture();
    change(f);
    await assert.rejects(checkIdle(target, f.options), /Unexpected course sandbox/);
    assert.deepEqual(f.actions, []);
  }
  for (const changes of [{token: ''}, {token: [claim.token]}, {retry_after: 5},
    {retry_after: undefined}, {retry_after: '60'}, {state: 'busy', retry_after: -1}]) {
    const f = fixture();
    f.options.command = () => ({...claim, ...changes});
    await assert.rejects(checkIdle(target, f.options), /Invalid idle claim/);
    assert.deepEqual(f.actions, []);
  }
});

test('definite stop denial releases admission, an ambiguous stop cannot admit new work', async () => {
  for (const status of [403, 429, 502, undefined]) {
    const f = fixture();
    f.session.stop = () => { f.actions.push('stop'); throw Object.assign(Error('stop failed'), {response: {status}}); };
    await assert.rejects(checkIdle(target, f.options), /stop failed/);
    assert.deepEqual(f.actions, [403, 429].includes(status) ? ['claim', 'stop', 'cancel'] : ['claim', 'stop']);
  }
});

test('an external worker address or denied claim cannot consume a stop', async () => {
  const f = fixture();
  f.session.domain = () => 'https://outside.example.edu';
  f.options.command = (url, body, key) => idleCommand(url, body, key, () => assert.fail('unexpected network'));
  await assert.rejects(checkIdle(target, f.options), /Unexpected course service origin/);
  f.session.domain = () => origin;
  f.options.command = (url, body, key) => idleCommand(url, body, key, () => new Response('', {status: 403}));
  await assert.rejects(checkIdle(target, f.options), /403/);
  assert.deepEqual(f.actions, []);
});
