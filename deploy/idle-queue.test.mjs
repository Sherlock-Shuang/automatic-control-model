import assert from 'node:assert/strict';
import { test } from 'node:test';
import { advanceIdleCheck, scheduleIdleCheck } from './vercel/lib/idle-queue.mjs';

const target = { name: 'course-' + 'a'.repeat(24), sessionId: 'sbx_first' };
const testKey = 'test-only-course-secret';
const unexpectedSend = () => assert.fail('unexpected publish');

async function firstDelivery() {
  let delivery;
  await scheduleIdleCheck(target, 300, (_topic, body) => { delivery = body; }, testKey);
  return delivery;
}

test('concurrent wakeups arm one timer per session, including a new run under the same sandbox name', async () => {
  const calls = [];
  const send = (...args) => calls.push(args);
  await Promise.all([
    scheduleIdleCheck({ ...target, origin: 'private', credentials: 'private' }, 300, send, testKey),
    scheduleIdleCheck(target, 300, send, testKey)
  ]);
  assert.deepEqual(calls[0], calls[1]);
  const [topic, body, options] = calls[0];
  assert.equal(topic, 'course-idle');
  assert.deepEqual(Object.keys(body).sort(), ['name', 'sequence', 'sessionId', 'signature']);
  assert.equal(body.sequence, 0);
  assert.equal(options.delaySeconds, 300);
  assert.ok(options.retentionSeconds > 45 * 60);
  await scheduleIdleCheck({ ...target, sessionId: 'sbx_second' }, 300, send, testKey);
  assert.notEqual(calls[2][2].idempotencyKey, options.idempotencyKey);
});

test('busy or recently used sessions rearm a single successor even after a lost queue acknowledgment', async () => {
  const message = await firstDelivery();
  const calls = [];
  const check = async received => {
    assert.deepEqual(received, target);
    return { done: false, retryAfter: 29.4 };
  };
  const send = (...args) => {
    calls.push(args);
    if (calls.length === 1) throw Error('lost response after publish');
  };
  await assert.rejects(advanceIdleCheck(message, check, send, testKey), /lost response/);
  await advanceIdleCheck(message, check, send, testKey);
  assert.deepEqual(calls[0], calls[1]);
  assert.equal(calls[0][1].sequence, 1);
  assert.equal(calls[0][2].delaySeconds, 30);
  await advanceIdleCheck(calls[0][1], check, send, testKey);
  assert.equal(calls[2][1].sequence, 2);
  assert.notEqual(calls[0][2].idempotencyKey, calls[2][2].idempotencyKey);
});

test('a stopped or stale session ends scheduling; temporary failures remain eligible for redelivery', async () => {
  const message = await firstDelivery();
  await advanceIdleCheck(message, () => ({ done: true }), unexpectedSend, testKey);
  await assert.rejects(advanceIdleCheck(message, () => { throw Error('unavailable'); }, unexpectedSend, testKey), /unavailable/);
  await assert.rejects(advanceIdleCheck(message, () => ({}), unexpectedSend, testKey), /result/);
  await assert.rejects(advanceIdleCheck(message, () => ({ done: false, retryAfter: 0 }), unexpectedSend, testKey), /delay/);
});

test('an unsigned, forged or altered delivery never inspects a sandbox', async () => {
  const message = await firstDelivery();
  const check = () => assert.fail('unexpected sandbox access');
  for (const changes of [{ signature: '' }, { signature: '0'.repeat(64) },
    { sequence: 1 }, { sessionId: 'sbx_second' }]) {
    await assert.rejects(advanceIdleCheck({ ...message, ...changes }, check, unexpectedSend, testKey), /signature/);
  }
  await assert.rejects(scheduleIdleCheck({ name: 'other', sessionId: 'test' }, 300, unexpectedSend, testKey), /target/);
});
