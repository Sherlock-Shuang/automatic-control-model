import assert from 'node:assert/strict';
import { test } from 'node:test';
import { advanceGradingQueue, enqueueGradingBatch } from './vercel/lib/grading-queue.mjs';

const job = { taskId: '第一周', batchId: 'batch1', action: 'submit', generation: 0 };

test('only batch identifiers enter the queue and duplicate submissions share one publish key', async () => {
  const calls = [];
  const send = (...args) => calls.push(args);
  await enqueueGradingBatch({ ...job, filename: 'private.pdf', grade: 20 }, send);
  await enqueueGradingBatch(job, send);
  const [topic, body, options] = calls[0];
  assert.equal(topic, 'course-grading');
  assert.deepEqual(body, { ...job, sequence: 0 });
  assert.equal(options.delaySeconds, 0);
  assert.equal(options.retentionSeconds, 604800);
  assert.deepEqual(calls[0], calls[1]);
  await enqueueGradingBatch({ ...job, action: 'retry', generation: 1 }, send);
  assert.notEqual(options.idempotencyKey, calls[2][2].idempotencyKey);
});

test('each nonterminal transition durably publishes its successor before the current delivery can finish', async () => {
  const deliveries = [];
  const first = { ...job, sequence: 0 };
  const step = async received => {
    assert.deepEqual(received, job);
    return { done: false, retryAfter: 2.4 };
  };
  let loseResponse = true;
  const send = async (topic, body, options) => {
    deliveries.push({ topic, body, options });
    if (loseResponse) { loseResponse = false; throw Error('response lost after queue accepted successor'); }
  };
  await assert.rejects(advanceGradingQueue(first, step, send), /response lost/);
  await advanceGradingQueue(first, step, send);
  assert.deepEqual(deliveries[0], deliveries[1]);
  assert.equal(deliveries[0].body.sequence, 1);
  assert.equal(deliveries[0].options.delaySeconds, 3);
  await advanceGradingQueue(deliveries[0].body, step, send);
  assert.equal(deliveries[2].body.sequence, 2);
  assert.notEqual(deliveries[0].options.idempotencyKey, deliveries[2].options.idempotencyKey);
});

test('terminal jobs stop; unavailable workers remain eligible for queue redelivery', async () => {
  const message = { ...job, sequence: 34 };
  const unexpectedSend = () => assert.fail('unexpected publish');
  await advanceGradingQueue(message, async () => ({ done: true }), unexpectedSend);
  await assert.rejects(advanceGradingQueue(message, async () => { throw Error('worker restarting'); }, unexpectedSend), /restarting/);
  await assert.rejects(advanceGradingQueue(message, async () => ({}), unexpectedSend), /Invalid grading worker result/);
});
