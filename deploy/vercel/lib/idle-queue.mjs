import { createHmac, timingSafeEqual } from 'node:crypto';
import { QueueClient } from '@vercel/queue';

const queue = new QueueClient({ region: process.env.COURSE_SANDBOX_REGION || 'iad1' });
const topic = 'course-idle';
// Keep duplicate keys past the lifetime of a Hobby sandbox session.
const retentionSeconds = 2 * 60 * 60;

function messageFor({ name, sessionId } = {}, sequence) {
  if (typeof name !== 'string' || !/^course-[a-f0-9]{24}$/.test(name) || typeof sessionId !== 'string' ||
      !/^[A-Za-z0-9_-]{1,160}$/.test(sessionId) ||
      !Number.isSafeInteger(sequence) || sequence < 0) throw Error('Invalid idle check target');
  return { name, sessionId, sequence };
}

function sign(message, secret) {
  if (!secret) throw Error('Missing idle check signing key');
  return createHmac('sha256', secret).update('course/idle-check/v1\n')
    .update(JSON.stringify(message)).digest('hex');
}

async function publish(target, sequence, delaySeconds, send, secret) {
  if (!Number.isFinite(delaySeconds) || delaySeconds <= 0) throw Error('Invalid idle check delay');
  const message = messageFor(target, sequence);
  const signature = sign(message, secret);
  await send(topic, { ...message, signature }, {
    idempotencyKey: signature,
    retentionSeconds,
    delaySeconds: Math.min(3600, Math.ceil(delaySeconds))
  });
}

export async function scheduleIdleCheck(target, delaySeconds = 300, send = queue.send,
  secret = process.env.COURSE_TEACHER_PASSWORD_HASH) {
  await publish(target, 0, delaySeconds, send, secret);
}

async function inspectSession(target) {
  const { checkIdle } = await import('./idle-worker.mjs');
  return checkIdle(target);
}

export async function advanceIdleCheck(payload, check = inspectSession, send = queue.send,
  secret = process.env.COURSE_TEACHER_PASSWORD_HASH) {
  const message = messageFor(payload, payload?.sequence);
  const expected = sign(message, secret);
  if (typeof payload.signature !== 'string' || !/^[0-9a-f]{64}$/.test(payload.signature) ||
      !timingSafeEqual(Buffer.from(payload.signature, 'hex'), Buffer.from(expected, 'hex'))) {
    throw Error('Invalid idle check signature');
  }
  const { sequence, ...target } = message;
  const result = await check(target);
  if (result?.done === true) return;
  if (result?.done !== false) throw Error('Invalid idle check result');
  // A callback acknowledges this delivery only after publishing its unique successor.
  await publish(target, sequence + 1, result.retryAfter, send, secret);
}

export const idleQueueCallback = queue.handleNodeCallback(
  message => advanceIdleCheck(message),
  {
    visibilityTimeoutSeconds: 120,
    retry: (_error, { deliveryCount }) => ({
      afterSeconds: Math.min(120, 5 * 2 ** Math.min(5, deliveryCount - 1))
    })
  }
);
