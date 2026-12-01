import { createHash } from 'node:crypto';
import { QueueClient } from '@vercel/queue';
import { stepGradingBatch } from './grading-worker.mjs';

const topic = 'course-grading';
const queue = new QueueClient({ region: process.env.COURSE_SANDBOX_REGION || 'iad1' });
const retentionSeconds = 7 * 24 * 60 * 60;

function messageFor(job, sequence) {
  const { taskId, batchId, action, generation } = job;
  if (typeof taskId !== 'string' || !taskId.trim() || Array.from(taskId).length > 120 ||
      typeof batchId !== 'string' || !batchId.length || batchId.length > 120 ||
      !['submit', 'retry'].includes(action) || !Number.isSafeInteger(generation) || generation < 0 ||
      !Number.isSafeInteger(sequence) || sequence < 0) {
    throw new Error('Invalid grading queue message');
  }
  // Only immutable routing identifiers belong in Queues. Uploaded work and grades stay on the Drive.
  return { taskId, batchId, action, generation, sequence };
}

async function publish(message, delaySeconds, send) {
  const idempotencyKey = createHash('sha256').update(JSON.stringify(message)).digest('hex');
  await send(topic, message, { idempotencyKey, retentionSeconds, delaySeconds });
}

export async function enqueueGradingBatch(job, send = queue.send) {
  await publish(messageFor(job, 0), 0, send);
}

export async function advanceGradingQueue(payload, step = stepGradingBatch, send = queue.send) {
  const message = messageFor(payload, payload.sequence);
  const { sequence, ...job } = message;
  const result = await step(job);
  if (result?.done === true) return;
  if (result?.done !== false) throw new Error('Invalid grading worker result');
  const delay = result.retryAfter ?? 0;
  if (!Number.isFinite(delay) || delay < 0) throw new Error('Invalid grading worker delay');
  // A push callback is acknowledged only after its successor is durably enqueued.
  // Redelivery after a lost acknowledgment publishes exactly the same successor key.
  await publish(messageFor(job, sequence + 1), Math.min(3600, Math.ceil(delay)), send);
}

export const gradingQueueCallback = queue.handleNodeCallback(
  message => advanceGradingQueue(message),
  {
    visibilityTimeoutSeconds: 300,
    retry: (_error, { deliveryCount }) => ({
      afterSeconds: Math.min(300, 5 * 2 ** Math.min(6, deliveryCount - 1))
    })
  }
);
