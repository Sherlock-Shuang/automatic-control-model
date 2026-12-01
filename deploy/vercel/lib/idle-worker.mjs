import { Sandbox } from '@vercel/sandbox';
import { sandboxConfig } from './course-sandbox.mjs';
import { idleCommand } from './worker-request.mjs';

// Look up a single existing VM. A late delivery must neither boot the classroom nor stop its replacement.
export async function checkIdle({name, sessionId}, {sdk = Sandbox, config = sandboxConfig(process.env),
  command = idleCommand} = {}) {
  let sandbox;
  try {
    sandbox = await sdk.get({name, resume: false, signal: AbortSignal.timeout(12000)});
  } catch (error) {
    if ([404, 410].includes(error?.response?.status)) return {done: true};
    throw error;
  }
  let session;
  try { session = sandbox.currentSession(); }
  catch (error) {
    if (error.message.startsWith('No active session.')) return {done: true};
    throw error;
  }
  if (session.sessionId !== sessionId || ['stopping', 'stopped', 'aborted', 'failed'].includes(session.status)) {
    return {done: true};
  }
  if (session.status !== 'running') return {done: false, retryAfter: 30};
  const mount = sandbox.mounts?.['/mnt/course-data'];
  if (sandbox.persistent !== false || name !== 'course-' + sandbox.tags?.release ||
      mount?.drive !== config.drive || mount.mode !== 'read-write') throw Error('Unexpected course sandbox');
  const origin = session.domain(8080);
  const secret = config.appEnv.COURSE_QUEUE_SECRET;
  const state = await command(origin, {action: 'claim', sessionId}, secret);
  if (state.state === 'busy' && Number.isSafeInteger(state.retry_after) && state.retry_after > 0) {
    return {done: false, retryAfter: state.retry_after};
  }
  if (state.state !== 'draining' || typeof state.token !== 'string' || !/^[\w-]{16,64}$/.test(state.token) ||
      !Number.isSafeInteger(state.retry_after) || state.retry_after < 45) {
    throw Error('Invalid idle claim');
  }
  // This SDK call addresses the immutable session ID. If a timeout leaves the result unknown,
  // keep admission closed until the drain lease expires or the machine has actually stopped.
  try { await session.stop({signal: AbortSignal.timeout(20000)}); }
  catch (error) {
    if ([400, 401, 403, 429].includes(error?.response?.status)) {
      await command(origin, {action: 'cancel', sessionId, token: state.token}, secret);
    }
    throw error;
  }
  return {done: true};
}
