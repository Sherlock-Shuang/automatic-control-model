import { sandboxConfig, wakeCourse } from './course-sandbox.mjs';
import { workerRequest } from './worker-request.mjs';

// The callback signs just this operation and its exact payload. Course passwords,
// session cookies and student files never pass through the queue.
export async function callGradingWorker(operation, job, {env=process.env, wake=wakeCourse, request=fetch} = {}) {
  const config = sandboxConfig(env);
  const origin = await wake(config);
  const response = await workerRequest(origin, operation, job, config.appEnv.COURSE_QUEUE_SECRET, request);
  if (!response.ok) {
    if ([404,409,422].includes(response.status)) {
      const result = await response.json();
      throw Object.assign(new Error(typeof result.detail === 'string' ? result.detail : '请检查批次和答卷上传状态。'),
                          {batchStatus:response.status});
    }
    throw new Error('Grading service temporarily unavailable (' + response.status + ')');
  }
  return response.json();
}

export async function stepGradingBatch(job) {
  const result = await callGradingWorker('step', job);
  if (typeof result.done !== 'boolean') throw new Error('Invalid grade step result');
  return result;
}
