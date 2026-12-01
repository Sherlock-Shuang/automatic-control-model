import { hasClassroomSession } from './classroom-ticket.mjs';
import { sandboxConfig } from './course-sandbox.mjs';
import { callGradingWorker } from './grading-worker.mjs';
import { enqueueGradingBatch } from './grading-queue.mjs';

const uuid = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

export function gradingDispatch({call=callGradingWorker, enqueue=enqueueGradingBatch, env=process.env} = {}) {
  return async (req, res) => {
    const reply = (status, data) => {
      res.statusCode = status;
      res.end(JSON.stringify(data));
    };
    res.setHeader('Content-Type','application/json; charset=utf-8');
    res.setHeader('Cache-Control','private, no-store');
    if (req.method !== 'POST') { res.setHeader('Allow','POST'); return reply(405, {}); }
    const ui = env.COURSE_NATIVE_TEACHER_ORIGIN;
    if (!ui || req.headers.origin !== ui) return reply(403, {detail:'请从教师端提交批改。'});
    try {
      const hash = sandboxConfig(env).appEnv.COURSE_TEACHER_PASSWORD_HASH;
      if (!hasClassroomSession(req.headers, 'teacher', ui, hash)) return reply(401, {detail:'请重新登录教师端。'});
      if (!req.headers['content-type']?.toLowerCase().startsWith('application/json')) return reply(415, {});
      if (Number(req.headers['content-length']) > 4096) return reply(413, {});
      let body = req.body;
      if (typeof body === 'string' || Buffer.isBuffer(body)) {
        try { body = JSON.parse(body.toString()); } catch { return reply(400, {detail:'批次请求格式有误。'}); }
      }
      const {task_id:taskId, batch_id:batchId, action, generation} = body || {};
      if (typeof taskId !== 'string' || !taskId.trim() || Array.from(taskId).length > 120 ||
          typeof batchId !== 'string' || !uuid.test(batchId) || !['submit','retry'].includes(action) ||
          !Number.isSafeInteger(generation) || generation < 0 || (action === 'submit' && generation !== 0)) {
        return reply(422, {detail:'批次信息有误，请重新打开这次作业。'});
      }
      const job = {taskId,batchId,action,generation};
      const state = await call('validate',job);
      if (typeof state.finished !== 'boolean' || !Number.isSafeInteger(state.generation)) throw Error('Invalid batch state');
      if (!state.finished) await enqueue(job);
      return reply(202, {accepted:true, finished:state.finished, generation:state.generation});
    } catch (err) {
      if ([404,409,422].includes(err.batchStatus)) return reply(err.batchStatus,{detail:err.message});
      res.setHeader('Retry-After','5');
      console.warn('Grading dispatch unavailable', err.courseStage || err.name);
      return reply(503,{detail:'后台暂时未确认接收，请保留已上传的答卷并重新提交。'});
    }
  };
}
