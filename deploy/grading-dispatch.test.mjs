import assert from 'node:assert/strict';
import { test } from 'node:test';
import { randomUUID } from 'node:crypto';
import bcrypt from './vercel/node_modules/bcryptjs/index.js';
import { signClaims,signingSecret } from './vercel/lib/classroom-ticket.mjs';
import { gradingDispatch } from './vercel/lib/grading-dispatch.mjs';

test('only a signed-in teacher gets an acceptance after durable enqueue', async () => {
  const ui = 'https://teacher.example.edu';
  const hash = await bcrypt.hash('teacher',4);
  const env = {COURSE_NATIVE_TEACHER_ORIGIN:ui, COURSE_SANDBOX_ENABLED:'1', COURSE_SANDBOX_DRIVE:'test',
    COURSE_SANDBOX_REGION:'iad1', COURSE_SANDBOX_SNAPSHOT:'test', COURSE_TEACHER_PASSWORD_HASH:hash,
    COURSE_STUDENT_PASSWORD_HASH:await bcrypt.hash('student',4)};
  const session=signClaims({r:'teacher',a:ui,e:Math.ceil(Date.now()/1000)+60},signingSecret(hash,'browser-session'));
  const headers={origin:ui,cookie:'__Host-course_teacher='+session,'content-type':'application/json'};
  const body={task_id:'中文作业',batch_id:randomUUID(),action:'submit',generation:0};
  const calls=[];
  const call=async(op,job)=>{calls.push(op);assert.equal(job.taskId,body.task_id);return {generation:0,finished:false};};
  const enqueue=async job=>{calls.push('send');assert.equal(job.batchId,body.batch_id);};
  const invoke=async(h=headers,opts={})=>{
    const res={setHeader(){},end(){}};
    await gradingDispatch({env,call,enqueue,...opts})({method:'POST',headers:h,body},res);
    return res.statusCode;
  };
  assert.equal(await invoke({...headers,origin:'https://student.example.edu'}),403);
  assert.equal(await invoke({...headers,cookie:''}),401);
  assert.deepEqual(calls,[]);
  assert.equal(await invoke(),202);
  assert.deepEqual(calls,['validate','send']);
  assert.equal(await invoke(headers,{enqueue:async()=>{throw Error('offline');}}),503);
});
