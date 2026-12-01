import assert from 'node:assert/strict';
import { test } from 'node:test';
import bcrypt from './vercel/node_modules/bcryptjs/index.js';
import { classroomTicket, signClaims, signingSecret } from './vercel/lib/classroom-ticket.mjs';

test('role login, browser cookie and replacement worker', async () => {
  const student = 'https://student.example.edu', teacher = 'https://teacher.example.edu';
  const studentHash = await bcrypt.hash('student-test', 4);
  Object.assign(process.env, {COURSE_NATIVE_STUDENT_ORIGIN:student, COURSE_NATIVE_TEACHER_ORIGIN:teacher,
    COURSE_SANDBOX_ENABLED:'1', COURSE_SANDBOX_DRIVE:'test', COURSE_SANDBOX_REGION:'iad1',
    COURSE_SANDBOX_SNAPSHOT:'test', COURSE_STUDENT_PASSWORD_HASH:studentHash,
    COURSE_TEACHER_PASSWORD_HASH:await bcrypt.hash('teacher-test', 4)});
  let starts = 0;
  const handler = classroomTicket(async () => 'https://test-' + (++starts) + '.vercel.run');
  const call = async (options = {}) => {
    const {role='student', origin=student, cookie, authorization, method='POST'} = options;
    const response = {headers:{}, setHeader(k,v){this.headers[k]=v;}, end(s){this.body=JSON.parse(s);}};
    await handler({method,url:'/api/classroom?role='+role,headers:{origin,cookie,authorization}}, response);
    return response;
  };
  const basic = 'Basic ' + Buffer.from('student:student-test').toString('base64');
  assert.equal((await call({method:'GET'})).statusCode, 405);
  assert.equal((await call({authorization:basic, origin:teacher})).statusCode, 403);
  assert.equal((await call()).statusCode, 401);
  assert.equal((await call({role:'teacher',origin:teacher,authorization:basic})).statusCode, 401);
  assert.equal(starts, 0);
  const first = await call({authorization:basic});
  assert.equal(first.statusCode, 200);
  assert.match(first.headers['Set-Cookie'], /Secure; HttpOnly; SameSite=Strict; Path=\//);
  const cookie = first.headers['Set-Cookie'].split(';')[0];
  const later = await call({cookie});
  assert.equal(later.statusCode, 200);
  assert.notEqual(later.body.url, first.body.url);
  assert.equal((await call({role:'teacher',origin:teacher,cookie})).statusCode, 401);
  const expired = signClaims({a:student,r:'student',e:1},signingSecret(studentHash,'browser-session'));
  assert.equal((await call({cookie:'__Host-course_student='+expired})).statusCode,401);
});
