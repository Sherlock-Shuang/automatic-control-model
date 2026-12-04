import assert from 'node:assert/strict';
import { randomBytes } from 'node:crypto';
import { test } from 'node:test';
import bcrypt from './vercel/node_modules/bcryptjs/index.js';
import { classroomTicket, signClaims, signingSecret } from './vercel/lib/classroom-ticket.mjs';

const student = 'https://student.example.edu', teacher = 'https://teacher.example.edu';

function checkLifetime(setCookie, seconds, issued) {
  assert.ok(setCookie.endsWith('Max-Age=' + seconds));
  const body = setCookie.split('=')[1].split('.')[0];
  const {e} = JSON.parse(Buffer.from(body, 'base64url'));
  assert.ok(e >= issued + seconds && e <= Math.floor(Date.now()/1000) + seconds);
}

async function classroom(t, overrides = {}) {
  const studentHash = await bcrypt.hash('student-test', 4);
  const env = {COURSE_NATIVE_STUDENT_ORIGIN:student, COURSE_NATIVE_TEACHER_ORIGIN:teacher,
    COURSE_SANDBOX_ENABLED:'1', COURSE_SANDBOX_DRIVE:'test', COURSE_SANDBOX_REGION:'iad1',
    COURSE_SANDBOX_SNAPSHOT:'test', COURSE_STUDENT_PASSWORD_HASH:studentHash,
    COURSE_TEACHER_PASSWORD_HASH:await bcrypt.hash('teacher-test', 4), COURSE_TRIAL_INVITES:'0', ...overrides};
  for (const [key, value] of Object.entries(env)) {
    const previous = process.env[key];
    t.after(() => previous === undefined ? delete process.env[key] : process.env[key] = previous);
    process.env[key] = value;
  }
  let starts = 0;
  const handler = classroomTicket(async () => 'https://test-' + (++starts) + '.vercel.run');
  const call = async (options = {}) => {
    const {role='student', origin=student, cookie, authorization, method='POST', session} = options;
    const response = {headers:{}, setHeader(k,v){this.headers[k]=v;}, end(s){this.body=JSON.parse(s);}};
    await handler({method,url:'/api/classroom?role='+role,headers:{origin,cookie,authorization,'x-course-session':session}}, response);
    return response;
  };
  return {call, studentHash, starts: () => starts};
}

test('role login, browser cookie and replacement worker', async t => {
  const {call, starts, studentHash} = await classroom(t);
  const basic = 'Basic ' + Buffer.from('student:student-test').toString('base64');
  assert.equal((await call({method:'GET'})).statusCode, 405);
  assert.equal((await call({authorization:basic, origin:teacher})).statusCode, 403);
  assert.equal((await call()).statusCode, 401);
  assert.equal((await call({role:'teacher',origin:teacher,authorization:basic})).statusCode, 401);
  assert.equal(starts(), 0);
  const issued = Math.floor(Date.now()/1000);
  const first = await call({authorization:basic});
  assert.equal(first.statusCode, 200);
  assert.match(first.headers['Set-Cookie'], /Secure; HttpOnly; SameSite=Strict; Path=\//);
  checkLifetime(first.headers['Set-Cookie'], 10 * 3600, issued);
  const cookie = first.headers['Set-Cookie'].split(';')[0];
  const later = await call({cookie});
  assert.equal(later.statusCode, 200);
  assert.notEqual(later.body.url, first.body.url);
  assert.equal((await call({role:'teacher',origin:teacher,cookie})).statusCode, 401);
  const expired = signClaims({a:student,r:'student',e:1},signingSecret(studentHash,'browser-session'));
  assert.equal((await call({cookie:'__Host-course_student='+expired})).statusCode,401);
});

test('role-specific trial links sign in once and then use the existing classroom session', async t => {
  const studentKey = randomBytes(32).toString('base64url');
  const teacherKey = randomBytes(32).toString('base64url');
  const {call, starts, studentHash} = await classroom(t, {COURSE_TRIAL_INVITES:'1',
    COURSE_STUDENT_INVITE_TOKEN:studentKey, COURSE_TEACHER_INVITE_TOKEN:teacherKey});
  for (const authorization of [undefined, 'Basic ' + Buffer.from('student:student-test').toString('base64'),
    'CourseInvite wrong', 'CourseInvite ' + teacherKey, 'CourseInvite ' + studentKey + 'x']) {
    const denied = await call({authorization});
    assert.equal(denied.statusCode, 401);
    assert.equal(denied.body.access, 'invite');
    assert.ok(!denied.headers['Set-Cookie'] && !denied.body.token);
  }
  assert.equal((await call({origin:teacher, authorization:'CourseInvite ' + studentKey})).statusCode, 403);
  assert.equal(starts(), 0);
  for (const [role, origin, key, otherRole, otherOrigin] of [
    ['student', student, studentKey, 'teacher', teacher], ['teacher', teacher, teacherKey, 'student', student]
  ]) {
    const issued = Math.floor(Date.now()/1000);
    const grant = await call({role,origin,authorization:'CourseInvite ' + key});
    assert.equal(grant.statusCode, 200);
    assert.ok(!JSON.stringify(grant).includes(key));
    assert.match(grant.headers['Set-Cookie'], /Secure; HttpOnly; SameSite=Strict/);
    checkLifetime(grant.headers['Set-Cookie'], 30 * 24 * 3600, issued);
    assert.ok(grant.body.expires >= issued + 180 && grant.body.expires <= Math.floor(Date.now()/1000) + 180);
    const cookie = grant.headers['Set-Cookie'].split(';')[0];
    assert.equal((await call({role,origin,cookie})).statusCode, 200);
    assert.equal((await call({role:otherRole,origin:otherOrigin,cookie})).statusCode, 401);
  }
  assert.equal(starts(), 4);
  const redeem = await call({authorization:'CourseInvite ' + studentKey, session:'redeem'});
  assert.equal(redeem.statusCode, 200);
  assert.deepEqual(redeem.body, {authenticated:true});
  assert.ok(redeem.headers['Set-Cookie']);
  assert.equal((await call({session:'redeem'})).statusCode, 401);
  assert.equal(starts(), 4);
  const existing = signClaims({a:student,r:'student',e:Math.floor(Date.now()/1000)+300}, signingSecret(studentHash,'browser-session'));
  assert.equal((await call({cookie:'__Host-course_student='+existing})).statusCode, 200);
  const issued = Math.floor(Date.now()/1000);
  const upgraded = await call({cookie:'__Host-course_student='+existing, authorization:'CourseInvite ' + studentKey, session:'redeem'});
  checkLifetime(upgraded.headers['Set-Cookie'], 30 * 24 * 3600, issued);
  for (const value of ['', 'malformed', teacherKey]) {
    process.env.COURSE_STUDENT_INVITE_TOKEN = value;
    assert.equal((await call({authorization:'CourseInvite ' + value})).statusCode, 401);
  }
  assert.equal(starts(), 5);
});
