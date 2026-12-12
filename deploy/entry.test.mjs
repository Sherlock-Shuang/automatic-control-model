import assert from 'node:assert/strict';
import { test } from 'node:test';
import bcrypt from './vercel/node_modules/bcryptjs/index.js';
import student from './vercel/api/student.js';
import teacher from './vercel/api/teacher.js';
import { courseEntry } from './vercel/lib/course-origin.mjs';
import { protectedEndpoints, sandboxConfig, wakeCourse } from './vercel/lib/course-sandbox.mjs';

async function open(handler, url, request = {}) {
  const headers = new Map();
  const response = {
    setHeader(name, value) { headers.set(name, value); },
    end() {}
  };
  await handler({ url, ...request }, response);
  return { status: response.statusCode, headers };
}

function configureOrigins(t, settings) {
  for (const name of ['COURSE_ORIGIN', 'COURSE_STUDENT_ORIGIN', 'COURSE_TEACHER_ORIGIN']) {
    const old = process.env[name];
    t.after(() => old === undefined ? delete process.env[name] : process.env[name] = old);
    if (settings[name] === undefined) delete process.env[name];
    else process.env[name] = settings[name];
  }
}

test('legacy shared origin preserves course parameters on the correct role path', async t => {
  configureOrigins(t, { COURSE_ORIGIN: 'https://classroom.example.edu' });
  for (const [handler, role] of [[student, 'student'], [teacher, 'teacher']]) {
    const response = await open(handler, '/api/' + role + '?chat=sample&turn=1&source=S1');
    assert.equal(response.status, 307);
    assert.equal(response.headers.get('Location'), 'https://classroom.example.edu/' + role + '/?chat=sample&turn=1&source=S1');
    assert.match(response.headers.get('Cache-Control'), /no-store/);
  }
  for (const invalid of ['http://example.edu', 'https://example.edu/student', 'not-configured']) {
    process.env.COURSE_ORIGIN = invalid;
    assert.equal((await open(teacher, '/api/teacher')).status, 503);
  }
});

test('student and teacher links select their own deployment and preserve exact query strings', async t => {
  configureOrigins(t, {
    COURSE_ORIGIN: 'https://shared.example.edu',
    COURSE_STUDENT_ORIGIN: 'https://student.example.edu/',
    COURSE_TEACHER_ORIGIN: 'https://teacher.example.edu'
  });
  const cases = [
    [student, 'student', '?chat=a%2Bb&source=S1&turn=2&x=1&x=2'],
    [teacher, 'teacher', '?feedback_manage=abc_def&lesson=%E8%AF%BE%E5%A0%82']
  ];
  for (const [handler, role, query] of cases) {
    const result = await open(handler, '/api/' + role + query);
    assert.equal(result.status, 307);
    assert.equal(result.headers.get('Location'), 'https://' + role + '.example.edu/' + role + '/' + query);
  }
  delete process.env.COURSE_TEACHER_ORIGIN;
  const result = await open(teacher, '/teacher?feedback_manage=sample');
  assert.equal(result.headers.get('Location'), 'https://shared.example.edu/teacher/?feedback_manage=sample');
});

test('an invalid role origin fails on that role instead of sending its query elsewhere', async t => {
  configureOrigins(t, { COURSE_ORIGIN: 'https://shared.example.edu' });
  for (const invalid of ['http://teacher.example.edu', 'https://user:pass@teacher.example.edu',
    'https://@teacher.example.edu', 'https://teacher.example.edu/secret/..', 'https://teacher.example.edu?',
    'https://teacher.example.edu#fragment', 'https:\\\\teacher.example.edu', 'https://', 'bad']) {
    process.env.COURSE_TEACHER_ORIGIN = invalid;
    const result = await open(teacher, '/teacher?feedback_manage=sample');
    assert.equal(result.status, 503);
    assert.equal(result.headers.get('X-Course-Status'), 'course-origin');
    assert.equal(result.headers.has('Location'), false);
    assert.equal((await open(student, '/student')).headers.get('Location'), 'https://shared.example.edu/student/');
  }
});

const env = {
  VERCEL_ENV: 'production', COURSE_SANDBOX_ENABLED: '1', COURSE_SANDBOX_DRIVE: 'course-data',
  COURSE_SANDBOX_SNAPSHOT: 'snap_fixture', COURSE_SANDBOX_REGION: 'iad1',
  COURSE_STUDENT_PASSWORD_HASH: bcrypt.hashSync('student-test', 4),
  COURSE_TEACHER_PASSWORD_HASH: bcrypt.hashSync('teacher-test', 4)
};

test('only a signed-in user of the correct role can wake the production course', async t => {
  configureOrigins(t, { COURSE_STUDENT_ORIGIN: 'https://student.example.edu' });
  for (const [key, value] of Object.entries(env)) {
    const original = process.env[key];
    t.after(() => original === undefined ? delete process.env[key] : process.env[key] = original);
    process.env[key] = value;
  }
  let starts = 0;
  const handler = courseEntry('teacher', async () => { starts++; return 'https://fixture.vercel.run'; });
  const url = '/teacher?turn=1';
  for (const value of ['', 'teacher:incorrect', 'student:student-test']) {
    const response = await open(handler, url, { headers: { authorization: 'Basic ' + Buffer.from(value).toString('base64') } });
    assert.equal(response.status, 401);
  }
  assert.equal((await open(handler, url, { method: 'POST' })).status, 405);
  assert.equal(starts, 0);
  const auth = { headers: { authorization: 'Basic ' + Buffer.from('teacher:teacher-test').toString('base64') } };
  assert.equal((await open(handler, url, auth)).headers.get('Location'), 'https://fixture.vercel.run/teacher/?turn=1');
  assert.equal(starts, 1);
  process.env.VERCEL_ENV = 'preview';
  assert.equal((await open(handler, url, auth)).status, 503);
  assert.equal(starts, 1);
});

test('one writer, one public port and a single start despite concurrent requests', async () => {
  const config = sandboxConfig({ ...env, VERCEL_PROJECT_PRODUCTION_URL: 'course.example.edu' });
  const commands = [], uploads = [], calls = [];
  let checks = 0;
  const fixture = {
    loadBundle: async () => ({ bytes: Buffer.from('fixture bundle'), digest: '1234' }),
    ready: async () => ++checks > 1, sleep: async () => {},
    sdk: { getOrCreate: async opts => {
      calls.push(opts);
      if (calls.length === 1) throw Object.assign(Error('concurrent create'), { response: { status: 409 } });
      return { mounts: opts.mounts, tags: opts.tags, routes: [{ port: 8080 }], domain: () => 'https://fixture.vercel.run',
        currentSession: () => ({ sessionId: 'sbx_fixture' }),
        writeFiles: async files => uploads.push(files), runCommand: async command => commands.push(command) };
    } }
  };
  const results = await Promise.all([wakeCourse(config, fixture), wakeCourse(config, fixture)]);
  assert.deepEqual(results, ['https://fixture.vercel.run', 'https://fixture.vercel.run']);
  assert.equal(calls.length, 2);
  assert.equal(calls[0].name, calls[1].name);
  assert.equal(calls[1].persistent, false);
  assert.deepEqual(calls[1].source, {type:'snapshot',snapshotId:config.snapshot});
  assert.deepEqual(calls[1].ports, [8080]);
  assert.deepEqual(calls[1].mounts, { '/mnt/course-data': { mode: 'read-write', drive: 'course-data' } });
  assert.equal(uploads.length, 1);
  assert.equal(commands.length, 1);
  assert.equal(commands[0].detached, true);
  assert.equal(commands[0].env.COURSE_DATA_DIR, '/mnt/course-data');
  assert.equal(commands[0].env.COURSE_ENTRY_ORIGIN, 'https://course.example.edu');
  assert.equal(calls[1].env, undefined);
  assert.equal(commands[0].env.VERCEL_OIDC_TOKEN, undefined);
  await wakeCourse(config, fixture);
  assert.equal(commands.length, 1, 'refresh reuses the authenticated running proxy');
  await wakeCourse({ ...config, snapshot: 'snap_updated' }, fixture);
  assert.notEqual(calls.at(-1).name, calls[1].name, 'release changes when the runtime changes');
});

test('unexpected public port, missing volume or missing role password prevents startup', async () => {
  assert.throws(() => sandboxConfig({ ...env, COURSE_STUDENT_PASSWORD_HASH: '' }));
  for (const unsafe of [{ routes: [{ port: 8080 }, { port: 8000 }] }, { mounts: {} }]) {
    await assert.rejects(wakeCourse(sandboxConfig(env), {
      loadBundle: () => ({ bytes: Buffer.alloc(0), digest: 'abc' }),
      sdk: { getOrCreate: async opts => ({ ...opts, routes: [{ port: 8080 }], ...unsafe }) }
    }), error => error.courseStage === 'sandbox-mount-or-ports');
  }
});

test('broker renews activity on every admission, arms each run once and withholds a draining VM', async () => {
  const config = sandboxConfig({...env, COURSE_NATIVE_TEACHER_ORIGIN: 'https://teacher.example.edu'});
  let sessionId = 'sbx_first', state = 'ready';
  const armed = [], touched = [];
  const fixture = {
    loadBundle: async () => ({digest: 'idle-fixture'}),
    ready: async () => true,
    sdk: {getOrCreate: async opts => ({...opts, routes: [{port: 8080}], domain: () => 'https://example.vercel.run',
      currentSession: () => ({sessionId})})},
    schedule: async target => { armed.push(target.sessionId); },
    command: async (_origin, payload) => { touched.push(payload); return {state}; }
  };
  await wakeCourse(config, fixture);
  await wakeCourse(config, fixture);
  state = 'draining';
  await assert.rejects(wakeCourse(config, fixture), err => err.courseStage === 'sandbox-draining');
  sessionId = 'sbx_second';
  state = 'ready';
  await wakeCourse(config, fixture);
  assert.deepEqual(armed, ['sbx_first', 'sbx_second']);
  assert.deepEqual(touched.map(item => item.action), Array(4).fill('touch'));
});

test('readiness requires a role-specific authentication challenge on both public pages', async () => {
  function replies(teacherRealm, teacherStatus = 401) {
    return async (url, opts) => {
      assert.equal(opts.method, 'HEAD');
      assert.equal(opts.redirect, 'manual');
      const teacher = url.pathname === '/teacher/';
      return new Response(null, { status: teacher ? teacherStatus : 401,
        headers: { 'www-authenticate': 'Basic realm="' + (teacher ? teacherRealm : 'student') + '"' } });
    };
  }
  assert.equal(await protectedEndpoints('https://fixture.example', replies('teacher')), true);
  assert.equal(await protectedEndpoints('https://fixture.example', replies('Vercel')), false);
  assert.equal(await protectedEndpoints('https://fixture.example', replies('teacher', 200)), false);
});
test('the short model is limited to the existing DashScope classroom account', () => {
  const settings = { ...env, DASHSCOPE_API_KEY: 'inert-fixture', LOGIC_MODEL: 'qwen-max', VISION_MODEL:'fixture-vision' };
  const config = extra => sandboxConfig({...settings, ...extra}).appEnv;
  assert.equal(config({}).COURSE_SHORT_ANSWERS, '1');
  assert.equal(config({}).VISION_MODEL, 'fixture-vision');
  assert.equal(config({}).LOGIC_MODEL, 'qwen-max');
  assert.equal(config({COURSE_SHORT_ANSWERS:'0'}).COURSE_SHORT_ANSWERS, undefined);
  assert.equal(config({LOGIC_MODEL:'configured-other-model'}).COURSE_SHORT_ANSWERS, undefined);
  assert.equal(config({DASHSCOPE_API_KEY:undefined}).COURSE_SHORT_ANSWERS, undefined);
  assert.equal(config({OPENAI_BASE_URL:'https://other.example/v1', COURSE_SHORT_ANSWERS:'1'}).COURSE_SHORT_ANSWERS, undefined);
});
