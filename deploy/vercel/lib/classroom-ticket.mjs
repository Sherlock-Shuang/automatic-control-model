import { createHmac, randomBytes, timingSafeEqual } from 'node:crypto';
import { authenticated, sandboxConfig, wakeCourse } from './course-sandbox.mjs';

const seconds = () => Math.floor(Date.now() / 1000);
const roles = new Set(['student', 'teacher']);

export function signingSecret(hash, purpose) {
  return createHmac('sha256', hash).update('course/' + purpose + '/v1').digest('hex');
}

export function signClaims(data, secret) {
  const body = Buffer.from(JSON.stringify(data)).toString('base64url');
  const signature = createHmac('sha256', secret).update(body).digest('base64url');
  return body + '.' + signature;
}

function readSession(value, secret) {
  if (!value || value.length > 1400) return null;
  const [body, mac, tail] = value.split('.');
  if (!body || !mac || tail !== undefined) return null;
  const expected = createHmac('sha256', secret).update(body).digest('base64url');
  const supplied = Buffer.from(mac);
  if (supplied.length !== expected.length || !timingSafeEqual(supplied, Buffer.from(expected))) return null;
  try { return JSON.parse(Buffer.from(body, 'base64url').toString('utf8')); }
  catch { return null; }
}

export function hasClassroomSession(headers, role, origin, hash) {
  const name = '__Host-course_' + role + '=';
  const cookie = (headers.cookie || '').split(';').map(s => s.trim()).find(s => s.startsWith(name));
  const claims = readSession(cookie?.slice(name.length), signingSecret(hash, 'browser-session'));
  return claims?.r === role && claims.a === origin && Number.isSafeInteger(claims.e) && claims.e > seconds();
}

export function classroomTicket(wake = wakeCourse) {
  return async (req, res) => {
    const reply = (status, data) => {
      res.statusCode = status;
      res.end(JSON.stringify(data));
    };
    res.setHeader('Content-Type', 'application/json; charset=utf-8');
    res.setHeader('Cache-Control', 'private, no-store');
    res.setHeader('Vary', 'Origin, Cookie, Authorization');
    if (req.method !== 'POST') { res.setHeader('Allow', 'POST'); return reply(405, {}); }
    const role = new URL(req.url, 'http://localhost').searchParams.get('role');
    if (!roles.has(role)) return reply(404, {});
    const ui = process.env['COURSE_NATIVE_' + role.toUpperCase() + '_ORIGIN'];
    if (!ui || !/^https:\/\/[a-z0-9-]+(?:\.[a-z0-9-]+)+$/i.test(ui)) return reply(503, {error:'课堂网址尚未配置。'});
    if (req.headers.origin !== ui) return reply(403, {error:'请从课程入口登录。'});
    try {
      const config = sandboxConfig(process.env);
      const hash = config.appEnv['COURSE_' + role.toUpperCase() + '_PASSWORD_HASH'];
      const secret = signingSecret(hash, 'browser-session');
      const cookie = '__Host-course_' + role;
      const now = seconds();
      if (!hasClassroomSession(req.headers, role, ui, hash)) {
        if (!await authenticated(role, req.headers.authorization, config)) return reply(401, {error:'请输入课程密码。'});
        const ticket = signClaims({r:role, a:ui, e:now+36000, n:randomBytes(12).toString('hex')}, secret);
        res.setHeader('Set-Cookie', cookie+'='+ticket+'; Secure; HttpOnly; SameSite=Strict; Path=/; Max-Age=36000');
      }
      const origin = new URL(await wake(config));
      if (origin.protocol !== 'https:' || !origin.hostname.endsWith('.vercel.run') || origin.origin+'/' !== origin.href) {
        throw Error('Unexpected worker address');
      }
      const expires = seconds() + 180;
      const token = signClaims({r:role, a:ui, e:expires}, signingSecret(hash, 'worker'));
      reply(200, {url:origin.origin+'/course-native', token, expires});
    } catch (err) {
      res.setHeader('Retry-After','5');
      console.warn('Classroom access', err?.courseStage || 'unavailable');
      reply(503, {error:'课堂计算服务正在启动，请稍后重试。'});
    }
  };
}
