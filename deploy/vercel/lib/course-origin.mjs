import { authenticated, sandboxConfig, wakeCourse } from './course-sandbox.mjs';

export function courseEntry(role, wake = wakeCourse) {
  if (role !== 'student' && role !== 'teacher') throw new TypeError('Unknown course role');
  const originSetting = 'COURSE_' + role.toUpperCase() + '_ORIGIN';
  return async (request, response) => {
    response.setHeader('Cache-Control', 'private, no-store');
    response.setHeader('Referrer-Policy', 'no-referrer');
    if (request.method && !['GET', 'HEAD'].includes(request.method)) {
      response.statusCode = 405;
      response.setHeader('Allow', 'GET, HEAD');
      response.end();
      return;
    }
    let destination;
    try {
      let location = process.env[originSetting] || process.env.COURSE_ORIGIN;
      if (!location) {
        const config = sandboxConfig(process.env);
        if (!await authenticated(role, request.headers?.authorization, config)) {
          response.statusCode = 401;
          response.setHeader('Content-Type', 'text/plain; charset=utf-8');
          response.setHeader('WWW-Authenticate', 'Basic realm="course-' + role + '", charset="UTF-8"');
          response.end('请用课程' + (role === 'teacher' ? '教师' : '学生') + '账号登录。');
          return;
        }
        location = await wake(config);
      }
      // Reject extra URL components before URL normalization can discard them.
      if (!/^https:\/\/[^/?#@\\\s]+\/?$/i.test(location)) throw Error('Invalid course origin');
      destination = new URL('/' + role + '/', location);
      destination.search = new URL(request.url, 'http://localhost').search;
    } catch (error) {
      response.statusCode = 503;
      const stage = error.courseStage || 'course-origin';
      response.setHeader('X-Course-Status', stage);
      if (process.env.VERCEL) console.warn('Course entry', stage, error.upstreamStatus || '');
      response.setHeader('Retry-After', '15');
      response.setHeader('Content-Type', 'text/plain; charset=utf-8');
      response.end('课程服务暂未就绪，请稍后从这个入口重试。');
      return;
    }
    response.statusCode = 307;
    response.setHeader('Location', destination.href);
    response.end();
  };
}
