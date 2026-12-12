import { createHash, createHmac, randomUUID } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import { join } from 'node:path';
import { setTimeout as wait } from 'node:timers/promises';
import bcrypt from 'bcryptjs';
import { Sandbox } from '@vercel/sandbox';
import { scheduleIdleCheck } from './idle-queue.mjs';
import { idleCommand } from './worker-request.mjs';

const PORT = 8080;
const DRIVE_PATH = '/mnt/course-data';
const APP_PATH = '/vercel/sandbox/course';
const BCRYPT = /^\$2[aby]\$(?:0[4-9]|[12]\d|3[01])\$[./A-Za-z0-9]{53}$/;
const settings = ['COURSE_STUDENT_PASSWORD_HASH', 'COURSE_TEACHER_PASSWORD_HASH', 'COURSE_ANSWER_MODE',
  'OPENAI_API_KEY', 'DASHSCOPE_API_KEY', 'OPENAI_BASE_URL', 'LOGIC_MODEL', 'VISION_MODEL'];
let bundlePromise;

function stopped(stage, status) {
  return Object.assign(new Error('Course sandbox is unavailable'), { courseStage: stage, upstreamStatus: status });
}

export function sandboxConfig(env) {
  if (env.COURSE_SANDBOX_ENABLED !== '1' || (env.VERCEL_ENV && env.VERCEL_ENV !== 'production')) {
    throw stopped('sandbox-disabled');
  }
  const drive = env.COURSE_SANDBOX_DRIVE;
  const region = env.COURSE_SANDBOX_REGION;
  const snapshot = env.COURSE_SANDBOX_SNAPSHOT;
  if (!/^[a-z0-9][a-z0-9-]{0,62}$/.test(drive || '') || !/^[a-z]{3}\d$/.test(region || '') ||
      !/^[A-Za-z0-9_-]{1,160}$/.test(snapshot || '') ||
      !BCRYPT.test(env.COURSE_STUDENT_PASSWORD_HASH || '') || !BCRYPT.test(env.COURSE_TEACHER_PASSWORD_HASH || '') ||
      env.COURSE_STUDENT_PASSWORD_HASH === env.COURSE_TEACHER_PASSWORD_HASH) {
    throw stopped('sandbox-settings');
  }
  const appEnv = Object.fromEntries(settings.filter(key => env[key]).map(key => [key, env[key]]));
  // Do not change the user's configured vision, grading or detailed answer models.
  const originalEndpoint = !env.OPENAI_BASE_URL ||
    /^https:\/\/dashscope\.aliyuncs\.com\/compatible-mode\/v1\/?$/.test(env.OPENAI_BASE_URL);
  if (originalEndpoint && env.DASHSCOPE_API_KEY &&
      (env.COURSE_SHORT_ANSWERS === '1' ||
       (env.COURSE_SHORT_ANSWERS === undefined && ['qwen-long','qwen-max'].includes(env.LOGIC_MODEL || 'qwen-long')))) {
    appEnv.COURSE_SHORT_ANSWERS = '1';
  }
  if (env.COURSE_NATIVE_TEACHER_ORIGIN) {
    appEnv.COURSE_QUEUE_SECRET = createHmac('sha256', appEnv.COURSE_TEACHER_PASSWORD_HASH)
      .update('course/grading-queue/v1').digest('hex');
  }
  for (const role of ['STUDENT', 'TEACHER']) {
    const ui = env['COURSE_NATIVE_' + role + '_ORIGIN'];
    if (!ui) continue;
    if (!/^https:\/\/[a-z0-9-]+(?:\.[a-z0-9-]+)+$/i.test(ui)) throw stopped('native-origin');
    appEnv['COURSE_NATIVE_' + role + '_ORIGIN'] = ui;
    appEnv['COURSE_NATIVE_' + role + '_SECRET'] = createHmac('sha256', appEnv['COURSE_' + role + '_PASSWORD_HASH'])
      .update('course/worker/v1').digest('hex');
  }
  // The Sandbox hostname belongs to one run. Bookmarks must pass through the production entry.
  const productionHost = env.VERCEL_PROJECT_PRODUCTION_URL;
  if (productionHost && /^[a-z0-9-]+(?:\.[a-z0-9-]+)+$/i.test(productionHost)) {
    appEnv.COURSE_ENTRY_ORIGIN = 'https://' + productionHost;
  }
  return { drive, region, snapshot, appEnv };
}

export async function authenticated(role, authorization, config) {
  if (typeof authorization !== 'string' || authorization.length > 1024 || !authorization.startsWith('Basic ')) return false;
  const value = Buffer.from(authorization.slice(6), 'base64').toString('utf8');
  const split = value.indexOf(':');
  if (split < 0 || value.slice(0, split) !== role) return false;
  return bcrypt.compare(value.slice(split + 1), config.appEnv['COURSE_' + role.toUpperCase() + '_PASSWORD_HASH']);
}

export async function readCourseBundle() {
  // Use the function root. includeFiles packages this file on the server only.
  bundlePromise ??= readFile(join(process.cwd(), 'private', 'course-code.tar.gz')).then(bytes => {
    if (bytes.length < 10 || bytes[0] !== 0x1f || bytes[1] !== 0x8b) throw Error('Invalid course bundle');
    return { bytes, digest: createHash('sha256').update(bytes).digest('hex') };
  }).catch(() => { bundlePromise = undefined; throw stopped('course-bundle'); });
  return bundlePromise;
}

// A VM may receive parallel startup requests from different Vercel instances.
// Every contender uploads to its own temp file. flock lets exactly one extract
// the release and supervise the services, and the OS releases it after a crash.
const launch = `set -eu
archive="$1"
release="$2"
app="$3"
exec 9>/tmp/course-start.lock
if ! flock -n 9; then rm -f -- "$archive"; exit 0; fi
trap 'rm -f -- "$archive"' EXIT
if ! mountpoint -q /mnt/course-data; then exit 1; fi
if [ "$(cat "$app/.course-release" 2>/dev/null || true)" != "$release" ]; then
  mkdir -p "$app"
  tar -xzf "$archive" -C "$app"
  printf '%s' "$release" > "$app/.course-release"
fi
rm -f -- "$archive"
cd "$app"
exec bash deploy/sandbox/start.sh`;

export async function protectedEndpoints(origin, request = fetch) {
  const replies = await Promise.all(['student', 'teacher'].map(async role => {
    try {
      const reply = await request(new URL('/' + role + '/', origin), {
        method: 'HEAD', redirect: 'manual', signal: AbortSignal.timeout(3500)
      });
      return reply.status === 401 && reply.headers.get('www-authenticate')?.toLowerCase()
        .includes('basic realm="' + role + '"');
    } catch { return false; }
  }));
  return replies.every(Boolean);
}

const starting = new Map();
// Most requests share the same broker process. Other processes use the Queue's session-specific deduplication key.
let armedSession;

export async function wakeCourse(config, { sdk = Sandbox, loadBundle = readCourseBundle,
  ready = protectedEndpoints, sleep = wait, command = idleCommand, schedule = scheduleIdleCheck } = {}) {
  const bundle = await loadBundle();
  // Immutable VM identity also rotates on credential or runtime changes.
  const version = createHash('sha256').update(JSON.stringify([config, bundle.digest, 'drive-only'])).digest('hex').slice(0, 24);
  const name = 'course-' + version;
  if (!starting.has(name)) {
    const boot = async () => {
      // Boot from the dependency snapshot each time. The mounted Drive owns all
      // classroom state, so stopping a release never needs a second copy of its system disk.
      const opts = { name, resume: true, persistent: false, region: config.region, ports: [PORT],
        timeout: 45 * 60 * 1000, source: { type: 'snapshot', snapshotId: config.snapshot },
        mounts: { [DRIVE_PATH]: { drive: config.drive, mode: 'read-write' } }, tags: { release: version } };
      let sandbox;
      for (let attempt = 0; attempt < 5; attempt++) {
        try { sandbox = await sdk.getOrCreate(opts); break; }
        catch (error) {
          // getOrCreate is a get followed by create. A concurrent invocation
          // can win the race for this name; retry against that same named VM.
          const status = error?.response?.status;
          if (status !== 409 || attempt === 4) {
            const cause = error?.json?.error || error;
            const code = [cause?.code, error?.name].find(s => typeof s === 'string' && /^[A-Za-z0-9_-]{1,60}$/.test(s));
            // Only the platform's reason for opening a VM is relevant; never log headers, settings or model keys.
            const reason = String(cause?.message || '').split('\n')[0]
              .replace(/(?:https?:\/\/|[A-Za-z0-9_+/.=-]{28,})\S*/g, '[redacted]').slice(0,190);
            console.warn('Course compute start', status || error?.response?.statusCode || 'local', code || '', reason);
            throw stopped('sandbox-open', Number.isInteger(status) ? status : undefined);
          }
          await sleep(500 * (attempt + 1));
        }
      }
      const mount = sandbox.mounts?.[DRIVE_PATH];
      if (sandbox.tags?.release !== version || mount?.drive !== config.drive || mount.mode !== 'read-write' ||
          sandbox.routes.length !== 1 || sandbox.routes[0].port !== PORT) throw stopped('sandbox-mount-or-ports');
      const origin = sandbox.domain(PORT);
      const sessionId = sandbox.currentSession().sessionId;
      async function admitCaller() {
        if (!config.appEnv.COURSE_QUEUE_SECRET) return origin;
        const state = await command(origin, {action: 'touch', sessionId}, config.appEnv.COURSE_QUEUE_SECRET);
        if (state.state !== 'ready') throw stopped('sandbox-draining');
        if (armedSession !== sessionId) {
          try {
            await schedule({name, sessionId});
            armedSession = sessionId;
          } catch {
            // The hard runtime limit still applies. A later admission will re-arm idle shutdown.
            console.warn('Course idle check scheduling unavailable');
          }
        }
        return origin;
      }
      if (await ready(origin)) return admitCaller();
      const archive = '/tmp/course-' + randomUUID() + '.tgz';
      try {
        await sandbox.writeFiles([{ path: archive, content: bundle.bytes, mode: 0o600 }]);
        await sandbox.runCommand({ cmd: 'bash', args: ['-c', launch, 'course-start', archive, version, APP_PATH],
          env: { ...config.appEnv, PORT: String(PORT), COURSE_DATA_DIR: DRIVE_PATH,
            COURSE_RUNTIME_SESSION_ID: sessionId }, detached: true });
      } catch (error) {
        throw stopped('sandbox-launch', error?.response?.status);
      }
      for (let attempt = 0; attempt < 35; attempt++) {
        if (await ready(origin)) return admitCaller();
        await sleep(1200);
      }
      throw stopped('sandbox-health');
    };
    starting.set(name, boot().finally(() => starting.delete(name)));
  }
  return starting.get(name);
}
