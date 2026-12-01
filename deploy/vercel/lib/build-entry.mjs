import { build } from 'esbuild';
import { fileURLToPath } from 'node:url';

// Some SDK modules require ESM from CommonJS. The hosted Node loader cannot
// bridge those files at request time. Link them into the server bundle here.
await build({
  absWorkingDir: fileURLToPath(new URL('../', import.meta.url)),
  stdin: {
    contents: [
      'export { courseEntry } from "./lib/course-origin.mjs";',
      'export { classroomTicket } from "./lib/classroom-ticket.mjs";',
      'export { readCourseBundle } from "./lib/course-sandbox.mjs";',
      'export { gradingDispatch } from "./lib/grading-dispatch.mjs";',
      'export { enqueueGradingBatch, gradingQueueCallback } from "./lib/grading-queue.mjs";',
      'export { idleQueueCallback } from "./lib/idle-queue.mjs";'
    ].join('\n'),
    resolveDir: fileURLToPath(new URL('../', import.meta.url)),
    sourcefile: 'server-entry.mjs',
  },
  bundle: true,
  platform: 'node',
  target: 'node24',
  format: 'esm',
  banner: { js: "import { createRequire as courseRequire } from 'node:module'; const require = courseRequire(import.meta.url);" },
  outfile: 'generated/entry.mjs',
});
