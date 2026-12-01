import { readdir } from 'node:fs/promises';
import { readCourseBundle } from '../generated/entry.mjs';
import student from '../api/student.js';
import teacher from '../api/teacher.js';
import classroom from '../api/classroom.js';
import gradingConsumer from '../api/queues/grading.js';
import idleConsumer from '../api/queues/idle.js';

if (![student, teacher, classroom, gradingConsumer, idleConsumer].every(handler => typeof handler === 'function')) throw Error('Missing course entry point');
const files = await readdir('public');
if (files.length !== 1 || files[0] !== 'robots.txt') throw Error('Unexpected file in public output');
if (process.env.COURSE_SANDBOX_ENABLED === '1' && !process.env.COURSE_ORIGIN) {
  const { digest } = await readCourseBundle();
  console.log('Verified course bundle ' + digest);
}
