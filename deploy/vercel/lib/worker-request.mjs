import { createHmac } from 'node:crypto';

export function workerRequest(origin, operation, payload, secret, request = fetch) {
  const url = new URL(origin);
  if (url.protocol !== 'https:' || !url.hostname.endsWith('.vercel.run') || url.href !== url.origin + '/') {
    throw new Error('Unexpected course service origin');
  }
  const body = JSON.stringify(payload);
  const issued = String(Math.floor(Date.now() / 1000));
  const signature = createHmac('sha256', secret).update(issued + '\n' + operation + '\n' + body).digest('hex');
  return request(new URL('/course-jobs/' + operation, url), {
    method: 'POST', body, redirect: 'error', headers: {
      'Content-Type': 'application/json', 'X-Course-Issued': issued, 'X-Course-Signature': signature
    }, signal: AbortSignal.timeout(operation === 'step' ? 210000 : 15000)
  });
}

export async function idleCommand(origin, payload, secret, request) {
  const response = await workerRequest(origin, 'idle', payload, secret, request);
  if (!response.ok) throw new Error('Idle control unavailable (' + response.status + ')');
  return response.json();
}
