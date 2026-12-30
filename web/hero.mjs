// Records the README clip: the interactive page as each arm's hand traces a
// loop and every posture that reaches it follows as a ghost.
//
//   node web/hero.mjs <page url> <frames dir>
//
// It drives headless Chrome over the DevTools protocol, like shot.mjs, and
// steps the page through app.js's window.__page one frame at a time, so the
// clip does not depend on how fast this machine runs. It writes the frames as
// <frames dir>/NNNN.png and their order and durations as frames.json;
// scripts/encode_hero.py turns them into the animated WebP and its still.
// docs/figures/README.md records how the committed clip was made.
import { spawn } from 'node:child_process';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const [url, dir] = process.argv.slice(2);
if (!url || !dir) {
  console.error('usage: node web/hero.mjs <page url> <frames dir>');
  process.exit(2);
}
const W = 1280, H = 800, SCALE = 2; // the desktop window of shot.mjs, rendered at twice its pixels
const FPS = 15;
// The arms in the page's picker order, each with its hand's loop (radius in
// metres, seconds per loop) and the page's view: a 7R arm's postures within
// the limits are already many; a 6R arm shows all its branches.
const SHOTS = [
  { key: 'panda', r: 0.13, s: 4.5, mode: 'limits' },
  { key: 'iiwa14', r: 0.13, s: 4.5, mode: 'limits' },
  { key: 'rizon4', r: 0.1, s: 4, mode: 'limits' },
  { key: 'ur5e', r: 0.07, s: 4, mode: 'all' },
  { key: 'yam', r: 0.05, s: 4, mode: 'all' },
  { key: 'z1', r: 0.05, s: 4, mode: 'all' },
];
const TILT = 0.3; // radians the hand nods as it goes round
const SWING = 10; // degrees the camera turns each way about the vertical
// The page frames each arm at its home pose to fill the space between the text;
// the camera stands this much farther back, so the loop and the ghosts that
// follow it stay clear of the text.
const BACK = 1.25;

const chromePath = process.env.CHROME ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const profile = mkdtempSync(join(tmpdir(), 'ssik-hero-'));
const port = 9300 + Math.floor(Math.random() * 500);
const chrome = spawn(chromePath, ['--headless=new', `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`, `--window-size=${W},${H}`, 'about:blank'], { stdio: 'ignore' });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const fail = (why) => { console.error(why); chrome.kill(); process.exit(1); };

let ws;
for (let i = 0; i < 150 && !ws; i++) {
  await sleep(200);
  try { ws = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find((t) => t.type === 'page')?.webSocketDebuggerUrl; } catch {}
}
if (!ws) fail('Chrome did not start');
const sock = new WebSocket(ws);
await new Promise((r) => (sock.onopen = r));
let next = 0;
const pending = new Map();
const errors = [];
sock.onmessage = (m) => {
  const d = JSON.parse(m.data);
  if (d.id && pending.has(d.id)) { pending.get(d.id)(d); pending.delete(d.id); }
  if (d.method === 'Runtime.exceptionThrown') errors.push(d.params.exceptionDetails.exception?.description ?? d.params.exceptionDetails.text);
};
const send = (method, params = {}) => new Promise((r) => { const id = ++next; pending.set(id, r); sock.send(JSON.stringify({ id, method, params })); });
const ev = async (expression) => {
  const r = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
  if (r.result?.exceptionDetails) fail(`${expression}: ${r.result.exceptionDetails.exception?.description}`);
  return r.result?.result?.value;
};

await send('Runtime.enable');
await send('Page.enable');
await send('Emulation.setDeviceMetricsOverride', { width: W, height: H, deviceScaleFactor: SCALE, mobile: false });
await send('Page.navigate', { url });
for (let i = 0; i < 200 && !(await ev('window.__ready ?? false')); i++) await sleep(50);
if (!(await ev('window.__ready ?? false'))) fail(`no first frame: ${JSON.stringify(errors)}`);
await ev('document.fonts.ready.then(() => true)');

// Quaternions as [x, y, z, w], three's order.
const qmul = ([ax, ay, az, aw], [bx, by, bz, bw]) => [
  aw * bx + ax * bw + ay * bz - az * by,
  aw * by - ax * bz + ay * bw + az * bx,
  aw * bz + ax * by - ay * bx + az * bw,
  aw * bw - ax * bx - ay * by - az * bz,
];
const axisAngle = ([x, y, z], a) => [x * Math.sin(a / 2), y * Math.sin(a / 2), z * Math.sin(a / 2), Math.cos(a / 2)];
const frame = () => ev('new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(() => r(true))))');

mkdirSync(dir, { recursive: true });
const frames = [];
const unreachable = [];
for (const shot of SHOTS) {
  await ev(`window.__page.setShowMode(${JSON.stringify(shot.mode)})`);
  await ev(`window.__page.select(${JSON.stringify(shot.key)}).then(() => true)`);
  for (let i = 0; i < 30; i++) await frame(); // the arm loads and the view settles
  const home = await ev('window.__page.home()');
  // The camera's starting place, which the swing turns about the vertical.
  const cam0 = await ev(`(() => {
    const s = window.__page.stage, t = s.orbit.target;
    s.camera.position.sub(t).multiplyScalar(${BACK}).add(t);
    return { c: s.camera.position.toArray(), t: t.toArray() };
  })()`);
  const n = Math.round(shot.s * FPS);
  for (let k = 0; k < n; k++) {
    const th = (2 * Math.PI * k) / n;
    // A figure eight across the arm's front, rising and falling a little:
    // it starts and ends at home, so the loop closes.
    const d = [shot.r * Math.sin(th), shot.r * 0.6 * Math.sin(2 * th), shot.r * 0.45 * (1 - Math.cos(th))];
    const p = home.p.map((v, i) => v + d[i]);
    const q = qmul(axisAngle([Math.cos(th), Math.sin(th), 0], TILT * Math.sin(th)), home.q);
    if (!(await ev(`window.__page.moveHand(${JSON.stringify(p)}, ${JSON.stringify(q)})`))) unreachable.push(`${shot.key} frame ${k}`);
    const a = (SWING * Math.PI / 180) * Math.sin(th);
    await ev(`(() => {
      const s = window.__page.stage, [cx, cy, cz] = ${JSON.stringify(cam0.c)}, [tx, ty, tz] = ${JSON.stringify(cam0.t)};
      const dx = cx - tx, dz = cz - tz, c = Math.cos(${a}), sn = Math.sin(${a});
      s.camera.position.set(tx + c * dx + sn * dz, cy, tz - sn * dx + c * dz);
      s.camera.lookAt(tx, ty, tz);
      s.camera.updateMatrixWorld();
    })()`);
    await frame();
    const shotPng = await send('Page.captureScreenshot', { format: 'png' });
    if (!shotPng.result) fail(`screenshot failed: ${JSON.stringify(shotPng.error)}`);
    const name = `${String(frames.length).padStart(4, '0')}.png`;
    writeFileSync(join(dir, name), Buffer.from(shotPng.result.data, 'base64'));
    frames.push({ file: name, ms: 1000 / FPS, arm: shot.key });
  }
}
sock.close();
chrome.kill();
rmSync(profile, { recursive: true, force: true });
writeFileSync(join(dir, 'frames.json'), JSON.stringify({ fps: FPS, frames }, null, 1));
if (errors.length) fail(`page errors: ${JSON.stringify(errors)}`);
if (unreachable.length) fail(`out of reach within the limits at ${unreachable.length} frames: ${unreachable.slice(0, 8).join(', ')}`);
console.log(`${frames.length} frames, ${(frames.length / FPS).toFixed(1)} s`);
