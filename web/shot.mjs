// Renders docs/figures/page.png: the interactive page as it first opens on a
// desktop (the Panda at its home target, its postures within the joint limits).
//
//   node web/shot.mjs <page url> <out.png>
//
// It drives headless Chrome over the DevTools protocol (Node 22 or later has
// the WebSocket it needs; no packages). Set CHROME to the browser's path when
// it is not the macOS default. docs/figures/README.md records how the
// committed image was made.
import { spawn } from 'node:child_process';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const [url, out] = process.argv.slice(2);
if (!url || !out) {
  console.error('usage: node web/shot.mjs <page url> <out.png>');
  process.exit(2);
}
const W = 1280, H = 800; // a laptop's desktop layout

const chromePath = process.env.CHROME ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const profile = mkdtempSync(join(tmpdir(), 'ssik-shot-'));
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
const ev = async (expression) => (await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true })).result?.result?.value;

await send('Runtime.enable');
await send('Page.enable');
await send('Emulation.setDeviceMetricsOverride', { width: W, height: H, deviceScaleFactor: 1, mobile: false });
await send('Page.navigate', { url });
for (let i = 0; i < 200 && !(await ev('window.__ready ?? false')); i++) await sleep(50);
if (!(await ev('window.__ready ?? false'))) fail(`no first frame: ${JSON.stringify(errors)}`);
await ev('document.fonts.ready.then(() => true)');
// The solve time printed under the tally differs from run to run.
await ev(`document.getElementById('timing').style.visibility = 'hidden'`);
await sleep(1000);

const shot = await send('Page.captureScreenshot', { format: 'png' });
if (!shot.result) fail(`screenshot failed: ${JSON.stringify(shot.error)}`);
writeFileSync(out, Buffer.from(shot.result.data, 'base64'));
console.log(await ev(`document.getElementById('note').textContent`));
console.log('errors', JSON.stringify(errors));
sock.close();
chrome.kill();
await new Promise((r) => chrome.once('exit', r));
rmSync(profile, { recursive: true, force: true });
if (errors.length) process.exit(1);
