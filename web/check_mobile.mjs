// Check the phone arm picker with browser hit-testing and a trusted touch,
// not select.value, a synthetic change event, or the page's test hook.
//
//   CHROME=google-chrome node web/check_mobile.mjs http://127.0.0.1:8801/
// Run against the built site. Node 22+ and Chrome, no packages.
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const url = process.argv[2];
if (!url) {
  console.error('usage: node web/check_mobile.mjs <page url>');
  process.exit(2);
}
const chromePath = process.env.CHROME ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const profile = mkdtempSync(join(tmpdir(), 'ssik-mobile-'));
const port = 9300 + Math.floor(Math.random() * 500);
const chrome = spawn(chromePath, [
  '--headless=new', `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`,
  '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--disable-dev-shm-usage',
  'about:blank',
], { stdio: 'ignore' });
let sock;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

try {
  let ws;
  for (let i = 0; i < 100 && !ws; i++) {
    await sleep(200);
    try {
      ws = (await (await fetch(`http://127.0.0.1:${port}/json`)).json())
        .find((t) => t.type === 'page')?.webSocketDebuggerUrl;
    } catch {}
  }
  assert.ok(ws, 'Chrome did not start');
  sock = new WebSocket(ws);
  await new Promise((resolve, reject) => { sock.onopen = resolve; sock.onerror = reject; });
  let next = 0;
  const pending = new Map();
  sock.onmessage = (m) => {
    const d = JSON.parse(m.data);
    if (pending.has(d.id)) {
      const { resolve, reject } = pending.get(d.id);
      pending.delete(d.id);
      if (d.error) reject(new Error(JSON.stringify(d.error)));
      else resolve(d.result);
    }
  };
  const send = (method, params = {}) => new Promise((resolve, reject) => {
    const id = ++next;
    pending.set(id, { resolve, reject });
    sock.send(JSON.stringify({ id, method, params }));
  });
  const ev = async (expression) => {
    const r = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
    assert.ok(!r.exceptionDetails, JSON.stringify(r.exceptionDetails));
    return r.result.value;
  };
  await send('Page.enable');
  await send('Emulation.setTouchEmulationEnabled', { enabled: true, maxTouchPoints: 5 });

  for (const [width, height] of [[390, 844], [844, 390], [360, 640]]) {
    await send('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: 2, mobile: true });
    // A new document starts with the Panda; wait for the actual app and fonts.
    const loaded = new URL(url);
    loaded.searchParams.set('arm', 'panda');
    await send('Page.navigate', { url: 'about:blank' });
    await send('Page.navigate', { url: loaded.href });
    for (let i = 0; i < 300; i++) {
      // A navigation can briefly destroy the previous execution context.
      try { if (await ev('Boolean(window.__ready)')) break; } catch {}
      await sleep(100);
    }
    assert.ok(await ev('Boolean(window.__ready)'), 'no first interactive frame');
    await ev('document.fonts.ready.then(() => true)');
    const pick = await ev(`(() => {
      const el = document.getElementById('arm-pick');
      const r = el.getBoundingClientRect();
      const x = r.x + r.width / 2, y = r.y + r.height / 2;
      window.__pickerTouch = null;
      document.addEventListener('pointerdown', (e) => {
        window.__pickerTouch = { id: e.target.id, type: e.pointerType, trusted: e.isTrusted };
      }, { capture: true, once: true });
      return { x, y, width: r.width, height: r.height,
        hit: document.elementFromPoint(x, y)?.id,
        options: Array.from(el.options, (o) => o.value), value: el.value };
    })()`);
    assert.deepEqual(pick.options, ['panda', 'iiwa14', 'rizon4', 'ur5e', 'yam', 'z1',
      'wxcore', 'wxpro', 'wxheavy', 'wxai', 'wx250s', 'vx300s', 'glide_left', 'glide_right']);
    assert.equal(pick.value, 'panda');
    assert.ok(pick.width > 0 && pick.height >= 44, 'picker is too small or hidden');
    assert.equal(pick.hit, 'arm-pick', `${width}×${height}: picker is not hit-testable`);
    await send('Input.dispatchTouchEvent', { type: 'touchStart', touchPoints: [{ x: pick.x, y: pick.y }] });
    await send('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: [] });
    assert.deepEqual(await ev('window.__pickerTouch'), { id: 'arm-pick', type: 'touch', trusted: true },
      `${width}×${height}: tap did not reach the native picker`);
    // The OS-native options popup is not exposed to headless CDP. Close it
    // before moving to the next viewport; the test covers the real tap.
    await send('Input.dispatchKeyEvent', { type: 'keyDown', key: 'Escape', code: 'Escape', windowsVirtualKeyCode: 27 });
    await send('Input.dispatchKeyEvent', { type: 'keyUp', key: 'Escape', code: 'Escape', windowsVirtualKeyCode: 27 });
    console.log(`${width}×${height}: ${pick.options.length} options, trusted touch reaches picker`);
  }
} finally {
  sock?.close();
  if (chrome.exitCode === null) {
    chrome.kill();
    await new Promise((r) => chrome.once('exit', r));
  }
  rmSync(profile, { recursive: true, force: true });
}
