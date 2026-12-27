// The ssik page: drag the hand, and ssik (WebAssembly, through solver.js)
// solves IK on every move; the viewer (web/viewer/) draws the arm and a ghost
// per other solution. scripts/build_web.py bundles this file.
import * as THREE from 'three';
import { fetchArm, loadArm } from './viewer/arm.js';
import { createGizmo } from './viewer/gizmo.js';
import { ghost, graphite, porcelain } from './viewer/materials.js';
import { createStage } from './viewer/stage.js';
import { createSolver } from './solver.js';
import loadSsik from './ssik.js';

const ARMS = {
  panda: { id: 1, label: 'Panda', tag: '7R' },
  z1: { id: 0, label: 'Z1', tag: '6R' },
};
// Ghost copies per arm: the Z1's every IK branch, or the Panda's samples of
// its elbow swing (see ghostPostures).
const N_GHOSTS = { panda: 48, z1: 16 };
const OK = new THREE.Color('#2f5bd3'), BAD = new THREE.Color('#d9573b');

// index.html starts fetching ssik.wasm and the first arm before this script loads.
const early = window.__early ?? {};
const wasmBytes = await early.wasm;
const solver = createSolver(await loadSsik(wasmBytes ? {
  // Instantiate from the bytes already downloaded, instead of fetching again.
  instantiateWasm(imports, receive) {
    WebAssembly.instantiate(wasmBytes, imports).then((r) => receive(r.instance, r.module));
    return {};
  },
} : {}));

const stage = createStage(document.getElementById('view'));
const gizmo = createGizmo(stage);
gizmo.onChange(() => solveAndShow());
const touch = matchMedia('(hover: none) and (pointer: coarse)').matches;
if (touch) gizmo.controls.setSize(0.85); // a bigger handle for a finger
const solidMaterials = { light: porcelain(), dark: graphite() };

let cur = null; // the arm on show

// One arm: its drawn copies and its ssik state. Loaded once, kept in memory.
async function loadPageArm(key) {
  const cfg = ARMS[key];
  const fetched = early.key === key ? { meta: await early.json, glb: await early.glb } : {};
  const { meta, glb } = fetched.meta && fetched.glb ? fetched : await fetchArm(`arms/${key}/`);
  const arm = await loadArm(meta, glb);
  if (arm.dof !== solver.dof(cfg.id)) throw new Error(`${key}: ${arm.dof} joints in arm.json, ssik has ${solver.dof(cfg.id)}`);
  const solid = arm.copy(stage.world, (s) => (s.dark ? solidMaterials.dark : solidMaterials.light), { shadow: true });
  const ghosts = Array.from({ length: N_GHOSTS[key] }, () => {
    const material = ghost(OK);
    return { material, copy: arm.copy(stage.world, () => material) };
  });
  const home = { p: new THREE.Vector3(), q: new THREE.Quaternion() };
  new THREE.Matrix4().set(...meta.home_T).decompose(home.p, home.q, new THREE.Vector3());
  return { key, cfg, arm, solid, ghosts, ...solver.limits(cfg.id), home, q: meta.home_q.slice(), all: [], chart: null };
}

const loaded = new Map();
function getArm(key) {
  if (!loaded.has(key)) loaded.set(key, loadPageArm(key));
  return loaded.get(key);
}

// Joint angles may be off by whole turns; a joint is within its limits if some
// whole-turn shift of it is.
const SHIFTS = [0, -1, 1, -2, 2].map((k) => 2 * Math.PI * k);
const within = (v, i) => v >= cur.lo[i] - 1e-9 && v <= cur.hi[i] + 1e-9;
const inLimits = (q) => q.every((v, i) => SHIFTS.some((s) => within(v + s, i)));
const intoLimits = (q) => q.map((v, i) => v + (SHIFTS.find((s) => within(v + s, i)) ?? 0));

let lastMs = 0;
function solveAndShow() {
  if (!cur) return;
  const T = gizmo.targetRowMajor();
  const t0 = performance.now();
  const all = solver.solve(cur.cfg.id, T);
  const nearest = solver.solve(cur.cfg.id, T, { respectLimits: true, seed: cur.q, max: 1 });
  lastMs = performance.now() - t0;
  cur.all = all;
  if (nearest.length) cur.q = nearest[0];
  if (cur.key === 'panda') {
    // Each branch of the elbow swing and where it exists. (Its exact in-limit
    // arcs cost ~13 ms a branch, too slow to redo every move for all of them.)
    const n = solver.panda.charts(T);
    cur.branches = Array.from({ length: n }, (_, c) => ({ chart: c, domain: solver.panda.domain(c) }));
  }
  show(nearest.length > 0);
}

// Panda: the self-motion chart the solid arm is on, its parameter t (joint 7's
// angle) and the in-limit arc containing t.
function solidChart() {
  if (cur.key !== 'panda') return null;
  const at = solver.panda.locate(cur.q);
  if (!at) return null;
  const arc = solver.panda.arcs(at.chart).find(([lo, hi]) => at.t >= lo - 1e-6 && at.t <= hi + 1e-6) ?? null;
  return { ...at, arc };
}
const chartQ = (chart, t) => {
  const q = solver.panda.q(chart, t);
  return q && intoLimits(q); // chart postures come without the whole-turn wrap
};
const swings = (chart) => chart?.arc && chart.arc[1] - chart.arc[0] > 1e-3;

// Show every solution ("all") or only what the arm can use ("limits").
let mode = 'limits';

// The Panda's ghosts: its elbow swing sampled on a fine grid of t (joint 7's
// angle) along every branch, each posture checked against the limits. "All
// branches" shows every m-th grid point; "within limits" shows those of them
// that are within the limits, so it is exactly the all-branches set filtered.
// An in-limit stretch that no m-th point lands on gets its middle point, in
// both views. m gives about FAN ghosts within limits and at most MAX_FAN in all.
const FINE = 192, FAN = 8, MAX_FAN = 24;
function swingSamples() {
  const total = cur.branches.reduce((sum, b) => sum + b.domain.reduce((s, [lo, hi]) => s + (hi - lo), 0), 0);
  if (total <= 0) return [];
  const fine = total / FINE;
  // Runs of consecutive grid points along one branch interval: [{k, q, ok}].
  const runs = [];
  for (const b of cur.branches) {
    for (const [lo, hi] of b.domain) {
      const run = [];
      for (let k = Math.ceil((lo + Math.PI) / fine - 0.5); -Math.PI + fine * (k + 0.5) <= hi; k++) {
        const q = chartQ(b.chart, -Math.PI + fine * (k + 0.5));
        if (q) run.push({ k, q, ok: inLimits(q) });
      }
      runs.push(run);
    }
  }
  const points = runs.flat();
  const nIn = points.filter((p) => p.ok).length;
  const m = Math.max(1, Math.ceil(nIn / FAN), Math.ceil(points.length / MAX_FAN));
  const picked = new Set(points.filter((p) => p.k % m === 0));
  // In-limit stretches with no picked point: add each one's middle point.
  for (const run of runs) {
    let start = -1;
    for (let i = 0; i <= run.length; i++) {
      const ok = i < run.length && run[i].ok;
      if (ok && start < 0) start = i;
      if (!ok && start >= 0) {
        const stretch = run.slice(start, i);
        if (!stretch.some((p) => picked.has(p))) picked.add(stretch[Math.floor(stretch.length / 2)]);
        start = -1;
      }
    }
  }
  return [...picked].filter((p) => mode === 'all' || p.ok).map((p) => p.q);
}

function ghostPostures() {
  const k = cur.ghosts.length;
  const spread = (list) => (list.length <= k ? list : Array.from({ length: k }, (_, i) => list[Math.floor((i * list.length) / k)]));
  if (cur.key === 'panda') return spread(swingSamples());
  return spread(mode === 'all' ? cur.all : cur.all.filter(inLimits));
}

const elbow = document.getElementById('elbow');
const elbowInput = document.getElementById('elbow-t');
elbowInput.addEventListener('input', () => {
  const q = cur.chart && chartQ(cur.chart.chart, +elbowInput.value);
  if (q) { cur.q = q; show(true); }
});

function show(reachable) {
  cur.chart = solidChart();
  cur.solid.pose(cur.q);
  // A ghost link that sits exactly where the solid arm's does is not drawn: a
  // ghost shows how it differs.
  const pick = ghostPostures();
  cur.ghosts.forEach((g, i) => {
    if (!pick[i]) return g.copy.hide();
    g.material.uniforms.color.value.copy(inLimits(pick[i]) ? OK : BAD);
    g.copy.pose(pick[i]);
    g.copy.hideShared(cur.solid);
  });
  showTally(reachable);
}

function showTally(reachable) {
  const { all, chart } = cur;
  const nIn = all.filter(inLimits).length;
  const big = document.getElementById('n-all'), cap = document.getElementById('cap'), note = document.getElementById('note');
  if (cur.key === 'panda') {
    big.textContent = all.length ? '∞' : '0';
    const deg = chart?.arc ? Math.round(((chart.arc[1] - chart.arc[0]) * 180) / Math.PI) : null;
    cap.innerHTML = deg !== null ? `postures hold this pose · <b>${deg}°</b> elbow swing within limits` : 'postures hold this pose';
    note.textContent = `A seven-joint arm can swing its elbow while the hand holds still. ssik samples that swing: ${all.length} postures here, ${nIn} within the joint limits.`;
  } else {
    big.textContent = all.length;
    cap.innerHTML = `exact solutions · <b>${nIn}</b> within joint limits`;
    note.textContent = 'The Z1’s shoulder and elbow bend only one way, so most of its exact solutions are out of its reach.';
  }
  document.getElementById('timing').textContent = `${lastMs.toFixed(2)} ms per move, in WebAssembly`;
  document.getElementById('status').textContent = reachable ? '' : 'Out of reach within the joint limits.';
  elbow.classList.toggle('off', !swings(chart));
  if (swings(chart)) {
    elbowInput.min = chart.arc[0];
    elbowInput.max = chart.arc[1];
    elbowInput.value = chart.t;
  }
}

function setShowMode(m) {
  mode = m;
  document.body.dataset.mode = m;
  for (const b of document.querySelectorAll('#mode button')) b.classList.toggle('on', b.dataset.mode === m);
  if (cur) show(true);
}
for (const b of document.querySelectorAll('#mode button')) b.onclick = () => setShowMode(b.dataset.mode);

// Step the solid arm to the next in-limit solution.
function cycle() {
  const options = cur.all.filter(inLimits);
  if (options.length < 2) return;
  const d = (q) => Math.max(...q.map((v, i) => Math.abs(Math.atan2(Math.sin(v - cur.q[i]), Math.cos(v - cur.q[i])))));
  const i = options.findIndex((q) => d(q) < 1e-6);
  cur.q = options[(i + 1) % options.length];
  show(true);
}

async function select(key) {
  const next = await getArm(key);
  if (cur) {
    cur.lastTarget = { p: gizmo.target.position.clone(), q: gizmo.target.quaternion.clone() };
    cur.solid.hide();
    for (const g of cur.ghosts) g.copy.hide();
  }
  cur = next;
  document.body.dataset.arm = key;
  const t = cur.lastTarget ?? cur.home;
  gizmo.setTarget(t.p, t.q);
  for (const b of document.querySelectorAll('#arms button')) b.classList.toggle('on', b.dataset.key === key);
  history.replaceState(null, '', `?arm=${key}`);
  solveAndShow();
  fit();
}

// Where the arm should sit: index.html's --frame names the layout, and the
// text around the arm bounds it. Returns the region and how full to fill it.
const layout = () => getComputedStyle(document.documentElement).getPropertyValue('--frame').trim();
const box = (sel) => document.querySelector(sel).getBoundingClientRect();
function freeRegion() {
  const W = innerWidth, H = innerHeight;
  switch (layout()) {
    case 'stacked': {
      const top = box('header').bottom, bottom = box('#panel').top;
      return { region: { x: 0, y: top, w: W, h: bottom - top }, fill: 1.5 };
    }
    case 'side': {
      const left = Math.max(box('header').right, box('#arms').right), right = box('#panel').left;
      return { region: { x: left, y: 0, w: right - left, h: H }, fill: 1.5 };
    }
    case 'auto': {
      // The larger of the band under the text and the column between it.
      const top = Math.max(box('header').bottom, box('#tally').bottom);
      const bottom = Math.min(...['#elbow', '#arms', 'footer', '#tools'].map(box).filter((r) => r.height > 0).map((r) => r.top));
      const band = { x: 0, y: top, w: W, h: bottom - top };
      const column = { x: box('header').right, y: 0, w: box('#tally').left - box('header').right, h: H };
      const side = (r) => Math.min(r.w, r.h);
      return { region: side(band) >= side(column) ? band : column, fill: 1.5 };
    }
    default:
      return { region: null, fill: 1.026 };
  }
}

// Fit the arm to its region. Until the first touch or click, refit whenever
// the layout settles (fonts arriving, the window changing). After that, the
// view is theirs: a window change only recentres it, and the panel's text
// changing never moves it.
let touched = false;
addEventListener('pointerdown', () => { touched = true; }, { capture: true });
function fit() {
  const { region, fill } = freeRegion();
  stage.frame(cur.solid.meshes, region, fill);
}
function relayout() {
  if (!cur) return;
  if (touched) stage.setRegion(freeRegion().region);
  else fit();
}
addEventListener('resize', relayout);
const watch = new ResizeObserver(() => { if (!touched) relayout(); });
for (const sel of ['header', '#panel', '#tally']) watch.observe(document.querySelector(sel));
document.fonts?.ready.then(() => { if (!touched) relayout(); });

// Move or rotate the hand: keys W / E, or the buttons on touch screens.
function setTool(tool) {
  gizmo.controls.setMode(tool);
  for (const b of document.querySelectorAll('#tools .seg button')) b.classList.toggle('on', b.dataset.tool === tool);
}
for (const b of document.querySelectorAll('#tools button')) {
  b.onclick = () => (b.dataset.tool === 'next' ? cycle() : setTool(b.dataset.tool));
}
addEventListener('keydown', (e) => {
  if (e.key === 'w') setTool('translate');
  if (e.key === 'e') setTool('rotate');
  if (e.key === 'c') cycle();
  if (e.key === 'a') setShowMode(mode === 'all' ? 'limits' : 'all');
});
for (const [key, arm] of Object.entries(ARMS)) {
  const b = document.createElement('button');
  b.innerHTML = `${arm.label}<small>${arm.tag}</small>`;
  b.dataset.key = key;
  b.onclick = () => select(key);
  document.getElementById('arms').appendChild(b);
}

document.body.dataset.mode = mode;
const asked = new URLSearchParams(location.search).get('arm');
const first = asked in ARMS ? asked : 'panda';
await select(first);
document.getElementById('loading').remove();
for (const el of document.querySelectorAll('.chrome')) el.classList.remove('hide');
stage.start(() => { window.__ready = performance.now(); }); // first interactive frame, for load timing
// Fetch the other arms once the page is idle, so switching is instant.
const idle = window.requestIdleCallback ?? ((f) => setTimeout(f, 500));
idle(() => { for (const k of Object.keys(ARMS)) if (k !== first) getArm(k); });
