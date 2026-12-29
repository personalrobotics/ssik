// Run the built site's ssik WebAssembly modules (through solver.js, as the page
// does) and the viewer's kinematics on the cases build_web.py writes, so it can
// compare them with the Python prebuilts and with MuJoCo.
//
//   node web/check.mjs <site> <cases.json>
//
// cases.json: {"solve": [{"arm": key, "T": [16]}], "charts": [{"arm": key, "T": [16], "q": [7]}],
//              "kinematics": [{"arm": key, "q": [dof]}], "collision": [{"arm": key, "q": [dof]}]}.
// Prints {"solve": [[q...]...], "charts": [{"chart", "arcs", "samples", "all"}],
//         "kinematics": [[{"p", "R"}...]...], "collision": [contacts...]} as JSON.
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { createSolver } from './solver.js';
import { geomPoses } from './viewer/kinematics.js';

const [, , site, casesPath] = process.argv;
const cases = JSON.parse(readFileSync(casesPath, 'utf8'));
// Each arm's own solver, arms/<key>/ssik.js, loaded once.
const solvers = {};
for (const { arm } of [...cases.solve, ...cases.charts]) {
  if (solvers[arm]) continue;
  const { default: loadSsik } = await import(pathToFileURL(join(site, 'arms', arm, 'ssik.js')).href);
  solvers[arm] = createSolver(await loadSsik());
}

const solve = cases.solve.map(({ arm, T }) => solvers[arm].solve(T));

const charts = cases.charts.map(({ arm, T, q }) => {
  const solver = solvers[arm];
  const n = solver.charts.build(T);
  // Every chart's domain and in-limit arcs, for comparison with Python's.
  const all = Array.from({ length: n }, (_, c) => ({ domain: solver.charts.domain(c), arcs: solver.charts.arcs(c) }));
  const at = solver.charts.locate(q);
  if (!at) return { chart: -1, arcs: [], samples: [], all };
  const arcs = solver.charts.arcs(at.chart);
  const samples = [];
  for (const [a, b] of arcs) {
    for (let k = 1; k < 6; k++) {
      const s = solver.charts.q(at.chart, a + ((b - a) * k) / 6);
      if (s) samples.push(s);
    }
  }
  return { chart: at.chart, arcs, samples, all };
});

// The collision check (collide.js), on each arm's collision.mjb.
const { default: loadCollide } = await import(pathToFileURL(join(site, 'collide.js')).href);
const collide = await loadCollide();
const colliders = {};
const collision = (cases.collision ?? []).map(({ arm, q }) => {
  if (!(arm in colliders)) {
    const mjb = readFileSync(join(site, 'arms', arm, 'collision.mjb'));
    const at = collide._malloc(mjb.length);
    collide.HEAPU8.set(mjb, at);
    colliders[arm] = { model: collide._collide_load(at, mjb.length), q: collide._malloc(8 * q.length) };
  }
  const c = colliders[arm];
  new Float64Array(collide.HEAPF64.buffer, c.q, q.length).set(q);
  return collide._collide_count(c.model, c.q);
});

const arms = {};
const kinematics = cases.kinematics.map(({ arm, q }) => {
  arms[arm] ??= JSON.parse(readFileSync(join(site, 'arms', arm, 'arm.json'), 'utf8'));
  return geomPoses(arms[arm], q);
});

console.log(JSON.stringify({ solve, charts, kinematics, collision }));
