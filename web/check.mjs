// Run the built site's ssik WebAssembly module (through solver.js, as the page
// does) and the viewer's kinematics on the cases build_web.py writes, so it can
// compare them with the Python prebuilts and with MuJoCo.
//
//   node web/check.mjs <site> <cases.json>
//
// cases.json: {"solve": [{"arm": id, "T": [16]}], "charts": [{"T": [16], "q": [7]}],
//              "kinematics": [{"arm": key, "q": [dof]}]}.
// Prints {"solve": [[q...]...], "charts": [{"chart", "arcs", "samples", "all"}],
//         "kinematics": [[{"p", "R"}...]...]} as JSON.
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { createSolver } from './solver.js';
import { geomPoses } from './viewer/kinematics.js';

const [, , site, casesPath] = process.argv;
const { default: loadSsik } = await import(pathToFileURL(join(site, 'ssik.js')).href);
const solver = createSolver(await loadSsik());
const cases = JSON.parse(readFileSync(casesPath, 'utf8'));

const solve = cases.solve.map(({ arm, T }) => solver.solve(arm, T));

const charts = cases.charts.map(({ T, q }) => {
  const n = solver.panda.charts(T);
  // Every chart's domain and in-limit arcs, for comparison with Python's.
  const all = Array.from({ length: n }, (_, c) => ({ domain: solver.panda.domain(c), arcs: solver.panda.arcs(c) }));
  const at = solver.panda.locate(q);
  if (!at) return { chart: -1, arcs: [], samples: [], all };
  const arcs = solver.panda.arcs(at.chart);
  const samples = [];
  for (const [a, b] of arcs) {
    for (let k = 1; k < 6; k++) {
      const s = solver.panda.q(at.chart, a + ((b - a) * k) / 6);
      if (s) samples.push(s);
    }
  }
  return { chart: at.chart, arcs, samples, all };
});

const arms = {};
const kinematics = cases.kinematics.map(({ arm, q }) => {
  arms[arm] ??= JSON.parse(readFileSync(join(site, 'arms', arm, 'arm.json'), 'utf8'));
  return geomPoses(arms[arm], q);
});

console.log(JSON.stringify({ solve, charts, kinematics }));
