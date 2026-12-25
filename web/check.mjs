// Run the built site's ssik WebAssembly module and the page's kinematics on the
// cases build_web.py writes, so it can compare them with the Python prebuilts
// and with MuJoCo.
//
//   node web/check.mjs <site> <cases.json>
//
// cases.json: {"solve": [{"arm": id, "T": [16]}], "charts": [{"T": [16], "q": [7]}],
//              "kinematics": [{"arm": key, "q": [dof]}]}.
// Prints {"solve": [[q...]...], "charts": [{"chart", "arcs", "samples"}],
//         "kinematics": [[{"p", "R"}...]...]} as JSON.
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { geomPoses } from './kinematics.js';

const [, , site, casesPath] = process.argv;
const { default: loadSsik } = await import(pathToFileURL(join(site, 'ssik.js')).href);
const ik = await loadSsik();
const cases = JSON.parse(readFileSync(casesPath, 'utf8'));
const CAP = 256;
const p = ik._malloc(8 * (64 + CAP * 7));
const heap = () => new Float64Array(ik.HEAPF64.buffer, p, 64 + CAP * 7);

const solve = cases.solve.map(({ arm, T }) => {
  heap().set(T, 0);
  const n = ik._ssik_solve(arm, p, 0, 0, -1, p + 8 * 64, CAP);
  const dof = ik._ssik_dof(arm);
  return Array.from({ length: n }, (_, i) => Array.from(heap().subarray(64 + dof * i, 64 + dof * (i + 1))));
});

const charts = cases.charts.map(({ T, q }) => {
  heap().set(T, 0);
  ik._ssik_panda_charts(p);
  heap().set(q, 16);
  const chart = ik._ssik_panda_locate(p + 8 * 16, p + 8 * 23);
  const n = chart < 0 ? 0 : ik._ssik_panda_in_limits(chart, p + 8 * 24, 16);
  const arcs = Array.from({ length: n }, (_, i) => [heap()[24 + 2 * i], heap()[25 + 2 * i]]);
  const samples = [];
  for (const [a, b] of arcs) {
    for (let k = 1; k < 6; k++) {
      if (ik._ssik_panda_q(chart, a + ((b - a) * k) / 6, p + 8 * 56)) samples.push(Array.from(heap().subarray(56, 63)));
    }
  }
  return { chart, arcs, samples };
});

const arms = {};
const kinematics = cases.kinematics.map(({ arm, q }) => {
  arms[arm] ??= JSON.parse(readFileSync(join(site, 'arms', arm, 'arm.json'), 'utf8'));
  return geomPoses(arms[arm], q);
});

console.log(JSON.stringify({ solve, charts, kinematics }));
