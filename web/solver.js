// ssik in WebAssembly (web/ssik_web.cc) behind plain JavaScript arrays. The
// page and the build's check (web/check.mjs) both go through this file, so the
// check covers the binding the page uses.
//
//   const solver = createSolver(await loadSsik());   // one arm's arms/<key>/ssik.js
//   solver.solve(T, { respectLimits: true, seed, max: 1 })   // -> [q, ...]
//
// T is a row-major 4x4 (16 numbers) in the arm's base frame.

const MAX_SOL = 256;
const MAX_DOF = 7;
const MAX_ARCS = 16;
// One scratch buffer, in doubles: target, a q, two limit vectors, output.
const T_OFF = 0, Q_OFF = 16, LO_OFF = Q_OFF + MAX_DOF, HI_OFF = LO_OFF + MAX_DOF, OUT_OFF = HI_OFF + MAX_DOF;
const SIZE = OUT_OFF + Math.max(MAX_SOL * MAX_DOF, 2 * MAX_ARCS);

export function createSolver(ik) {
  const base = ik._malloc(8 * SIZE);
  const at = (off) => base + 8 * off;
  const heap = () => new Float64Array(ik.HEAPF64.buffer, base, SIZE); // re-read: memory can grow
  const read = (off, n) => Array.from(heap().subarray(off, off + n));

  const dof = ik._ssik_dof();

  function limits() {
    ik._ssik_limits(at(LO_OFF), at(HI_OFF));
    return { lo: read(LO_OFF, dof), hi: read(HI_OFF, dof) };
  }

  // Every IK solution (one per branch, no winding copies), or with
  // respectLimits only those within the joint limits; with a seed they are
  // nearest first, and max caps how many (-1: no cap).
  function solve(T, { respectLimits = false, seed = null, max = -1 } = {}) {
    heap().set(T, T_OFF);
    if (seed) heap().set(seed, Q_OFF);
    const n = ik._ssik_solve(at(T_OFF), respectLimits ? 1 : 0, seed ? at(Q_OFF) : 0, max, at(OUT_OFF), MAX_SOL);
    return Array.from({ length: n }, (_, i) => read(OUT_OFF + dof * i, dof));
  }

  // A 7R arm's self-motion: one chart set at a time, for the last target
  // given to build(T). A chart is one branch of the elbow swing;
  // its parameter t is joint 7's angle (Panda) or the swivel angle (iiwa).
  const charts = {
    // Build the charts for T; returns how many there are, or -1 if ssik has
    // no charts for this arm.
    build(T) {
      heap().set(T, T_OFF);
      return ik._ssik_charts(at(T_OFF));
    },
    // The chart q lies on and q's parameter there, or null.
    locate(q) {
      heap().set(q, Q_OFF);
      const chart = ik._ssik_charts_locate(at(Q_OFF), at(LO_OFF));
      return chart < 0 ? null : { chart, t: heap()[LO_OFF] };
    },
    // Where the chart's branch exists, as [lo, hi] pairs of t.
    domain(chart) {
      const n = ik._ssik_charts_domain(chart, at(OUT_OFF), MAX_ARCS);
      return Array.from({ length: n }, (_, i) => read(OUT_OFF + 2 * i, 2));
    },
    // The chart's in-limit arcs, as [lo, hi] pairs of t (inside its domain).
    arcs(chart) {
      const n = ik._ssik_charts_in_limits(chart, at(OUT_OFF), MAX_ARCS);
      return Array.from({ length: n }, (_, i) => read(OUT_OFF + 2 * i, 2));
    },
    // The posture at t on the chart, or null where the chart has none.
    q(chart, t) {
      return ik._ssik_charts_q(chart, t, at(Q_OFF)) ? read(Q_OFF, 7) : null;
    },
  };

  return { dof, limits, solve, charts };
}
