"""Benchmark UFCA's fixed against its adaptive retained-joint choice (#738).

UFCA tries the 16 x 16 problem of one set of retained joints (a "triple") per
target and falls back to a 24 x 24 problem, about twice the cost, when that
problem fails its rank test. Upstream chooses the triple adaptively, from
pass/fail counts kept on the robot across solves. ssik's vendored copy fixes
it once per arm (``ufca::choose_triple``: upstream's ``settle`` on three fixed
targets, then its first choice), so a solve is a pure function of the arm and
the target. Which triple is tried decides only cost, never the solutions.

This measures what fixing it costs. For every ``ikgeo.general_6r`` prebuilt
arm and four workloads, it compiles a small C++ harness against the vendored
header and times UFCA's own solve, per target, in two modes on the same build:

- ``fixed``: ``solve_frozen`` with the triple ``choose_triple`` picks (ssik).
- ``adaptive``: upstream's default ``solve``, which counts and relearns, from
  a fresh robot with no ``settle`` (upstream's default construction).

Workloads: ``uniform`` (the native-parity gate's uniform poses), ``near_limit``
and ``near_singular`` (its committed hard poses), and ``trajectory`` (FK along a
smooth path through random waypoints, the teleoperation case). For each it
reports the median time per target in each mode, the share of targets that
took the 24 x 24 fallback, and whether both modes returned the same number of
solutions at every target.

    uv run python scripts/bench_ufca_triple.py --out /tmp/ufca_triple.json

Timing is machine-dependent; the fallback shares and solution counts are not.
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

from tests import _native_parity as npar  # noqa: E402

from ssik.solvers.ikgeo.general_6r_ufca import ufca_chain  # noqa: E402

_REPS = 15
_HARNESS = r"""
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>
#include "ssik_cpp/third_party/ufca_ik.hpp"

// stdin: B (16), F (6 x 16), n, then n targets (16 each), all row-major doubles.
// stdout per target: fixed_us adaptive_us fixed_path adaptive_path fixed_n adaptive_n
int main() {
  double bf[7 * 16];
  if (std::fread(bf, sizeof(double), 7 * 16, stdin) != 7 * 16) return 2;
  double nd;
  if (std::fread(&nd, sizeof(double), 1, stdin) != 1) return 2;
  const int n = static_cast<int>(nd);
  std::vector<double> ts(16 * static_cast<size_t>(n));
  if (std::fread(ts.data(), sizeof(double), ts.size(), stdin) != ts.size()) return 2;
  auto fixed = new ssik::ufca::Robot;
  ssik::ufca::init(*fixed, bf, bf + 16);
  const int triple = ssik::ufca::choose_triple(*fixed);
  auto adaptive = new ssik::ufca::Robot;
  ssik::ufca::init(*adaptive, bf, bf + 16);
  std::printf("triple %d\n", triple);
  double q[32 * 6];
  int info[7];
  using clk = std::chrono::steady_clock;
  for (int i = 0; i < n; ++i) {
    const double* t = ts.data() + 16 * i;
    // Adaptive first: its counts must see each target once, in order, as a
    // caller's stream would. Its timing is that single solve, repeated on a
    // copy of the robot taken before it, so the counts advance exactly once.
    ssik::ufca::Robot before = *adaptive;
    const int na = ssik::ufca::solve(*adaptive, t, q, info);
    const int pa = info[4];
    std::vector<double> ta;
    for (int r = 0; r < REPS; ++r) {
      ssik::ufca::Robot copy = before;
      const auto t0 = clk::now();
      ssik::ufca::solve(copy, t, q, info);
      ta.push_back(std::chrono::duration<double, std::micro>(clk::now() - t0).count());
    }
    std::vector<double> tf;
    int nf = 0, pf = 0;
    for (int r = 0; r < REPS; ++r) {
      const auto t0 = clk::now();
      nf = ssik::ufca::solve_frozen(*fixed, triple, t, q, info);
      tf.push_back(std::chrono::duration<double, std::micro>(clk::now() - t0).count());
      pf = info[4];
    }
    std::nth_element(ta.begin(), ta.begin() + REPS / 2, ta.end());
    std::nth_element(tf.begin(), tf.begin() + REPS / 2, tf.end());
    std::printf("%.3f %.3f %d %d %d %d\n", tf[REPS / 2], ta[REPS / 2], pf, pa, nf, na);
  }
  return 0;
}
"""


def _trajectory(m: object, rng: np.random.Generator, n: int = 400) -> list[np.ndarray]:
    lo = np.array([lim[0] if lim else -np.pi for lim in m._JOINT_LIMITS])  # type: ignore[attr-defined]
    hi = np.array([lim[1] if lim else np.pi for lim in m._JOINT_LIMITS])  # type: ignore[attr-defined]
    mid, half = (lo + hi) / 2, (hi - lo) / 2 * 0.8
    way = rng.uniform(mid - half, mid + half, (5, 6))
    s = np.linspace(0.0, 4.0, n)
    qs = np.array([np.interp(s, np.arange(5), way[:, j]) for j in range(6)]).T
    return [np.asarray(m.fk(q)) for q in qs]  # type: ignore[attr-defined]


def _build(work: Path) -> Path:
    src = work / "harness.cpp"
    src.write_text(_HARNESS.replace("REPS", str(_REPS)))
    exe = work / "harness"
    cxx = shutil.which("clang++") or shutil.which("g++")
    if cxx is None:
        raise SystemExit("needs clang++ or g++")
    inc = f"-I{_ROOT / 'cpp/include'}"
    cmd = [cxx, "-O2", "-DNDEBUG", "-std=c++20", inc, str(src), "-o", str(exe)]
    subprocess.run(cmd, check=True)
    return exe


def _run(exe: Path, m: object, targets: list[np.ndarray]) -> dict[str, object]:
    b, f = ufca_chain(m._KB)  # type: ignore[attr-defined]
    payload = np.concatenate(
        [b.ravel(), np.concatenate([x.ravel() for x in f]), [float(len(targets))]]
        + [t.ravel() for t in targets]
    ).astype(np.float64)
    out = subprocess.run([str(exe)], input=payload.tobytes(), capture_output=True, check=True)
    lines = out.stdout.decode().split("\n")
    triple = int(lines[0].split()[1])
    rows = np.array([[float(x) for x in ln.split()] for ln in lines[1:] if ln.strip()])
    return {
        "triple": triple,
        "targets": len(targets),
        "fixed_us": float(np.median(rows[:, 0])),
        "adaptive_us": float(np.median(rows[:, 1])),
        "fixed_fallback": float(np.mean(rows[:, 2] == 24)),
        "adaptive_fallback": float(np.mean(rows[:, 3] == 24)),
        "same_counts": bool(np.all(rows[:, 4] == rows[:, 5])),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True, help="where to write the JSON record")
    args = ap.parse_args()
    arms = [a for a in npar.arm_names() if npar.family(a) == "ikgeo.general_6r"]
    record: dict[str, object] = {"machine": platform.platform(), "reps": _REPS, "arms": {}}
    with tempfile.TemporaryDirectory() as tmp:
        exe = _build(Path(tmp))
        for arm in arms:
            m = npar.module(arm)
            poses = npar._full_poses(arm)
            loads = {
                k: [np.asarray(m.fk(q)) for q in poses[k]]
                for k in ("uniform", "near_limit", "near_singular")
            }
            loads["trajectory"] = _trajectory(m, np.random.default_rng(738))
            res = {k: _run(exe, m, v) for k, v in loads.items()}
            record["arms"][arm] = res  # type: ignore[index]
            cells = "  ".join(
                f"{k} {r['fixed_us']:.1f}/{r['adaptive_us']:.1f}us "
                f"fb {r['fixed_fallback']:.0%}/{r['adaptive_fallback']:.0%}"
                + ("" if r["same_counts"] else " COUNTS DIFFER")
                for k, r in res.items()
            )
            print(f"{arm:20s} triple {res['uniform']['triple']}  {cells}")
    args.out.write_text(json.dumps(record, indent=1) + "\n")
    print(f"(fixed/adaptive) wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
