"""Approximately-spherical-wrist 6R arms, end to end (#729).

``ikgeo.spherical_two_parallel_polished`` solves an arm whose wrist axes miss a
common point by up to 1e-4 m with the closed form on the idealized wrist,
polished on the arm's own chain, and hands a pose to ``general_6r`` when that
might lose a solution. Every check runs the shipped artifact ``solve()`` on
both backends.

Oracle. For each pose, the union of the genuine solutions (FK on the arm's own
chain below 1e-9, distinct modulo 2 pi) of two ``general_6r`` solves on the
arm's own chain, one with a tight policy and refinement and one with the
default policy; near the wrist singularity each misses roots the other finds.
Where the fast path answers, the artifact must return every one of them, close
FK on the arm's own chain to 1e-11, and return no root twice. Poses are uniform
within the joint limits, inside the wrist guard, and in a band just outside it,
where the polish is most fragile; a guard set too narrow shows up as a wrong
set inside it.

Artifact. Each arm writes its per-pose counts and worst residuals as JSON under
pytest's ``tmp_path``; rerun with ``pytest tests/test_spherical_two_parallel_polished.py
--basetemp=<dir>`` to inspect it. Seeds are fixed, so the poses are the same on
every run.
"""

from __future__ import annotations

import importlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ssik import _native
from ssik.core.tolerances import DEFAULT_TOLERANCE_POLICY
from ssik.solvers.ikgeo import general_6r
from ssik.solvers.ikgeo.spherical_two_parallel_polished import fast_solve, idealize

ARMS = ["rm65_ik", "rml63ii_ik", "rml63iii_ik", "m1013_ik", "m0609_ik", "piper_ik"]
_N = 12  # poses per stratum
_GENUINE = 1e-9  # FK residual of a genuine solution
_EXACT = 1e-11  # FK residual the polish reaches
_SAME = 1e-5  # two configurations are the same root (rad, modulo 2 pi)
_TIGHT = replace(DEFAULT_TOLERANCE_POLICY, subproblem_numerical=1e-11)


def _dist(a: Any, b: Any) -> float:
    d = (np.asarray(a) - np.asarray(b) + np.pi) % (2.0 * np.pi) - np.pi
    return float(np.max(np.abs(d)))


def _poses(m: Any) -> list[tuple[str, np.ndarray]]:
    lim = np.array(m._JOINT_LIMITS, dtype=np.float64)
    ideal = idealize(m._KB)
    assert ideal is not None
    guard = ideal.guard
    rng = np.random.default_rng(729)
    out = []
    for i in range(_N):
        out.append((f"uniform/{i}", rng.uniform(lim[:, 0], lim[:, 1])))
    for name, (lo, hi) in (("inside", (0.1, 1.0)), ("edge", (1.0, 4.0))):
        for i in range(_N):
            q = rng.uniform(lim[:, 0], lim[:, 1])
            q[4] = float(rng.uniform(lo, hi) * guard * rng.choice([-1.0, 1.0]))
            out.append((f"{name}/{i}", q))
    return out


def _oracle(m: Any, t: np.ndarray) -> list[np.ndarray]:
    found: list[np.ndarray] = []
    sols = [
        *general_6r.solve(m._KB, t, _TIGHT, allow_refinement=True, ufca=False)[0],
        *general_6r.solve(m._KB, t, DEFAULT_TOLERANCE_POLICY, ufca=False)[0],
    ]
    for s in sols:
        q = np.asarray(s.q, dtype=np.float64)
        if np.linalg.norm(m.fk(q) - t) < _GENUINE and all(_dist(q, f) > _SAME for f in found):
            found.append(q)
    return found


@pytest.mark.parametrize("native", [False, True], ids=["python", "native"])
@pytest.mark.parametrize("arm", ARMS)
def test_returns_every_solution_on_the_fast_path(arm: str, native: bool, tmp_path: Path) -> None:
    if native and not _native.native_available():
        pytest.skip("native extension not built")
    m = importlib.import_module(f"ssik.prebuilt.{arm}")
    assert m.SOLVER_NAME == "ikgeo.spherical_two_parallel_polished"
    record = []
    fast_poses = 0
    for pid, q in _poses(m):
        t = np.asarray(m.fk(q))
        fast = fast_solve(m._KB, t, DEFAULT_TOLERANCE_POLICY) is not None
        got = [np.asarray(s.q) for s in m.solve(t, respect_limits=False, native=native)]
        want = _oracle(m, t)
        missing = [w.tolist() for w in want if all(_dist(w, g) > _SAME for g in got)]
        worst = max((float(np.linalg.norm(m.fk(g) - t)) for g in got), default=0.0)
        twice = [(i, j) for i in range(len(got)) for j in range(i) if _dist(got[i], got[j]) < _SAME]
        record.append(
            {
                "pose": pid,
                "q": q.tolist(),
                "fast_path": fast,
                "returned": len(got),
                "oracle": len(want),
                "missing": missing,
                "worst_fk": worst,
                "same_root_pairs": twice,
            }
        )
        if fast:
            fast_poses += 1
            assert not missing, f"{arm} {pid}: fast path lacks {missing}"
            assert worst <= _EXACT, f"{arm} {pid}: FK {worst:.1e}"
            assert not twice, f"{arm} {pid}: a root returned twice {twice}"
    (tmp_path / f"{arm}_{'native' if native else 'python'}.json").write_text(
        json.dumps(record, indent=1)
    )
    # The family exists to take this path: most poses must.
    assert fast_poses >= len(record) // 2, (
        f"{arm}: only {fast_poses}/{len(record)} on the fast path"
    )
