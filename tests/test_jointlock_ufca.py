"""The jointlock 7R arms with UFCA per lock sample, end to end (#738).

A jointlock.seven_r arm (Rizon 4, Rizon 10, Kassow KR810) locks one joint at
16 fixed values and solves each locked 6R sub-chain. Each sample now tries
UFCA first, with the near-singular guard of
``ssik.solvers.ikgeo.general_6r_ufca``, and falls back to its inner solver
(cached Raghavan-Roth, or Husty-Pfurner on the KR810) only when UFCA declines.
Every check runs the shipped artifact ``solve()`` on both backends.

Reference. The same Python solve with UFCA off (``seven_r.solve(...,
ufca=False)``, the inner solvers alone): its genuine roots (FK below 1e-9) at
an on-grid lock value. The artifact must return each of them, close FK to the
default policy's 1e-5 on every root it returns, and return no root twice. A
root at an off-grid lock value comes from the T-perturbation rescue, which runs
only when the sweep finds nothing and samples a continuous self-motion
manifold, so two such sets need not match root for root. Poses come from the
native-parity gate: uniform, near-limit and its sigma_min-minimised
near-singular configurations.

Repeatability. On the native backend, every target solves to the same bytes on
every call, serially and from several threads at once.

Artifact. Each arm writes its per-pose counts as JSON under pytest's
``tmp_path``; rerun with ``pytest tests/test_jointlock_ufca.py
--basetemp=<dir>`` to inspect it. The poses are the committed ones, so they are
the same on every run.
"""

from __future__ import annotations

import importlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ssik import _native
from ssik.solvers.jointlock import seven_r
from tests import _native_parity as npar

ARMS = ["rizon4_ik", "rizon10_ik", "kassow_kr810_ik"]
_N = 6  # poses per stratum
_GENUINE = 1e-9
_GATE = 1e-5
_SAME = 1e-5


def _dist(a: Any, b: Any) -> float:
    d = (np.asarray(a) - np.asarray(b) + np.pi) % (2.0 * np.pi) - np.pi
    return float(np.max(np.abs(d)))


def _targets(arm: str, m: Any) -> list[tuple[str, np.ndarray]]:
    poses = npar._full_poses(arm)
    return [
        (f"{st}/{i}", np.asarray(m.fk(q)))
        for st in ("uniform", "near_limit", "near_singular")
        for i, q in enumerate(poses[st][:_N])
    ]


def _on_grid(m: Any, q: np.ndarray) -> bool:
    lock = q[m._LOCK_IDX]
    return bool(np.min(np.abs((m._LOCK_SAMPLES - lock + np.pi) % (2 * np.pi) - np.pi)) < 1e-12)


@pytest.fixture
def ufca_off() -> Any:
    """Run the Python jointlock sweep with its inner solvers alone."""

    def run(m: Any, t: np.ndarray) -> list[Any]:
        defaults = seven_r.solve.__kwdefaults__
        assert defaults is not None
        defaults["ufca"] = False
        try:
            return list(m.solve(t, respect_limits=False, native=False))
        finally:
            defaults["ufca"] = True

    return run


@pytest.mark.parametrize("native", [False, True], ids=["python", "native"])
@pytest.mark.parametrize("arm", ARMS)
def test_keeps_every_inner_solver_root(
    arm: str, native: bool, ufca_off: Any, tmp_path: Path
) -> None:
    if native and not _native.native_available():
        pytest.skip("native extension not built")
    m = importlib.import_module(f"ssik.prebuilt.{arm}")
    assert m.SOLVER_NAME == "jointlock.seven_r"
    record = []
    for pid, t in _targets(arm, m):
        ref = [
            np.asarray(s.q)
            for s in ufca_off(m, t)
            if _on_grid(m, np.asarray(s.q)) and np.linalg.norm(m.fk(s.q) - t) < _GENUINE
        ]
        got = [np.asarray(s.q) for s in m.solve(t, respect_limits=False, native=native)]
        missing = [r.tolist() for r in ref if all(_dist(r, g) > _SAME for g in got)]
        worst = max((float(np.linalg.norm(m.fk(g) - t)) for g in got), default=0.0)
        twice = [(i, j) for i in range(len(got)) for j in range(i) if _dist(got[i], got[j]) < _SAME]
        record.append(
            {
                "pose": pid,
                "reference_on_grid": len(ref),
                "returned": len(got),
                "missing": missing,
                "worst_fk": worst,
                "same_root_pairs": twice,
            }
        )
        assert not missing, f"{arm} {pid}: lost inner-solver roots {missing}"
        assert worst <= _GATE, f"{arm} {pid}: FK {worst:.1e}"
        assert not twice, f"{arm} {pid}: a root returned twice {twice}"
    (tmp_path / f"{arm}_{'native' if native else 'python'}.json").write_text(
        json.dumps(record, indent=1)
    )


@pytest.mark.parametrize("arm", ARMS)
def test_native_solves_are_repeatable_and_thread_safe(arm: str) -> None:
    if not _native.native_available():
        pytest.skip("native extension not built")
    m = importlib.import_module(f"ssik.prebuilt.{arm}")
    targets = [t for _, t in _targets(arm, m)]

    def run(t: np.ndarray) -> bytes:
        sols = m.solve(t, respect_limits=False, native=True)
        return b"".join(np.asarray(s.q, dtype=np.float64).tobytes() for s in sols)

    first = [run(t) for t in targets]
    assert [run(t) for t in targets] == first, f"{arm}: a serial re-solve differs"
    with ThreadPoolExecutor(max_workers=8) as pool:
        assert list(pool.map(run, targets * 2)) == first * 2, f"{arm}: a concurrent solve differs"
