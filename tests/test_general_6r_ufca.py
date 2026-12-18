"""``ikgeo.general_6r`` arms with the UFCA fast path, end to end (#738).

A ``general_6r`` arm solves a regular target with UFCA and a target UFCA
reports as degenerate with Raghavan-Roth (RR). Every check runs the shipped
artifact ``solve()`` on both backends.

Oracle. For each pose, the union of the genuine solutions (FK on the arm's own
chain below 1e-9, distinct modulo 2 pi) of two RR solves, one with a tight
policy and refinement and one with the default policy, so the reference does
not use UFCA. Where UFCA answers (the fast path), the artifact must return
every oracle root, close FK to 1e-10, and return no root twice. Where it does
not, the artifact is the RR artifact of 9.2.0 and is held to that. Poses are
uniform within the joint limits, at special joint values (0 and multiples of
pi/2, where roots repeat and RR's back-substitution is hardest, #595), near the
wrist (q5 within 1e-3 rad of 0), at the native-parity gate's sigma_min-minimised
near-singular configurations (where UFCA can report a target regular yet miss
roots, so the fast path must defer them to RR), and out of reach (no solution
on any path).

Repeatability. Every target, whichever path solves it, returns the same bytes
on every native call, serially and from several threads at once: UFCA's fixed
triple means its solve writes nothing, and RR's QZ draws its exceptional
shifts from a generator of its own (#740).

Artifact. Each arm writes its per-pose counts and worst residuals as JSON under
pytest's ``tmp_path``; rerun with ``pytest tests/test_general_6r_ufca.py
--basetemp=<dir>`` to inspect it. Seeds are fixed, so the poses are the same on
every run.
"""

from __future__ import annotations

import importlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ssik import _native
from ssik.core.tolerances import DEFAULT_TOLERANCE_POLICY
from ssik.solvers.ikgeo import general_6r
from ssik.solvers.ikgeo.general_6r_ufca import fast_solve
from tests import _native_parity as npar

ARMS = [
    "jaco2_ik",
    "xarm6_ik",
    "fanuc_crx3ia_ik",
    "fanuc_crx5ia_ik",
    "fanuc_crx10ia_ik",
    "fanuc_crx10ialp_ik",
    "fanuc_crx20ial_ik",
    "fanuc_crx30ia_ik",
    "fanuc_crx10ial_ik",
    "yam_ik",
    "big_yam_ik",
    "gen3_lite_ik",
    "hc10_ik",
    "xmatecr7_ik",
    "xmatesr3_ik",
]
_N = 10  # poses per stratum
_GENUINE = 1e-9  # FK residual of a genuine solution
_EXACT = 1e-10  # FK residual of a fast-path solution
_SAME = 1e-5  # two configurations are the same root (rad, modulo 2 pi)
_TIGHT = replace(DEFAULT_TOLERANCE_POLICY, subproblem_numerical=1e-11)


def _dist(a: Any, b: Any) -> float:
    d = (np.asarray(a) - np.asarray(b) + np.pi) % (2.0 * np.pi) - np.pi
    return float(np.max(np.abs(d)))


def _poses(m: Any, arm: str) -> list[tuple[str, np.ndarray]]:
    lo = np.array([lim[0] if lim else -np.pi for lim in m._JOINT_LIMITS])
    hi = np.array([lim[1] if lim else np.pi for lim in m._JOINT_LIMITS])
    rng = np.random.default_rng(738)
    out = []
    for i in range(_N):
        out.append((f"uniform/{i}", np.asarray(m.fk(rng.uniform(lo, hi)))))
    for i in range(_N):
        q = rng.integers(-2, 3, 6) * (np.pi / 2)
        out.append((f"special/{i}", np.asarray(m.fk(q))))
    for i in range(_N):
        q = rng.uniform(lo, hi)
        q[4] = float(rng.uniform(-1e-3, 1e-3))
        out.append((f"near_wrist/{i}", np.asarray(m.fk(q))))
    for i, q in enumerate(npar._full_poses(arm)["near_singular"]):
        out.append((f"near_singular/{i}", np.asarray(m.fk(q))))
    for i in range(3):
        t = np.asarray(m.fk(rng.uniform(lo, hi))).copy()
        t[:3, 3] *= 5.0
        out.append((f"unreachable/{i}", t))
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
    assert m.SOLVER_NAME == "ikgeo.general_6r"
    record = []
    fast_poses = 0
    for pid, t in _poses(m, arm):
        fast = fast_solve(m._KB, t, DEFAULT_TOLERANCE_POLICY.subproblem_numerical) is not None
        got = [np.asarray(s.q) for s in m.solve(t, respect_limits=False, native=native)]
        want = _oracle(m, t)
        missing = [w.tolist() for w in want if all(_dist(w, g) > _SAME for g in got)]
        worst = max((float(np.linalg.norm(m.fk(g) - t)) for g in got), default=0.0)
        twice = [(i, j) for i in range(len(got)) for j in range(i) if _dist(got[i], got[j]) < _SAME]
        record.append(
            {
                "pose": pid,
                "fast_path": fast,
                "returned": len(got),
                "oracle": len(want),
                "missing": missing,
                "worst_fk": worst,
                "same_root_pairs": twice,
            }
        )
        if pid.startswith("unreachable"):
            assert not got, f"{arm} {pid}: {len(got)} solutions out of reach"
        if fast:
            fast_poses += 1
            assert not missing, f"{arm} {pid}: fast path lacks {missing}"
            assert worst <= _EXACT, f"{arm} {pid}: FK {worst:.1e}"
            assert not twice, f"{arm} {pid}: a root returned twice {twice}"
    (tmp_path / f"{arm}_{'native' if native else 'python'}.json").write_text(
        json.dumps(record, indent=1)
    )
    # UFCA is the path for a target away from singular configurations: nearly
    # every uniform target must take it.
    uniform = [r for r in record if str(r["pose"]).startswith("uniform")]
    taken = sum(bool(r["fast_path"]) for r in uniform)
    assert taken >= len(uniform) - 1, f"{arm}: only {taken}/{len(uniform)} uniform on UFCA"
    assert fast_poses > 0


@pytest.mark.parametrize("arm", ARMS)
def test_native_solves_are_repeatable_and_thread_safe(arm: str) -> None:
    """Every target, on UFCA or on RR, solves to the same bytes on every call,
    serially and from several threads at once (#740: RR's QZ once drew shifts
    from the global std::rand(), so a degenerate target varied per call)."""
    if not _native.native_available():
        pytest.skip("native extension not built")
    m = importlib.import_module(f"ssik.prebuilt.{arm}")
    targets = [t for _, t in _poses(m, arm)]

    def run(t: np.ndarray) -> bytes:
        sols = m.solve(t, respect_limits=False, native=True)
        return b"".join(np.asarray(s.q, dtype=np.float64).tobytes() for s in sols)

    first = [run(t) for t in targets]
    again = [run(t) for t in targets]
    assert again == first, f"{arm}: a serial re-solve differs"
    with ThreadPoolExecutor(max_workers=8) as pool:
        threaded = list(pool.map(run, targets * 3))
    assert threaded == first * 3, f"{arm}: a concurrent solve differs"
