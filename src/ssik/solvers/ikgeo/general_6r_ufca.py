"""UFCA fast path for ``ikgeo.general_6r`` arms (#738).

UFCA (``ssik._vendor.ufca_ik``) returns every isolated IK solution of a 6R arm
from one 16 x 16 eigenvalue problem, with a 24 x 24 fallback, and reports a
target with a continuum of solutions, or a singular Jacobian at a solution, as
degenerate. A ``general_6r`` arm takes its solutions when the target is
regular and solves it with Raghavan-Roth otherwise, so the continuum slide and
the rescue see exactly what they saw before.

The arm is handed to UFCA in its own form, ``T = B Rz(q1) F1 ... Rz(q6) F6``:
each POE joint rotates about its axis through the origin of its frame, which a
fixed rotation ``A_i`` taking z to the axis turns into a z rotation. The set
of retained joints UFCA tries first is fixed once per arm (``freeze``), so a
solve depends on nothing but the arm and the target, as in the native port
(``ssik_cpp/solvers/general_6r_ufca.hpp``), which builds the same chain.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ssik._kinbody import KinBody
from ssik._vendor.ufca_ik import UfcaIK
from ssik.core.solution import Solution
from ssik.kinematics.poe_fk import poe_forward_kinematics

__all__ = ["axis_frame", "fast_solve", "ufca_chain"]


def axis_frame(axis: NDArray[np.float64]) -> NDArray[np.float64]:
    """A rotation (4 x 4) whose z axis is ``axis``; mirrors the C++ ``axis_frame``."""
    u = np.asarray(axis, dtype=np.float64)
    u = u / np.linalg.norm(u)
    h = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = np.cross(h, u)
    x /= np.linalg.norm(x)
    y = np.cross(u, x)
    a = np.eye(4)
    a[:3, 0], a[:3, 1], a[:3, 2] = x, y, u
    return a


def ufca_chain(kb: KinBody) -> tuple[NDArray[np.float64], list[NDArray[np.float64]]]:
    """``(B, [F1..F6])`` with ``FK_kb(q) = B Rz(q1) F1 ... Rz(q6) F6``."""
    js = kb.joints
    a = [axis_frame(j.axis) for j in js]
    a_inv = [m.T for m in a]  # rotations: the inverse is the transpose
    b = js[0].T_left @ a[0]
    f = [a_inv[i] @ js[i].T_right @ js[i + 1].T_left @ a[i + 1] for i in range(5)]
    f.append(a_inv[5] @ js[5].T_right)
    return b, f


_CACHE: dict[int, tuple[KinBody, UfcaIK]] = {}


def _cached_solver(kb: KinBody) -> UfcaIK:
    """One frozen UFCA solver per chain object (an artifact reuses one ``_KB``)."""
    hit = _CACHE.get(id(kb))
    if hit is not None and hit[0] is kb:
        return hit[1]
    b, f = ufca_chain(kb)
    # The vendored module is untyped (it stays as close to upstream as possible).
    ik = UfcaIK(b, f)  # type: ignore[no-untyped-call]
    ik.freeze()  # type: ignore[no-untyped-call]
    if len(_CACHE) >= 64:
        _CACHE.clear()
    _CACHE[id(kb)] = (kb, ik)
    return ik


def fast_solve(kb: KinBody, T_target: NDArray[np.float64], fk_atol: float) -> list[Solution] | None:
    """Every isolated solution of a regular target, or ``None`` to solve it with RR.

    ``None`` too when a returned solution misses ``fk_atol`` on ``kb``, which a
    caller tightening the FK gate below UFCA's 1e-12 pose residual can cause.
    """
    t = np.asarray(T_target, dtype=np.float64)
    ik = _cached_solver(kb)
    info: dict[str, object] = {}
    qs = ik.ik_frozen(t, info)  # type: ignore[no-untyped-call]
    if not info["regular"]:
        return None
    out = []
    for q in qs:
        q = np.asarray(q, dtype=np.float64)
        res = float(np.linalg.norm(poe_forward_kinematics(kb, q) - t))
        if res > fk_atol:
            return None
        out.append(Solution(q=q, fk_residual=res))
    return out
