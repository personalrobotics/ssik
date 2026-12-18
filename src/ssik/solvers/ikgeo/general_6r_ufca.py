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
from ssik.refinement import kinbody_fk_jacobian_batch

__all__ = ["SIGMA_MIN", "axis_frame", "fast_solve", "frozen_solver", "ufca_chain"]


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


def frozen_solver(kb: KinBody) -> UfcaIK:
    """A UFCA solver for ``kb`` with its retained-joint choice fixed (uncached)."""
    b, f = ufca_chain(kb)
    # The vendored module is untyped (it stays as close to upstream as possible).
    ik = UfcaIK(b, f)  # type: ignore[no-untyped-call]
    ik.freeze()  # type: ignore[no-untyped-call]
    return ik


def _cached_solver(kb: KinBody) -> UfcaIK:
    """One frozen UFCA solver per chain object (an artifact reuses one ``_KB``)."""
    hit = _CACHE.get(id(kb))
    if hit is not None and hit[0] is kb:
        return hit[1]
    ik = frozen_solver(kb)
    if len(_CACHE) >= 64:
        _CACHE.clear()
    _CACHE[id(kb)] = (kb, ik)
    return ik


# UFCA's answer is taken only if every returned solution's spatial Jacobian has
# its smallest singular value at least this (#738). Near a singular
# configuration UFCA can report a target as regular yet miss roots: on the
# parity gate's 4,705 poses of the 15 general_6r arms, every regular target
# where it missed a genuine RR root returned a solution with sigma_min below
# 9e-5, or returned none. 1e-3 keeps 99% of uniform targets on UFCA.
# scripts/survey_ufca_guard.py reproduces this measurement.
SIGMA_MIN = 1e-3


def fast_solve(
    kb: KinBody, T_target: NDArray[np.float64], fk_atol: float, ik: UfcaIK | None = None
) -> list[Solution] | None:
    """Every isolated solution of a regular target, or ``None`` to solve it with RR.

    ``None`` also when UFCA returns no solution, when a returned solution has a
    Jacobian smallest singular value below :data:`SIGMA_MIN` (the target is
    near a singular configuration, where UFCA can miss roots), or when one
    misses ``fk_atol`` on ``kb``, which a caller tightening the FK gate below
    UFCA's 1e-12 pose residual can cause. ``ik`` is a frozen solver for ``kb``
    (:func:`frozen_solver`) for a caller that keeps its own; by default one is
    cached per ``kb`` object.
    """
    t = np.asarray(T_target, dtype=np.float64)
    if ik is None:
        ik = _cached_solver(kb)
    info: dict[str, object] = {}
    qs = np.asarray(ik.ik_frozen(t, info), dtype=np.float64)  # type: ignore[no-untyped-call]
    if not info["regular"] or len(qs) == 0:
        return None
    fk, jac = kinbody_fk_jacobian_batch(kb, qs)
    # sigma_min^2 as the smallest eigenvalue of J^T J, as the C++ port computes it.
    if not np.min(np.linalg.eigvalsh(np.swapaxes(jac, 1, 2) @ jac)) >= SIGMA_MIN**2:
        return None
    out = []
    for q, f in zip(qs, fk, strict=True):
        res = float(np.linalg.norm(f - t))
        if res > fk_atol:
            return None
        out.append(Solution(q=q, fk_residual=res))
    return out
