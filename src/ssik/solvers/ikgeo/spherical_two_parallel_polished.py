"""Approximately-spherical-wrist 6R IK: closed-form seeds + polish (#729).

Some 6R URDFs are ``spherical_two_parallel`` arms up to rounding. A vendor
writes pi/2 as ``1.5708`` and the wrist axes miss a common point by ~5e-7 m
(Realman RM65, RML63), or by ~1e-5 m (Doosan M1013/M0609, AgileX PiPER). The
exact predicates (1e-8) reject them, so they would route to tier-2
``general_6r``. This solver does what the 7R ``*_polished`` families do: build
the nearest exact geometry once, run ``spherical_two_parallel`` on it, and
Newton-polish each candidate against the unmodified chain. Every returned
solution is polished on, and its residual measured against, the true chain.

Idealization (:func:`idealize`): the three wrist joint origins move to the
least-squares common point of their axes. The component perpendicular to an
axis is the idealization; the along-axis component is a gauge (FK-identical).
The tool point is held fixed in the last joint's frame.

Fallback: the polish is a local Newton step, so near the true arm's wrist
singularity it can stall, or two idealized candidates can converge onto one
root. That neighbourhood grows with the miss: its |sin q5|-width scales like
the square root of the miss over the reach (#729 comment). When the closed form
returns less than the full set of 8 (:func:`complete_branches`), any candidate
is inside the wrist guard, any polish stalls, or two polished candidates merge,
the pose is solved by ``general_6r`` on the true chain instead -- the solver
these arms used before.

Not covered: near-three-parallel arms (i2rt YAM, joints 1-3 parallel to
~3e-6 rad). ``three_parallel`` drops roots on YAM's exactly-parallel
idealization, and a missing seed is invisible to the polish, so they stay on
``general_6r``.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from ssik._kinbody import KinBody
from ssik.core.solution import Solution
from ssik.core.tolerances import DEFAULT_TOLERANCE_POLICY, TolerancePolicy
from ssik.kinematics.poe_fk import poe_forward_kinematics
from ssik.refinement import kinbody_jacobian, lm_refine
from ssik.subproblems._rotation import rotation_matrix

_LOG = logging.getLogger(__name__)
_SOLVER_NAME = "ikgeo.spherical_two_parallel_polished"

MAX_DRIFT_M = 1e-4
"""Largest wrist-concurrency miss (m) accepted. The largest shipped is PiPER's
5.9e-5 m."""

GUARD_SCALE = 10.0
"""Wrist-guard width in units of sqrt(miss / reach). Calibrated on the six
arms (#729): 3 lets a wrong set through at q5 = 3e-4 on PiPER; 10 had none in
a sweep from q5 = 0.1 down to 0."""

_SEED_FK_ATOL = 1e-2
"""Inner closed-form FK gate on the idealized chain. Loose on purpose: the
candidates are seeds; acceptance is the polish on the true chain."""

_POLISH_FK_ATOL = 1e-12
_POLISH_MAX_ITERS = 15
_MERGE_ATOL = 1e-6


@dataclass(frozen=True)
class Idealized:
    """The exact ``spherical_two_parallel`` chain nearest a near-exact one."""

    kb: KinBody
    """The idealized chain (candidates only)."""
    miss: float
    """Wrist-concurrency miss of the true chain (m)."""
    guard: float
    """|sin| of the wrist angle below which a candidate falls back."""


def _axes_origins(kb: KinBody) -> tuple[list[NDArray[np.float64]], NDArray[np.float64]]:
    axes = [np.asarray(j.axis, dtype=np.float64) / float(np.linalg.norm(j.axis)) for j in kb.joints]
    origins = np.cumsum([j.T_left[:3, 3] for j in kb.joints], axis=0)
    return axes, origins


def _wrist_point(
    axes: list[NDArray[np.float64]], origins: NDArray[np.float64]
) -> tuple[NDArray[np.float64], float]:
    mat = np.zeros((3, 3))
    vec = np.zeros(3)
    for i in (3, 4, 5):
        proj = np.eye(3) - np.outer(axes[i], axes[i])
        mat += proj
        vec += proj @ origins[i]
    point: NDArray[np.float64] = np.asarray(np.linalg.solve(mat, vec), dtype=np.float64)
    miss = max(float(np.linalg.norm(np.cross(point - origins[i], axes[i]))) for i in (3, 4, 5))
    return point, miss


def wrist_miss(kb: KinBody) -> float | None:
    """Wrist-concurrency miss (m) of a normalized 6R chain, or ``None`` when the
    chain is not a normalized all-revolute 6R or its wrist axes are parallel."""
    if len(kb.joints) != 6 or any(j.joint_type != "revolute" for j in kb.joints):
        return None
    # Normalized POE: pure-translation T_left, identity T_right before the tool.
    for i, j in enumerate(kb.joints):
        if not np.allclose(j.T_left[:3, :3], np.eye(3), atol=1e-12):
            return None
        if i < 5 and not np.allclose(j.T_right, np.eye(4), atol=1e-12):
            return None
    axes, origins = _axes_origins(kb)
    try:
        _point, miss = _wrist_point(axes, origins)
    except np.linalg.LinAlgError:
        return None
    return miss


def idealize(kb: KinBody) -> Idealized | None:
    """Nearest exact-wrist chain to ``kb``, or ``None`` if the miss exceeds
    :data:`MAX_DRIFT_M` (or ``kb`` is not a normalized 6R chain)."""
    miss = wrist_miss(kb)
    if miss is None or miss > MAX_DRIFT_M:
        return None
    axes, origins = _axes_origins(kb)
    point, _ = _wrist_point(axes, origins)
    new_origins = origins.copy()
    for i in (3, 4, 5):
        new_origins[i] = point
    joints = []
    prev = np.zeros(3)
    for i, j in enumerate(kb.joints):
        left = j.T_left.copy()
        left[:3, 3] = new_origins[i] - prev
        prev = new_origins[i]
        right = j.T_right
        if i == 5:
            right = right.copy()
            right[:3, 3] = right[:3, 3] + (origins[5] - new_origins[5])
        joints.append(replace(j, T_left=left, T_right=right, axis=axes[i]))
    ideal = KinBody(links=list(kb.links), joints=joints)
    reach = float(np.sum([np.linalg.norm(j.T_left[:3, 3]) for j in kb.joints]))
    reach += float(np.linalg.norm(kb.joints[5].T_right[:3, 3]))
    guard = GUARD_SCALE * math.sqrt(miss / max(reach, 1e-3))
    return Idealized(kb=ideal, miss=miss, guard=guard)


def wrist_sine(kb: KinBody, q: NDArray[np.float64]) -> float:
    """|sin| of the angle between joints 4 and 6's axes at ``q``: zero exactly at
    the spherical wrist's singularity. Normalized POE axes are base-frame, so
    joint ``i``'s world axis is the upstream rotations applied to it."""
    rot = np.eye(3)
    world = []
    for i, joint in enumerate(kb.joints):
        world.append(rot @ joint.axis)
        if i < 5:
            rot = rot @ rotation_matrix(joint.axis, float(q[i]))
    return float(np.linalg.norm(np.cross(world[3], world[5])))


_IDEAL_CACHE: dict[int, tuple[KinBody, Idealized | None]] = {}


def _cached_idealize(kb: KinBody) -> Idealized | None:
    """:func:`idealize`, once per chain object (an artifact reuses one ``_KB``)."""
    hit = _IDEAL_CACHE.get(id(kb))
    if hit is not None and hit[0] is kb:
        return hit[1]
    ideal = idealize(kb)
    if len(_IDEAL_CACHE) >= 64:
        _IDEAL_CACHE.clear()
    _IDEAL_CACHE[id(kb)] = (kb, ideal)
    return ideal


def _seeds(
    ideal: Idealized, t_target: NDArray[np.float64], policy: TolerancePolicy
) -> list[NDArray[np.float64]] | None:
    """Closed-form candidates on the idealized chain, or ``None`` to fall back."""
    from ssik.solvers.ikgeo import spherical_two_parallel

    loose = replace(policy, subproblem_numerical=max(_SEED_FK_ATOL, policy.subproblem_numerical))
    sols, _ = spherical_two_parallel.solve(ideal.kb, t_target, loose)
    seeds = []
    for s in sols:
        q = np.asarray(s.q, dtype=np.float64)
        if wrist_sine(ideal.kb, q) < ideal.guard:
            return None
        seeds.append(q)
    return seeds if complete_branches(seeds) else None


def complete_branches(seeds: list[NDArray[np.float64]]) -> bool:
    """Whether ``seeds`` is the full generic set: 4 arm branches, each with both wrists.

    A spherical-wrist arm has at most 8 solutions: two shoulders times two
    elbows (q1, q2, q3), each with two wrist flips. A closed form near a
    singularity can drop branches outright -- the native core loses a q5 ~ pi
    wrist, or a whole shoulder at a pose where the elbow and wrist are both
    singular (Doosan M1013, #729) -- and neither the wrist guard nor the polish
    can see a candidate it was not given. Only the full set is certain to have
    lost nothing, so anything less falls back: a reach-limited pose with four
    genuine solutions (about a fifth of Realman RML63's workspace) is solved by
    general_6r, as before.
    """
    if len(seeds) != 8:
        return False
    branches: list[tuple[NDArray[np.float64], int]] = []
    for q in seeds:
        for k, (arm, n) in enumerate(branches):
            if _same(q[:3], arm):
                branches[k] = (arm, n + 1)
                break
        else:
            branches.append((q[:3], 1))
    return len(branches) == 4 and all(n == 2 for _arm, n in branches)


def _same(a: NDArray[np.float64], b: NDArray[np.float64]) -> bool:
    d = (np.asarray(a) - np.asarray(b) + math.pi) % (2.0 * math.pi) - math.pi
    return float(np.max(np.abs(d))) < _MERGE_ATOL


def _polish(
    kb: KinBody, seeds: list[NDArray[np.float64]], t_target: NDArray[np.float64]
) -> list[Solution] | None:
    """Polish every seed on ``kb``; ``None`` if any stalls or two merge."""

    def fk(q: NDArray[np.float64]) -> NDArray[np.float64]:
        pose: NDArray[np.float64] = poe_forward_kinematics(kb, q)
        return pose

    def jac(q: NDArray[np.float64]) -> NDArray[np.float64]:
        j: NDArray[np.float64] = kinbody_jacobian(kb, q)
        return j

    out: list[Solution] = []
    for seed in seeds:
        res = lm_refine(
            seed,
            fk,
            t_target,
            fk_atol=_POLISH_FK_ATOL,
            max_iters=_POLISH_MAX_ITERS,
            jacobian_fn=jac,
        )
        if res is None:
            return None
        q, resid, _iters = res
        if any(_same(q, s.q) for s in out):
            return None
        out.append(Solution(q=q, fk_residual=resid, refinement_used="lm"))
    return out


def fast_solve(
    kb: KinBody, T_target: NDArray[np.float64], policy: TolerancePolicy
) -> list[Solution] | None:
    """The polished closed-form set, or ``None`` when the pose must fall back."""
    ideal = _cached_idealize(kb)
    if ideal is None:
        raise ValueError(f"{_SOLVER_NAME}: wrist miss exceeds {MAX_DRIFT_M} m or chain is not 6R")
    t_target = np.asarray(T_target, dtype=np.float64)
    seeds = _seeds(ideal, t_target, policy)
    return None if seeds is None else _polish(kb, seeds, t_target)


def solve(
    kb: KinBody,
    T_target: NDArray[np.float64],
    policy: TolerancePolicy = DEFAULT_TOLERANCE_POLICY,
    *,
    allow_refinement: bool = False,
    refinement_max_iters: int = 15,
    max_solutions: int | None = None,
    flag_continua: bool = False,
) -> tuple[list[Solution], bool]:
    """IK for an approximately-spherical-wrist ``spherical_two_parallel`` arm.

    Same contract as :func:`ssik.solvers.ikgeo.spherical_two_parallel.solve`:
    ``(solutions, is_ls)``, each ``fk_residual`` measured on ``kb``. Falls back
    to :func:`ssik.solvers.ikgeo.general_6r.solve` on ``kb`` for the whole pose
    near the wrist singularity (module docstring); ``allow_refinement``,
    ``refinement_max_iters`` and ``flag_continua`` are forwarded to it. The
    polish always runs, and its solutions are isolated roots (never flagged).
    """
    if max_solutions is not None and max_solutions < 1:
        raise ValueError(f"max_solutions must be >= 1 or None; got {max_solutions}")
    fast = fast_solve(kb, T_target, policy)
    if fast is None:
        from ssik.solvers.ikgeo import general_6r

        _LOG.info("%s: near the wrist singularity, falling back to general_6r", _SOLVER_NAME)
        return general_6r.solve(
            kb,
            T_target,
            policy,
            allow_refinement=allow_refinement,
            refinement_max_iters=refinement_max_iters,
            max_solutions=max_solutions,
            flag_continua=flag_continua,
            ufca=False,
        )
    if max_solutions is not None:
        fast = fast[:max_solutions]
    return fast, len(fast) == 0
