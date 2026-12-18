"""Universal 7R IK via joint-locking + sweep over a tier-0/1 6R sub-solver.

For any 7-DOF revolute arm, fixing one joint collapses the chain to a 6R
arm whose IK is analytical for most commercial topologies. This solver:

1. **Auto-selects the lock joint** (done once per KinBody) by trying each
   of the 7 joints and ranking the resulting 6R sub-chain by the
   strongest tier-0 / tier-1 solver it matches. Pure topology test, no
   pose involved.
2. Sweeps the lock joint over N samples (or a user-supplied list).
3. At each sample, dispatches the 6R sub-chain to the best-matching
   ikgeo solver and collects its IK solutions, padded back to 7D with
   the locked angle.
4. Deduplicates the full 7D output in angle space.

This one solver covers Franka Panda, FR3, KUKA iiwa, Flexiv Rizon,
Kinova Gen3, uFactory xArm7, and any other 7R arm -- all by reusing
the tier-0 speed of the inner 6R solvers.

## Completeness note

Sampling a single redundant joint returns a 1D slice of the 2D IK
manifold. With N=16 default samples we get ~16 * (up-to-8) = up to
128 candidate solutions per target; after dedup typically 16-32 are
distinct. Users who need exact redundancy parametrisation should
eventually use a specialist solver (``specialist.geofik`` for Franka,
``specialist.stereo_sew`` for iiwa / SRS arms). This generic wrapper
is the "works now, works everywhere" fallback.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import replace

import numpy as np
from numpy.typing import NDArray

from ssik._kinbody import Joint, KinBody
from ssik._vendor.ufca_ik import UfcaIK
from ssik.core.solution import Solution
from ssik.core.tolerances import DEFAULT_TOLERANCE_POLICY, TolerancePolicy
from ssik.kinematics._scalar3 import _se3_inv
from ssik.kinematics.poe_to_dh import poe_to_dh
from ssik.kinematics.predicates import (
    axis_parallel,
    three_consecutive_intersecting,
    three_consecutive_parallel,
)
from ssik.kinematics.reverse import map_reversed_q, reverse_kinematic_chain
from ssik.postprocess import _onto_limits
from ssik.refinement import dedup_by_wrap_close
from ssik.solvers.husty_pfurner import general_6r as hp_general_6r
from ssik.solvers.ikgeo import (
    general_6r as rr_general_6r,
)
from ssik.solvers.ikgeo import (
    spherical,
    spherical_two_intersecting,
    spherical_two_parallel,
    three_parallel,
    two_intersecting,
    two_parallel,
)
from ssik.solvers.ikgeo._raghavan_roth import primed_linearity_for_dh
from ssik.solvers.ikgeo.general_6r_ufca import fast_solve, frozen_solver
from ssik.subproblems._rotation import rotation_matrix

__all__ = ["choose_lock_joint", "solve"]

_DEFAULT_SAMPLES = 16
_SOLVER_NAME = "jointlock.seven_r"
_LOG = logging.getLogger(__name__)
_TWO_PI = 2.0 * np.pi


def _wrap_to_limits_inplace(q: NDArray[np.float64], kb: KinBody) -> NDArray[np.float64]:
    """Try ``q ± k*2π`` per revolute joint to bring it into URDF limits.
    Returns the (possibly modified) ``q``; mutates in place for speed.
    Joints with ``limits=None`` or prismatic type are left alone. A value
    within round-off of a limit lands on it, as in ``postprocess.wrap_to_limits``
    (#624), so this pre-filter keeps what ``finalize_solutions`` keeps.
    """
    for i, j in enumerate(kb.joints):
        if j.limits is None or j.joint_type != "revolute":
            continue
        lo, hi = j.limits
        qi = float(q[i])
        for k in (0, 1, -1, 2, -2):
            v = _onto_limits(qi + _TWO_PI * k, lo, hi)
            if v is not None:
                q[i] = v
                break
    return q


def _in_limits(q: NDArray[np.float64], kb: KinBody) -> bool:
    """Check every joint's q against the KinBody's limits, up to the
    round-off band of ``postprocess.respect_limits`` (#624)."""
    for i, j in enumerate(kb.joints):
        if j.limits is None:
            continue
        if _onto_limits(float(q[i]), j.limits[0], j.limits[1]) is None:
            return False
    return True


def _lock_joint(kb: KinBody, lock_idx: int, q_lock: float) -> KinBody:
    """Return a 6R KinBody with joint ``lock_idx`` folded out of the chain.

    The locked rotation ``R = R(axes[lock_idx], q_lock)`` is propagated
    through every subsequent joint's axis and offset via similarity
    transform, then absorbed into the last joint's ``T_right`` (composing
    with any existing ``R_home`` rotation). This preserves the POE
    invariant that ``T_left`` and (for non-final joints) ``T_right`` are
    pure translations — the assumption every IK-Geo solver relies on.

    Algebra: at the lock point the chain has
    ``... T_left[k] @ R @ T_right[k] @ T_left[k+1] @ R(axes[k+1], q[k+1]) @ ...``
    Pushing R to the right by similarity (``R @ M = M' @ R`` where ``M'``
    has axes/translations rotated by R), R eventually lands at the
    rightmost position and becomes part of ``T_right[-1]``.
    """
    if not (0 <= lock_idx < len(kb.joints)):
        raise IndexError(f"lock_idx {lock_idx} out of range")

    locked = kb.joints[lock_idx]
    last_idx = len(kb.joints) - 1
    R_lock = rotation_matrix(locked.axis, q_lock)

    new_joints: list[Joint] = []
    for i, j in enumerate(kb.joints):
        if i == lock_idx:
            continue
        if i < lock_idx:
            # Pre-lock joints unchanged.
            new_joints.append(replace(j, dof_index=len(new_joints)))
            continue

        # Post-lock joints: rotate axis and translations by R_lock as
        # the locked rotation propagates through them via similarity.
        # The rotation BLOCK of T_left and T_right stays identity for
        # intermediate joints; only the LAST joint's T_right absorbs
        # R_lock as its final rotation (composing with any R_home).
        new_axis = R_lock @ j.axis
        new_T_left = np.eye(4)
        new_T_left[:3, 3] = R_lock @ j.T_left[:3, 3]
        new_T_right = np.eye(4)
        new_T_right[:3, 3] = R_lock @ j.T_right[:3, 3]
        if i == last_idx:
            # End of chain: R_lock lands here, composed with any existing
            # R_home rotation in the original T_right.
            new_T_right[:3, :3] = R_lock @ j.T_right[:3, :3]

        if i == lock_idx + 1:
            # Absorb the locked-joint translation contribution: the chain
            # had ``T_left[k] @ R @ T_right[k] @ T_left[k+1]`` which (in
            # the typical POE case where T_left[k] and T_right[k] are pure
            # translations) factors as
            #   trans(t_left[k] + R(t_right[k] + t_left[k+1])) @ rot4(R)
            # The rot4(R) then propagates through subsequent joints via
            # similarity, eventually landing in T_right[-1].
            t_combined = locked.T_left[:3, 3] + R_lock @ (locked.T_right[:3, 3] + j.T_left[:3, 3])
            new_T_left[:3, 3] = t_combined
            new_T_left[:3, :3] = np.eye(3)

        new_joints.append(
            replace(
                j,
                axis=new_axis,
                T_left=new_T_left,
                T_right=new_T_right,
                dof_index=len(new_joints),
            )
        )

    if lock_idx == last_idx:
        # Locking the final joint: there are no downstream joints to propagate
        # R_lock through, so the loop above left the locked joint's fixed
        # transform ``T_left @ Rot(axis, q_lock) @ T_right`` out entirely. Absorb
        # it into the new last joint's T_right (now the final joint, so it may
        # carry this rotation on top of its own translation).
        r_lock4 = np.eye(4)
        r_lock4[:3, :3] = R_lock
        absorbed = locked.T_left @ r_lock4 @ locked.T_right
        prev = new_joints[-1]
        new_joints[-1] = replace(prev, T_right=prev.T_right @ absorbed)

    # Drop one link to preserve N+1 links / N joints. Drop the link
    # immediately after the locked joint (or the locked joint's own link
    # if locking the last joint).
    drop_link_idx = lock_idx if lock_idx == last_idx else lock_idx + 1
    new_links = [link for i, link in enumerate(kb.links) if i != drop_link_idx]

    return KinBody(links=new_links, joints=new_joints)


# ---------------------------------------------------------------------------
# Lock-joint selection by topology rank.
# ---------------------------------------------------------------------------


def _topology_rank_direct(sub_kb: KinBody, policy: TolerancePolicy) -> tuple[int, str]:
    """Score a 6R KinBody by its best matching solver family at canonical
    sub-chain positions: parallel triple at ``(1, 2, 3)`` and spherical
    wrist at ``(3, 4, 5)``. Sub-chains whose structure sits elsewhere are
    handled by :func:`_topology_rank` via chain reversal.
    """
    # Tier-0 closed-form: rank 0 = best.
    if three_consecutive_parallel(sub_kb.joints, policy) == (1, 2, 3):
        return (0, "three_parallel")
    if three_consecutive_intersecting(sub_kb.joints, policy) == (3, 4, 5):
        p1_norm = float(np.linalg.norm(sub_kb.joints[1].T_left[:3, 3]))
        p1_on_axis = p1_norm < policy.axis_intersect
        j12_parallel = axis_parallel(sub_kb.joints[1].axis, sub_kb.joints[2].axis, policy)
        if p1_on_axis and j12_parallel:
            # Both specializations match; pick parallel (smaller IK set typically).
            return (0, "spherical_two_parallel")
        if j12_parallel:
            return (0, "spherical_two_parallel")
        if p1_on_axis:
            return (0, "spherical_two_intersecting")
        return (1, "spherical")  # generic spherical wrist
    # Tier-1 univariate: rank 2.
    p5_norm = float(np.linalg.norm(sub_kb.joints[5].T_left[:3, 3]))
    if p5_norm < policy.axis_intersect:
        return (2, "two_intersecting")
    if axis_parallel(sub_kb.joints[1].axis, sub_kb.joints[2].axis, policy):
        return (2, "two_parallel")
    # Tier-2 fallback (universal 6R analytical via Husty-Pfurner).
    # HP handles arms where no Pieper / parallel-axis predicate matches
    # the locked sub-chain (typical for KUKA iiwa / Rizon / non-Pieper 7R
    # arms). HP's perturbation path (#176) covers the measure-zero
    # singularities common in locked-7R DHs (Tv2 case [a_1=0, a_2=0]).
    # Faster than Raghavan-Roth for these symmetric DHs (RR's m_quad
    # conditioning blows up; empirically RR takes 25-60 s on iiwa14
    # locked sub-chains while HP takes 100-220 ms).
    return (3, "husty_pfurner.general_6r")


def _topology_rank(sub_kb: KinBody, policy: TolerancePolicy) -> tuple[int, str]:
    """Score a 6R KinBody by its best matching solver family, considering
    both the original chain ordering and the chain reversal.

    Lower rank = better. Returns ``(rank, solver_name)`` where
    ``solver_name`` is either a plain name (e.g. ``"three_parallel"``)
    for the original chain or a ``"reversed:..."`` prefixed name when
    reversal lands the kinematic structure at a canonical position.

    The reversal pre-pass closes the EAIK ``REVERSED`` decomposition
    family: arms whose post-lock 6R sub-chain has its spherical wrist or
    parallel triple at the BASE (not the END) of the chain. Franka Panda
    after locking joint 4 is the canonical example -- joints 0,1,2 of
    the sub-chain all pass through the shoulder origin, so reversing
    the chain places the spherical wrist at sub-chain positions
    ``(3, 4, 5)`` where :mod:`ssik.solvers.ikgeo.spherical_two_parallel`
    matches it directly.
    """
    orig_rank, orig_name = _topology_rank_direct(sub_kb, policy)
    if orig_rank == 0:
        # Already a tier-0 closed-form match on the original chain --
        # reversal can't beat that.
        return (orig_rank, orig_name)

    # Try the reversed chain. If it ranks better, use the reversed
    # dispatch path.
    sub_kb_rev = reverse_kinematic_chain(sub_kb)
    rev_rank, rev_name = _topology_rank_direct(sub_kb_rev, policy)
    if rev_rank < orig_rank:
        return (rev_rank, "reversed:" + rev_name)
    return (orig_rank, orig_name)


def choose_lock_joint(kb: KinBody, policy: TolerancePolicy = DEFAULT_TOLERANCE_POLICY) -> int:
    """Return the joint index whose locked sub-chain (at the rest pose)
    matches the best-ranked solver.

    Pure function of kinematic topology, called once per arm. The
    *actual* inner-solver dispatch happens per-sample inside
    :func:`solve` because rotating downstream axes by ``R_lock`` can
    change which tier-0/1 specialization applies at each q_lock.
    """
    if len(kb.joints) != 7:
        raise ValueError(f"jointlock.seven_r requires 7 joints; got {len(kb.joints)}")

    best: tuple[int, int] | None = None  # (rank, lock_idx)
    for lock_idx in range(7):
        sub_kb = _lock_joint(kb, lock_idx, 0.0)
        rank, _ = _topology_rank(sub_kb, policy)
        if best is None or rank < best[0]:
            best = (rank, lock_idx)

    assert best is not None
    return best[1]


# ---------------------------------------------------------------------------
# Dispatch: map solver name -> solver function.
# ---------------------------------------------------------------------------


# Frozen UFCA solvers of each lock sample's 6R sub-chain (#738), per 7R chain
# object: {id(kb): (kb, {(lock_idx, q_lock): (sub_kb, solver)})}. Fixing a
# solver's retained joints costs 60-550 ms in NumPy, so it is paid once per
# sample of an arm (an artifact or a Manipulator keeps one kb), not per solve.
_UFCA_LOCKS: dict[int, tuple[KinBody, dict[tuple[int, float], tuple[KinBody, UfcaIK]]]] = {}


def _ufca_lock(kb: KinBody, lock_idx: int, q_lock: float) -> tuple[KinBody, UfcaIK]:
    """The locked sub-chain at ``q_lock`` and its frozen UFCA solver, cached."""
    hit = _UFCA_LOCKS.get(id(kb))
    if hit is None or hit[0] is not kb:
        if len(_UFCA_LOCKS) >= 16:
            _UFCA_LOCKS.clear()
        hit = (kb, {})
        _UFCA_LOCKS[id(kb)] = hit
    key = (lock_idx, q_lock)
    entry = hit[1].get(key)
    if entry is None:
        sub_kb = _lock_joint(kb, lock_idx, q_lock)
        entry = (sub_kb, frozen_solver(sub_kb))
        hit[1][key] = entry
    return entry


def _dispatch(
    solver_name: str,
    sub_kb: KinBody,
    T_target: NDArray[np.float64],
    policy: TolerancePolicy,
    *,
    allow_refinement: bool,
    refinement_max_iters: int,
    max_solutions: int | None = None,
    cached_rr_only: bool = False,
) -> tuple[list[Solution], bool]:
    """Call the named ikgeo solver on ``sub_kb``. Returns ``(solutions, is_ls)``.

    ``solver_name`` may be prefixed with ``"reversed:"`` to indicate that
    the inner solver should be called on the chain-reversed sub-chain
    with target ``T_target^{-1}``; the returned q-vectors are then mapped
    back to the original-chain ordering. This handles the EAIK
    ``REVERSED`` decomposition family (e.g. Franka post-lock-4).

    ``max_solutions`` (#198) is plumbed through to the inner solver so a
    capped-IK request stops branch enumeration once the cap is reached
    inside the sub-chain, avoiding wasted Newton polish on extra seeds.

    ``cached_rr_only`` (#319 follow-up) is the lock-sweep's primary-pass
    flag: when the inner solver is cached-RR-eligible AND its derivation
    is primed, but cached-RR yields nothing for this sample, skip the
    expensive named-solver fallback (Husty-Pfurner / 1-D search) and
    return empty. Most lock samples are configurationally unreachable
    (the locked pose can't reach the 6-D target -- not catchable by a
    reach check, since the target position is fixed across samples), so
    running HP on each only to confirm 0 is pure overhead (measured: HP
    recovered 0 extra solutions across 105 poses x 7 arms while costing
    2-11x). The caller (:func:`solve`) re-runs the sweep with
    ``cached_rr_only=False`` ONLY if the whole primary pass came up empty,
    so the HP last-resort still fires for the rare reachable pose that
    cached-RR misses on every sample. The cold (un-primed, URDF-loaded)
    path is unaffected: with no prime there is no cached-RR primary, so
    the named solver is the primary and always runs.
    """
    if solver_name.startswith("reversed:"):
        inner_name = solver_name[len("reversed:") :]
        sub_kb_rev = reverse_kinematic_chain(sub_kb)
        T_target_rev = _se3_inv(np.asarray(T_target, dtype=np.float64))
        sub_sols_rev, is_ls = _dispatch(
            inner_name,
            sub_kb_rev,
            T_target_rev,
            policy,
            allow_refinement=allow_refinement,
            refinement_max_iters=refinement_max_iters,
            max_solutions=max_solutions,
            cached_rr_only=cached_rr_only,
        )
        # Map reversed-chain q's back to original-chain ordering.
        sub_sols_orig = [replace(sol, q=map_reversed_q(sol.q)) for sol in sub_sols_rev]
        return sub_sols_orig, is_ls

    # Cached-RR fast path (#210): for any non-strict-tier-0 inner solver,
    # try Raghavan-Roth first IF its symbolic derivation has been primed
    # at artifact-import time. Primed cache => ~1 ms warm solve; no prime
    # => the original solver (HP / two_parallel / etc.) runs as before.
    # This keeps the URDF-loaded path (tests, interactive use) on the
    # original solvers (no cold-cache cost) while letting production
    # artifacts opt in to the 15-30x speedup.
    if solver_name in _RR_ELIGIBLE_INNER_SOLVERS:
        rr_result = _try_cached_rr(
            sub_kb,
            T_target,
            policy,
            allow_refinement=allow_refinement,
            refinement_max_iters=refinement_max_iters,
            max_solutions=max_solutions,
        )
        if rr_result is not None:
            return rr_result
        if cached_rr_only:
            # cached-RR was the primary path for this sample. If it is
            # primed (the DH has a baked derivation), a None result means
            # cached-RR ran and found nothing -- almost always because the
            # locked pose is unreachable -- so skip the expensive
            # named-solver fallback this pass (the caller's last-resort
            # pass handles the rare genuine miss). If it is NOT primed
            # (cold URDF path), fall through: the named solver is the only
            # primary available.
            dh = poe_to_dh(sub_kb)
            if (
                primed_linearity_for_dh(
                    tuple(float(x) for x in dh.alpha),
                    tuple(float(x) for x in dh.a),
                    tuple(float(x) for x in dh.d),
                )
                is not None
            ):
                return [], True

    table = {
        "three_parallel": three_parallel.solve,
        "spherical_two_parallel": spherical_two_parallel.solve,
        "spherical_two_intersecting": spherical_two_intersecting.solve,
        "spherical": spherical.solve,
        "two_intersecting": two_intersecting.solve,
        "two_parallel": two_parallel.solve,
        "husty_pfurner.general_6r": hp_general_6r.solve,
    }
    # ``Cython.Shadow``'s ``@cython.locals`` decorator widens the wrapped
    # function's signature for mypy, so the dispatch-table lookup returns
    # ``Any``. Reasserting the annotated return type here keeps the strict
    # ``no-any-return`` check happy without affecting runtime behaviour.
    result: tuple[list[Solution], bool] = table[solver_name](
        sub_kb,
        T_target,
        policy,
        allow_refinement=allow_refinement,
        refinement_max_iters=refinement_max_iters,
        max_solutions=max_solutions,
    )
    return result


# Inner solvers eligible for cached-RR fast path. New arms get this
# treatment automatically -- the codegen at
# ``ssik.codegen._compose.seven_r`` collects every per-sample inner
# solver name and emits AOT-baked RR derivations (#320) whenever the
# name lands here.
#
# **Decision criterion (current):** include any inner solver where
# (a) warm-call cost materially exceeds cached-RR's ~1 ms, AND (b) the
# per-DH build cost is acceptable. The eligible set today is governed
# by both criteria:
#
#   - Build cost: ``_cached_best_leftvar`` runs 3 symbolic derivations
#     per DH (~30-100 s each) to pick the optimal AE-3 linearity, plus
#     the final derivation. For an arm with 15 lock samples that's
#     ~45 minutes of cold sympy work per arm. Acceptable for arms
#     where the per-call benefit pays back; not free.
#   - Import cost: post-#320 the artifact embeds lambdified Python
#     source verbatim, so module-import is plain parse+exec (~80 ms
#     total). Import lag is NOT a meaningful constraint anymore.
#
# What's excluded, and why:
#
#   - Strict tier-0 specialisations (three_parallel,
#     spherical_two_parallel, spherical_two_intersecting): these
#     already run 1-2 ms per call -- on par with or beating cached-RR.
#     Priming them adds build time without measurable runtime gain.
#
#   - Rank-1 ``spherical`` (~7.5 ms per call): cached-RR would save
#     ~6 ms per call, but the build cost is the highest in the roster
#     -- ~45 min per arm for Franka Panda, FR3, xArm7, OpenArm L/R,
#     iiwa-family arms. Estimated total build cost across the
#     spherical-dispatched roster is ~3.75 hours of cold sympy work.
#     Sized investigation pending in a follow-up: confirm the per-call
#     runtime win is large enough to justify that build investment
#     (the original "100 ms savings per IK" estimate doesn't match the
#     measured xArm7 bench of 37 ms/IK; the actual win is likely
#     smaller). See the follow-up issue tracking the measurement.
#
# What's included today:
#
#   - ``two_intersecting`` / ``two_parallel`` (rank 2, ~261 ms - 1.2
#     s per call): cached-RR wins by 2-3 orders of magnitude.
#   - ``husty_pfurner.general_6r`` (rank 3, ~13-35 ms per call):
#     cached-RR wins by ~12-25x. Covers Rizon 4 / Kassow / Rizon 10.
_RR_ELIGIBLE_INNER_SOLVERS: frozenset[str] = frozenset(
    {
        "two_intersecting",  # rank 2: tier-1 search, ~1.2 s
        "two_parallel",  # rank 2: tier-1 search, ~261 ms
        "husty_pfurner.general_6r",  # rank 3: ~13-35 ms
    }
)


def _try_cached_rr(
    sub_kb: KinBody,
    T_target: NDArray[np.float64],
    policy: TolerancePolicy,
    *,
    allow_refinement: bool,
    refinement_max_iters: int,
    max_solutions: int | None = None,
) -> tuple[list[Solution], bool] | None:
    """Attempt cached-RR solve on the sub-chain. Returns ``(sols, is_ls)``
    if RR's derivation cache is primed for this DH AND it produces a
    valid IK; ``None`` otherwise (caller falls back to original solver).

    Bulletproof gate: only accepts RR's output if (a) ``is_ls=False``,
    (b) at least one solution exists, and (c) max FK closure passes
    ``policy.subproblem_numerical``.
    """
    # poe_to_dh is cached on the kb object, so this is fast after first call.
    dh = poe_to_dh(sub_kb)
    alpha = tuple(float(x) for x in dh.alpha)
    a = tuple(float(x) for x in dh.a)
    d = tuple(float(x) for x in dh.d)

    # Look up the baked (linearity, apply_so3) for this DH. None means
    # the artifact hasn't primed RR for this sub-chain -- fall back to
    # the original solver to avoid the 30-150s cold-cache + leftvar
    # probe cost.
    primed = primed_linearity_for_dh(alpha, a, d)
    if primed is None:
        return None

    linearity, apply_so3 = primed
    try:
        # Pass the baked linearity to bypass the runtime AE-3 leftvar
        # probe inside ``solve_all_ik`` -- the leftvar selection at
        # codegen time is recorded in the prime; running it again at
        # runtime would cost ~42 s (3 derivations) per unique sub-chain.
        rr_sols, rr_is_ls = rr_general_6r.solve(
            sub_kb,
            T_target,
            policy,
            allow_refinement=allow_refinement,
            refinement_max_iters=refinement_max_iters,
            linearity_joint=linearity,
            apply_so3=apply_so3,
            max_solutions=max_solutions,
            ufca=False,
        )
    except Exception as exc:
        _LOG.debug("jointlock cached-RR raised %s; falling back", type(exc).__name__)
        return None

    if rr_is_ls or not rr_sols:
        return None
    if max(s.fk_residual for s in rr_sols) >= policy.subproblem_numerical:
        return None
    return rr_sols, rr_is_ls


# ---------------------------------------------------------------------------
# Public solve.
# ---------------------------------------------------------------------------


def solve(
    kb: KinBody,
    T_target: NDArray[np.float64],
    *,
    lock_samples: int | Sequence[float] | NDArray[np.float64] = _DEFAULT_SAMPLES,
    policy: TolerancePolicy = DEFAULT_TOLERANCE_POLICY,
    allow_refinement: bool = False,
    refinement_max_iters: int = 15,
    lock_idx: int | None = None,
    max_solutions: int | None = None,
    q_seed: NDArray[np.float64] | None = None,
    dispatch_cache: Sequence[str] | None = None,
    respect_limits: bool | str = False,
    ufca: bool = True,
) -> tuple[list[Solution], bool]:
    """Analytic IK for any 7R arm via joint-locking + inner 6R solver.

    :param kb: POE-normalized :class:`KinBody` with 7 revolute joints.
    :param T_target: 4x4 target end-effector pose in the base frame.
    :param lock_samples: either an ``int N`` (uniform sweep over the
        locked joint's reachable range with ``N`` samples), or an explicit
        sequence of lock-joint values. Default 16. The sweep range is
        ``kb.joints[lock_idx].limits`` if set, otherwise ``[-pi, pi]``
        (which is the full revolution and the right default for
        continuous / unspecified-limit joints). Explicit sequences
        bypass the range clamp -- the caller's values win.
    :param policy: tolerances (forwarded to inner 6R solver).
    :param allow_refinement: opt into Newton polish on each inner-solver
        candidate (#74). Default off.
    :param refinement_max_iters: cap on Newton iterations per candidate.
    :param lock_idx: pre-computed lock joint index. When provided, skips
        the per-call :func:`choose_lock_joint` topology-rank scan over
        all 7 lock candidates. Codegen artifacts pass the baked value
        here; runtime callers usually leave ``None``.
    :param max_solutions: optional early-exit cap. When set, stop the
        lock-sweep as soon as this many *deduplicated* solutions have
        been collected. ``None`` (default) sweeps every sample. Use
        ``max_solutions=1`` for the "give me any IK" case (typical
        speedup ~24x vs the full sweep) and ``max_solutions=N`` when you
        need a fixed-size handful (e.g. for a downstream postprocess
        ranker). Solutions returned under early-exit are a *subset* of
        what the full sweep would return, never different solutions.
    :param q_seed: optional length-7 seed configuration. When provided,
        the lock-joint samples are visited in order of wrap-to-pi
        distance to ``q_seed[lock_idx]``, nearest-first. Combined with
        ``max_solutions=1`` this turns the trajectory-tracking case
        ("track this current config") into a 1-2 sample lookup instead
        of a full 16/24 sweep.
    :param dispatch_cache: optional pre-computed inner-solver dispatch
        names, one per element of ``lock_samples`` and aligned by
        sample index. When provided, the per-sample
        :func:`_topology_rank` call (~70 us with chain reversal) is
        skipped -- saving ~1 ms per IK on a 16-sample sweep. Must
        match ``len(lock_samples)``; mismatch is a ``ValueError``.
        Codegen artifacts emitted for non-SRS 7R arms bake this from
        the codegen-time topology probe (#142 item 4); manual callers
        leave ``None``.
    :param ufca: solve each lock sample's 6R sub-chain with UFCA first
        (#738, :mod:`ssik.solvers.ikgeo.general_6r_ufca`, with its
        near-singular guard) and dispatch to the inner solver only for a
        sample UFCA declines. ``False`` gives the inner solvers alone.
    :returns: ``(solutions, is_ls)``. Each :class:`Solution.q` is a
        7-vector including the locked joint's value. Solutions are
        deduplicated in wrap-to-pi joint-angle distance. Solutions are
        returned in the order their lock-samples were evaluated, so
        under ``q_seed=...`` ordering the first solution is the one
        with lock-sample closest to the seed.

    Common idioms::

        # Default: exhaustive search (~64 solutions, ~41 ms on Franka 7R).
        solutions, _ = seven_r.solve(kb, T_target)

        # "Just give me one IK" -- ~17x faster on Franka.
        solutions, _ = seven_r.solve(kb, T_target, max_solutions=1)

        # Trajectory tracking: find the IK closest to current config
        # (~37x faster on Franka).
        solutions, _ = seven_r.solve(
            kb, T_target, q_seed=q_current, max_solutions=1,
        )
    """
    if len(kb.joints) != 7:
        raise ValueError(f"jointlock.seven_r requires a 7-DOF chain; got {len(kb.joints)}")
    if max_solutions is not None and max_solutions < 1:
        raise ValueError(f"max_solutions must be >= 1 or None; got {max_solutions}")
    if q_seed is not None:
        q_seed_arr = np.asarray(q_seed, dtype=np.float64)
        if q_seed_arr.shape != (7,):
            raise ValueError(f"q_seed must have shape (7,); got {q_seed_arr.shape}")
    else:
        q_seed_arr = None

    if lock_idx is None:
        lock_idx = choose_lock_joint(kb, policy)

    if isinstance(lock_samples, int):
        # Clamp the uniform sweep to the locked joint's reachable range
        # when known (limits=None for continuous joints means free
        # rotation -> sweep [-pi, pi] = one full revolution, the unique
        # sample space). For limited joints this avoids wasting samples
        # in unreachable territory.
        joint_limits = kb.joints[lock_idx].limits
        if joint_limits is None:
            lo, hi = -np.pi, np.pi
        else:
            lo, hi = joint_limits
        samples = np.linspace(lo, hi, lock_samples, endpoint=False)
    else:
        samples = np.array(list(lock_samples), dtype=np.float64)

    cache_arr: list[str] | None
    if dispatch_cache is not None:
        cache_arr = list(dispatch_cache)
        if len(cache_arr) != len(samples):
            raise ValueError(
                f"dispatch_cache length {len(cache_arr)} must match "
                f"lock_samples length {len(samples)}"
            )
    else:
        cache_arr = None

    if q_seed_arr is not None:
        # Reorder samples by wrap-to-pi distance to seed[lock_idx], nearest
        # first -- the "outward from the seed's redundancy value" walk that
        # makes the trajectory-tracking fast path work (#331): the nearest IK
        # lives in the first slice(s) to yield, so the seed-ordered early-exit
        # stops after usually one or two dispatches. The unstable sort +
        # numerical tiebreak below keeps ordering deterministic even when two
        # samples land at equal distance.
        seed_lock = float(q_seed_arr[lock_idx])
        diffs = np.abs((samples - seed_lock + np.pi) % (2 * np.pi) - np.pi)
        order = np.lexsort((samples, diffs))
        samples = samples[order]
        # Apply the same permutation to the dispatch cache so the
        # cache[i] still corresponds to samples[i].
        if cache_arr is not None:
            cache_arr = [cache_arr[i] for i in order]

    dedup_tol = policy.subproblem_dedup

    # Seeded "lock-outward-from-seed" tracking (#331). The lock samples are
    # already ordered outward from ``seed[lock_idx]`` (above), so the nearest IK
    # lives in the first slice(s) that yield. To return the branch-continuous
    # one we need that slice's *full* branch set, not a single capped branch --
    # so per-slice we ask the inner solver for ALL branches (max_solutions=None)
    # and let the seed-ordered early-exit stop after the first slice provides
    # enough. The orchestrator then L-infinity-ranks those branches against the
    # seed (postprocess) and takes ``max_solutions``. Net: ~1 sub-solve in the
    # tracking case (fast) AND no elbow/wrist branch flips (smooth).
    seeded = q_seed_arr is not None
    inner_max_solutions = None if seeded else max_solutions

    # UFCA's answer per lock value, computed at most once per call (the
    # primary and the fallback pass both consult it): None when it declines.
    ufca_memo: dict[float, list[Solution] | None] = {}

    def _ufca_sample(q_lock: float) -> list[Solution] | None:
        if q_lock not in ufca_memo:
            sub_kb, ik = _ufca_lock(kb, lock_idx, q_lock)
            ufca_memo[q_lock] = fast_solve(sub_kb, T_target, policy.subproblem_numerical, ik)
        return ufca_memo[q_lock]

    def _solve_sample(
        sub_kb: KinBody, sample_idx: int, cached_rr_only: bool
    ) -> tuple[list[Solution] | None, bool]:
        """The inner solver's answer for one lock sample; ``(None, True)`` when
        its topology probe fails on this lock value."""
        if cache_arr is not None:
            # Codegen-time topology probe (#142 item 4); skip the per-IK
            # ``_topology_rank`` call (~70 us with chain-reversal).
            solver_name = cache_arr[sample_idx]
        else:
            # Re-check topology per sample: rotating downstream axes by
            # R_lock can switch which tier-0/1 specialization matches.
            _, solver_name = _topology_rank(sub_kb, policy)
        try:
            return _dispatch(
                solver_name,
                sub_kb,
                T_target,
                policy,
                allow_refinement=allow_refinement,
                refinement_max_iters=refinement_max_iters,
                max_solutions=inner_max_solutions,
                cached_rr_only=cached_rr_only,
            )
        except ValueError:
            # Topology may fail marginally on some lock values (e.g.
            # near-parallel becoming exactly parallel). Skip.
            return None, True

    def _sweep(cached_rr_only: bool) -> tuple[list[Solution], int]:
        """Run the lock-sweep once. With ``cached_rr_only`` (the primary
        pass on the primed artifact path), only the cached-RR fast path is
        tried per sample; the expensive named-solver fallback (HP / 1-D
        search) is deferred to a whole-sweep last resort -- see
        ``_dispatch(cached_rr_only=...)``."""
        candidates: list[Solution] = []
        samples_evaluated = 0
        for sample_idx, q_lock in enumerate(samples):
            samples_evaluated = sample_idx + 1
            fast = _ufca_sample(float(q_lock)) if ufca else None
            if fast is not None:
                sub_sols = fast if inner_max_solutions is None else fast[:inner_max_solutions]
            else:
                sub_kb = _lock_joint(kb, lock_idx, float(q_lock))
                found, is_ls = _solve_sample(sub_kb, sample_idx, cached_rr_only)
                if found is None or is_ls:
                    continue
                sub_sols = found
            if not sub_sols:
                continue
            for inner in sub_sols:
                sub_q = inner.q
                full_q = np.empty(7, dtype=np.float64)
                full_q[:lock_idx] = sub_q[:lock_idx]
                full_q[lock_idx] = float(q_lock)
                full_q[lock_idx + 1 :] = sub_q[lock_idx:]
                # In-sweep limits filter (#238 review). When respect_limits=True,
                # try wrapping each joint into its limit range; drop branches
                # that still violate. This lets the outer short-circuit fire
                # on the first IN-LIMITS valid IK rather than waste samples on
                # out-of-limits candidates that postprocess would drop anyway.
                if respect_limits:
                    full_q = _wrap_to_limits_inplace(full_q, kb)
                    # "wrap" keeps every branch, wrapped: only True drops.
                    if respect_limits != "wrap" and not _in_limits(full_q, kb):
                        continue
                candidates.append(
                    Solution(
                        q=full_q,
                        fk_residual=inner.fk_residual,
                        refinement_used=inner.refinement_used,
                    )
                )
            # Incremental dedup so we know how many *unique* solutions we
            # actually have. Cheaper than waiting until the end and then
            # discovering we already had enough; the dedup primitive's
            # early-exit per-pair check (#141) keeps this affordable.
            if (
                max_solutions is not None
                and len(dedup_by_wrap_close(candidates, dedup_tol)) >= max_solutions
            ):
                break
        return candidates, samples_evaluated

    # On the primed artifact path (dispatch_cache present => RR derivations
    # baked), the primary pass uses cached-RR only and defers the expensive
    # named-solver fallback to a whole-sweep last resort that fires ONLY if
    # cached-RR found nothing on every lock sample. Most lock samples are
    # configurationally unreachable, so running HP on each just to confirm 0
    # is pure overhead (measured 2-11x; HP recovered 0 extra sols across
    # 105 poses x 7 arms). The rare reachable pose that cached-RR misses on
    # every sample still gets the HP last resort, and the top-level #319
    # rescue backstops a still-empty result. The cold URDF path (no
    # dispatch_cache => nothing primed) keeps the original single pass --
    # ``cached_rr_only`` is a no-op without a prime, so a second pass would
    # just repeat the same work.
    primed_path = cache_arr is not None
    candidates, samples_evaluated = _sweep(cached_rr_only=primed_path)
    if primed_path and not candidates:
        candidates, samples_evaluated = _sweep(cached_rr_only=False)

    solutions = dedup_by_wrap_close(candidates, dedup_tol)
    if not seeded and max_solutions is not None and len(solutions) > max_solutions:
        # Trim to exactly max_solutions. The incremental check above
        # exits the *outer* loop on the first sample that pushes the
        # deduped count past the cap, so the final dedup may yield
        # slightly more than the cap (the last sample contributed
        # multiple new unique solutions).
        #
        # Skipped when seeded (#331): the candidates here are the first
        # yielding lock slice's *full* branch set in branch order, NOT
        # nearest-to-seed order. Trimming now would keep an arbitrary
        # branch; the caller (orchestrator / Manipulator) L-infinity-ranks
        # against the seed and *then* trims, so we hand back every branch.
        solutions = solutions[:max_solutions]
    _LOG.info(
        "%s: lock_idx=%d, %d/%d samples -> %d candidates -> %d unique solutions (is_ls=%s)",
        _SOLVER_NAME,
        lock_idx,
        samples_evaluated,
        len(samples),
        len(candidates),
        len(solutions),
        len(solutions) == 0,
    )
    return solutions, len(solutions) == 0
