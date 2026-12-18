"""Generated IK module for FANUC CRX-30iA.

This file was emitted by ``ssik build`` and is the public artifact for
running analytical inverse kinematics on this specific arm. The
per-arm KinBody constants are baked in below; you do not need to
load a URDF or MJCF at runtime.

Provenance: KinBody hash d9501ab988d5 (sha256/12 of the input chain).
``T_target`` is the pose of ``tool0`` (end-effector link) in
``base_link`` (base link). If your URDF differs (calibrated
geometry, custom tool past the flange, different link names),
run ``ssik build <your.urdf> --base <yours> --ee <yours>`` to
produce an artifact correct for your hardware.

DOF: 6    BASE_LINK: "base_link"    EE_LINK: "tool0"
Solver: ``ikgeo.general_6r`` (tier 2)
Expected median IK time: ~5.0 ms on commodity
single-thread hardware. FLOP budget: 30,000,000 per solve.

Usage:

    import fanuc_crx30ia_ik
    import numpy as np
    T_target = np.eye(4)  # 4x4 SE(3) pose of tool0 in base_link
    T_target[:3, 3] = [0.5, 0.1, 0.3]
    solutions = fanuc_crx30ia_ik.solve(T_target)
    for sol in solutions:
        print(sol.q, sol.fk_residual)

``solve(T)`` returns ``list[Solution]``. Empty list iff no
candidate closed within the solver's FK tolerance -- check
``if not solutions:`` for the "unreachable" case.

Sanity-check the baked geometry: ``fanuc_crx30ia_ik.T_HOME`` is the
4x4 home pose (FK at ``q = np.zeros(DOF)``). If it doesn't match
your robot's home pose, the artifact is for a different URDF.
"""

from __future__ import annotations

import math
from ssik.solvers.ikgeo._raghavan_roth import (
    eliminate_q0_q1 as _ssik_eliminate_q0_q1,
    weierstrass_eliminate_trig as _ssik_weierstrass,
    build_m_matrix as _ssik_build_m_matrix,
    solve_x2_branches as _ssik_solve_x2_branches,
    _back_substitute_inner as _ssik_back_substitute_inner,
    _fk_dh as _ssik_fk_dh,
)

import cython
import numpy as np

from ssik._kinbody import Joint, KinBody, Link
from ssik.core.solution import Solution
from ssik.core.tolerances import DEFAULT_TOLERANCE_POLICY, TolerancePolicy
from ssik._solve_inputs import check_joints as _check_joints, check_solve_inputs as _check_solve_inputs
from ssik.refinement import lm_refine as _lm_refine
from ssik.refinement.polish import Chain as _PolishChain, polish_accepted_flagged as _polish_flagged
from ssik.continuum import NOT_FLAGGED as _NOT_FLAGGED, slide_continua as _slide_continua
from ssik.continuum import FREE_FROM_KERNEL as _FREE_FROM_KERNEL, has_null as _has_null
from ssik.refinement import is_same_root as _is_same_root, same_root_floor as _same_root_floor
import functools as _functools
from ssik.refinement.rescue import rescue_via_T_perturbation as _rescue_via_T_perturbation
from ssik.postprocess import finalize_solutions as _ps_finalize
from ssik._native import try_native_solve as _try_native_solve
from pathlib import Path as _Path
from ssik.solvers.ikgeo.general_6r_ufca import fast_solve as _ufca_fast_solve
from ssik.subproblems._rotation import rotation_matrix as _rotation_matrix

SOLVER_NAME = "ikgeo.general_6r"
SOLVER_TIER = 2
EXPECTED_MS_MEDIAN = 5.0
FLOP_BUDGET = 30000000
DISPATCH_REASON = 'No tier-0 (Pieper-class) match.\nTier-2 numeric Raghavan-Roth + Manocha-Canny pipeline with AE-3 leftvar selection. Closes the EAIK coverage gap (Kinova JACO 2 classical, Agilex Piper, custom non-Pieper 6R).\nWeaker structural matches (not used):\n  - axes[1] parallel to axes[2] (would match tier-1 `two_parallel`, but tier-2 RR is ~50x faster)'
BASE_LINK = "base_link"
EE_LINK = "tool0"
DOF = 6
# Home pose: FK at q = np.zeros(DOF). Sanity-check this against
# your robot's documented home pose to verify the baked geometry
# matches your URDF.
T_HOME = np.array([[1.0, 0.0, 0.0, 0.9299999999999999], [0.0, 1.0, 0.0, -0.185], [0.0, 0.0, 1.0, 1.3199999999999998], [0.0, 0.0, 0.0, 1.0]], dtype=np.float64)

# --- baked KinBody constants ---

_LINK_NAMES = ['base_link', '_poe_link_1', '_poe_link_2', '_poe_link_3', '_poe_link_4', '_poe_link_5', 'tool0']

_JOINT_NAMES = [
    'J1',
    'J2',
    'J3',
    'J4',
    'J5',
    'J6',
]

_JOINT_AXES = [
    np.array([0.0, 0.0, 1.0], dtype=np.float64),
    np.array([0.0, 1.0, 0.0], dtype=np.float64),
    np.array([0.0, -1.0, 0.0], dtype=np.float64),
    np.array([-1.0, 0.0, 0.0], dtype=np.float64),
    np.array([0.0, -1.0, 0.0], dtype=np.float64),
    np.array([-1.0, 0.0, 0.0], dtype=np.float64),
]

_JOINT_T_LEFTS = [
    np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.37], [0.0, 0.0, 0.0, 1.0]], dtype=np.float64),
    np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float64),
    np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.9499999999999998], [0.0, 0.0, 0.0, 1.0]], dtype=np.float64),
    np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float64),
    np.array([[1.0, 0.0, 0.0, 0.75], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float64),
    np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, -0.185], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float64),
]

_JOINT_T_RIGHTS = [
    np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float64),
    np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float64),
    np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float64),
    np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float64),
    np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float64),
    np.array([[1.0, 0.0, 0.0, 0.17999999999999994], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float64),
]

_JOINT_TYPES = [
    'revolute',
    'revolute',
    'revolute',
    'revolute',
    'revolute',
    'revolute',
]

_JOINT_LIMITS = [
    (-3.139847324337799, 3.139847324337799),
    (-3.139847324337799, 3.139847324337799),
    (-4.71238898038469, 4.71238898038469),
    (-3.3161255787892263, 3.3161255787892263),
    (-3.139847324337799, 3.139847324337799),
    (-3.9269908169872414, 3.9269908169872414),
]


def _build_kb() -> KinBody:
    """Reconstruct the baked KinBody. Run once at module import."""
    links = [Link(name=n) for n in _LINK_NAMES]
    joints = [
        Joint(
            name=_JOINT_NAMES[i],
            dof_index=i,
            parent_link=links[i],
            T_left=_JOINT_T_LEFTS[i],
            T_right=_JOINT_T_RIGHTS[i],
            axis=_JOINT_AXES[i],
            joint_type=_JOINT_TYPES[i],
            limits=_JOINT_LIMITS[i],
        )
        for i in range(len(_JOINT_NAMES))
    ]
    return KinBody(links=links, joints=joints)


_KB = _build_kb()



# Baked Raghavan-Roth elimination tensor for the native (C++) backend,
# loaded lazily from the sidecar ``.npz`` beside this module (the ~30s
# sympy derivation ran at build time). Cached; ``None`` when the sidecar
# is absent so ``native=True`` silently falls back to Python.
_RR_NATIVE_NPZ = _Path(__file__).with_name(
    _Path(__file__).stem.removesuffix("_ik") + "_rr.npz"
)
_rr_native_geometry_cache = None
_rr_native_geometry_loaded = False


def _rr_native_geometry():
    global _rr_native_geometry_cache, _rr_native_geometry_loaded
    if not _rr_native_geometry_loaded:
        _rr_native_geometry_loaded = True
        if _RR_NATIVE_NPZ.exists():
            from ssik._native import load_rr_native_geometry

            _rr_native_geometry_cache = load_rr_native_geometry(str(_RR_NATIVE_NPZ))
    return _rr_native_geometry_cache


# --- baked DH parameters (from poe_to_dh at build time) ---
_DH_ALPHA = np.array([1.5707963267948966, 3.141592653589793, 1.5707963267948966, 1.5707963267948966, 1.5707963267948966, 1.5707963267948966], dtype=np.float64)
_DH_A = np.array([0.0, 0.9499999999999998, -0.0, 0.0, 0.0, 0.0], dtype=np.float64)
_DH_D = np.array([0.0, 0.0, 0.0, -0.75, 0.185, -0.17999999999999994], dtype=np.float64)
_DH_TUPLE = (_DH_ALPHA, _DH_A, _DH_D)
_DH_THETA_OFFSET = np.array([3.141592653589793, 1.5707963267948966, 3.141592653589793, 3.141592653589793, 3.141592653589793, -1.5707963267948966], dtype=np.float64)
_T_PRE = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.37], [0.0, 0.0, 0.0, 1.0]], dtype=np.float64)
_T_POST = np.array([[0.0, 1.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float64)
_T_PRE_INV = np.linalg.inv(_T_PRE)
_T_POST_INV = np.linalg.inv(_T_POST)

_LINEARITY_JOINT = 1
_LEFT_BILINEAR = (2, 3)
_RIGHT_BILINEAR = (0, 5)
_DROP_JOINT = 4
_RR_META = {
    "linearity_joint": _LINEARITY_JOINT,
    "left_bilinear": _LEFT_BILINEAR,
    "right_bilinear": _RIGHT_BILINEAR,
    "drop_joint": _DROP_JOINT,
    "apply_so3": False,
}


# --- inlined per-arm matrix builders (sympy.cse'd) ---
# Per-arm DH constants combine with T_target here. JACO 2's
# 0.866 (cos 60-deg) and friends become explicit coefficients.
# Generic linear algebra (Q-rank, Weierstrass, eigvals,
# back-substitution) stays imported from ssik.solvers.ikgeo.

def _build_pq_matrices(T_0, T_1, T_2, T_3, T_4, T_5, T_6, T_7, T_8, T_9, T_10, T_11):
    """Build (P_sin, P_cos, P_one, Q) for this T_target. CSE-shared."""
    _pq_x0 = 3.74939945665464e-33*T_10
    _pq_x1 = 6.12323399573677e-17*T_9
    _pq_x2 = 2.29584502165847e-49*T_10
    _pq_x3 = 3.74939945665464e-33*T_9
    _pq_x4 = 1.10218211923262e-17*T_10
    _pq_x5 = 1.0*T_11
    _pq_x6 = 0.18*T_9
    _pq_x7 = 6.74891902197836e-34*T_10
    _pq_x8 = 6.12323399573677e-17*T_11
    _pq_x9 = 1.10218211923262e-17*T_9
    _pq_x10 = T_10**2
    _pq_x11 = T_2**2
    _pq_x12 = 3.74939945665464e-33*T_2
    _pq_x13 = 6.12323399573677e-17*T_1
    _pq_x14 = 6.12323399573677e-17*T_5
    _pq_x15 = -T_3*_pq_x14 + T_7*_pq_x13
    _pq_x16 = 3.74939945665464e-33*T_1
    _pq_x17 = T_7*_pq_x16
    _pq_x18 = 5.27109897161526e-82*T_6
    _pq_x19 = 2.29584502165847e-49*T_2
    _pq_x20 = 3.74939945665464e-33*T_5
    _pq_x21 = T_3*_pq_x20
    _pq_x22 = 2.29584502165847e-49*T_6
    _pq_x23 = T_1*T_2
    _pq_x24 = 3.96785562923742e-18*_pq_x23
    _pq_x25 = T_1*T_3
    _pq_x26 = 0.36*_pq_x25
    _pq_x27 = 2.20436423846523e-17*T_11
    _pq_x28 = T_10*_pq_x27
    _pq_x29 = T_10*T_9
    _pq_x30 = 3.96785562923742e-18*_pq_x29
    _pq_x31 = T_11*T_9
    _pq_x32 = 0.36*_pq_x31
    _pq_x33 = T_2*T_3
    _pq_x34 = 2.20436423846523e-17*_pq_x33
    _pq_x35 = T_5*T_6
    _pq_x36 = 3.96785562923742e-18*_pq_x35
    _pq_x37 = T_5*T_7
    _pq_x38 = 0.36*_pq_x37
    _pq_x39 = T_6*T_7
    _pq_x40 = 2.20436423846523e-17*_pq_x39
    _pq_x41 = T_0**2
    _pq_x42 = 0.034225*_pq_x41
    _pq_x43 = T_1**2
    _pq_x44 = T_11**2
    _pq_x45 = 1.0*_pq_x44
    _pq_x46 = T_3**2
    _pq_x47 = 1.0*_pq_x46
    _pq_x48 = T_4**2
    _pq_x49 = 0.034225*_pq_x48
    _pq_x50 = T_5**2
    _pq_x51 = T_6**2
    _pq_x52 = T_7**2
    _pq_x53 = 1.0*_pq_x52
    _pq_x54 = T_8**2
    _pq_x55 = 0.034225*_pq_x54
    _pq_x56 = T_9**2
    _pq_x57 = T_3*_pq_x13
    _pq_x58 = T_11*_pq_x1
    _pq_x59 = T_7*_pq_x14
    _pq_x60 = 3.74939945665464e-33*T_6
    _pq_x61 = 1.10218211923262e-17*_pq_x43
    _pq_x62 = 1.10218211923262e-17*_pq_x50
    _pq_x63 = 1.10218211923262e-17*_pq_x56
    _pq_x64 = 4.27642353614751e-50*T_10
    _pq_x65 = T_0*_pq_x64
    _pq_x66 = T_1*T_10
    _pq_x67 = 7.99850190802798e-67*T_5
    _pq_x68 = 4.89766987982023e-83*T_6
    _pq_x69 = 1.89911354915196e-65*T_7
    _pq_x70 = 4.27642353614751e-50*T_8
    _pq_x71 = T_2*_pq_x70
    _pq_x72 = T_2*T_9
    _pq_x73 = T_10**3
    _pq_x74 = T_9**3
    _pq_x75 = 1.48770757403469e-50*T_10
    _pq_x76 = 2.69956760879134e-33*T_11
    _pq_x77 = 1.22464679914735e-16*T_11
    _pq_x78 = _pq_x25*_pq_x77
    _pq_x79 = 2.42961084791221e-34*T_9
    _pq_x80 = T_10*_pq_x31
    _pq_x81 = 7.49879891330929e-33*T_11
    _pq_x82 = _pq_x37*_pq_x77
    _pq_x83 = 4.07807384116068e-18*T_10
    _pq_x84 = 0.37*T_11
    _pq_x85 = 0.0666*T_9
    _pq_x86 = 1.2148054239561e-34*T_10
    _pq_x87 = _pq_x27*_pq_x43
    _pq_x88 = 1.98392781461871e-18*T_9
    _pq_x89 = 4.55479079652213e-67*T_10
    _pq_x90 = T_10*_pq_x56
    _pq_x91 = 8.26504207797048e-50*T_11
    _pq_x92 = T_9*_pq_x10
    _pq_x93 = _pq_x27*_pq_x50
    _pq_x94 = _pq_x27*_pq_x56
    _pq_x95 = _pq_x1*_pq_x44
    _pq_x96 = 7.43853787017343e-51*T_9
    _pq_x97 = _pq_x1*_pq_x46
    _pq_x98 = _pq_x1*_pq_x52
    _pq_x99 = T_10*_pq_x23
    _pq_x100 = 1.6530084155941e-49*T_11
    _pq_x101 = _pq_x25*_pq_x81
    _pq_x102 = T_9*_pq_x23
    _pq_x103 = 1.05421979432305e-81*T_10
    _pq_x104 = 9.10958159304426e-67*_pq_x35
    _pq_x105 = 4.59169004331693e-49*T_11
    _pq_x106 = _pq_x37*_pq_x81
    _pq_x107 = T_9*_pq_x33
    _pq_x108 = 1.48770757403469e-50*_pq_x35
    _pq_x109 = 2.49710003813199e-34*T_10
    _pq_x110 = 2.2655965784226e-17*T_11
    _pq_x111 = 4.07807384116068e-18*T_9
    _pq_x112 = 7.43853787017343e-51*T_10
    _pq_x113 = 1.34978380439567e-33*T_11
    _pq_x114 = _pq_x113*_pq_x43
    _pq_x115 = 1.2148054239561e-34*T_9
    _pq_x116 = 2.78900498487332e-83*T_10
    _pq_x117 = 2.49710003813199e-34*_pq_x48
    _pq_x118 = 5.06087866280237e-66*T_11
    _pq_x119 = _pq_x113*_pq_x50
    _pq_x120 = _pq_x113*_pq_x56
    _pq_x121 = _pq_x3*_pq_x44
    _pq_x122 = T_9*_pq_x11
    _pq_x123 = _pq_x3*_pq_x46
    _pq_x124 = 4.55479079652213e-67*_pq_x51
    _pq_x125 = _pq_x3*_pq_x52
    _pq_x126 = 1.0*T_4
    _pq_x127 = 1.0*T_6
    _pq_x128 = -_pq_x127 + _pq_x14
    _pq_x129 = 1.0*T_0
    _pq_x130 = 1.0*T_2
    _pq_x131 = _pq_x13 - _pq_x130
    _pq_x132 = _pq_x14 + _pq_x60
    _pq_x133 = _pq_x12 + _pq_x13
    _pq_x134 = 6.12323399573677e-17*T_0
    _pq_x135 = 6.12323399573677e-17*T_4
    _pq_x136 = 6.12323399573677e-17*T_6
    _pq_x137 = 1.0*T_8
    _pq_x138 = 1.0*T_10
    _pq_x139 = 6.12323399573677e-17*T_8
    _pq_x140 = 6.12323399573677e-17*T_10
    _pq_x141 = 0.185*T_4
    _pq_x142 = 1.1327982892113e-17*T_5 - 0.185*T_6
    _pq_x143 = -0.185*T_0
    _pq_x144 = -1.1327982892113e-17*T_1 + 0.185*T_2
    _pq_x145 = 0.18*T_5
    _pq_x146 = 1.10218211923262e-17*T_6
    _pq_x147 = 1.0*T_7 + _pq_x145 + _pq_x146
    _pq_x148 = 0.18*T_1
    _pq_x149 = 1.10218211923262e-17*T_2
    _pq_x150 = 1.0*T_3 + _pq_x148 + _pq_x149
    _pq_x151 = 1.10218211923262e-17*T_1
    _pq_x152 = 6.74891902197836e-34*T_2
    _pq_x153 = 1.10218211923262e-17*T_5
    _pq_x154 = 6.74891902197836e-34*T_6
    _pq_x155 = T_0*_pq_x4 + T_0*_pq_x5 + T_0*_pq_x6 - 0.18*T_1*T_8 - 1.10218211923262e-17*T_2*T_8 - 1.0*T_3*T_8
    _pq_x156 = T_1*_pq_x8 - 6.12323399573677e-17*T_3*T_9
    _pq_x157 = T_10*_pq_x148 - 1.0*T_11*T_2 - 0.18*T_2*T_9 + T_3*_pq_x138 + _pq_x156
    _pq_x158 = T_4*_pq_x4 + T_4*_pq_x5 + T_4*_pq_x6 - T_7*_pq_x137 - T_8*_pq_x145 - T_8*_pq_x146
    _pq_x159 = T_7*_pq_x1
    _pq_x160 = T_10*_pq_x145 + T_5*_pq_x8 - T_6*_pq_x5 - T_6*_pq_x6 + T_7*_pq_x138 - _pq_x159
    _pq_x161 = -3.74939945665464e-33*T_10*T_3 + T_11*_pq_x12 + _pq_x156
    _pq_x162 = 6.12323399573677e-17*T_11*T_5 + 3.74939945665464e-33*T_11*T_6 - T_7*_pq_x0 - _pq_x159
    _pq_x163 = T_11*_pq_x20 - 3.74939945665464e-33*T_7*T_9
    _pq_x164 = T_11*_pq_x16 - 3.74939945665464e-33*T_3*T_9
    _pq_x165 = T_10*T_2
    _pq_x166 = 6.12323399573677e-17*T_2
    _pq_x167 = T_1*_pq_x64
    _pq_x168 = 4.27642353614751e-50*T_2*T_9
    _pq_x169 = 9.4955677457598e-66*T_10
    _pq_x170 = T_4**3
    _pq_x171 = T_0*T_1
    _pq_x172 = 0.0648*T_5
    _pq_x173 = 3.96785562923742e-18*T_1
    _pq_x174 = T_0*T_6
    _pq_x175 = 0.36*T_7
    _pq_x176 = 3.96785562923742e-18*T_5
    _pq_x177 = T_0*T_2
    _pq_x178 = 2.42961084791221e-34*T_2
    _pq_x179 = 2.20436423846523e-17*T_7
    _pq_x180 = T_0*T_3
    _pq_x181 = 0.36*T_5
    _pq_x182 = 2.20436423846523e-17*T_3
    _pq_x183 = 2.0*T_7
    _pq_x184 = T_10*T_8
    _pq_x185 = 2.42961084791221e-34*T_6
    _pq_x186 = T_11*T_8
    _pq_x187 = T_6*T_8
    _pq_x188 = T_8*T_9
    _pq_x189 = 3.96785562923742e-18*T_9
    _pq_x190 = -3.96785562923742e-18*T_1*T_2*T_4 - 0.36*T_1*T_3*T_4 - 2.20436423846523e-17*T_10*T_11*T_4 - 3.96785562923742e-18*T_10*T_4*T_9 - 0.36*T_11*T_4*T_9 - 2.20436423846523e-17*T_2*T_3*T_4 - 1.2148054239561e-34*T_4*_pq_x10 - 1.2148054239561e-34*T_4*_pq_x11 + 3.96785562923742e-18*T_4*_pq_x35 + T_4*_pq_x38 + T_4*_pq_x40 + T_4*_pq_x42 - 0.0324*T_4*_pq_x43 - 1.0*T_4*_pq_x44 - 1.0*T_4*_pq_x46 + 0.0324*T_4*_pq_x50 + 1.2148054239561e-34*T_4*_pq_x51 + T_4*_pq_x53 + T_4*_pq_x55 - 0.0324*T_4*_pq_x56 + 0.034225*_pq_x170 + _pq_x171*_pq_x172 + _pq_x171*_pq_x175 + _pq_x172*_pq_x188 + _pq_x173*_pq_x174 + _pq_x174*_pq_x178 + _pq_x174*_pq_x182 + _pq_x175*_pq_x188 + _pq_x176*_pq_x177 + _pq_x176*_pq_x184 + _pq_x177*_pq_x179 + _pq_x179*_pq_x184 + _pq_x180*_pq_x181 + _pq_x180*_pq_x183 + _pq_x181*_pq_x186 + _pq_x183*_pq_x186 + _pq_x184*_pq_x185 + _pq_x187*_pq_x189 + _pq_x187*_pq_x27
    _pq_x191 = T_5**3
    _pq_x192 = T_6**3
    _pq_x193 = 4.19135367008182e-18*T_4
    _pq_x194 = 0.06845*T_4
    _pq_x195 = 7.70371977754894e-34*T_6
    _pq_x196 = 1.22464679914735e-16*T_7
    _pq_x197 = _pq_x196*_pq_x25
    _pq_x198 = T_10*T_11
    _pq_x199 = _pq_x196*_pq_x31
    _pq_x200 = 2.09567683504091e-18*T_5
    _pq_x201 = 1.98392781461871e-18*T_5
    _pq_x202 = 0.0324*T_6
    _pq_x203 = _pq_x179*_pq_x43
    _pq_x204 = 1.2148054239561e-34*T_6
    _pq_x205 = _pq_x14*_pq_x44
    _pq_x206 = _pq_x14*_pq_x46
    _pq_x207 = T_5*_pq_x48
    _pq_x208 = T_6*_pq_x48
    _pq_x209 = T_5*_pq_x51
    _pq_x210 = _pq_x14*_pq_x52
    _pq_x211 = _pq_x179*_pq_x50
    _pq_x212 = _pq_x179*_pq_x56
    _pq_x213 = -T_6*_pq_x26 - T_6*_pq_x32 + T_6*_pq_x38 + T_6*_pq_x42 - T_6*_pq_x45 - T_6*_pq_x47 + T_6*_pq_x53 + T_6*_pq_x55 + _pq_x10*_pq_x176 + _pq_x10*_pq_x179 + _pq_x10*_pq_x204 + _pq_x11*_pq_x176 + _pq_x11*_pq_x179 + _pq_x11*_pq_x204 - _pq_x171*_pq_x193 + _pq_x172*_pq_x23 + _pq_x172*_pq_x29 + _pq_x175*_pq_x23 + _pq_x175*_pq_x29 + _pq_x177*_pq_x194 + _pq_x179*_pq_x51 + _pq_x181*_pq_x198 + _pq_x181*_pq_x33 + _pq_x183*_pq_x198 + _pq_x183*_pq_x33 + _pq_x184*_pq_x194 - _pq_x188*_pq_x193 - 1.98392781461871e-18*_pq_x191 + 1.2148054239561e-34*_pq_x192 - _pq_x195*_pq_x23 - _pq_x195*_pq_x29 - _pq_x197 - _pq_x199 - _pq_x200*_pq_x41 - _pq_x200*_pq_x54 - _pq_x201*_pq_x43 - _pq_x201*_pq_x56 - _pq_x202*_pq_x43 + _pq_x202*_pq_x50 - _pq_x202*_pq_x56 - _pq_x203 + _pq_x205 + _pq_x206 - 6.28703050512272e-18*_pq_x207 + 0.102675*_pq_x208 + 3.96785562923742e-18*_pq_x209 - _pq_x210 - _pq_x211 - _pq_x212
    _pq_x214 = T_0**3
    _pq_x215 = 0.36*T_1
    _pq_x216 = T_1*T_4
    _pq_x217 = T_4*T_6
    _pq_x218 = 0.0648*T_1
    _pq_x219 = 2.42961084791221e-34*T_8
    _pq_x220 = T_2*T_8
    _pq_x221 = 2.0*T_3
    _pq_x222 = T_2*T_4
    _pq_x223 = T_3*T_4
    _pq_x224 = 0.36*T_3
    _pq_x225 = 2.20436423846523e-17*T_0*T_10*T_11 + 3.96785562923742e-18*T_0*T_10*T_9 + 0.36*T_0*T_11*T_9 + 3.96785562923742e-18*T_0*T_5*T_6 + 0.36*T_0*T_5*T_7 + 2.20436423846523e-17*T_0*T_6*T_7 + 1.2148054239561e-34*T_0*_pq_x10 - 1.2148054239561e-34*T_0*_pq_x11 - 3.96785562923742e-18*T_0*_pq_x23 - T_0*_pq_x26 - T_0*_pq_x34 - 0.0324*T_0*_pq_x43 + 1.0*T_0*_pq_x44 - T_0*_pq_x47 - T_0*_pq_x49 + 0.0324*T_0*_pq_x50 + 1.2148054239561e-34*T_0*_pq_x51 + 1.0*T_0*_pq_x52 - T_0*_pq_x55 + 0.0324*T_0*_pq_x56 - _pq_x165*_pq_x219 - _pq_x172*_pq_x216 - _pq_x173*_pq_x184 - _pq_x173*_pq_x217 - _pq_x175*_pq_x216 - _pq_x176*_pq_x222 - _pq_x178*_pq_x217 - _pq_x179*_pq_x222 - _pq_x181*_pq_x223 - _pq_x182*_pq_x184 - _pq_x182*_pq_x217 - _pq_x183*_pq_x223 - _pq_x186*_pq_x215 - _pq_x186*_pq_x221 - _pq_x188*_pq_x218 - _pq_x188*_pq_x224 - _pq_x189*_pq_x220 - 0.034225*_pq_x214 - _pq_x220*_pq_x27
    _pq_x226 = T_1**3
    _pq_x227 = T_2**3
    _pq_x228 = T_0*_pq_x184
    _pq_x229 = T_0*T_5
    _pq_x230 = T_11*_pq_x66
    _pq_x231 = 7.70371977754894e-34*T_2
    _pq_x232 = 1.22464679914735e-16*T_3
    _pq_x233 = _pq_x232*_pq_x31
    _pq_x234 = _pq_x232*_pq_x37
    _pq_x235 = T_1*_pq_x41
    _pq_x236 = T_2*_pq_x41
    _pq_x237 = T_1*_pq_x11
    _pq_x238 = _pq_x13*_pq_x46
    _pq_x239 = 2.09567683504091e-18*T_1
    _pq_x240 = 1.98392781461871e-18*T_1
    _pq_x241 = 0.0324*T_2
    _pq_x242 = _pq_x182*_pq_x43
    _pq_x243 = 1.2148054239561e-34*T_2
    _pq_x244 = _pq_x182*_pq_x50
    _pq_x245 = _pq_x182*_pq_x56
    _pq_x246 = -4.19135367008182e-18*T_0*_pq_x188 + T_2*_pq_x26 - T_2*_pq_x32 - T_2*_pq_x38 - T_2*_pq_x45 + T_2*_pq_x47 + T_2*_pq_x49 - T_2*_pq_x53 + T_2*_pq_x55 + _pq_x10*_pq_x173 + _pq_x10*_pq_x182 + _pq_x10*_pq_x243 + _pq_x11*_pq_x182 + _pq_x13*_pq_x44 + _pq_x13*_pq_x52 + _pq_x173*_pq_x51 + _pq_x174*_pq_x194 + _pq_x182*_pq_x51 - _pq_x193*_pq_x229 + _pq_x198*_pq_x221 + _pq_x215*_pq_x39 + _pq_x218*_pq_x29 + _pq_x218*_pq_x35 + _pq_x221*_pq_x39 + _pq_x224*_pq_x29 + _pq_x224*_pq_x35 - 1.98392781461871e-18*_pq_x226 + 1.2148054239561e-34*_pq_x227 + 0.06845*_pq_x228 + 0.36*_pq_x230 - _pq_x231*_pq_x29 - _pq_x231*_pq_x35 - _pq_x233 - _pq_x234 - 6.28703050512272e-18*_pq_x235 + 0.102675*_pq_x236 + 3.96785562923742e-18*_pq_x237 - _pq_x238 - _pq_x239*_pq_x48 - _pq_x239*_pq_x54 - _pq_x240*_pq_x50 - _pq_x240*_pq_x56 + _pq_x241*_pq_x43 - _pq_x241*_pq_x50 - _pq_x241*_pq_x56 - _pq_x242 + _pq_x243*_pq_x51 - _pq_x244 - _pq_x245
    _pq_x247 = 2.42961084791221e-34*T_5
    _pq_x248 = 1.48770757403469e-50*T_6
    _pq_x249 = 2.69956760879134e-33*T_7
    _pq_x250 = T_10*_pq_x81
    _pq_x251 = 7.49879891330929e-33*T_7
    _pq_x252 = T_6*_pq_x37
    _pq_x253 = 1.98392781461871e-18*T_5
    _pq_x254 = 1.2148054239561e-34*T_6
    _pq_x255 = 7.43853787017343e-51*T_5
    _pq_x256 = 4.55479079652213e-67*T_6
    _pq_x257 = 8.26504207797048e-50*T_7
    _pq_x258 = T_6*_pq_x50
    _pq_x259 = -0.0666*T_5*_pq_x41 - 0.0666*T_5*_pq_x48 - 0.0666*T_5*_pq_x54 - 4.07807384116068e-18*T_6*_pq_x41 - 3.74939945665464e-33*T_6*_pq_x44 - 3.74939945665464e-33*T_6*_pq_x46 - 4.07807384116068e-18*T_6*_pq_x48 - 4.07807384116068e-18*T_6*_pq_x54 + T_7*_pq_x250 - 0.37*T_7*_pq_x41 - 0.37*T_7*_pq_x48 - 0.37*T_7*_pq_x54 + _pq_x10*_pq_x255 + _pq_x10*_pq_x256 + _pq_x10*_pq_x257 + _pq_x11*_pq_x255 + _pq_x11*_pq_x256 + _pq_x11*_pq_x257 + 1.98392781461871e-18*_pq_x191 + 4.55479079652213e-67*_pq_x192 + _pq_x197 + _pq_x199 + _pq_x203 - _pq_x205 - _pq_x206 + 2.23156136105203e-50*_pq_x209 + _pq_x210 + _pq_x211 + _pq_x212 + _pq_x23*_pq_x247 + _pq_x23*_pq_x248 + _pq_x23*_pq_x249 + _pq_x247*_pq_x29 + _pq_x248*_pq_x29 + _pq_x249*_pq_x29 + _pq_x251*_pq_x33 + 2.69956760879134e-33*_pq_x252 + _pq_x253*_pq_x43 + _pq_x253*_pq_x56 + _pq_x254*_pq_x43 + _pq_x254*_pq_x56 + _pq_x257*_pq_x51 + 3.64441627186831e-34*_pq_x258 + _pq_x52*_pq_x60
    _pq_x260 = 2.42961084791221e-34*T_1
    _pq_x261 = T_2*_pq_x25
    _pq_x262 = 1.48770757403469e-50*T_2
    _pq_x263 = 2.69956760879134e-33*T_3
    _pq_x264 = 7.49879891330929e-33*T_3
    _pq_x265 = 7.43853787017343e-51*T_1
    _pq_x266 = 1.98392781461871e-18*T_1
    _pq_x267 = T_2*_pq_x43
    _pq_x268 = T_2*_pq_x10
    _pq_x269 = 8.26504207797048e-50*T_3
    _pq_x270 = 1.2148054239561e-34*T_2
    _pq_x271 = 0.0666*T_1*_pq_x41 + 6.12323399573677e-17*T_1*_pq_x44 + 0.0666*T_1*_pq_x48 + 6.12323399573677e-17*T_1*_pq_x52 + 0.0666*T_1*_pq_x54 - T_2*_pq_x108 - T_2*_pq_x124 + 4.07807384116068e-18*T_2*_pq_x41 + 3.74939945665464e-33*T_2*_pq_x44 + 4.07807384116068e-18*T_2*_pq_x48 + 3.74939945665464e-33*T_2*_pq_x52 + 4.07807384116068e-18*T_2*_pq_x54 - T_3*_pq_x250 + 0.37*T_3*_pq_x41 + 0.37*T_3*_pq_x48 + 0.37*T_3*_pq_x54 - _pq_x10*_pq_x265 - _pq_x10*_pq_x269 - _pq_x11*_pq_x269 - _pq_x12*_pq_x46 - 1.98392781461871e-18*_pq_x226 - 4.55479079652213e-67*_pq_x227 - _pq_x233 - _pq_x234 - 2.23156136105203e-50*_pq_x237 - _pq_x238 - _pq_x242 - _pq_x244 - _pq_x245 - _pq_x260*_pq_x29 - _pq_x260*_pq_x35 - 2.69956760879134e-33*_pq_x261 - _pq_x262*_pq_x29 - _pq_x263*_pq_x29 - _pq_x263*_pq_x35 - _pq_x264*_pq_x39 - _pq_x265*_pq_x51 - _pq_x266*_pq_x50 - _pq_x266*_pq_x56 - 3.64441627186831e-34*_pq_x267 - 4.55479079652213e-67*_pq_x268 - _pq_x269*_pq_x51 - _pq_x270*_pq_x50 - _pq_x270*_pq_x56
    _pq_x272 = 2.61855419767073e-66*T_5
    _pq_x273 = 2.42961084791221e-34*T_0
    _pq_x274 = 2.20436423846523e-17*T_0
    _pq_x275 = 1.34978380439567e-33*T_0
    _pq_x276 = T_8*_pq_x27
    _pq_x277 = 1.48770757403469e-50*_pq_x165
    _pq_x278 = 1.34978380439567e-33*T_3
    _pq_x279 = T_3*_pq_x77
    _pq_x280 = 1.34978380439567e-33*T_7
    _pq_x281 = T_4*T_5
    _pq_x282 = 1.98392781461871e-18*T_0
    _pq_x283 = 7.43853787017343e-51*T_0
    _pq_x284 = 7.43853787017343e-51*_pq_x11
    _pq_x285 = 2.09567683504091e-18*T_0
    _pq_x286 = 2.42961084791221e-34*_pq_x10
    _pq_x287 = _pq_x16*_pq_x44
    _pq_x288 = 2.42961084791221e-34*_pq_x51
    _pq_x289 = _pq_x16*_pq_x52
    _pq_x290 = 2.09567683504091e-18*T_2
    _pq_x291 = 7.43853787017343e-51*_pq_x51
    _pq_x292 = T_7*_pq_x77
    _pq_x293 = 2.09567683504091e-18*T_4
    _pq_x294 = 2.5664639280801e-34*T_4
    _pq_x295 = T_6*_pq_x23
    _pq_x296 = 2.20436423846523e-17*T_6
    _pq_x297 = _pq_x25*_pq_x251
    _pq_x298 = _pq_x251*_pq_x31
    _pq_x299 = 1.28323196404005e-34*T_5
    _pq_x300 = 2.09567683504091e-18*T_6
    _pq_x301 = 1.2148054239561e-34*T_5
    _pq_x302 = 1.98392781461871e-18*T_6
    _pq_x303 = _pq_x280*_pq_x43
    _pq_x304 = T_6*_pq_x10
    _pq_x305 = T_5*_pq_x11
    _pq_x306 = _pq_x20*_pq_x52
    _pq_x307 = _pq_x280*_pq_x50
    _pq_x308 = _pq_x280*_pq_x56
    _pq_x309 = 1.48770757403469e-50*_pq_x29
    _pq_x310 = T_10*_pq_x105
    _pq_x311 = 9.10958159304426e-67*_pq_x29
    _pq_x312 = 1.6530084155941e-49*T_3
    _pq_x313 = 1.89911354915196e-65*_pq_x31
    _pq_x314 = 2.2655965784226e-17*T_3
    _pq_x315 = 4.55479079652213e-67*_pq_x10
    _pq_x316 = 4.07807384116068e-18*T_1
    _pq_x317 = 1.2148054239561e-34*T_1
    _pq_x318 = 5.06087866280237e-66*T_3
    _pq_x319 = 7.43853787017343e-51*T_2
    _pq_x320 = 1.6530084155941e-49*T_7
    _pq_x321 = 1.2148054239561e-34*T_5
    _pq_x322 = 7.43853787017343e-51*T_6
    _pq_x323 = 5.06087866280237e-66*T_7
    _pq_x324 = T_8**3
    _pq_x325 = T_0*T_10
    _pq_x326 = 0.36*T_11
    _pq_x327 = 0.0648*T_9
    _pq_x328 = 2.42961084791221e-34*T_0
    _pq_x329 = 2.0*T_11
    _pq_x330 = 0.36*T_9
    _pq_x331 = T_10*T_4
    _pq_x332 = T_11*T_4
    _pq_x333 = T_4*T_9
    _pq_x334 = T_8*_pq_x171
    _pq_x335 = T_8*_pq_x177
    _pq_x336 = 2.09567683504091e-18*T_9
    _pq_x337 = 0.0324*T_10
    _pq_x338 = 1.98392781461871e-18*T_9
    _pq_x339 = 1.2148054239561e-34*T_10
    _pq_x340 = T_10*_pq_x54
    _pq_x341 = T_9*_pq_x54
    _pq_x342 = T_0*T_9
    _pq_x343 = 2.09567683504091e-18*T_8
    _pq_x344 = 2.20436423846523e-17*T_10
    _pq_x345 = 2.09567683504091e-18*T_10
    _pq_x346 = 1.28323196404005e-34*T_9
    _pq_x347 = 1.98392781461871e-18*T_10
    _pq_x348 = 1.2148054239561e-34*T_9

    p_sin = np.array([
        [1.00000000000000, 0, 0, -6.12323399573677e-17, 0, -6.12323399573677e-17, 0, -1.22464679914735e-16, 4.59169004331693e-49],
        [0, 6.12323399573677e-17, 1.00000000000000, 0, 6.12323399573677e-17, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0.750000000000000, 0, 0, -5.62409918498197e-33],
        [0, 0, 0, 0, -0.750000000000000, 0, 0, 0, 0.950000000000000],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [-1.16341445918999e-16, 0.750000000000000, 4.59242549680257e-17, 7.12385896764382e-33, 0, 7.12385896764382e-33, 9.18485099360515e-17, -0.950000000000000, 3.56192948382191e-33],
        [-4.59242549680257e-17, 0, 0, 0.750000000000000, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [1.46500000000000, 1.74512168878498e-16, 1.06857884514657e-32, -8.97053780375436e-17, 0, -2.08189955855050e-17, -1.42500000000000, -1.79410756075087e-16, 1.56117461472776e-49],
        [0, -2.08189955855050e-17, -0.340000000000000, 0, -8.97053780375436e-17, -3.03858167864314e-64, 0, 0, 8.72560844392489e-17],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
    ], dtype=np.float64)

    p_cos = np.array([
        [0, 6.12323399573677e-17, 1.00000000000000, 0, 6.12323399573677e-17, 0, 0, 0, 0],
        [-1.00000000000000, 0, 0, 6.12323399573677e-17, 0, 6.12323399573677e-17, 0, 1.22464679914735e-16, -4.59169004331693e-49],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, -0.750000000000000, 0, 0, 0, 0.950000000000000],
        [0, 0, 0, 0, 0, -0.750000000000000, 0, 0, 5.62409918498197e-33],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [-4.59242549680257e-17, 0, 0, 0.750000000000000, 0, 0, 0, 0, 0],
        [1.16341445918999e-16, -0.750000000000000, -4.59242549680257e-17, -7.12385896764382e-33, 0, -7.12385896764382e-33, -9.18485099360515e-17, 0.950000000000000, -3.56192948382191e-33],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, -2.08189955855050e-17, -0.340000000000000, 0, -8.97053780375436e-17, -3.03858167864314e-64, 0, 0, 8.72560844392489e-17],
        [-1.46500000000000, -1.74512168878498e-16, -1.06857884514657e-32, 8.97053780375436e-17, 0, 2.08189955855050e-17, 1.42500000000000, 1.79410756075087e-16, -1.56117461472776e-49],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
    ], dtype=np.float64)

    p_one = np.array([
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, -_pq_x0 - _pq_x1],
        [1.22464679914735e-16, 0, 0, -7.49879891330929e-33, 0, -7.49879891330929e-33, 0, 1.00000000000000, -_pq_x2 - _pq_x3 - 3.74939945665464e-33],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, -_pq_x4 - _pq_x5 - _pq_x6],
        [0, 0, 0, 0, 0, 9.18485099360515e-17, 0, 0, -_pq_x7 - _pq_x8 - _pq_x9 + 4.59242549680257e-17],
        [0, 0, 0, 0, 0, 0, 0, 0, -5.27109897161526e-82*_pq_x10 - 5.27109897161526e-82*_pq_x11],
        [0, 0, 0, 0, 0, 0, 0, 0, 3.74939945665464e-33*T_3*T_6 - T_7*_pq_x12 - _pq_x15],
        [0.950000000000000, 9.18485099360515e-17, 5.62409918498197e-33, -5.81707229594993e-17, 0, -5.81707229594993e-17, -0.750000000000000, -1.16341445918999e-16, T_2*_pq_x18 + T_3*_pq_x22 - T_7*_pq_x19 - _pq_x17 + _pq_x21 + 4.36210554115109e-49],
        [0, 0, 0, 0, -1.42500000000000, -1.36845553156720e-48, 0, 0, -1.2148054239561e-34*_pq_x10 - 1.2148054239561e-34*_pq_x11 - _pq_x24 - _pq_x26 - _pq_x28 - _pq_x30 - _pq_x32 - _pq_x34 - _pq_x36 - _pq_x38 - _pq_x40 - _pq_x42 - 0.0324*_pq_x43 - _pq_x45 - _pq_x47 - _pq_x49 - 0.0324*_pq_x50 - 1.2148054239561e-34*_pq_x51 - _pq_x53 - _pq_x55 - 0.0324*_pq_x56 + 1.465],
        [0, 5.81707229594993e-17, 0.950000000000000, 0, 5.81707229594993e-17, 1.51929083932157e-64, 0, 0, -T_11*_pq_x0 - T_3*_pq_x12 - T_7*_pq_x60 - 4.13252103898524e-50*_pq_x10 - 4.13252103898524e-50*_pq_x11 - 1.34978380439567e-33*_pq_x23 - 1.34978380439567e-33*_pq_x29 - 1.34978380439567e-33*_pq_x35 + 0.185*_pq_x41 + 0.185*_pq_x48 - 4.13252103898524e-50*_pq_x51 + 0.185*_pq_x54 - _pq_x57 - _pq_x58 - _pq_x59 - _pq_x61 - _pq_x62 - _pq_x63 - 4.59242549680257e-17],
        [0, 0, 0, 0, 0, 0, 0, 0, T_4*_pq_x65 - T_4*_pq_x71 + _pq_x66*_pq_x67 + _pq_x66*_pq_x68 + _pq_x66*_pq_x69 - _pq_x67*_pq_x72 - _pq_x68*_pq_x72 - _pq_x69*_pq_x72],
        [0, 0, 0, 0, 0, 0, 0, 0, _pq_x0*_pq_x44 - _pq_x0*_pq_x46 - _pq_x0*_pq_x52 + _pq_x10*_pq_x91 + _pq_x11*_pq_x89 + _pq_x11*_pq_x91 + _pq_x11*_pq_x96 + _pq_x23*_pq_x75 + _pq_x23*_pq_x76 + _pq_x23*_pq_x79 + _pq_x33*_pq_x81 + _pq_x35*_pq_x75 + _pq_x35*_pq_x76 + _pq_x35*_pq_x79 + _pq_x39*_pq_x81 - _pq_x41*_pq_x83 - _pq_x41*_pq_x84 - _pq_x41*_pq_x85 + _pq_x43*_pq_x86 + _pq_x43*_pq_x88 - _pq_x48*_pq_x83 - _pq_x48*_pq_x84 - _pq_x48*_pq_x85 + _pq_x50*_pq_x86 + _pq_x50*_pq_x88 + _pq_x51*_pq_x89 + _pq_x51*_pq_x91 + _pq_x51*_pq_x96 - _pq_x54*_pq_x83 - _pq_x54*_pq_x84 - _pq_x54*_pq_x85 + 4.55479079652213e-67*_pq_x73 + 1.98392781461871e-18*_pq_x74 + _pq_x78 + 2.69956760879134e-33*_pq_x80 + _pq_x82 + _pq_x87 + 3.64441627186831e-34*_pq_x90 + 2.23156136105203e-50*_pq_x92 + _pq_x93 + _pq_x94 + _pq_x95 - _pq_x97 - _pq_x98],
        [1.79410756075087e-16, -1.42500000000000, -8.72560844392489e-17, -1.09857404079981e-32, 0, -2.54959163052516e-33, -1.74512168878498e-16, 1.46500000000000, -T_0*_pq_x71 + T_10*_pq_x104 - T_10*_pq_x117 + 1.89911354915196e-65*T_10*_pq_x25 + 5.06087866280237e-66*T_11*_pq_x10 + T_9*_pq_x108 + T_9*_pq_x124 + _pq_x100*_pq_x23 + _pq_x100*_pq_x35 + _pq_x101 + 1.48770757403469e-50*_pq_x102 + _pq_x103*_pq_x33 + _pq_x103*_pq_x39 + _pq_x105*_pq_x33 + _pq_x105*_pq_x39 + _pq_x106 - 1.89911354915196e-65*_pq_x107 - _pq_x109*_pq_x41 - _pq_x109*_pq_x54 + _pq_x11*_pq_x116 + _pq_x11*_pq_x118 - _pq_x110*_pq_x41 - _pq_x110*_pq_x48 - _pq_x110*_pq_x54 - _pq_x111*_pq_x41 - _pq_x111*_pq_x48 - _pq_x111*_pq_x54 + _pq_x112*_pq_x43 + _pq_x112*_pq_x50 + _pq_x114 + _pq_x115*_pq_x43 + _pq_x115*_pq_x50 + _pq_x116*_pq_x51 + _pq_x118*_pq_x51 + _pq_x119 + _pq_x120 + _pq_x121 + 4.55479079652213e-67*_pq_x122 - _pq_x123 - _pq_x125 + _pq_x2*_pq_x44 - _pq_x2*_pq_x46 - _pq_x2*_pq_x52 + 2.78900498487332e-83*_pq_x73 + 1.2148054239561e-34*_pq_x74 + 1.6530084155941e-49*_pq_x80 + 2.23156136105203e-50*_pq_x90 + 1.36643723895664e-66*_pq_x92 + 9.10958159304426e-67*_pq_x99 - 1.27479581526258e-33],
    ], dtype=np.float64)

    q = np.array([
        [_pq_x126, _pq_x128, _pq_x129, _pq_x131, _pq_x132, _pq_x133, 0, 0],
        [-_pq_x134, 6.12323399573677e-17*T_2 - _pq_x16, _pq_x135, -_pq_x136 + _pq_x20, -_pq_x16 - _pq_x19, _pq_x20 + _pq_x22, _pq_x137, _pq_x1 - _pq_x138],
        [_pq_x129, _pq_x131, -_pq_x126, -_pq_x128, _pq_x133, -_pq_x132, _pq_x139, -_pq_x140 + _pq_x3],
        [-_pq_x141, -_pq_x142, _pq_x143, _pq_x144, _pq_x147, _pq_x150, 0, 0],
        [1.1327982892113e-17*T_0, 6.93638899481109e-34*T_1 - 1.1327982892113e-17*T_2, -1.1327982892113e-17*T_4, -6.93638899481109e-34*T_5 + 1.1327982892113e-17*T_6, -6.12323399573677e-17*T_3 - _pq_x151 - _pq_x152, 6.12323399573677e-17*T_7 + _pq_x153 + _pq_x154, -0.185*T_8, 0.185*T_10 - 1.1327982892113e-17*T_9],
        [_pq_x143, _pq_x144, _pq_x141, _pq_x142, _pq_x150, -_pq_x147, -1.1327982892113e-17*T_8, 1.1327982892113e-17*T_10 - 6.93638899481109e-34*T_9],
        [-_pq_x155, -_pq_x157, _pq_x158, _pq_x160, -_pq_x161, _pq_x162, 0, 0],
        [-T_4*_pq_x7 - T_4*_pq_x8 - T_4*_pq_x9 + 1.10218211923262e-17*T_5*T_8 + 6.74891902197836e-34*T_6*T_8 + 6.12323399573677e-17*T_7*T_8, 6.12323399573677e-17*T_11*T_6 - T_5*_pq_x4 + 1.10218211923262e-17*T_6*T_9 - T_7*_pq_x140 - _pq_x163, -T_0*_pq_x7 - T_0*_pq_x8 - T_0*_pq_x9 + 1.10218211923262e-17*T_1*T_8 + 6.74891902197836e-34*T_2*T_8 + 6.12323399573677e-17*T_3*T_8, -T_1*_pq_x4 + 6.12323399573677e-17*T_11*T_2 + 1.10218211923262e-17*T_2*T_9 - T_3*_pq_x140 - _pq_x164, 2.29584502165847e-49*T_10*T_7 - T_10*_pq_x18 - T_11*_pq_x22 - _pq_x163, 2.29584502165847e-49*T_10*T_3 - T_11*_pq_x19 - _pq_x164 - 5.27109897161526e-82*_pq_x165, T_0*_pq_x145 + T_0*_pq_x146 - T_3*_pq_x126 - T_4*_pq_x148 - T_4*_pq_x149 + T_7*_pq_x129, -T_2*_pq_x145 + T_3*_pq_x127 + T_6*_pq_x148 - T_7*_pq_x130 + _pq_x15],
        [_pq_x158, _pq_x160, _pq_x155, _pq_x157, _pq_x162, _pq_x161, T_0*_pq_x153 + T_0*_pq_x154 - T_3*_pq_x135 - T_4*_pq_x151 - T_4*_pq_x152 + T_7*_pq_x134, T_1*_pq_x146 + T_3*_pq_x136 - T_5*_pq_x149 - T_7*_pq_x166 + _pq_x17 - _pq_x21],
        [4.27642353614751e-50*T_2*T_8 - _pq_x65, 0, T_4*_pq_x64 - T_6*_pq_x70, 0, _pq_x167 - _pq_x168, -T_5*_pq_x64 + 4.27642353614751e-50*T_6*T_9, -0.0666*T_0*T_1 - 4.07807384116068e-18*T_0*T_2 - 0.37*T_0*T_3 - 0.0666*T_4*T_5 - 4.07807384116068e-18*T_4*T_6 - 0.37*T_4*T_7 - T_8*_pq_x83 - T_8*_pq_x84 - T_8*_pq_x85, T_10*_pq_x84 + 4.07807384116068e-18*_pq_x10 + 4.07807384116068e-18*_pq_x11 + 0.0666*_pq_x23 - 2.2655965784226e-17*_pq_x25 + 0.0666*_pq_x29 - 2.2655965784226e-17*_pq_x31 + 0.37*_pq_x33 + 0.0666*_pq_x35 - 2.2655965784226e-17*_pq_x37 + 0.37*_pq_x39 - 4.07807384116068e-18*_pq_x43 - 4.07807384116068e-18*_pq_x50 + 4.07807384116068e-18*_pq_x51 - 4.07807384116068e-18*_pq_x56],
        [0, 0, 0, 0, T_1*_pq_x169 - 9.4955677457598e-66*T_2*T_9, -T_5*_pq_x169 + 9.4955677457598e-66*T_6*T_9, T_0*_pq_x148 + T_0*_pq_x149 + T_3*_pq_x129 + T_4*_pq_x145 + T_4*_pq_x146 + T_7*_pq_x126 + T_8*_pq_x4 + T_8*_pq_x5 + T_8*_pq_x6, -T_10*_pq_x5 - T_10*_pq_x6 - T_2*_pq_x148 - T_3*_pq_x130 - T_6*_pq_x145 - T_7*_pq_x127 - 1.10218211923262e-17*_pq_x10 - 1.10218211923262e-17*_pq_x11 - 1.10218211923262e-17*_pq_x51 + _pq_x57 + _pq_x58 + _pq_x59 + _pq_x61 + _pq_x62 + _pq_x63],
        [-_pq_x190, _pq_x213, _pq_x225, _pq_x246, -_pq_x259, _pq_x271, 4.27642353614751e-50*T_1*T_10*T_4 - 1.60340200828566e-82*T_10*_pq_x174 - 2.61855419767073e-66*T_10*_pq_x229 + 2.61855419767073e-66*T_2*T_5*T_8 + 1.60340200828566e-82*T_2*T_6*T_8 - T_4*_pq_x168, -T_6*_pq_x167 + T_6*_pq_x168 + _pq_x272*_pq_x66 - _pq_x272*_pq_x72],
        [-T_0*T_10*_pq_x113 + T_0*_pq_x284 + T_1*_pq_x276 + T_8*_pq_x277 + T_8*_pq_x279 + 2.42961084791221e-34*T_8*_pq_x66 - _pq_x10*_pq_x283 + _pq_x113*_pq_x220 - _pq_x134*_pq_x44 + _pq_x134*_pq_x46 - _pq_x134*_pq_x52 + _pq_x173*_pq_x188 + _pq_x176*_pq_x216 + _pq_x179*_pq_x216 + _pq_x182*_pq_x188 + _pq_x182*_pq_x281 + _pq_x184*_pq_x278 + _pq_x185*_pq_x216 + _pq_x196*_pq_x223 + 2.09567683504091e-18*_pq_x214 + _pq_x217*_pq_x262 + _pq_x217*_pq_x278 + _pq_x219*_pq_x72 + _pq_x222*_pq_x247 + _pq_x222*_pq_x280 + _pq_x23*_pq_x273 + _pq_x25*_pq_x274 - _pq_x273*_pq_x29 - _pq_x273*_pq_x35 - _pq_x274*_pq_x31 - _pq_x274*_pq_x37 + _pq_x275*_pq_x33 - _pq_x275*_pq_x39 + _pq_x282*_pq_x43 - _pq_x282*_pq_x50 - _pq_x282*_pq_x56 - _pq_x283*_pq_x51 + _pq_x285*_pq_x48 + _pq_x285*_pq_x54, 2.5664639280801e-34*T_0*T_4*T_5 + 2.5664639280801e-34*T_0*T_8*T_9 - T_1*_pq_x28 - T_1*_pq_x286 - T_1*_pq_x288 - T_1*_pq_x30 - T_1*_pq_x36 - T_1*_pq_x40 + 3.84969589212016e-34*T_1*_pq_x41 + 3.74939945665464e-33*T_1*_pq_x46 + 1.28323196404005e-34*T_1*_pq_x48 + 1.2148054239561e-34*T_1*_pq_x50 + 1.28323196404005e-34*T_1*_pq_x54 + 1.2148054239561e-34*T_1*_pq_x56 + 8.55284707229503e-50*T_10*T_2*T_9 - T_10*_pq_x279 + 2.20436423846523e-17*T_11*T_2*T_9 + 7.49879891330929e-33*T_11*T_3*T_9 + 4.27642353614751e-50*T_2*T_5*T_6 + 2.20436423846523e-17*T_2*T_5*T_7 - T_2*_pq_x291 + 6.12323399573677e-17*T_2*_pq_x44 + 1.98392781461871e-18*T_2*_pq_x50 + 6.12323399573677e-17*T_2*_pq_x52 + 1.98392781461871e-18*T_2*_pq_x56 + 7.49879891330929e-33*T_3*T_5*T_7 + 1.34978380439567e-33*T_3*_pq_x43 + 1.34978380439567e-33*T_3*_pq_x50 + 1.34978380439567e-33*T_3*_pq_x56 - _pq_x10*_pq_x278 - _pq_x11*_pq_x278 - _pq_x166*_pq_x46 - _pq_x174*_pq_x193 - _pq_x182*_pq_x29 - _pq_x182*_pq_x35 + 1.2148054239561e-34*_pq_x226 - 7.43853787017343e-51*_pq_x227 - 4.19135367008182e-18*_pq_x228 - _pq_x232*_pq_x39 - 6.28703050512272e-18*_pq_x236 - 2.42961084791221e-34*_pq_x237 - 2.20436423846523e-17*_pq_x261 - 1.98392781461871e-18*_pq_x267 - 7.43853787017343e-51*_pq_x268 - _pq_x278*_pq_x51 - _pq_x287 - _pq_x289 - _pq_x290*_pq_x48 - _pq_x290*_pq_x54, 2.42961084791221e-34*T_1*T_2*T_4 + 2.20436423846523e-17*T_1*T_3*T_4 + 1.34978380439567e-33*T_10*T_11*T_4 + 2.42961084791221e-34*T_10*T_4*T_9 + 2.20436423846523e-17*T_11*T_4*T_9 + 1.34978380439567e-33*T_2*T_3*T_4 + 7.43853787017343e-51*T_4*_pq_x10 + 7.43853787017343e-51*T_4*_pq_x11 - T_4*_pq_x291 - 2.42961084791221e-34*T_4*_pq_x35 - 2.20436423846523e-17*T_4*_pq_x37 - 1.34978380439567e-33*T_4*_pq_x39 + 1.98392781461871e-18*T_4*_pq_x43 + 6.12323399573677e-17*T_4*_pq_x44 + 6.12323399573677e-17*T_4*_pq_x46 - 1.98392781461871e-18*T_4*_pq_x50 + 1.98392781461871e-18*T_4*_pq_x56 - 2.42961084791221e-34*T_5*_pq_x177 - T_5*_pq_x276 - 2.42961084791221e-34*T_6*_pq_x171 - T_8*_pq_x292 - _pq_x113*_pq_x187 - _pq_x135*_pq_x52 - 2.09567683504091e-18*_pq_x170 - _pq_x171*_pq_x176 - _pq_x171*_pq_x179 - _pq_x174*_pq_x262 - _pq_x174*_pq_x278 - _pq_x176*_pq_x188 - _pq_x177*_pq_x280 - _pq_x179*_pq_x188 - _pq_x180*_pq_x196 - _pq_x182*_pq_x229 - _pq_x184*_pq_x247 - _pq_x184*_pq_x280 - _pq_x185*_pq_x188 - _pq_x187*_pq_x75 - _pq_x293*_pq_x41 - _pq_x293*_pq_x54, T_10*_pq_x292 + T_5*_pq_x24 + T_5*_pq_x28 + T_5*_pq_x286 + T_5*_pq_x30 + T_5*_pq_x34 + T_6*_pq_x284 - 8.55284707229503e-50*T_6*_pq_x29 + _pq_x10*_pq_x280 + _pq_x11*_pq_x280 - _pq_x136*_pq_x44 - _pq_x136*_pq_x46 + _pq_x136*_pq_x52 - _pq_x171*_pq_x294 + _pq_x177*_pq_x193 + _pq_x179*_pq_x23 + _pq_x179*_pq_x29 + _pq_x184*_pq_x193 - _pq_x188*_pq_x294 - 1.2148054239561e-34*_pq_x191 + 7.43853787017343e-51*_pq_x192 + _pq_x196*_pq_x33 + _pq_x20*_pq_x44 + _pq_x20*_pq_x46 - 3.84969589212016e-34*_pq_x207 + 6.28703050512272e-18*_pq_x208 + 2.42961084791221e-34*_pq_x209 - _pq_x25*_pq_x296 + 2.20436423846523e-17*_pq_x252 + 1.98392781461871e-18*_pq_x258 + _pq_x280*_pq_x51 - 4.27642353614751e-50*_pq_x295 - _pq_x296*_pq_x31 - _pq_x297 - _pq_x298 - _pq_x299*_pq_x41 - _pq_x299*_pq_x54 + _pq_x300*_pq_x41 + _pq_x300*_pq_x54 - _pq_x301*_pq_x43 - _pq_x301*_pq_x56 - _pq_x302*_pq_x43 - _pq_x302*_pq_x56 - _pq_x303 + 7.43853787017343e-51*_pq_x304 + 2.42961084791221e-34*_pq_x305 - _pq_x306 - _pq_x307 - _pq_x308, -T_0*T_10*_pq_x70 + T_1*_pq_x108 + T_1*_pq_x124 + T_1*_pq_x309 + T_1*_pq_x315 + 1.05421979432305e-81*T_11*_pq_x165 + T_2*_pq_x104 - T_2*_pq_x117 + T_2*_pq_x311 + T_2*_pq_x313 + 1.05421979432305e-81*T_2*_pq_x39 + 2.78900498487332e-83*T_2*_pq_x51 - 2.49710003813199e-34*T_2*_pq_x54 + 5.06087866280237e-66*T_3*_pq_x11 + T_3*_pq_x310 + 4.59169004331693e-49*T_3*_pq_x39 + _pq_x10*_pq_x318 + _pq_x16*_pq_x46 - _pq_x19*_pq_x44 + _pq_x19*_pq_x46 - _pq_x19*_pq_x52 + 1.2148054239561e-34*_pq_x226 + 2.78900498487332e-83*_pq_x227 - 1.89911354915196e-65*_pq_x230 - 4.07807384116068e-18*_pq_x235 - 2.49710003813199e-34*_pq_x236 + 1.36643723895664e-66*_pq_x237 + 1.6530084155941e-49*_pq_x261 + _pq_x264*_pq_x31 + _pq_x264*_pq_x37 + 2.23156136105203e-50*_pq_x267 + 2.78900498487332e-83*_pq_x268 + _pq_x278*_pq_x43 + _pq_x278*_pq_x50 + _pq_x278*_pq_x56 - _pq_x287 - _pq_x289 + _pq_x29*_pq_x312 + _pq_x312*_pq_x35 - _pq_x314*_pq_x41 - _pq_x314*_pq_x48 - _pq_x314*_pq_x54 - _pq_x316*_pq_x48 - _pq_x316*_pq_x54 + _pq_x317*_pq_x50 + _pq_x317*_pq_x56 + _pq_x318*_pq_x51 + _pq_x319*_pq_x50 + _pq_x319*_pq_x56, 1.89911354915196e-65*T_10*T_11*T_5 + 4.27642353614751e-50*T_10*T_4*T_8 - T_11*T_6*_pq_x103 - 1.48770757403469e-50*T_5*_pq_x23 - T_5*_pq_x309 - T_5*_pq_x315 + 4.07807384116068e-18*T_5*_pq_x41 + 3.74939945665464e-33*T_5*_pq_x44 + 3.74939945665464e-33*T_5*_pq_x46 + 4.07807384116068e-18*T_5*_pq_x48 + 4.07807384116068e-18*T_5*_pq_x54 - 2.78900498487332e-83*T_6*_pq_x11 - T_6*_pq_x311 - T_6*_pq_x313 - 1.05421979432305e-81*T_6*_pq_x33 + 2.49710003813199e-34*T_6*_pq_x41 + 2.29584502165847e-49*T_6*_pq_x44 + 2.29584502165847e-49*T_6*_pq_x46 + 2.49710003813199e-34*T_6*_pq_x48 + 2.49710003813199e-34*T_6*_pq_x54 - T_7*_pq_x310 - 4.59169004331693e-49*T_7*_pq_x33 + 2.2655965784226e-17*T_7*_pq_x41 + 2.2655965784226e-17*T_7*_pq_x48 - 5.06087866280237e-66*T_7*_pq_x51 + 2.2655965784226e-17*T_7*_pq_x54 - _pq_x10*_pq_x323 - _pq_x11*_pq_x323 - 1.2148054239561e-34*_pq_x191 - 2.78900498487332e-83*_pq_x192 - 1.36643723895664e-66*_pq_x209 - _pq_x22*_pq_x52 - _pq_x23*_pq_x320 - 1.6530084155941e-49*_pq_x252 - 2.23156136105203e-50*_pq_x258 - _pq_x29*_pq_x320 - 9.10958159304426e-67*_pq_x295 - _pq_x297 - _pq_x298 - _pq_x303 - 2.78900498487332e-83*_pq_x304 - 4.55479079652213e-67*_pq_x305 - _pq_x306 - _pq_x307 - _pq_x308 - _pq_x321*_pq_x43 - _pq_x321*_pq_x56 - _pq_x322*_pq_x43 - _pq_x322*_pq_x56, 3.96785562923742e-18*T_1*T_2*T_8 + 0.36*T_1*T_3*T_8 + 2.20436423846523e-17*T_2*T_3*T_8 + 3.96785562923742e-18*T_5*T_6*T_8 + 0.36*T_5*T_7*T_8 + 2.20436423846523e-17*T_6*T_7*T_8 - 1.2148054239561e-34*T_8*_pq_x10 + 1.2148054239561e-34*T_8*_pq_x11 - T_8*_pq_x28 - 3.96785562923742e-18*T_8*_pq_x29 - T_8*_pq_x32 - T_8*_pq_x42 + 0.0324*T_8*_pq_x43 - T_8*_pq_x45 + 1.0*T_8*_pq_x46 - T_8*_pq_x49 + 0.0324*T_8*_pq_x50 + 1.2148054239561e-34*T_8*_pq_x51 + 1.0*T_8*_pq_x52 - 0.0324*T_8*_pq_x56 - _pq_x165*_pq_x328 - _pq_x171*_pq_x326 - _pq_x171*_pq_x327 - _pq_x172*_pq_x333 - _pq_x173*_pq_x325 - _pq_x175*_pq_x333 - _pq_x176*_pq_x331 - _pq_x177*_pq_x189 - _pq_x177*_pq_x27 - _pq_x179*_pq_x331 - _pq_x180*_pq_x329 - _pq_x180*_pq_x330 - _pq_x181*_pq_x332 - _pq_x182*_pq_x325 - _pq_x183*_pq_x332 - _pq_x185*_pq_x331 - _pq_x189*_pq_x217 - _pq_x217*_pq_x27 - 0.034225*_pq_x324, -T_10*_pq_x26 + T_10*_pq_x32 - 7.70371977754894e-34*T_10*_pq_x35 - T_10*_pq_x38 + T_10*_pq_x42 + T_10*_pq_x45 - T_10*_pq_x47 + T_10*_pq_x49 - T_10*_pq_x53 - T_5*T_8*_pq_x193 + _pq_x10*_pq_x27 + 0.0648*_pq_x102 + 0.36*_pq_x107 + _pq_x11*_pq_x27 + _pq_x11*_pq_x339 + 3.96785562923742e-18*_pq_x122 + _pq_x187*_pq_x194 + _pq_x189*_pq_x51 + _pq_x23*_pq_x326 + _pq_x27*_pq_x51 + _pq_x326*_pq_x35 + _pq_x327*_pq_x35 + _pq_x329*_pq_x33 + _pq_x329*_pq_x39 + _pq_x330*_pq_x39 - 4.19135367008182e-18*_pq_x334 + 0.06845*_pq_x335 - _pq_x336*_pq_x41 - _pq_x336*_pq_x48 - _pq_x337*_pq_x43 - _pq_x337*_pq_x50 - _pq_x338*_pq_x43 - _pq_x338*_pq_x50 + _pq_x339*_pq_x51 + 0.102675*_pq_x340 - 6.28703050512272e-18*_pq_x341 + 1.2148054239561e-34*_pq_x73 - 1.98392781461871e-18*_pq_x74 - _pq_x78 - _pq_x82 - _pq_x87 + 0.0324*_pq_x90 + 3.96785562923742e-18*_pq_x92 - _pq_x93 - _pq_x94 - _pq_x95 + _pq_x97 + _pq_x98 - 7.70371977754894e-34*_pq_x99],
        [_pq_x225, _pq_x246, _pq_x190, -_pq_x213, _pq_x271, _pq_x259, -T_0*_pq_x277 - 2.42961084791221e-34*T_0*_pq_x72 + 2.42961084791221e-34*T_1*T_2*T_8 + 2.20436423846523e-17*T_1*T_3*T_8 + 1.34978380439567e-33*T_2*T_3*T_8 - T_4*_pq_x292 + 2.42961084791221e-34*T_5*T_6*T_8 + 2.20436423846523e-17*T_5*T_7*T_8 + 1.34978380439567e-33*T_6*T_7*T_8 - 7.43853787017343e-51*T_8*_pq_x10 + 7.43853787017343e-51*T_8*_pq_x11 - 2.42961084791221e-34*T_8*_pq_x29 - 2.20436423846523e-17*T_8*_pq_x31 + 1.98392781461871e-18*T_8*_pq_x43 + 6.12323399573677e-17*T_8*_pq_x46 + 1.98392781461871e-18*T_8*_pq_x50 + 7.43853787017343e-51*T_8*_pq_x51 + 6.12323399573677e-17*T_8*_pq_x52 - 1.98392781461871e-18*T_8*_pq_x56 - _pq_x113*_pq_x177 - _pq_x113*_pq_x184 - _pq_x113*_pq_x217 - _pq_x139*_pq_x44 - _pq_x171*_pq_x27 - _pq_x173*_pq_x342 - _pq_x176*_pq_x333 - _pq_x179*_pq_x333 - _pq_x180*_pq_x77 - _pq_x182*_pq_x342 - _pq_x185*_pq_x333 - _pq_x217*_pq_x75 - _pq_x247*_pq_x331 - _pq_x27*_pq_x281 - _pq_x278*_pq_x325 - _pq_x280*_pq_x331 - 2.09567683504091e-18*_pq_x324 - _pq_x328*_pq_x66 - _pq_x343*_pq_x41 - _pq_x343*_pq_x48, T_10*_pq_x284 + T_10*_pq_x291 - 2.5664639280801e-34*T_8*_pq_x281 + T_9*_pq_x24 + T_9*_pq_x288 + T_9*_pq_x34 + T_9*_pq_x36 + T_9*_pq_x40 + _pq_x10*_pq_x113 - _pq_x101 - _pq_x106 + _pq_x11*_pq_x113 + _pq_x113*_pq_x51 - _pq_x114 - _pq_x119 - _pq_x120 - _pq_x121 + 2.42961084791221e-34*_pq_x122 + _pq_x123 + _pq_x125 + _pq_x140*_pq_x44 - _pq_x140*_pq_x46 - _pq_x140*_pq_x52 + _pq_x187*_pq_x193 + _pq_x23*_pq_x27 - _pq_x25*_pq_x344 + _pq_x27*_pq_x35 + _pq_x33*_pq_x77 - 2.5664639280801e-34*_pq_x334 + 4.19135367008182e-18*_pq_x335 + 6.28703050512272e-18*_pq_x340 - 3.84969589212016e-34*_pq_x341 - _pq_x344*_pq_x37 + _pq_x345*_pq_x41 + _pq_x345*_pq_x48 - _pq_x346*_pq_x41 - _pq_x346*_pq_x48 - _pq_x347*_pq_x43 - _pq_x347*_pq_x50 - _pq_x348*_pq_x43 - _pq_x348*_pq_x50 - _pq_x35*_pq_x64 + _pq_x39*_pq_x77 + 7.43853787017343e-51*_pq_x73 - 1.2148054239561e-34*_pq_x74 + 2.20436423846523e-17*_pq_x80 + 1.98392781461871e-18*_pq_x90 + 2.42961084791221e-34*_pq_x92 - 8.55284707229503e-50*_pq_x99],
    ], dtype=np.float64)

    return p_sin, p_cos, p_one, q



def _solve_algebraic(T_target):
    """Tier-2 Raghavan-Roth IK candidates with INLINED P/Q matrices.

    Per-arm DH constants substituted into the 4 RR matrix builders
    (CSE'd above); generic linear algebra (eliminate_q0_q1,
    Weierstrass, eigvals, back-substitution) stays imported.
    """
    T = np.asarray(T_target, dtype=np.float64)
    T_dh = _T_PRE_INV @ T @ _T_POST_INV

    # Destructure T_dh's free entries (top 3 rows, 4 cols).
    T_0, T_1, T_2, T_3 = T_dh[0, 0], T_dh[0, 1], T_dh[0, 2], T_dh[0, 3]
    T_4, T_5, T_6, T_7 = T_dh[1, 0], T_dh[1, 1], T_dh[1, 2], T_dh[1, 3]
    T_8, T_9, T_10, T_11 = T_dh[2, 0], T_dh[2, 1], T_dh[2, 2], T_dh[2, 3]
    p_sin, p_cos, p_one, q_mat = _build_pq_matrices(
        T_0, T_1, T_2, T_3, T_4, T_5, T_6, T_7, T_8, T_9, T_10, T_11
    )

    # Generic linear algebra: arm-agnostic, runtime-imported. Phase 4
    # Cython links these to LAPACK directly.
    e_sin, e_cos, e_one = _ssik_eliminate_q0_q1(p_sin, p_cos, p_one, q_mat)
    e_quad, e_lin, e_const = _ssik_weierstrass(e_sin, e_cos, e_one)
    m_quad, m_lin, m_const = _ssik_build_m_matrix(e_quad, e_lin, e_const)
    # Companion route where accurate, QZ on the pencil where not, and
    # every branch vector a repeated root carries (#595, #640), as
    # solve_all_ik and the native core do.
    roots, eigvecs = _ssik_solve_x2_branches(m_quad, m_lin, m_const)

    q_pinv = np.linalg.pinv(q_mat).astype(np.float64)

    # Back-substitute per real root. ``_back_substitute_inner``
    # returns ``(q_dh, fk_err_alg)`` -- we drop fk_err here because
    # the outer ``solve()`` re-runs FK on each candidate (mirroring
    # the wrapper version's behavior, kept for parity).
    inner_qs = []
    for x_lin, eigvec in zip(roots, eigvecs):
        bs_result = _ssik_back_substitute_inner(
            x_lin, eigvec, p_sin, p_cos, p_one, q_pinv,
            _DH_TUPLE, T_dh, _RR_META,
        )
        if bs_result is None:
            continue
        q_dh, _fk_err = bs_result
        inner_qs.append(q_dh)

    # Map DH-frame q back to POE frame.
    return [
        list(np.asarray(q_dh, dtype=np.float64) - _DH_THETA_OFFSET)
        for q_dh in inner_qs
    ]


# Module-scope ``2*pi`` constant referenced inside the dedup hot
# loop (Cython compiles ``_TWO_PI`` to a typed C ``double``).
_TWO_PI: float = 2.0 * math.pi

# The POE chain accepted candidates are polished on (ssik.refinement.polish).
_POLISH_CHAIN = _PolishChain.from_kinbody(_KB)

# Cached 4x4 identity reused inside ``_fk`` / ``_spatial_jacobian``
# so each call avoids ``len(_JOINT_AXES)+1`` per-iteration ``np.eye(4)``
# allocations -- the orchestrator's #1 hotspot per Slice 4 profile
# (~22% of ``_fk`` cost on Puma 560).
_FK_EYE4 = np.eye(4, dtype=np.float64)
_FK_EYE4.flags.writeable = False


@cython.ccall
@cython.locals(
    i=cython.int,
    n=cython.int,
    ax=cython.double, ay=cython.double, az=cython.double,
    qi=cython.double, c=cython.double, s=cython.double, oc=cython.double,
    r00=cython.double, r01=cython.double, r02=cython.double,
    r10=cython.double, r11=cython.double, r12=cython.double,
    r20=cython.double, r21=cython.double, r22=cython.double,
    l00=cython.double, l01=cython.double, l02=cython.double, l03=cython.double,
    l10=cython.double, l11=cython.double, l12=cython.double, l13=cython.double,
    l20=cython.double, l21=cython.double, l22=cython.double, l23=cython.double,
    m00=cython.double, m01=cython.double, m02=cython.double, m03=cython.double,
    m10=cython.double, m11=cython.double, m12=cython.double, m13=cython.double,
    m20=cython.double, m21=cython.double, m22=cython.double, m23=cython.double,
    t00=cython.double, t01=cython.double, t02=cython.double, t03=cython.double,
    t10=cython.double, t11=cython.double, t12=cython.double, t13=cython.double,
    t20=cython.double, t21=cython.double, t22=cython.double, t23=cython.double,
    n00=cython.double, n01=cython.double, n02=cython.double, n03=cython.double,
    n10=cython.double, n11=cython.double, n12=cython.double, n13=cython.double,
    n20=cython.double, n21=cython.double, n22=cython.double, n23=cython.double,
    a00=cython.double, a01=cython.double, a02=cython.double, a03=cython.double,
    a10=cython.double, a11=cython.double, a12=cython.double, a13=cython.double,
    a20=cython.double, a21=cython.double, a22=cython.double, a23=cython.double,
    b00=cython.double, b01=cython.double, b02=cython.double, b03=cython.double,
    b10=cython.double, b11=cython.double, b12=cython.double, b13=cython.double,
    b20=cython.double, b21=cython.double, b22=cython.double, b23=cython.double,
)
def _fk(q):
    """POE forward kinematics using the baked chain constants.

    Hand-rolled scalar 4x4 matmul + inline Rodrigues -- no per-call
    ``np.eye(4)`` allocations and no per-joint numpy ``@`` dispatch.
    Each numpy ``@`` on a 4x4 has ~3 us of dispatch overhead;
    inlining the ~85 scalar ops per joint turns the inner loop into
    a single native-code chunk under Cython compile.

    Bottom row of the accumulator stays [0, 0, 0, 1] implicitly.
    """
    n = len(_JOINT_AXES)
    # Identity accumulator (the bottom row [0,0,0,1] is implicit).
    a00 = 1.0; a01 = 0.0; a02 = 0.0; a03 = 0.0
    a10 = 0.0; a11 = 1.0; a12 = 0.0; a13 = 0.0
    a20 = 0.0; a21 = 0.0; a22 = 1.0; a23 = 0.0
    for i in range(n):
        # Inline Rodrigues for this joint's axis.
        ax = float(_JOINT_AXES[i][0])
        ay = float(_JOINT_AXES[i][1])
        az = float(_JOINT_AXES[i][2])
        qi = float(q[i])
        c = math.cos(qi); s = math.sin(qi); oc = 1.0 - c
        r00 = c + ax*ax*oc;     r01 = ax*ay*oc - az*s; r02 = ax*az*oc + ay*s
        r10 = ay*ax*oc + az*s;  r11 = c + ay*ay*oc;    r12 = ay*az*oc - ax*s
        r20 = az*ax*oc - ay*s;  r21 = az*ay*oc + ax*s; r22 = c + az*az*oc
        # T_left[i] entries.
        Tl = _JOINT_T_LEFTS[i]
        l00 = float(Tl[0,0]); l01 = float(Tl[0,1])
        l02 = float(Tl[0,2]); l03 = float(Tl[0,3])
        l10 = float(Tl[1,0]); l11 = float(Tl[1,1])
        l12 = float(Tl[1,2]); l13 = float(Tl[1,3])
        l20 = float(Tl[2,0]); l21 = float(Tl[2,1])
        l22 = float(Tl[2,2]); l23 = float(Tl[2,3])
        # M = T_left[i] @ R (R is the homogeneous version of the 3x3
        # rotation above with column 3 = [0,0,0,1]^T).
        m00 = l00*r00 + l01*r10 + l02*r20
        m01 = l00*r01 + l01*r11 + l02*r21
        m02 = l00*r02 + l01*r12 + l02*r22
        m03 = l03
        m10 = l10*r00 + l11*r10 + l12*r20
        m11 = l10*r01 + l11*r11 + l12*r21
        m12 = l10*r02 + l11*r12 + l12*r22
        m13 = l13
        m20 = l20*r00 + l21*r10 + l22*r20
        m21 = l20*r01 + l21*r11 + l22*r21
        m22 = l20*r02 + l21*r12 + l22*r22
        m23 = l23
        # T_right[i] entries.
        Tr = _JOINT_T_RIGHTS[i]
        t00 = float(Tr[0,0]); t01 = float(Tr[0,1])
        t02 = float(Tr[0,2]); t03 = float(Tr[0,3])
        t10 = float(Tr[1,0]); t11 = float(Tr[1,1])
        t12 = float(Tr[1,2]); t13 = float(Tr[1,3])
        t20 = float(Tr[2,0]); t21 = float(Tr[2,1])
        t22 = float(Tr[2,2]); t23 = float(Tr[2,3])
        # N = M @ T_right[i]
        n00 = m00*t00 + m01*t10 + m02*t20
        n01 = m00*t01 + m01*t11 + m02*t21
        n02 = m00*t02 + m01*t12 + m02*t22
        n03 = m00*t03 + m01*t13 + m02*t23 + m03
        n10 = m10*t00 + m11*t10 + m12*t20
        n11 = m10*t01 + m11*t11 + m12*t21
        n12 = m10*t02 + m11*t12 + m12*t22
        n13 = m10*t03 + m11*t13 + m12*t23 + m13
        n20 = m20*t00 + m21*t10 + m22*t20
        n21 = m20*t01 + m21*t11 + m22*t21
        n22 = m20*t02 + m21*t12 + m22*t22
        n23 = m20*t03 + m21*t13 + m22*t23 + m23
        # T_acc = T_acc @ N
        b00 = a00*n00 + a01*n10 + a02*n20
        b01 = a00*n01 + a01*n11 + a02*n21
        b02 = a00*n02 + a01*n12 + a02*n22
        b03 = a00*n03 + a01*n13 + a02*n23 + a03
        b10 = a10*n00 + a11*n10 + a12*n20
        b11 = a10*n01 + a11*n11 + a12*n21
        b12 = a10*n02 + a11*n12 + a12*n22
        b13 = a10*n03 + a11*n13 + a12*n23 + a13
        b20 = a20*n00 + a21*n10 + a22*n20
        b21 = a20*n01 + a21*n11 + a22*n21
        b22 = a20*n02 + a21*n12 + a22*n22
        b23 = a20*n03 + a21*n13 + a22*n23 + a23
        a00, a01, a02, a03 = b00, b01, b02, b03
        a10, a11, a12, a13 = b10, b11, b12, b13
        a20, a21, a22, a23 = b20, b21, b22, b23
    return np.array(
        [[a00, a01, a02, a03],
         [a10, a11, a12, a13],
         [a20, a21, a22, a23],
         [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


@cython.ccall
@cython.locals(i=cython.int, n=cython.int)
def _spatial_jacobian(q):
    """6 x n_dof spatial Jacobian using the baked chain constants.

    Math identical to ssik.refinement.kinbody_jacobian: column i
    is (p_i x z_i, z_i) where z_i is the i-th joint axis in the
    world frame at q and p_i is the i-th joint origin. This is
    the SPATIAL twist representation -- T(q+dq) @ T(q)^-1 ~
    exp([J @ dq]) -- matching the residual extracted by
    ssik.refinement.se3_log_residual. Per-arm version with
    baked _JOINT_AXES / _JOINT_T_LEFTS / _JOINT_T_RIGHTS so
    there's no KinBody walk at runtime.
    """
    n = len(_JOINT_AXES)
    cum = _FK_EYE4.copy()
    cums = [cum.copy()]
    rot = _FK_EYE4.copy()
    for i in range(n):
        rot[:3, :3] = _rotation_matrix(_JOINT_AXES[i], float(q[i]))
        cum = cum @ _JOINT_T_LEFTS[i] @ rot @ _JOINT_T_RIGHTS[i]
        cums.append(cum.copy())
    J = np.zeros((6, n), dtype=np.float64)
    for i in range(n):
        t_pre = cums[i] @ _JOINT_T_LEFTS[i]
        axis_unit = _JOINT_AXES[i] / np.linalg.norm(_JOINT_AXES[i])
        z_i = t_pre[:3, :3] @ axis_unit
        p_i = t_pre[:3, 3]
        # Scalar cross product p_i x z_i: bit-identical to np.cross but
        # ~11x faster for 3-vectors (np.cross's moveaxis / axis-normalize
        # overhead dominates the LM-refine loop). Mirrors the live
        # kinbody_jacobian, which is already scalar-inlined.
        J[0, i] = p_i[1] * z_i[2] - p_i[2] * z_i[1]
        J[1, i] = p_i[2] * z_i[0] - p_i[0] * z_i[2]
        J[2, i] = p_i[0] * z_i[1] - p_i[1] * z_i[0]
        J[3:, i] = z_i
    return J


@cython.ccall
def _wrap_to_pi(a: float) -> float:
    """Wrap an angle to ``(-pi, pi]``. Called inside the per-IK
    dedup hot loop (235k+ times on Franka 7R)."""
    return ((a + math.pi) % _TWO_PI) - math.pi


@cython.ccall
@cython.locals(
    i=cython.int,
    n=cython.int,
    diff=cython.double,
    ai=cython.double,
    bi=cython.double,
)
def _q_close_wrap(a, b, tol: float) -> bool:
    """Return ``True`` if joint vectors ``a`` and ``b`` agree (mod 2pi)
    within ``tol`` per element. Replaces the
    ``np.array([_wrap_to_pi(...)]) -> np.all(np.abs(...) < tol)``
    pipeline that allocated a numpy array per dedup-loop iteration --
    a per-element scalar loop avoids the array creation and the
    ``np.all`` reduction overhead, which together dominated the
    artifact's ``solve()`` body at the per-IK level."""
    n = len(a)
    for i in range(n):
        ai = float(a[i])
        bi = float(b[i])
        diff = ((ai - bi + math.pi) % _TWO_PI) - math.pi
        if abs(diff) > tol:
            return False
    return True


def solve(
    T_target,
    *,
    max_solutions: int | None = None,
    q_seed=None,
    respect_limits: bool | str = True,
    allow_refinement: bool = False,
    allow_rescue: bool = True,
    policy: TolerancePolicy = DEFAULT_TOLERANCE_POLICY,
    refinement_max_iters: int = 15,
    seed_metric: str = "wrap_linf",
    seed_tolerance: float | None = None,
    enumerate_windings: bool = True,
    native: bool = True,
):
    """Inverse kinematics. Returns ``list[Solution]``.

    :param T_target: 4x4 SE(3) target end-effector pose.
    :param max_solutions: optional cap on returned IKs (post-dedup,
        post-limits filter). ``None`` = full redundancy enumeration.
        Combine with ``q_seed`` for the "give me the IK closest to
        where I am now" trajectory-tracking idiom.
    :param q_seed: optional joint configuration. When provided,
        returned solutions are sorted by distance from ``q_seed``
        (closest first, via ``seed_metric``); with ``max_solutions``
        this returns the nearest ``max_solutions`` to the seed -- the
        trajectory-tracking idiom.
    :param seed_metric: distance used to rank against ``q_seed``.
        ``"wrap_linf"`` (default) minimises the *largest* single-joint
        wrap-to-pi move, which holds the branch during tracking;
        ``"wrap_l2"`` minimises the summed move (can favour a flip
        "paid for" by smaller moves elsewhere). Ignored when
        ``q_seed`` is ``None``.
    :param seed_tolerance: optional max per-joint deviation from
        ``q_seed`` (radians, wrap-to-pi). When set, only solutions with
        *every* joint within ``seed_tolerance`` are returned -- a hard
        tracking guarantee that may return an empty list when no branch
        qualifies. ``None`` (default) keeps the best-effort behaviour.
        Requires ``q_seed``.
    :param respect_limits: when ``True`` (default), solutions
        outside URDF joint limits are dropped. Pass ``False`` for
        the raw geometric set (e.g. analysis / debugging), or
        ``"wrap"`` for the full set wrapped into the joint ranges
        with nothing dropped.
    :param allow_refinement: opt into Newton polish for near-miss
        algebraic candidates that don't quite meet ``fk_atol``.
        Default ``False`` -- the algebraic path is already at
        machine precision on tier-0 / SRS arms. On tier-2 RR
        arms (JACO 2, Rizon 4, Kassow), polish can recover
        edge-case candidates whose algebraic FK drifts above
        ``fk_atol``, at ~100-300 us per polished branch.
    :param allow_rescue: when ``True`` (default), if the analytical
        path returns no solutions for a target within the arm's
        reach (a measure-zero rank-deficient RR ridge -- a
        reachable pose the algebraic path can't extract),
        ``solve()`` recovers the IK via the T-perturbation rescue
        (#319), returning machine-precision solutions tagged
        ``refinement_used="lm"``. Set ``False`` for a guaranteed
        purely-analytical result (returns ``[]`` at such ridges).
        Gated by a reach-sphere, so far-field unreachable targets
        stay cheap.
    :param policy: tolerance policy (FK closure + dedup tolerance).
        Rarely customised.
    :param refinement_max_iters: cap on Newton iterations per
        candidate when ``allow_refinement=True``.
    :param native: use the shipped native (C++) backend for this arm's
        solver family (the default; typically 2-100x faster). Returns the
        same solution *set*; the *order* without a seed and the
        near-singular *representative* may differ (numpy vs Eigen), and
        redundant-7R arms may sample the self-motion manifold differently.
        Silently falls back to the Python path when the native extension
        isn't bundled (Windows / source installs), and when ``policy`` is
        not equal to ``DEFAULT_TOLERANCE_POLICY`` or ``allow_refinement``
        is ``True``, which native does not implement. Pass ``native=False``
        for the pure-Python path (identical algorithm, no C++ dependency).
        Default ``True``.
    :returns: list of :class:`Solution`; empty list iff no IK
        closed within ``policy.subproblem_numerical`` (or all
        IKs were filtered by ``respect_limits=True``).
    """
    T_target, q_seed, max_solutions = _check_solve_inputs(
        T_target,
        q_seed,
        DOF,
        max_solutions=max_solutions,
        seed_tolerance=seed_tolerance,
        refinement_max_iters=refinement_max_iters,
        policy=policy,
    )
    if max_solutions == 0:  # at most 0 solutions: checked, nothing to solve
        return []
    if native:
        _native_sols = _try_native_solve(
            SOLVER_NAME,
            _KB,
            T_target,
            respect_limits=respect_limits,
            q_seed=q_seed,
            seed_metric=seed_metric,
            seed_tolerance=seed_tolerance,
            max_solutions=max_solutions,
            allow_rescue=allow_rescue,
            enumerate_windings=enumerate_windings,
            refinement_max_iters=refinement_max_iters,
            policy=policy,
            allow_refinement=allow_refinement,
            rr_geometry=_rr_native_geometry(),
        )
        if _native_sols is not None:
            return _native_sols
    T = np.asarray(T_target, dtype=np.float64)
    # UFCA (#738): every isolated solution of a regular target. None for a
    # target it reports as degenerate, which the Raghavan-Roth path below
    # solves.
    _fast = _ufca_fast_solve(_KB, T, policy.subproblem_numerical)
    candidates = _solve_algebraic(T) if _fast is None else []
    # Per candidate, whether it may sample a singular continuum
    # (ssik.continuum): set from its Jacobian below.
    _free = [_NOT_FLAGGED] * len(candidates)

    fk_atol = policy.subproblem_numerical
    dedup_atol = policy.subproblem_dedup

    # Three-bucket sort: exact (closes within fk_atol), near-miss
    # (refinable when allow_refinement=True), or drop.
    # The Jacobians the near-miss refinement evaluates, the last of which
    # flags a refined candidate (ssik.continuum.has_null).
    _lm_jac: list[np.ndarray] = []

    def _lm_jacobian(x: np.ndarray) -> np.ndarray:
        j = _spatial_jacobian(x)
        _lm_jac.append(j)
        return j

    verified: list[tuple[np.ndarray, float, str, int, int]] = []
    for _ci, cand_q in enumerate(candidates):
        q = np.asarray(cand_q, dtype=np.float64)
        if not np.all(np.isfinite(q)):
            continue
        T_check = _fk(q)
        residual = float(np.linalg.norm(T_check - T))
        if residual <= fk_atol:
            verified.append((q, residual, "none", 0, _free[_ci]))
            continue
        if not (allow_refinement or True):
            continue
        # Refine only NEAR-misses. An algebraic candidate whose FK is
        # already >0.1 off (Frobenius) is an eigensolve root that does not
        # correspond to a real IK solution here (genuine near-double-root
        # marginals sit at ~1e-4); polishing it just burns Newton iters
        # that stall out and add nothing (#490: force_refine was 5-10x on
        # degenerate arms doing exactly this). 0.1 is 100x looser than the
        # 1e-3 band that once dropped genuine piper solutions -- it only
        # skips candidates clearly not near any solution.
        if residual >= 0.1:
            continue
        # Newton polish using the per-arm spatial Jacobian.
        _lm_jac.clear()
        refined = _lm_refine(
            q,
            _fk,
            T,
            fk_atol=fk_atol,
            max_iters=refinement_max_iters,
            jacobian_fn=_lm_jacobian,
        )
        if refined is None:
            continue
        q_ref, resid_ref, iters = refined
        # A refined near-miss is flagged from the last Jacobian its
        # refinement evaluated (one step from q_ref).
        _f = (
            _FREE_FROM_KERNEL
            if not _lm_jac or _has_null(_lm_jac[-1])
            else _NOT_FLAGGED
        )
        verified.append((q_ref, resid_ref, "lm", iters, _f))

    # Polish every accepted candidate to machine precision on its own
    # branch, before the dedup sees it (ssik.refinement.polish).
    _accepted = [i for i, v in enumerate(verified) if v[2] == "none"]
    if _accepted:
        _q_pol, _r_pol, _polished, _singular = _polish_flagged(
            np.array([verified[i][0] for i in _accepted]),
            T,
            _POLISH_CHAIN,
        )
        for _k, _i in enumerate(_accepted):
            _f = _FREE_FROM_KERNEL if _singular[_k] else _NOT_FLAGGED
            if _polished[_k]:
                verified[_i] = (_q_pol[_k], float(_r_pol[_k]), "none", 0, _f)
            else:
                verified[_i] = (*verified[_i][:4], _f)

    # Same-root dedup (#600), mirroring ``ssik.refinement.dedup_same_root``:
    # a pair within ``dedup_atol`` merges only if its midpoint also
    # closes FK, so twin roots near a fold both survive. The survivor
    # changes only on a residual gain above round-off. ``_q_close_wrap``
    # is the cheap pre-filter (typed scalar loop, #137 Slice 3).
    _floor = _same_root_floor(T)
    deduped: list[tuple[np.ndarray, float, str, int, int]] = []
    for cand_q, cand_res, ref_used, ref_iters, cand_free in verified:
        dup_idx = None
        for j, (existing_q, existing_res, _, _, _) in enumerate(deduped):
            if _q_close_wrap(cand_q, existing_q, dedup_atol) and _is_same_root(
                cand_q, cand_res, existing_q, existing_res, _fk, T, _floor
            ):
                dup_idx = j
                break
        if dup_idx is None:
            deduped.append((cand_q, cand_res, ref_used, ref_iters, cand_free))
            continue
        # A merge keeps the flag either side had.
        _kept = deduped[dup_idx]
        _f = _kept[4] if _kept[4] != _NOT_FLAGGED else cand_free
        if cand_res < _kept[1] - _floor:
            deduped[dup_idx] = (cand_q, cand_res, ref_used, ref_iters, _f)
        elif _f != _kept[4]:
            deduped[dup_idx] = (*_kept[:4], _f)

    solutions = [
        Solution(
            q=q,
            fk_residual=residual,
            refinement_used=ref_used,
        )
        for q, residual, ref_used, _ref_iters, _f in deduped
    ]
    # The singular-continuum slide (ssik.continuum, docs/api.md#singular-
    # continua): each flagged solution moves to its continuum's point under
    # the rule, seeded or not. Only flagged solutions pay.
    solutions = _slide_continua(
        solutions,
        [_f for _q, _r, _u, _i, _f in deduped],
        _KB,
        T,
        fk=_fk,
        jac=_spatial_jacobian,
        q_seed=q_seed,
        respect_limits=respect_limits,
        dedup_atol=dedup_atol,
    )

    # Bulletproof fallback (#319): the analytical path found nothing.
    # If the target is within the arm's max reach it may be a
    # measure-zero rank-deficient ridge (a reachable pose the algebraic
    # path can't extract) rather than an unreachable target -- recover
    # via the T-perturbation rescue. The reach-sphere (sum of link
    # lengths; an exact upper bound by the triangle inequality, so it
    # never rejects a reachable pose) is the gate: it is checked only
    # here in the rare empty branch and keeps genuinely far-field
    # targets cheap. (The RR real-root count is NOT used as a gate -- it
    # is an unreliable reachability signal: some reachable ridges, e.g.
    # Rizon 4's, yield only complex roots, so gating on it would
    # silently drop real solutions.) The perturbed re-solves run with
    # allow_rescue=False (recursion guard + analytical-only escape
    # hatch). Rescued sols carry refinement_used="lm", FK-gated to
    # machine precision.
    # Shared post-processing pipeline (limits -> seed -> truncate); the
    # one definition lives in ssik.postprocess.finalize_solutions.
    # Limit pass only (no seed/tolerance/truncate yet): the rescue gate is
    # "no in-limits solution exists", so it must not depend on the
    # seed-tolerance / max_solutions filters (a seed filter emptying a
    # non-empty in-limits set is a user preference, not a missing solution).
    if _fast is not None:
        solutions = _fast
    _in_limits = _ps_finalize(
        solutions, _KB, respect_limits=respect_limits, T_target=T
    )
    # Rescue on LIMIT-empty (#524): fire when nothing survives the limit
    # filter (not just when the analytical count was zero), so a pose
    # whose only analytical candidates were out-of-limits still gets
    # rescued. Perturbed re-solves run with allow_rescue=False.
    if not _in_limits and allow_rescue:
        _reach_radius = sum(
            float(np.linalg.norm(np.asarray(_t)[:3, 3]))
            for _t in (*_JOINT_T_LEFTS, *_JOINT_T_RIGHTS)
        )
        if float(np.linalg.norm(T[:3, 3])) <= _reach_radius:
            _in_limits = _ps_finalize(
                _rescue_via_T_perturbation(
                    _fk,
                    _functools.partial(solve, allow_rescue=False),
                    T,
                    jacobian_fn=_spatial_jacobian,
                ),
                _KB,
                T_target=T,
                respect_limits=respect_limits,
            )
    # Seed tolerance / ranking / truncate over the in-limits set.
    return _ps_finalize(
        _in_limits,
        _KB,
        T_target=T,
        respect_limits=False,
        q_seed=q_seed,
        seed_metric=seed_metric,
        seed_tolerance=seed_tolerance,
        max_solutions=max_solutions,
        # The single lifting stage (#562): the call that yields the
        # returned set. Skipped when the caller asked for raw geometry.
        enumerate_windings=enumerate_windings and respect_limits,
    )


def fk(q):
    """Forward kinematics: the 4x4 base->ee pose at ``q``, shape ``(DOF,)``."""
    return _fk(_check_joints(q, DOF, "q", finite=False))

__all__ = [
    "BASE_LINK",
    "DISPATCH_REASON",
    "DOF",
    "EE_LINK",
    "EXPECTED_MS_MEDIAN",
    "FLOP_BUDGET",
    "SOLVER_NAME",
    "SOLVER_TIER",
    "T_HOME",
    "fk",
    "solve",
]
