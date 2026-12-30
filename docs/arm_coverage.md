# Arm coverage

Per-arm tested fixture tables, dispatched solver, and speed, by kinematic class, with where each arm's prebuilt lives. The Speed column is a hand-kept snapshot from an earlier release and is not regenerated. Current measurements for every shipped arm are in the README's EAIK comparison table, which [`scripts/regen_bench.py`](https://github.com/personalrobotics/ssik/blob/main/scripts/regen_bench.py) measures into `MANIFEST.toml` (reachable poses in the joint interior, single-thread on the reference machine, mean ± 95% CI via 1000-resample bootstrap) and `scripts/regen_docs.py` renders.

**Status legend**: ✅ shipped in [`ssik.prebuilt`](https://github.com/personalrobotics/ssik/tree/main/src/ssik/prebuilt) and exercised by the test suite. 🔗 external URDF, fixture import pending. 📐 synthetic-only (no canonical commercial arm with this exact topology).

## 6R industrial arms (Pieper-class)

Closed-form IK via subproblem decomposition (SP1–SP6).

| Arm | Solver | Speed | Status |
|-----|--------|:-----:|:-----:|
| **UR5** (also UR3 / UR10 / UR16) | `ikgeo.three_parallel` | 532 ± 10 µs / 2-8 sols | ✅ `ssik.prebuilt.ur5_ik` (UR5 in tests/fixtures); others 🔗 |
| **Unitree Z1** | `ikgeo.three_parallel` | 487 ± 7 µs / 4-8 sols | ✅ `ssik.prebuilt.z1_ik` |
| **Puma 560** | `ikgeo.spherical_two_parallel` | 220 ± 3 µs / 8 sols | ✅ `ssik.prebuilt.puma560_ik` |
| ABB IRB120 / IRB4600 | `ikgeo.spherical_two_parallel` | expected ~1 ms | 🔗 [ros-industrial/abb](https://github.com/ros-industrial/abb) |
| Fanuc LR Mate / CR | `ikgeo.spherical_two_parallel` | expected ~1 ms | 🔗 (vendor URDF) |
| KUKA KR | `ikgeo.spherical_two_parallel` | expected ~1 ms | 🔗 [ros-industrial/kuka_experimental](https://github.com/ros-industrial/kuka_experimental) |
| uFactory lite6 | `ikgeo.spherical_two_parallel` | expected ~1 ms | 🔗 [xArm-Developer/xarm_ros](https://github.com/xArm-Developer/xarm_ros) |

EAIK is ~100× faster on Pieper-class 6R (5 µs vs ssik's ~250-550 µs); that's its native sweet spot and we don't try to compete. See README's comparison table.

## 6R non-Pieper (the EAIK gap)

The arms ssik exists for: deliberate non-orthogonal twists that violate Pieper's condition. Subproblem-decomposition libraries refuse these; ssik solves a regular target with UFCA ([#738](https://github.com/personalrobotics/ssik/issues/738)), which returns every isolated solution from a real 16 × 16 eigenvalue problem, and a target near a singular configuration, where UFCA can miss roots, analytically via Raghavan–Roth + AE-3 leftvar selection. AE-3 picks the spectral parameter that puts pathological joints out of the linearity variable. On JACO 2 this drops `cond(m_quad)` from 3.75 × 10^16 → 127 (14 orders of magnitude).

| Arm | Solver | Speed | Status |
|-----|--------|:-----:|:-----:|
| **Kinova JACO 2 (j2n6s200, 55° DH)** | `ikgeo.general_6r` (UFCA; RR + AE-3 if degenerate) | 0.09 ms / 2-12 sols | ✅ `ssik.prebuilt.jaco2_ik` |
| **UFactory xArm6** (joint-6 y-offset breaks spherical wrist) | `ikgeo.general_6r` (UFCA; RR + AE-3 if degenerate) | 0.09 ms / 8-16 sols | ✅ `ssik.prebuilt.xarm6_ik` |
| Custom non-Pieper 6R | `ikgeo.general_6r` | expected ~0.05-0.1 ms native | use `ssik build` to compile a per-arm artifact |

## 6R approximately-spherical wrist (`ikgeo.spherical_two_parallel_polished`)

Pieper arms up to rounding: a URDF that writes π/2 as `1.5708` leaves the wrist axes missing a common point by ~5e-7 m, and the exact predicates (1e-8) reject them. ssik solves the arm with its wrist idealized (origins moved to the axes' common point) in closed form, then Newton-polishes each solution on the arm's own URDF to ~1e-12. Near the wrist singularity, or when the closed form returns fewer than its 8 solutions, the pose is solved by `ikgeo.general_6r` instead ([#729](https://github.com/personalrobotics/ssik/issues/729)). Times are `native=True`, macOS arm64, over the bench poses (which include near-singular ones that fall back).

| Arm | Wrist miss | Speed | Status |
|-----|:-----:|:-----:|:-----:|
| **Realman RM65** | 2.6e-7 m | 0.05 ms / 8-38 sols | ✅ `ssik.prebuilt.rm65_ik` |
| **Realman RML63 II / III** | 6.0e-7 m | 0.16 ms / 4-9 sols | ✅ `ssik.prebuilt.rml63ii_ik`, `rml63iii_ik` |
| **Doosan M1013 / M0609** | 1.2e-5 m | 0.07 / 0.10 ms / 2-9 sols | ✅ `ssik.prebuilt.m1013_ik`, `m0609_ik` |
| **AgileX PiPER** (joints 4 & 6 share a tilted axis) | 5.9e-5 m | 0.24 ms / 2-13 sols | ✅ `ssik.prebuilt.piper_ik` |

The solution counts include the near-singular bench poses, where `general_6r` can return near-duplicates along the wrist continuum (#729); on the fast path every arm returns its isolated solutions.

## 7R redundant: pure SRS (`seven_r.srs`)

Closed-form Singh-Kreutz 1989 algorithm. Predicate-driven dispatch via `is_srs_7r` (no per-arm hardcoding); auto-applies to any 7R chain whose shoulder axes (0,1,2) and wrist axes (4,5,6) each meet at a common point. Default 16 swivel samples × 8 branches = 128 IK candidates per call (URDF joint limits filter most down to ~80-96).

| Arm | Speed | Status |
|-----|:-----:|:-----:|
| **KUKA iiwa LBR 14** | 4.54 ± 0.03 ms / 128 sols / FK 4e-13 | ✅ `ssik.prebuilt.iiwa14_ik` |
| KUKA iiwa LBR 7 (R820 / R14) | expected ~5 ms | 🔗 [mujoco_menagerie/kuka_iiwa_14](https://github.com/google-deepmind/mujoco_menagerie/tree/main/kuka_iiwa_14) |

## 7R redundant: approximately-SRS with LM polish (`seven_r.srs_polished`)

For arms whose URDF axes only **nearly** meet at common shoulder/wrist points (Kinova Gen3: 12 mm shoulder + 0.4 mm wrist drift), the strict SRS predicate refuses but the relaxed-policy Singh-Kreutz solver still produces good warm-start candidates. Each is LM-polished against the original URDF FK to reach machine-precision closure. Refused (drift exceeds Newton's basin, ~3–5 cm): falls back to `jointlock + HP`.

| Arm | Drift (shoulder / wrist) | Speed | Status |
|-----|---|:-----:|:-----:|
| **Kinova Gen3 (7-DOF)** | 12 mm / 0.4 mm | 41.46 ± 1.25 ms / 10-95 sols / FK 1e-12 | ✅ `ssik.prebuilt.gen3_ik` |

## 7R redundant: non-SRS (`jointlock.seven_r`)

For 7R arms whose topology doesn't match strict or approximate SRS, `jointlock.seven_r` is the universal fallback: locks one joint (auto-selected by topology rank of the resulting 6R sub-chain) and dispatches the 6R IK to the best-matching tier-0/1 ikgeo or HP solver. 16-sample lock sweep × inner 6R solver per call.

For non-Pieper inner sub-chains (Rizon 4, Kassow KR810), `ssik build` bakes the per-(DH, linearity) Raghavan-Roth derivation into the artifact (cached-RR fast path, #210/#220). Module import primes the cache once (~5 seconds); subsequent calls amortise.

Since 9.4.0 each lock sample tries UFCA first ([#738](https://github.com/personalrobotics/ssik/issues/738)), on both backends. UFCA solves the sample's 6R sub-chain under the near-singular guard of the general-6R path, and only a sample it declines goes to the inner solver below. Natively the sweep runs about 3× faster on the Rizons and 16× faster on the KR810, and it finds roots the inner solvers miss: on the parity gate's poses, 118 more on Rizon 4 and 196 more on the KR810. The Python sweep is about 1.6–1.9× slower and pays a one-time setup of about 1–3.5 s per arm.

The lock-sweep uses cached-RR as the per-sample primary and defers the symbolic Husty-Pfurner fallback to a whole-sweep last resort (fires only if cached-RR finds nothing on every sample). Most lock samples are configurationally unreachable, so this avoids paying the per-call sympy cost just to confirm a 0, cutting full-sweep time 1.6–2.8× on cached-RR arms with no change to the solution set (#326).

| Arm | Drift (shoulder / wrist) | Inner | Speed (full sweep) | Status |
|-----|---|---|:-----:|:-----:|
| **Franka Emika Panda** | non-SRS by design | tier-0 inner (`reversed:spherical_two_parallel`) | 29.27 ± 2.81 ms / 8-124 sols / FK 1e-6 | ✅ `ssik.prebuilt.franka_panda_ik` |
| **uFactory xArm7** | non-SRS by design | tier-0 inner (`reversed:spherical`) | 37.10 ± 0.49 ms / 56-64 sols / FK 4e-11 | ✅ `ssik.prebuilt.xarm7_ik` |
| **Flexiv Rizon 4** | 65 mm / 151 mm | UFCA, then cached-RR (HP otherwise) | 0.43 ms native / 10-64 sols / FK 4e-14 | ✅ `ssik.prebuilt.rizon4_ik` |
| **Flexiv Rizon 10** (~1.4 m reach) | 65 mm / 151 mm | UFCA, then cached-RR (HP otherwise) | 0.41 ms native / 10-64 sols / FK 2e-15 | ✅ `ssik.prebuilt.rizon10_ik` |
| **Kassow KR810** | 86 mm / 111 mm | UFCA, then HP | 0.92 ms native / 6-56 sols / FK 2e-8 | ✅ `ssik.prebuilt.kassow_kr810_ik` |
| Sawyer / Baxter (Rethink) | likely non-SRS | TBD | expected ~30-50 ms | 🔗 |

> **Mean vs median:** both 30 ms and ~17 ms are honest measurements of the same prebuilt: the canonical bench reports mean ± 95% CI, an earlier per-pose measurement reported median. Verified 2026-05-13 on Rizon 4 with the canonical pose distribution: mean 28.7 ms / **median 19 ms** / p95 62 ms / min 16.4 ms. The cached-RR fast path is firing on most poses; mean is dragged up by occasional near-singular configurations where the lock-sweep can't short-circuit.

## Worst-case FK floor under adversarial fuzz

The README's EAIK comparison table reports **averaged** max FK across 100 canonical reachable poses. Under 500-pose Hypothesis fuzz (`tests/test_prebuilt_uniform_fuzz.py`), worst-case residuals on jointlock 7R arms are materially worse, but only at the **default tolerance policy**. Investigation (#271) confirmed the floor is set by `subproblem_numerical = 1e-5`, not a solver bug; opt-in to tight policy + LM polish recovers machine precision.

| Arm | Solver path | Default-policy worst | Tight + `allow_refinement` worst |
|-----|---|:---:|:---:|
| UR5 | `ikgeo.three_parallel` | ~2e-8 | (already machine precision) |
| Puma 560 | `ikgeo.spherical_two_parallel` | ~1e-13 | n/a |
| JACO 2 | `ikgeo.general_6r` (UFCA; RR + AE-3 if degenerate) | ~3e-15 (UFCA); ~1e-5 near a singular configuration (RR) | ~1e-10 (LM polish) |
| iiwa14 | `seven_r.srs` | ~3e-12 | n/a |
| Gen3 | `seven_r.srs_polished` | ~1e-10 | n/a |
| Franka Panda | `jointlock + reversed:spherical_two_parallel` | ~5e-6 | **~3e-10** |
| Rizon 4 | `jointlock + UFCA / cached-RR` | ~9e-6 | **~3e-10** |
| Kassow KR810 | `jointlock + UFCA / HP` | ~6e-6 | **~3e-10** |

### Getting machine precision from a jointlock 7R prebuilt

```python
from ssik import TolerancePolicy
from ssik.prebuilt import franka_panda_ik

tight = TolerancePolicy(
    axis_parallel=1e-8,
    axis_intersect=1e-8,
    subproblem_feasibility=1e-9,
    subproblem_numerical=1e-9,         # ← 4 orders tighter than default
    subproblem_degeneracy=1e-12,
    subproblem_dedup=1e-3,
)
sols = franka_panda_ik.solve(T_target, policy=tight, allow_refinement=True)
# every returned IK FK-closes ~1e-10 (machine-precision)
```

The default policy is deliberately loose (1e-5) for throughput: most users don't need 1e-10. Adversarial workloads (RL, sample-based motion planning, learning from demonstration) should opt in.

## Trajectory-tracking speed (`max_solutions=1`)

For real-time control where you only need one IK per waypoint, `max_solutions=1` + `q_seed` short-circuits the lock-sweep on the first in-limits branch closest to seed. Speedup is roughly proportional to lock-sample count (16 by default on 7R jointlock arms): ~5–10× on 7R, sub-ms on 6R and SRS arms. See the README quickstart for the canonical pattern; per-arm trajectory-tracking benches will land alongside the [#236](https://github.com/personalrobotics/ssik/issues/236) MINK / TracIK comparison.

## Fixture provenance

Each prebuilt's kinematic chain is sourced from a specific upstream URDF (or, for legacy DH arms, the published parameter set). The IK promise (that the q-vector lands a real arm at the target) only holds when ssik's chain matches the manufacturer's. We lock this in with [`tests/test_prebuilt_fixture_parity.py`](https://github.com/personalrobotics/ssik/blob/main/tests/test_prebuilt_fixture_parity.py): for every arm whose source is reachable via `robot_descriptions`, it asserts `module.fk(q) == upstream.fk(q)` to machine precision.

<!-- AUTOGEN:fixture_source_table -->
<details markdown="1">
<summary><b>Universal Robots</b>: <code>ssik.prebuilt.universal_robots</code> (11 arms)</summary>

| Module | Fixture provenance |
|---|---|
| `ur5_ik` | robot_descriptions / ur5_description |
| `ur3e_ik` | robot_descriptions / ur3e_description (ur.urdf.xacro, ur_type:=ur3e) |
| `ur5e_ik` | robot_descriptions / ur5e_description (ur.urdf.xacro, ur_type:=ur5e) |
| `ur10e_ik` | robot_descriptions / ur10e_description (ur.urdf.xacro, ur_type:=ur10e) |
| `ur16e_ik` | robot_descriptions / ur16e_description (ur.urdf.xacro, ur_type:=ur16e) |
| `ur20_ik` | robot_descriptions / ur20_description (ur.urdf.xacro, ur_type:=ur20) |
| `ur30_ik` | robot_descriptions / ur30_description (ur.urdf.xacro, ur_type:=ur30) |
| `ur7e_ik` | robot_descriptions / ur7e_description (ur.urdf.xacro, ur_type:=ur7e) |
| `ur12e_ik` | robot_descriptions / ur12e_description (ur.urdf.xacro, ur_type:=ur12e) |
| `ur15_ik` | robot_descriptions / ur15_description (ur.urdf.xacro, ur_type:=ur15) |
| `ur18_ik` | robot_descriptions / ur18_description (ur.urdf.xacro, ur_type:=ur18) |

</details>

<details markdown="1">
<summary><b>Unimation</b>: <code>ssik.prebuilt.unimation</code> (1 arm)</summary>

| Module | Fixture provenance |
|---|---|
| `puma560_ik` | classical DH (Lee, Asada & Slotine 1986) |

</details>

<details markdown="1">
<summary><b>Kinova</b>: <code>ssik.prebuilt.kinova</code> (5 arms)</summary>

| Module | Fixture provenance |
|---|---|
| `jaco2_ik` | Kinova j2n6s200 DH (kinova-ros / kinova_description) |
| `gen3_ik` | Kinovarobotics / ros_kortex (kortex_description / gen3.xacro) |
| `gen3_lite_ik` | robot_descriptions / gen3_lite_description |
| `j2s6s300_ik` | robot_descriptions / j2s6s300_description |
| `j2s7s300_ik` | kinova-ros (kinova_description / j2s7s300_standalone.xacro) |

</details>

<details markdown="1">
<summary><b>KUKA</b>: <code>ssik.prebuilt.kuka</code> (4 arms)</summary>

| Module | Fixture provenance |
|---|---|
| `iiwa14_ik` | robot_descriptions / iiwa14_description |
| `iiwa7_ik` | robot_descriptions / iiwa7_description |
| `kr6_r900_ik` | kroshu/kuka_robot_descriptions (kuka_agilus_support, Apache-2.0) |
| `kr210_r2700_ik` | kroshu/kuka_robot_descriptions (kuka_quantec_support, Apache-2.0) |

</details>

<details markdown="1">
<summary><b>Franka</b>: <code>ssik.prebuilt.franka</code> (2 arms)</summary>

| Module | Fixture provenance |
|---|---|
| `panda_ik` | robot_descriptions / panda_description |
| `fr3_ik` | robot_descriptions / fr3_description |

</details>

<details markdown="1">
<summary><b>UFactory</b>: <code>ssik.prebuilt.ufactory</code> (2 arms)</summary>

| Module | Fixture provenance |
|---|---|
| `xarm7_ik` | robot_descriptions / xarm7_description |
| `xarm6_ik` | robot_descriptions / xarm6_description |

</details>

<details markdown="1">
<summary><b>Unitree</b>: <code>ssik.prebuilt.unitree</code> (1 arm)</summary>

| Module | Fixture provenance |
|---|---|
| `z1_ik` | robot_descriptions / z1_description |

</details>

<details markdown="1">
<summary><b>AgileX</b>: <code>ssik.prebuilt.agilex</code> (1 arm)</summary>

| Module | Fixture provenance |
|---|---|
| `piper_ik` | robot_descriptions / piper_description |

</details>

<details markdown="1">
<summary><b>Flexiv</b>: <code>ssik.prebuilt.flexiv</code> (2 arms)</summary>

| Module | Fixture provenance |
|---|---|
| `rizon4_ik` | robot_descriptions / rizon4_description |
| `rizon10_ik` | Flexiv Rizon 10 URDF (vendor-supplied) |

</details>

<details markdown="1">
<summary><b>Kassow</b>: <code>ssik.prebuilt.kassow</code> (1 arm)</summary>

| Module | Fixture provenance |
|---|---|
| `kr810_ik` | Kassow KR810 URDF (vendor-supplied) |

</details>

<details markdown="1">
<summary><b>FANUC</b>: <code>ssik.prebuilt.fanuc</code> (10 arms)</summary>

| Module | Fixture provenance |
|---|---|
| `crx3ia_ik` | FANUC-CORPORATION/fanuc_description (Apache-2.0) |
| `crx5ia_ik` | FANUC-CORPORATION/fanuc_description (Apache-2.0) |
| `crx10ia_ik` | FANUC-CORPORATION/fanuc_description (Apache-2.0) |
| `crx10ialp_ik` | FANUC-CORPORATION/fanuc_description (Apache-2.0) |
| `crx20ial_ik` | FANUC-CORPORATION/fanuc_description (Apache-2.0) |
| `crx30ia_ik` | FANUC-CORPORATION/fanuc_description (Apache-2.0) |
| `crx10ial_ik` | ros-industrial / fanuc_crx10ia_support |
| `m710ic_ik` | robot_descriptions / fanuc_m710ic_description |
| `lrmate200id_ik` | ros-industrial/fanuc (fanuc_lrmate200id_support, BSD-3-Clause) |
| `r2000ic210l_ik` | ros-industrial/fanuc (fanuc_r2000ic_support, BSD-3-Clause) |

</details>

<details markdown="1">
<summary><b>I2RT</b>: <code>ssik.prebuilt.i2rt</code> (2 arms)</summary>

| Module | Fixture provenance |
|---|---|
| `yam_ik` | robot_descriptions / yam_description |
| `big_yam_ik` | i2rt-robotics / i2rt |

</details>

<details markdown="1">
<summary><b>Enactic OpenArm</b>: <code>ssik.prebuilt.openarm</code> (2 arms)</summary>

| Module | Fixture provenance |
|---|---|
| `left_ik` | enactic / openarm_description |
| `right_ik` | enactic / openarm_description |

</details>

<details markdown="1">
<summary><b>Galaxea</b>: <code>ssik.prebuilt.galaxea</code> (2 arms)</summary>

| Module | Fixture provenance |
|---|---|
| `r1pro_left_ik` | OpenGalaxea / GalaxeaManipSim (Apache-2.0) |
| `r1pro_right_ik` | OpenGalaxea / GalaxeaManipSim (Apache-2.0) |

</details>

<details markdown="1">
<summary><b>Standard Bots</b>: <code>ssik.prebuilt.standard_bots</code> (3 arms)</summary>

| Module | Fixture provenance |
|---|---|
| `thor_ik` | standardbots / ros2-realtime-api (robot_urdfs/thor.urdf) |
| `core_ik` | standardbots / ros2-realtime-api (robot_urdfs/core.urdf) |
| `spark_ik` | standardbots / ros2-realtime-api (robot_urdfs/spark.urdf) |

</details>

<details markdown="1">
<summary><b>Abb</b>: <code>ssik.prebuilt.abb</code> (5 arms)</summary>

| Module | Fixture provenance |
|---|---|
| `yumi_left_ik` | robot_descriptions / yumi_description |
| `yumi_right_ik` | robot_descriptions / yumi_description |
| `irb120_ik` | ros-industrial/abb (abb_irb120_support, Apache-2.0) |
| `irb1600_ik` | ros-industrial/abb (abb_irb1600_support, Apache-2.0) |
| `irb6700_ik` | ros-industrial/abb (abb_irb6700_support, Apache-2.0) |

</details>

<details markdown="1">
<summary><b>Yaskawa</b>: <code>ssik.prebuilt.yaskawa</code> (2 arms)</summary>

| Module | Fixture provenance |
|---|---|
| `gp8_ik` | ros-industrial/motoman (motoman_gp8_support, BSD-3-Clause) |
| `hc10_ik` | ros-industrial/motoman (motoman_hc10_support, BSD-3-Clause) |

</details>

<details markdown="1">
<summary><b>Kawasaki</b>: <code>ssik.prebuilt.kawasaki</code> (1 arm)</summary>

| Module | Fixture provenance |
|---|---|
| `rs007n_ik` | Kawasaki-Robotics/khi_robot (khi_rs_description, BSD-3-Clause) |

</details>

<details markdown="1">
<summary><b>Staubli</b>: <code>ssik.prebuilt.staubli</code> (1 arm)</summary>

| Module | Fixture provenance |
|---|---|
| `rx160_ik` | ros-industrial/staubli (staubli_rx160_support, Apache-2.0) |

</details>

<details markdown="1">
<summary><b>Realman</b>: <code>ssik.prebuilt.realman</code> (13 arms)</summary>

| Module | Fixture provenance |
|---|---|
| `rm75_ik` | RealManRobot/rm_models (RM75, Apache-2.0) |
| `gen72_ik` | RealManRobot/rm_models (GEN72, Apache-2.0) |
| `eco62_ik` | RealManRobot/rm_models (ECO62/ECO62-B, Apache-2.0) |
| `eco63_ik` | RealManRobot/rm_models (ECO63/ECO63-B, Apache-2.0) |
| `eco65_ik` | RealManRobot/rm_models (ECO65/ECO65-B, Apache-2.0) |
| `gen62_ik` | RealManRobot/rm_models (GEN62/GEN62-B-C4, Apache-2.0) |
| `rm65_ik` | RealManRobot/rm_models (RM65/RM65-B, Apache-2.0) |
| `rml63ii_ik` | RealManRobot/rm_models (RML63/RML63II-B, Apache-2.0) |
| `rml63iii_ik` | RealManRobot/rm_models (RML63/RML63III-B, Apache-2.0) |
| `rx75_left_ik` | RealManRobot/rm_models (RX75/RXL-B-V, Apache-2.0) |
| `rx75_right_ik` | RealManRobot/rm_models (RX75/RXR-B-V, Apache-2.0) |
| `rx75s_left_ik` | RealManRobot/rm_models (RX75S/RXL75S-6F-4C, Apache-2.0) |
| `rx75s_right_ik` | RealManRobot/rm_models (RX75S/RXR75S-6F-4C, Apache-2.0) |

</details>

<details markdown="1">
<summary><b>Dobot</b>: <code>ssik.prebuilt.dobot</code> (2 arms)</summary>

| Module | Fixture provenance |
|---|---|
| `cr5_ik` | Dobot-Arm/TCP-IP-ROS-6AXis (dobot_description, MIT) |
| `nova5_ik` | Dobot-Arm/TCP-IP-ROS-6AXis (dobot_description, MIT) |

</details>

<details markdown="1">
<summary><b>Mitsubishi</b>: <code>ssik.prebuilt.mitsubishi</code> (1 arm)</summary>

| Module | Fixture provenance |
|---|---|
| `rv4fr_ik` | Mitsubishi-Electric-Asia/melfa_ros2_driver (melfa_description, Apache-2.0) |

</details>

<details markdown="1">
<summary><b>Hyundai</b>: <code>ssik.prebuilt.hyundai</code> (1 arm)</summary>

| Module | Fixture provenance |
|---|---|
| `hh020_ik` | hyundai-robotics/hdr_description (Apache-2.0) |

</details>

<details markdown="1">
<summary><b>Denso</b>: <code>ssik.prebuilt.denso</code> (1 arm)</summary>

| Module | Fixture provenance |
|---|---|
| `vs060_ik` | DENSORobot/denso_robot_ros2 (denso_robot_descriptions, Apache-2.0) |

</details>

<details markdown="1">
<summary><b>Doosan</b>: <code>ssik.prebuilt.doosan</code> (2 arms)</summary>

| Module | Fixture provenance |
|---|---|
| `m1013_ik` | DoosanRobotics/doosan-robot2 (dsr_description2, Apache-2.0) |
| `m0609_ik` | DoosanRobotics/doosan-robot2 (dsr_description2, Apache-2.0) |

</details>

<details markdown="1">
<summary><b>Rokae</b>: <code>ssik.prebuilt.rokae</code> (3 arms)</summary>

| Module | Fixture provenance |
|---|---|
| `xmatepro7_ik` | RokaeRobot/rokae_ros2 (rokae_xMatePro7_moveit_config, Apache-2.0) |
| `xmatecr7_ik` | RokaeRobot/rokae_ros2 (rokae_description, Apache-2.0) |
| `xmatesr3_ik` | RokaeRobot/rokae_ros2 (rokae_description, Apache-2.0) |

</details>

<details markdown="1">
<summary><b>Trossen</b>: <code>ssik.prebuilt.trossen</code> (8 arms)</summary>

| Module | Fixture provenance |
|---|---|
| `viperx300s_ik` | robot_descriptions / viper_mj_description (MuJoCo Menagerie trossen_vx300s, BSD-3-Clause) |
| `widowx250s_ik` | robot_descriptions / widow_mj_description (MuJoCo Menagerie trossen_wx250s, BSD-3-Clause) |
| `widowx_core_ik` | TrossenRobotics/trossen_arm_mujoco @ e836cd3 (wxcore/wxcore.xml, BSD-3-Clause) |
| `widowx_pro_ik` | TrossenRobotics/trossen_arm_mujoco @ e836cd3 (wxpro/wxpro.xml, BSD-3-Clause) |
| `widowx_heavy_ik` | TrossenRobotics/trossen_arm_mujoco @ e836cd3 (wxheavy/wxheavy.xml, BSD-3-Clause) |
| `widowx_ai_ik` | TrossenRobotics/trossen_arm_mujoco @ e836cd3 (wxai/wxai_follower.xml, BSD-3-Clause) |
| `glide_left_ik` | TrossenRobotics/trossen_arm_mujoco @ e836cd3 (glide_left/glide_left.xml, BSD-3-Clause) |
| `glide_right_ik` | TrossenRobotics/trossen_arm_mujoco @ e836cd3 (glide_right/glide_right.xml, BSD-3-Clause) |

</details>
<!-- /AUTOGEN -->
