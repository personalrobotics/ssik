# `ssik.prebuilt`

Pre-built `ssik` IK modules for popular robot arms, shipped with the wheel.
Each `.py` file is a self-contained artifact emitted by `ssik build`. It
bakes the per-arm KinBody constants, dispatched solver choice, and any cached
symbolic preprocessing into a single Python module. **No URDF parsing, no
`urchin` dependency, no cold-cache work at import time**: just a `solve(T)`
function.

## Usage

```python
from ssik.prebuilt import ur5_ik
import numpy as np

T_target = np.eye(4)
T_target[:3, 3] = [0.5, 0.1, 0.3]
sols = ur5_ik.solve(T_target)
```

Or use them via the top-level `Manipulator` class for a uniform API:

```python
import ssik
arm = ssik.Manipulator.from_urdf("tests/fixtures/ur5.urdf",
                                  base="base_link", ee="ee_link")
sols = arm.ik(T_target)
```

The artifact's `solve()` and `Manipulator.ik()` produce identical results;
the artifact is faster on first call (no URDF parsing, no symbolic
preprocessing) and cleaner to ship in production stacks.

## What's included

<!-- AUTOGEN:prebuilt_readme_table -->
<details markdown="1">
<summary><b>Universal Robots</b>: <code>ssik.prebuilt.universal_robots</code> (11 arms)</summary>

| Arm | Solver | Build time | Artifact size |
|---|---|:---:|:---:|
| `ur5_ik` | `ikgeo.three_parallel` | <1 s | ~26 KB |
| `ur3e_ik` | `ikgeo.three_parallel` | <1 s | ~33 KB |
| `ur5e_ik` | `ikgeo.three_parallel` | <1 s | ~33 KB |
| `ur10e_ik` | `ikgeo.three_parallel` | <1 s | ~33 KB |
| `ur16e_ik` | `ikgeo.three_parallel` | <1 s | ~33 KB |
| `ur20_ik` | `ikgeo.three_parallel` | <1 s | ~33 KB |
| `ur30_ik` | `ikgeo.three_parallel` | <1 s | ~33 KB |
| `ur7e_ik` | `ikgeo.three_parallel` | <1 s | ~10 KB |
| `ur12e_ik` | `ikgeo.three_parallel` | <1 s | ~10 KB |
| `ur15_ik` | `ikgeo.three_parallel` | <1 s | ~10 KB |
| `ur18_ik` | `ikgeo.three_parallel` | <1 s | ~10 KB |

</details>

<details markdown="1">
<summary><b>Unimation</b>: <code>ssik.prebuilt.unimation</code> (1 arm)</summary>

| Arm | Solver | Build time | Artifact size |
|---|---|:---:|:---:|
| `puma560_ik` | `ikgeo.spherical_two_parallel` | <1 s | ~27 KB |

</details>

<details markdown="1">
<summary><b>Kinova</b>: <code>ssik.prebuilt.kinova</code> (5 arms)</summary>

| Arm | Solver | Build time | Artifact size |
|---|---|:---:|:---:|
| `jaco2_ik` | `ikgeo.general_6r` | ~25 s | ~73 KB |
| `gen3_ik` | `seven_r.srs_polished` | <1 s | ~10 KB |
| `gen3_lite_ik` | `ikgeo.general_6r` | <1 s | ~10 KB |
| `j2s6s300_ik` | `ikgeo.spherical_two_parallel` | <1 s | ~28 KB |
| `j2s7s300_ik` | `seven_r.srs_polished` | <1 s | ~14 KB |

</details>

<details markdown="1">
<summary><b>KUKA</b>: <code>ssik.prebuilt.kuka</code> (4 arms)</summary>

| Arm | Solver | Build time | Artifact size |
|---|---|:---:|:---:|
| `iiwa14_ik` | `seven_r.srs` | <1 s | ~9 KB |
| `iiwa7_ik` | `seven_r.srs` | <1 s | ~14 KB |
| `kr6_r900_ik` | `ikgeo.spherical_two_parallel` | <1 s | ~28 KB |
| `kr210_r2700_ik` | `ikgeo.spherical_two_parallel` | <1 s | ~43 KB |

</details>

<details markdown="1">
<summary><b>Franka</b>: <code>ssik.prebuilt.franka</code> (2 arms)</summary>

| Arm | Solver | Build time | Artifact size |
|---|---|:---:|:---:|
| `panda_ik` | `seven_r.spherical_shoulder` | <1 s | ~22 KB |
| `fr3_ik` | `seven_r.spherical_shoulder` | <1 s | ~22 KB |

</details>

<details markdown="1">
<summary><b>UFactory</b>: <code>ssik.prebuilt.ufactory</code> (2 arms)</summary>

| Arm | Solver | Build time | Artifact size |
|---|---|:---:|:---:|
| `xarm7_ik` | `seven_r.spherical_shoulder_polished` | <1 s | ~22 KB |
| `xarm6_ik` | `ikgeo.general_6r` | ~15 s | ~70 KB |

</details>

<details markdown="1">
<summary><b>Unitree</b>: <code>ssik.prebuilt.unitree</code> (1 arm)</summary>

| Arm | Solver | Build time | Artifact size |
|---|---|:---:|:---:|
| `z1_ik` | `ikgeo.three_parallel` | <1 s | ~23 KB |

</details>

<details markdown="1">
<summary><b>AgileX</b>: <code>ssik.prebuilt.agilex</code> (1 arm)</summary>

| Arm | Solver | Build time | Artifact size |
|---|---|:---:|:---:|
| `piper_ik` | `ikgeo.spherical_two_parallel_polished` | ~25 s | ~101 KB |

</details>

<details markdown="1">
<summary><b>Flexiv</b>: <code>ssik.prebuilt.flexiv</code> (2 arms)</summary>

| Arm | Solver | Build time | Artifact size |
|---|---|:---:|:---:|
| `rizon4_ik` | `jointlock.seven_r` + cached-RR | ~8 min | ~1052 KB |
| `rizon10_ik` | `jointlock.seven_r` + cached-RR | ~8 min | ~992 KB |

</details>

<details markdown="1">
<summary><b>Kassow</b>: <code>ssik.prebuilt.kassow</code> (1 arm)</summary>

| Arm | Solver | Build time | Artifact size |
|---|---|:---:|:---:|
| `kr810_ik` | `jointlock.seven_r` + cached-RR | ~4 min | ~729 KB |

</details>

<details markdown="1">
<summary><b>FANUC</b>: <code>ssik.prebuilt.fanuc</code> (10 arms)</summary>

| Arm | Solver | Build time | Artifact size |
|---|---|:---:|:---:|
| `crx3ia_ik` | `ikgeo.general_6r` | ~28 s | ~63 KB |
| `crx5ia_ik` | `ikgeo.general_6r` | ~24 s | ~61 KB |
| `crx10ia_ik` | `ikgeo.general_6r` | ~28 s | ~61 KB |
| `crx10ialp_ik` | `ikgeo.general_6r` | ~26 s | ~61 KB |
| `crx20ial_ik` | `ikgeo.general_6r` | ~26 s | ~61 KB |
| `crx30ia_ik` | `ikgeo.general_6r` | ~31 s | ~63 KB |
| `crx10ial_ik` | `ikgeo.general_6r` | ~36 s | ~76 KB |
| `m710ic_ik` | `ikgeo.spherical_two_parallel` | <1 s | ~28 KB |
| `lrmate200id_ik` | `ikgeo.spherical_two_parallel` | <1 s | ~28 KB |
| `r2000ic210l_ik` | `ikgeo.spherical_two_parallel` | <1 s | ~28 KB |

</details>

<details markdown="1">
<summary><b>I2RT</b>: <code>ssik.prebuilt.i2rt</code> (2 arms)</summary>

| Arm | Solver | Build time | Artifact size |
|---|---|:---:|:---:|
| `yam_ik` | `ikgeo.general_6r` | ~36 s | ~106 KB |
| `big_yam_ik` | `ikgeo.general_6r` | ~36 s | ~106 KB |

</details>

<details markdown="1">
<summary><b>Enactic OpenArm</b>: <code>ssik.prebuilt.openarm</code> (2 arms)</summary>

| Arm | Solver | Build time | Artifact size |
|---|---|:---:|:---:|
| `left_ik` | `seven_r.srs` | <1 s | ~9 KB |
| `right_ik` | `seven_r.srs` | <1 s | ~9 KB |

</details>

<details markdown="1">
<summary><b>Galaxea</b>: <code>ssik.prebuilt.galaxea</code> (2 arms)</summary>

| Arm | Solver | Build time | Artifact size |
|---|---|:---:|:---:|
| `r1pro_left_ik` | `seven_r.srs` | <1 s | ~12 KB |
| `r1pro_right_ik` | `seven_r.srs` | <1 s | ~12 KB |

</details>

<details markdown="1">
<summary><b>Standard Bots</b>: <code>ssik.prebuilt.standard_bots</code> (3 arms)</summary>

| Arm | Solver | Build time | Artifact size |
|---|---|:---:|:---:|
| `thor_ik` | `ikgeo.three_parallel` | <1 s | ~26 KB |
| `core_ik` | `ikgeo.three_parallel` | <1 s | ~26 KB |
| `spark_ik` | `ikgeo.three_parallel` | <1 s | ~26 KB |

</details>

<details markdown="1">
<summary><b>Abb</b>: <code>ssik.prebuilt.abb</code> (5 arms)</summary>

| Arm | Solver | Build time | Artifact size |
|---|---|:---:|:---:|
| `yumi_left_ik` | `seven_r.srs_polished` | <1 s | ~14 KB |
| `yumi_right_ik` | `seven_r.srs_polished` | <1 s | ~14 KB |
| `irb120_ik` | `ikgeo.spherical_two_parallel` | <1 s | ~27 KB |
| `irb1600_ik` | `ikgeo.spherical_two_parallel` | <1 s | ~27 KB |
| `irb6700_ik` | `ikgeo.spherical_two_parallel` | <1 s | ~27 KB |

</details>

<details markdown="1">
<summary><b>Yaskawa</b>: <code>ssik.prebuilt.yaskawa</code> (2 arms)</summary>

| Arm | Solver | Build time | Artifact size |
|---|---|:---:|:---:|
| `gp8_ik` | `ikgeo.spherical_two_parallel` | <1 s | ~28 KB |
| `hc10_ik` | `ikgeo.general_6r` | <1 s | ~43 KB |

</details>

<details markdown="1">
<summary><b>Kawasaki</b>: <code>ssik.prebuilt.kawasaki</code> (1 arm)</summary>

| Arm | Solver | Build time | Artifact size |
|---|---|:---:|:---:|
| `rs007n_ik` | `ikgeo.spherical_two_parallel` | <1 s | ~30 KB |

</details>

<details markdown="1">
<summary><b>Staubli</b>: <code>ssik.prebuilt.staubli</code> (1 arm)</summary>

| Arm | Solver | Build time | Artifact size |
|---|---|:---:|:---:|
| `rx160_ik` | `ikgeo.spherical_two_parallel` | <1 s | ~27 KB |

</details>

<details markdown="1">
<summary><b>Realman</b>: <code>ssik.prebuilt.realman</code> (13 arms)</summary>

| Arm | Solver | Build time | Artifact size |
|---|---|:---:|:---:|
| `rm75_ik` | `seven_r.srs_polished` | <1 s | ~14 KB |
| `gen72_ik` | `seven_r.spherical_shoulder_polished` | <1 s | ~14 KB |
| `eco62_ik` | `ikgeo.three_parallel` | <1 s | ~20 KB |
| `eco63_ik` | `ikgeo.three_parallel` | <1 s | ~20 KB |
| `eco65_ik` | `ikgeo.three_parallel` | <1 s | ~20 KB |
| `gen62_ik` | `ikgeo.three_parallel` | <1 s | ~20 KB |
| `rm65_ik` | `ikgeo.spherical_two_parallel_polished` | <1 s | ~84 KB |
| `rml63ii_ik` | `ikgeo.spherical_two_parallel_polished` | <1 s | ~103 KB |
| `rml63iii_ik` | `ikgeo.spherical_two_parallel_polished` | <1 s | ~97 KB |
| `rx75_left_ik` | `seven_r.spherical_shoulder_polished` | <1 s | ~20 KB |
| `rx75_right_ik` | `seven_r.spherical_shoulder_polished` | <1 s | ~20 KB |
| `rx75s_left_ik` | `seven_r.spherical_shoulder_polished` | <1 s | ~20 KB |
| `rx75s_right_ik` | `seven_r.spherical_shoulder_polished` | <1 s | ~20 KB |

</details>

<details markdown="1">
<summary><b>Dobot</b>: <code>ssik.prebuilt.dobot</code> (2 arms)</summary>

| Arm | Solver | Build time | Artifact size |
|---|---|:---:|:---:|
| `cr5_ik` | `ikgeo.three_parallel` | <1 s | ~34 KB |
| `nova5_ik` | `ikgeo.three_parallel` | <1 s | ~34 KB |

</details>

<details markdown="1">
<summary><b>Mitsubishi</b>: <code>ssik.prebuilt.mitsubishi</code> (1 arm)</summary>

| Arm | Solver | Build time | Artifact size |
|---|---|:---:|:---:|
| `rv4fr_ik` | `ikgeo.spherical_two_parallel` | <1 s | ~27 KB |

</details>

<details markdown="1">
<summary><b>Hyundai</b>: <code>ssik.prebuilt.hyundai</code> (1 arm)</summary>

| Arm | Solver | Build time | Artifact size |
|---|---|:---:|:---:|
| `hh020_ik` | `ikgeo.spherical_two_parallel` | <1 s | ~32 KB |

</details>

<details markdown="1">
<summary><b>Denso</b>: <code>ssik.prebuilt.denso</code> (1 arm)</summary>

| Arm | Solver | Build time | Artifact size |
|---|---|:---:|:---:|
| `vs060_ik` | `ikgeo.spherical_two_parallel` | <1 s | ~27 KB |

</details>

<details markdown="1">
<summary><b>Doosan</b>: <code>ssik.prebuilt.doosan</code> (2 arms)</summary>

| Arm | Solver | Build time | Artifact size |
|---|---|:---:|:---:|
| `m1013_ik` | `ikgeo.spherical_two_parallel_polished` | <1 s | ~93 KB |
| `m0609_ik` | `ikgeo.spherical_two_parallel_polished` | <1 s | ~95 KB |

</details>

<details markdown="1">
<summary><b>Rokae</b>: <code>ssik.prebuilt.rokae</code> (3 arms)</summary>

| Arm | Solver | Build time | Artifact size |
|---|---|:---:|:---:|
| `xmatepro7_ik` | `seven_r.srs` | <1 s | ~13 KB |
| `xmatecr7_ik` | `ikgeo.general_6r` | <1 s | ~47 KB |
| `xmatesr3_ik` | `ikgeo.general_6r` | <1 s | ~45 KB |

</details>

<details markdown="1">
<summary><b>Trossen</b>: <code>ssik.prebuilt.trossen</code> (8 arms)</summary>

| Arm | Solver | Build time | Artifact size |
|---|---|:---:|:---:|
| `viperx300s_ik` | `ikgeo.spherical_two_parallel` | <1 s | ~20 KB |
| `widowx250s_ik` | `ikgeo.spherical_two_parallel` | <1 s | ~20 KB |
| `widowx_core_ik` | `ikgeo.three_parallel` | <1 s | ~34 KB |
| `widowx_pro_ik` | `ikgeo.three_parallel` | <1 s | ~34 KB |
| `widowx_heavy_ik` | `ikgeo.three_parallel` | <1 s | ~34 KB |
| `widowx_ai_ik` | `ikgeo.three_parallel` | <1 s | ~34 KB |
| `glide_left_ik` | `ikgeo.three_parallel` | <1 s | ~36 KB |
| `glide_right_ik` | `ikgeo.three_parallel` | <1 s | ~36 KB |

</details>
<!-- /AUTOGEN -->

The slow ones (`rizon4_ik`, `kassow_kr810_ik`) carry the cached
Raghavan-Roth symbolic derivations as base85-encoded zlib-compressed pickle
blobs. Module-init takes ~5 seconds (deserialise + re-`lambdify`), then
every IK call hits warm-cache speed.

## Examples that use these

See [`examples/`](../../../examples/) for runnable scripts:

- `01_quickstart.py`: the basic API tour on `ur5_ik`
- `02_trajectory_tracking.py`: seeded tracking through a UR5 wrist singularity
- `04_redundant_arms.py`: self-motion on `franka_panda_ik`, samples and tracking on `gen3_ik`
- `07_cpp_from_the_wheel.py`: the C++ solver input for `ur5_ik`

The EAIK comparison behind the README's table is `scripts/regen_bench.py`.

## Regenerating

These files are committed to the repo and act as **codegen-drift snapshot
tests**: `tests/test_artifact_snapshots.py` re-emits them and asserts
byte-equal against the committed copy.

If you change `ssik.core.codegen` or any solver's dispatch reasoning, the
snapshot test will fail. Regenerate with:

```bash
uv run python scripts/regen_artifacts.py                 # fast arms only (~30 s)
uv run python scripts/regen_artifacts.py --include-slow  # also rebuild rizon4 + kassow (~30 min)
```

Then commit the updated `src/ssik/prebuilt/*.py` alongside your codegen
change so reviewers can see the user-facing diff.
