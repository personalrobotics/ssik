# Quickstart

## Install

```bash
pip install ssik                  # core: library + 13 prebuilt arms + CLI
pip install ssik[urdf]            # adds urchin + sympy for ssik build / Manipulator.from_urdf
```

Python 3.10+. Wheels for Linux x86_64, macOS arm64, macOS x86_64, Windows x86_64.

## Use a prebuilt arm

```python
from ssik.prebuilt import franka_panda_ik
import numpy as np

T_target = np.eye(4)
T_target[:3, 3] = [0.5, 0.1, 0.3]
sols = franka_panda_ik.solve(T_target)        # every analytical IK branch
```

`sols` is a `list[Solution]`. Each `Solution` carries `q` (the joint vector), `fk_residual` (`‖FK(q) − T‖_F`), and which polish path fired. An empty list means no certified solution was returned, which by itself does not prove the pose unreachable ([diagnosing an empty result](solutions.md#diagnosing-an-empty-result-explaintrue)).

### Shipped prebuilts

The wheel ships <!-- AUTOGEN:arm_count -->83<!-- /AUTOGEN --> prebuilt arms. [Artifacts and prebuilt arms](artifacts.md#use-a-prebuilt-arm-ssikprebuilt) lists each one's module, kinematic class, and base and end-effector links.

Each prebuilt exposes `BASE_LINK`, `EE_LINK`, `DOF`, `T_HOME` constants so you can verify the baked geometry matches your robot:

```python
from ssik.prebuilt import franka_panda_ik
print(franka_panda_ik.BASE_LINK, "→", franka_panda_ik.EE_LINK)
# base_link → ee_link
print(franka_panda_ik.T_HOME[:3, 3])
# array([0.088, 0., 0.926])    ← matches Franka's documented home
```

## Trajectory tracking pattern

For teleoperation or any live stream of poses, use `ssik.Tracker`: it keeps
the branch, the last configuration and the time for you, rate-limits joint
motion, and never switches branch silently. See the
[Teleoperation guide](teleop.md) and [Streaming IK](api.md#streaming-ik-tracker).

```python
import ssik

arm = ssik.Manipulator.from_prebuilt("panda")
tracker = arm.tracker(q_current, max_joint_speed=2.0)   # q_current: where the arm is now
for T, t in device.poses():
    step = tracker.update(T, t)    # step.q, step.status, step.reason
```

For a scripted trajectory, or to see what a tracker does underneath, the raw
pattern is a seeded solve, "give me the IK closest to where I am now":

```python
q_current = np.array([0.0, -0.5, 0.0, 0.7, 0.0, 1.2, 0.0])

# max_solutions=1 + q_seed: returns the single solution nearest q_current.
# On 7R jointlock arms the seed also drives the lock-outward fast path
# (~20x faster than the full sweep).
sols = franka_panda_ik.solve(T_target, max_solutions=1, q_seed=q_current)
q_command = sols[0].q if sols else q_current
```

Two knobs refine what "nearest" means when a seed is given:

```python
# seed_metric (default "wrap_linf"): rank by the LARGEST single-joint move,
# so the arm holds its branch instead of flipping. Use "wrap_l2" for
# summed-distance ranking.
sols = franka_panda_ik.solve(T_target, q_seed=q_current, seed_metric="wrap_linf")

# seed_tolerance (radians): a HARD bound -- only return solutions where every
# joint is within the tolerance of the seed. The list may come back EMPTY,
# which is the signal that smooth continuation isn't possible at this pose
# (replan / accept a larger jump). Best-effort behaviour when omitted.
sols = franka_panda_ik.solve(
    T_target, q_seed=q_current, max_solutions=1, seed_tolerance=np.deg2rad(6)
)
if not sols:
    ...  # no config within 6 deg of q_current -- handle the discontinuity
```

## When `solve()` returns an empty list

Use `explain=True` to attribute the failure:

```python
import ssik
arm = ssik.Manipulator.from_urdf("my_arm.urdf", base="base_link", ee="tool0")

sols, diag = arm.solve(T_target, explain=True)
if not sols:
    print(diag.summary())
    # solver: ikgeo.three_parallel (tier 0)
    # dispatch: Three consecutive parallel axes at joints (1, 2, 3) ...
    #   -> 0 raw candidates: pose appears unreachable
```

Distinguishes **unreachable** (zero raw candidates) from **all-filtered** (out-of-limits or below FK threshold) from **capped** (truncated by `max_solutions`).

## Build an artifact for your own arm

```bash
ssik build my_arm.urdf --base base_link --ee tool0
# → my_arm_ik.py
```

Build time:
- **<1 s** for tier-0 closed-form (UR-class, Pieper, SRS-class 7R)
- **~30 s** for non-Pieper 6R (Raghavan–Roth symbolic derivation)
- **7–20 min** for non-SRS 7R (cached HP per lock sample)

Then `import my_arm_ik` and use exactly like a prebuilt. See [Setting up your robot](setting_up_your_robot.md) for the full URDF-to-artifact workflow.
