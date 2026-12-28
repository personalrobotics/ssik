# What `solve()` returns

A call to `solve(T)` asks for the joint configurations that place the end effector at
the pose `T`. The answer is a set, and what that set looks like depends on the arm. This
page describes the result, how its size should be read for six- and seven-joint arms,
how to choose one configuration from it, and how to find out why it is empty.

## The result

A `list[Solution]`. Each `Solution` has:

- `q`: joint-angle vector (length DOF)
- `fk_residual`: `‖FK(q) − T_target‖_F` (Frobenius norm against the original URDF / spec FK)
- `refinement_used`: `"none"` or `"lm"` if Levenberg–Marquardt polish fired

For a generic **6R** arm the IK solution set is finite, with at most **16 isolated solutions** (8 typical for a Pieper-class arm: 4 shoulder × 2 elbow, wrist deterministic). ssik recovers these discrete branches and rejects any candidate that does not close under the original forward kinematics.

For a **7R** arm the situation is different: the solution set is generically a one-dimensional self-motion manifold, so there is no finite set of "all 7R IK solutions." ssik parameterizes or samples that redundancy and enumerates the discrete algebraic branches associated with each sample. A result count of 128 therefore means, for example, 16 redundancy samples × 8 conditional branches — **not** that the arm has only 128 IK solutions. This distinction is intentional: **6R enumeration is over isolated solutions; 7R enumeration is conditional on a redundancy parameterization.**

<figure markdown>
  <picture>
    <source media="(max-width: 600px)" srcset="../figures/solution-sets-narrow.svg">
    <img alt="Left, a 6R arm: a finite set of isolated configurations, each returned once. Middle, a 7R arm: each branch is a curve of configurations, and solve() returns samples along it. Right, a joint whose limits span more than a full turn: one geometric branch appears at several joint coordinates a full turn apart." src="../figures/solution-sets.svg">
  </picture>
  <figcaption>What one call returns. A 6R arm has finitely many solutions; a 7R arm has curves
  of them, which solve() samples and ssik.chart exposes whole; a joint that can turn more
  than once adds coordinates for the same posture.</figcaption>
</figure>

By default `solve()` runs **`respect_limits=True`**: out-of-URDF-limit branches are dropped (with a `q ± 2π` rescue pass first), then duplicates are merged. On 7R jointlock arms the limits filter runs *during* the lock-sweep, so `max_solutions=1` short-circuits on the first in-limits candidate. Pass `respect_limits=False` for the raw geometric set. Seed ranking, seed tolerances, and `max_solutions` then select among the recovered branches for trajectory continuation or control.

The `allow_refinement=True` opt-in runs LM polish per algebraic candidate at a few hundred microseconds per branch, useful when an algebraic candidate lands just above `fk_atol` near a kinematic singularity.

## Choosing one solution: seeds and tracking

For teleoperation, use `ssik.Tracker` (described at the end of this section) rather than a hand-rolled solve loop. For scripted trajectories the canonical pattern is "give me the IK closest to where the robot is now":

```python
# Robot's current configuration (from joint sensors, last command, etc.).
q_current = np.array([0.0, -0.5, 0.0, 0.7, 0.0, 1.2, 0.0])

# Target pose updates every control tick (VR controller, planner, etc.).
T_target = ...

# max_solutions=1 + q_seed: returns the single solution nearest q_current.
# On 7R jointlock arms the seed drives the lock-outward fast path (~20×
# faster than the full sweep); sub-ms on 6R / SRS arms.
sols = franka_panda_ik.solve(T_target, max_solutions=1, q_seed=q_current)
q_command = sols[0].q if sols else q_current
```

When a seed is given, two knobs control what "nearest" means:

- **`seed_metric`** (default `"wrap_linf"`) ranks by the *largest* single-joint move, so the arm holds its branch instead of flipping mid-trajectory; `"wrap_l2"` ranks by summed distance.
- **`seed_tolerance`** (radians) is a *hard* bound: only solutions whose every joint is within the tolerance of the seed are returned. The result may be **empty**, which is the signal that smooth continuation isn't possible at this pose (replan / accept a jump). Omitted ⇒ best-effort (always returns the nearest if any IK exists).

```python
# "no joint jumps more than 6° from where I am, or tell me it can't":
sols = franka_panda_ik.solve(
    T_target, q_seed=q_current, max_solutions=1, seed_tolerance=np.deg2rad(6)
)
q_command = sols[0].q if sols else replan()   # empty ⇒ discontinuity
```

For teleoperation, `ssik.Tracker` keeps that state for you: one pose in, one configuration out, and never a silent branch switch. Each update reports `OK`, `LIMITED` (clamped to a joint-speed limit), `HELD` (unreachable, out of limits, or a branch jump it refused) or `JUMPED` (a switch you allowed). `ssik.teleop` has the frame helpers (calibration, tool offset, workspace scaling, a clutch); any device that yields `(T, t)` plugs in. The [teleoperation guide](teleop.md) walks through wiring a device, calibrating a mounted arm, and handling each status; see also `examples/06_teleop.py` and [Streaming IK](api.md#streaming-ik-tracker).

```python
arm = ssik.Manipulator.from_prebuilt("panda")
tracker = arm.tracker(q_current, max_joint_speed=2.0)
for T, t in device.poses():
    step = tracker.update(T, t)    # step.q, step.status, step.reason
```

## Joints that can turn more than once

A joint whose limits span more than a full turn — the UR family's `[−2π, 2π]`, and 53 of the 83 prebuilt arms have at least one — reaches the same pose at several different joint coordinates. With limits `[−2π, 2π]`, −10° and +350° are the same place and different configurations: different distance from where the robot is now, different room to keep turning, different chance of hitting the limit mid-trajectory.

Since v6.0, `solve()` returns all of them:

```python
sols = ur5e_ik.solve(T)            # 256 = 8 geometric branches x 2^5 wide joints
sols = ur5e_ik.solve(T, enumerate_windings=False)   # 8, one per geometric branch
```

These are **finite-limit lifts** of the same geometric branch, not additional IK branches, and the distinction is kept in the diagnostics rather than blurred:

```python
sols, diag = arm.solve(T, explain=True)
diag.geometric_branches        # 8   -- real IK branches
diag.winding_representatives   # 256 -- their in-limit coordinates
```

Ranking accounts for it. A finite joint's configuration space is an interval, not a circle: it cannot rotate through its limit, so its distance to a seed is the ordinary coordinate difference, and +3 really is 6 radians from −3. Only continuous joints (`limits=None`), which can always take the short way, are measured modulo 2π. So a seed at +350° gets the +350° representative back rather than an equivalent one a full turn away.

Returning 32× more configurations costs proportionally more, but a capped solve never pays for what it discards: `solve(T, q_seed=q, max_solutions=1)` — the tracking idiom — returns the globally nearest configuration for the same cost as the un-enumerated solve, and is identical to enumerating, ranking and truncating.

## The redundant arm's other answers: self-motion charts

A 7R arm holding a 6-DOF pose is not at a point in configuration space, it is on a curve: the **self-motion manifold**, the one-parameter family of postures with the same end-effector pose. `solve()` samples that curve and hands back points. Since v6.1 you can ask for the curve itself.

<img src="assets/self_motion.gif" alt="A Franka Panda sweeping one branch of its self-motion manifold: the elbow travels from folded to fully extended while the gripper and its frame stay exactly in place." height="256">

One Panda, one target, one branch. The shoulder and elbow travel several radians while the hand does not move: every frame is an exact IK solution for the same pose, not an interpolation between two of them. `python examples/04_redundant_arms.py` checks that claim on a Panda branch with no display; `python examples/05_viser_interactive_ik.py --self-motion` animates it.

```python
arm = ssik.Manipulator.from_prebuilt("panda")   # charts live on Manipulator

manifold = arm.self_motion(T_target)   # every branch at this pose
chart = manifold.charts[0]             # one continuous branch q(t)

chart.q(t)          # the posture at t
chart.tangent(t)    # the self-motion direction and rate; J @ direction == 0
chart.domain        # the intervals of t where the branch exists
chart.in_limits()   # the sub-arcs of those that stay inside the joint box
chart.sample(20)    # ~20 postures along the branch, spaced evenly in arc length
                    # (returned per continuous segment, as (t, q) arrays)
```

The closed-form solvers already compute this internally, as a branch label plus a redundancy coordinate, and used to discard both at the `Solution` boundary. The tangent comes from implicit differentiation of `FK(q(t)) = T`, so `J·q' = 0` holds by construction rather than by choosing a step size. Where a branch folds back, the rate of travel diverges while the direction stays well defined: `rate` is `inf` there and the direction is the Jacobian's kernel, exact rather than extrapolated, because a fold is a critical point of the coordinate and not of the manifold. `sample()` includes those endpoints, and the tangent is usable on every one of them.

Beyond one branch, the manifold knows its own structure: `sheets()` glues charts that meet at folds, so you get the components a controller can actually reach by self-motion; `gap(a, b)` and `escape(a, b)` measure how close two sheets come and the task-space twist that closes the distance fastest; `locate(q)` inverts back to a chart and parameter. Along a path, `solve_path(poses)` tracks every branch by label, reporting folds, unreachable poses, and on a closed loop the monodromy permutation.

Available for `seven_r.spherical_shoulder` (Panda, FR3), `seven_r.srs` (iiwa and other exactly-concurrent SRS arms), and `ikgeo.three_parallel` (UR-class 6R, where the charts are the isolated solutions with geometric labels). Other families raise `NotImplementedError`. What a `label` promises differs per family and is written down in the `ssik.chart` module docstring, because the joint-lock and polished solvers cannot offer the same guarantee.

On the native backend a family builds in roughly 20 µs and `q(t)` costs a few µs, so this fits inside a 1 kHz loop. See [`docs/api.md`](api.md) for the full surface.

In a streaming loop, `Tracker.set_redundancy(t)` slides the arm along its chart with the hand held at the target, and `Tracker.redundancy` gives the in-limits arc it can slide along. `examples/05_viser_interactive_ik.py` shows it as an elbow slider on the Panda, FR3 and iiwa; `--self-motion` sweeps that slider.

## Diagnosing an empty result: `explain=True`

If `solve()` returns `[]`, you can attribute the failure with `explain=True` instead of guessing:

```python
import ssik
arm = ssik.Manipulator.from_urdf("my_arm.urdf", base="base_link", ee="tool0")
sols, diag = arm.solve(T_target, explain=True)
if not sols:
    print(diag.summary())
    # solver: ikgeo.three_parallel (tier 0)
    # dispatch: Three consecutive parallel axes at joints (1, 2, 3) ...
    #   -> 0 raw candidates: pose appears unreachable
    #      (or outside this solver's analytical envelope)
```

The `Diagnostic` record distinguishes:
- **Unreachable** (`raw_candidates == 0`): pose is outside the solver's analytical envelope
- **All-filtered** (`raw_candidates > 0`, `final_count == 0`): try `respect_limits=False` for the raw geometric set
- **Capped** (`dropped_by_max_solutions > 0`): pass a larger `max_solutions`

Available on `ssik.Manipulator.solve` today; per-prebuilt explain mode tracked in [#265](https://github.com/personalrobotics/ssik/issues/265).
