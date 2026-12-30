# ssik

[![PyPI](https://img.shields.io/pypi/v/ssik.svg?v=1)](https://pypi.org/project/ssik/)
[![Python](https://img.shields.io/pypi/pyversions/ssik.svg?v=1)](https://pypi.org/project/ssik/)
[![License: BSD-3-Clause](https://img.shields.io/badge/license-BSD--3--Clause-blue.svg)](https://github.com/personalrobotics/ssik/blob/main/LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20278005.svg)](https://doi.org/10.5281/zenodo.20278005)

A robot arm can usually reach a pose in more than one way. A six-joint arm may have up to
sixteen distinct configurations for the same hand pose, and a seven-joint arm has a
continuous family of them. Which one to use is a decision for the application: the one
closest to where the arm is now, the one farthest from its joint limits, or the one that
keeps the elbow clear of an obstacle. That decision needs the complete set.

ssik computes that set analytically for 6R and 7R revolute arms, including the non-Pieper
6R and non-SRS 7R geometries that subproblem-decomposition solvers do not cover, fast enough
to call inside a control loop. Every solution of a six-joint arm takes
<!-- AUTOGEN:solve_time_6r -->10–240 µs<!-- /AUTOGEN -->, and a seven-joint arm's sampled
branches take <!-- AUTOGEN:solve_time_7r -->0.12–2.7 ms<!-- /AUTOGEN -->, measured over
the prebuilt arms ([How it compares](https://personalrobotics.github.io/ssik/docs/comparison/)).
Every configuration it returns has been checked against the robot's own forward kinematics.
The library ships <!-- AUTOGEN:arm_count -->89<!-- /AUTOGEN --> prebuilt arms, and
`ssik build` specializes the same pipeline to a new robot from its URDF.

<a href="https://personalrobotics.github.io/ssik/"><picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="https://raw.githubusercontent.com/personalrobotics/ssik/3f2ed347d0bf3f4a15e0f0e6b7a8391dd517f766/docs/figures/hero.jpg">
  <img width="100%" src="https://raw.githubusercontent.com/personalrobotics/ssik/3f2ed347d0bf3f4a15e0f0e6b7a8391dd517f766/docs/figures/hero.webp" alt="The interactive page with each of six arms in turn: the Panda, iiwa 14, Rizon 4, UR5e, YAM and Z1. The hand traces a loop while translucent copies follow every posture that reaches it, blue within the joint limits and red outside them, and the solution count updates at every step.">
</picture></a>

[View the animation directly](https://raw.githubusercontent.com/personalrobotics/ssik/3f2ed347d0bf3f4a15e0f0e6b7a8391dd517f766/docs/figures/hero.webp).

*[The interactive page](https://personalrobotics.github.io/ssik/) solves in the browser.
Drag the hand of one of fourteen arms, from the Franka Panda to the WidowX Core, and every posture
that reaches it is drawn as a ghost: all branches, those within the joint limits, or those also free of
self-collision.*

The scope is deliberately narrow. ssik is an inverse kinematics library: it does not plan
motions, check collisions with the environment, or choose among the solutions for you.
Numerical IK libraries that return one configuration near a seed remain the better tool
when one nearby answer is all a controller needs ([How it compares](https://personalrobotics.github.io/ssik/docs/comparison/)).

## Install and a first solve

```sh
pip install ssik
```

Wheels are published for Python 3.10 to 3.14 on Linux x86_64, macOS (arm64 and x86_64),
and Windows x86_64. The Linux and macOS wheels include the native C++ backend, which runs
by default; Windows and source installs run the same algorithm in pure Python.

The program below asks a UR5e for every configuration that reaches a pose, then for the
one nearest the arm's current configuration:

```python
import numpy as np
from ssik.prebuilt import ur5e_ik

q_now = np.array([0.3, -1.2, 1.4, -0.4, 1.1, 0.2])
T = ur5e_ik.fk(q_now)  # a pose the arm is known to reach

sols = ur5e_ik.solve(T, enumerate_windings=False)  # one per geometric branch
print(len(sols), "branches, worst FK residual", f"{max(s.fk_residual for s in sols):.0e}")

nearest = ur5e_ik.solve(T, q_seed=q_now, max_solutions=1)[0]
print("nearest to q_now:", np.round(nearest.q, 3))
```

It prints eight branches with a residual near machine precision, and recovers `q_now` as
the nearest. Each `Solution` carries the joint vector `q`, its forward-kinematics residual
`‖FK(q) − T‖`, and whether numerical refinement was used. Without
`enumerate_windings=False` the same call returns 256 configurations, because five of the
UR5e's joints can turn more than once and each branch then appears at several joint
coordinates. [What `solve()` returns](https://personalrobotics.github.io/ssik/docs/solutions/)
explains this, the self-motion of seven-joint arms, and how to read an empty result.

The [examples](https://github.com/personalrobotics/ssik/tree/main/examples) cover
trajectory tracking through a singularity, building a solver for your own URDF, redundant
arms, teleoperation, and the C++ headers in the wheel; `pip install 'ssik[demo]'` installs
what they need. CI runs every one against the built wheel.

## Solvability and recovery

General 6R inverse kinematics has been solvable in principle for decades. Raghavan and
Roth, Manocha and Canny, and Husty and Pfurner reduced it to finite polynomial or
eigenvalue problems, and geometric methods such as IK-Geo solve the structured cases in
closed form. What remains is a numerical problem. Two formulations of the same equations
can behave very differently in floating point: on the Kinova JACO 2, changing which joint
is eliminated changes the condition number of the key matrix from 3.75 × 10¹⁶ to 127. One
formulation loses solutions to rounding; the other recovers them.

ssik therefore treats a solver as more than a derivation. It classifies each arm's
geometry and uses a closed form where the structure allows one, falls back to general
algebraic elimination where it does not, and chooses among equivalent formulations for
numerical conditioning. Every candidate is then checked against the original forward
kinematics before it is returned.

<picture>
  <source media="(max-width: 600px)" srcset="https://raw.githubusercontent.com/personalrobotics/ssik/main/docs/figures/recovery-narrow.svg">
  <img alt="A robot model passes through structural classification and representation selection to produce candidate joint configurations. Each candidate is checked by forward kinematics against the original model; those that pass are returned as certified solutions, and those that miss the tolerance are refined and checked again, or rejected." src="https://raw.githubusercontent.com/personalrobotics/ssik/main/docs/figures/recovery.svg">
</picture>

*Structure decides how cheaply an arm is solved, representation how reliably, and the
forward-kinematics check what is returned.*

The check establishes that every returned configuration is correct. It cannot show that
none were missed, so the test suite measures recovery separately: on poses generated from
known configurations, where a solution is guaranteed to exist, it checks that solutions
are found, across randomized, adversarial, and near-singular targets and against
independent solvers. [Reliability](https://personalrobotics.github.io/ssik/docs/reliability/)
describes both.

## Artifacts

The work that depends only on the robot (reading its description, classifying its
geometry, choosing a solver, and specializing its algebra) happens once, when an artifact
is built. An artifact is a self-contained Python module whose `solve()` is purely numerical: no
URDF parsing or symbolic algebra runs at deployment. The same solver can be emitted as a
header-only C++ file. The prebuilt arms are artifacts built from published descriptions of each robot.
For a robot that is not among them, or one with a tool or calibration of its own:

```sh
pip install "ssik[urdf]"
ssik build my_arm.urdf --base base_link --ee tool0   # writes my_arm_ik.py
```

[Artifacts and prebuilt arms](https://personalrobotics.github.io/ssik/docs/artifacts/)
says when a prebuilt is enough, how long a build takes for each kind of arm, and how to
check the result against your robot.

## Supported arms

<!-- AUTOGEN:class_table -->
| Kinematic class | Arms | Prebuilt |
|---|:---:|---|
| three-parallel 6R | 27 | UR5, UR3e, UR5e, UR10e, UR16e, UR20, UR30, Z1, Thor, Core, Spark, UR7E, UR12E, UR15, UR18, CR5, Nova5, ECO62, ECO63, ECO65, GEN62, WidowX Core, WidowX Pro, WidowX Heavy, WidowX AI, Glide Left, Glide Right |
| Pieper 6R | 18 | Puma 560, M-710iC, JACO j2s6s300, IRB 120, IRB 1600, IRB 6700, KR 6 R900, KR 210 R2700, GP8, RS007N, LR Mate 200iD, R-2000iC/210L, RX160, RV-4FR, HH020, VS-060, ViperX 300s, WidowX 250s |
| non-Pieper 6R | 15 | JACO 2, xArm6, CRX-3iA, CRX-5iA, CRX-10iA, CRX-10iA/LP, CRX-20iA/L, CRX-30iA, CRX-10iA/L, YAM, big_yam, Gen3 Lite, HC10, xMate CR7, xMate SR3 |
| approximately-spherical-wrist 6R | 6 | PiPER, M1013, M0609, RM65, RML63 II, RML63 III |
| SRS 7R | 7 | iiwa14, OpenArm L, OpenArm R, R1 Pro L, R1 Pro R, iiwa7, xMate Pro7 |
| approximate-SRS 7R | 5 | Gen3, YuMi L, YuMi R, JACO j2s7s300, RM75 |
| spherical-shoulder + offset-wrist 7R | 2 | Franka Panda, FR3 |
| approximately-spherical-shoulder 7R | 6 | xArm7, GEN72, RX75 L, RX75 R, RX75S L, RX75S R |
| non-SRS 7R | 3 | Rizon 4, Kassow KR810, Rizon 10 |
<!-- /AUTOGEN -->

Each prebuilt's module, links, and source description are listed in
[Artifacts and prebuilt arms](https://personalrobotics.github.io/ssik/docs/artifacts/), and
its measured speed and accuracy in [Arm coverage](https://personalrobotics.github.io/ssik/docs/arm_coverage/).

## Current capabilities

| Capability | Status | Details |
| --- | --- | --- |
| Every IK branch for 6R arms; sampled branches for 7R arms | Implemented for <!-- AUTOGEN:arm_count -->89<!-- /AUTOGEN --> prebuilt arms and for URDFs through `ssik build` | [Solutions](https://personalrobotics.github.io/ssik/docs/solutions/) |
| Self-motion of 7R arms as continuous curves (`ssik.chart`) | Implemented for spherical-shoulder and SRS 7R arms, and UR-class 6R | [Solutions](https://personalrobotics.github.io/ssik/docs/solutions/#the-redundant-arms-other-answers-self-motion-charts) |
| Native C++ backend, and header-only C++ solvers | Implemented; the default in the Linux and macOS wheels | [Tuning](https://personalrobotics.github.io/ssik/docs/tuning/), [C++](https://personalrobotics.github.io/ssik/docs/cpp/) |
| Streaming IK and teleoperation (`ssik.Tracker`, `ssik.teleop`) | Implemented | [Teleoperation](https://personalrobotics.github.io/ssik/docs/teleop/) |
| Interactive page, with the self-collision check from MuJoCo | Fourteen arms including the Trossen WidowX, ViperX and Glide families | [The interactive page](https://personalrobotics.github.io/ssik/docs/web/) |
| A MoveIt `KinematicsBase` plugin | Planned ([#493](https://github.com/personalrobotics/ssik/issues/493)) | [C++](https://personalrobotics.github.io/ssik/docs/cpp/) |
| Collision checking against the environment | Out of scope; use FCL, MuJoCo, or a planner | |

## Documentation

| Task | Document |
| --- | --- |
| Install, solve, and track a trajectory | [Quickstart](https://personalrobotics.github.io/ssik/docs/quickstart/) |
| Use a prebuilt arm or build one from a URDF | [Artifacts and prebuilt arms](https://personalrobotics.github.io/ssik/docs/artifacts/) |
| Prepare your robot's URDF, base, tool, and calibration | [Setting up your robot](https://personalrobotics.github.io/ssik/docs/setting_up_your_robot/) |
| Understand a result: branches, windings, self-motion, empty results | [What `solve()` returns](https://personalrobotics.github.io/ssik/docs/solutions/) |
| Change tolerances, filters, or the backend | [Tuning](https://personalrobotics.github.io/ssik/docs/tuning/) |
| Drive an arm from a device | [Teleoperation](https://personalrobotics.github.io/ssik/docs/teleop/) |
| Use ssik without Python | [Using ssik from C++](https://personalrobotics.github.io/ssik/docs/cpp/) |
| Look up a class, function, or option | [API reference](https://personalrobotics.github.io/ssik/docs/api/) |
| See how solvers are chosen and why they are reliable | [Architecture](https://personalrobotics.github.io/ssik/docs/architecture/), [Reliability](https://personalrobotics.github.io/ssik/docs/reliability/) |
| Compare ssik with EAIK, IK-Geo, IKFast, and numerical IK | [How it compares](https://personalrobotics.github.io/ssik/docs/comparison/) |
| Build or reuse the interactive page | [The interactive page](https://personalrobotics.github.io/ssik/docs/web/) |
| Contribute, or add an arm | [CONTRIBUTING.md](https://github.com/personalrobotics/ssik/blob/main/CONTRIBUTING.md) |

## License

BSD-3-Clause; see [LICENSE](https://github.com/personalrobotics/ssik/blob/main/LICENSE).
ssik contains clean-room implementations of algorithms from the BSD-3-licensed IK-Geo
(Elias and Wen) and from the publications of Raghavan and Roth (1990), Manocha and Canny
(1994), Singh and Kreutz (1989), and Husty and Pfurner (2007). It vendors UFCA (Wan and
Harada, 2026, MIT), which solves the general 6R arms; see
[third_party/ufca_ik](https://github.com/personalrobotics/ssik/tree/main/third_party/ufca_ik).

## Citation

If you use ssik in academic work, please cite it. [CITATION.cff](https://github.com/personalrobotics/ssik/blob/main/CITATION.cff)
holds the same metadata, which GitHub offers as "Cite this repository".

```bibtex
@software{ssik,
  author    = {Srinivasa, Siddhartha},
  title     = {ssik: reliable enumerative inverse kinematics for 6R and 7R revolute arms},
  url       = {https://github.com/personalrobotics/ssik},
  doi       = {10.5281/zenodo.20278005},
  year      = {2026},
  publisher = {Zenodo},
}
```
