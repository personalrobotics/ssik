# The interactive page

[The interactive page](https://personalrobotics.github.io/ssik/) shows what a complete IK
solution set looks like. It holds an arm's hand at a target and draws every posture that
reaches the target at once: the arm itself, and each other posture as a translucent ghost.
Drag the hand, and the set is solved again on every movement.

![The interactive page with the Franka Panda. A solid arm holds the target while translucent blue copies show other postures that reach the same hand pose within the joint limits.](figures/page.png)

## What it shows

The picker groups fourteen arms by joint count.

The six-joint arms include the **Universal Robots UR5e**, **I2RT YAM**, **Unitree Z1**
and the Trossen models below. For an ordinary reachable pose the page draws up to
eight distinct solutions. Their joint limits decide how many of them the arm can use:
every joint of the UR5e turns at least half a turn each way, so all of its solutions are
within its limits, while the YAM's and the Z1's shoulders and elbows bend in only one
direction, so usually just one of theirs is.

Choose a Trossen arm below to open it directly. The viewer solves for the wrist and
holds the gripper fingers or handle trigger fixed.

- [WidowX Core](https://personalrobotics.github.io/ssik/?arm=wxcore),
  [WidowX Pro](https://personalrobotics.github.io/ssik/?arm=wxpro),
  [WidowX Heavy](https://personalrobotics.github.io/ssik/?arm=wxheavy) and
  [WidowX AI](https://personalrobotics.github.io/ssik/?arm=wxai) have three parallel joint axes.
- [WidowX 250s](https://personalrobotics.github.io/ssik/?arm=wx250s) and
  [ViperX 300s](https://personalrobotics.github.io/ssik/?arm=vx300s) have spherical wrists.
- [Glide Left](https://personalrobotics.github.io/ssik/?arm=glide_left) and
  [Glide Right](https://personalrobotics.github.io/ssik/?arm=glide_right) are passive leader arms
  used for teleoperation.

The seven-joint arms, the **Franka Panda**, the **KUKA LBR iiwa 14** and the **Flexiv
Rizon 4**, can swing their elbows while the hand holds still, so their solutions are
curves rather than points. For the Panda and the iiwa, ssik follows those curves
exactly ([self-motion charts](solutions.md#the-redundant-arms-other-answers-self-motion-charts)):
the page samples postures along every branch, and a slider moves the solid arm along its
own branch while the hand stays in place. The iiwa's shoulder and wrist each turn about
one point, so its branches are circles of the elbow around the line between them. The
Rizon 4 has no such closed form; ssik locks one of its joints at 16 angles and solves for
the other six, and the page draws a selection of those samples, with no slider.

Three views select which postures are drawn:

| View | Postures drawn | Colour |
| --- | --- | --- |
| All branches | every solution, or every sample of every branch | blue within the joint limits, red outside them |
| Within limits | those inside the joint limits; the default | blue |
| Collision-free | those inside the limits whose links do not intersect one another | blue |

When the collision check is loaded, the first two views also mark postures within the
limits that collide with the arm itself in amber. A posture that collides is still a
correct solution of the IK problem; the check answers a different question, about the
arm's geometry. Collisions with anything other than the arm are not checked.

On a phone or tablet, buttons switch the handle between moving and rotating the hand; on
a desktop, the keys listed at the bottom of the page do the same.

## What runs in the browser

Nothing on the page is precomputed. ssik's generated C++ solver for each arm is compiled
to its own WebAssembly module, and every movement of the handle calls it, as a Python
program would call `solve()`. The page downloads the solver of the arm it shows first,
and loads other arms on demand. The viewer poses models from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) and
[Trossen Robotics](https://github.com/TrossenRobotics/trossen_arm_mujoco/tree/e836cd308ad6e741597b27407623f16ac315d501/src/trossen_arm_mujoco/assets)
with a small JavaScript forward-kinematics routine. The Trossen Core, Pro, Heavy and
Glide models use provisional convex hulls for collision checks. Menagerie rounds some arms' dimensions (the
UR5e's to the millimetre), so before an arm is exported each of its joint axes is moved
onto the axis ssik solves for, by at most 2 mm and 0.1°; the drawn arm is then the solved
arm, and `check.json` records each arm's largest move. The collision-free view uses MuJoCo's own
collision pipeline, compiled to WebAssembly from the MuJoCo release the project is locked
to, and is downloaded only when that view is first chosen, so the first view does not
pay for it.

## How it is checked

The page is built by `scripts/build_web.py`, which refuses to produce it unless the
browser code agrees with the Python library and with MuJoCo:

- the WebAssembly solver against the Python prebuilts on seeded random targets: the same
  number of solutions for each target, every solution on its target to 1e-9, and for the
  Panda and the iiwa the same self-motion branches and in-limit arcs to 1e-6;
- the JavaScript forward kinematics against MuJoCo, for every drawn part, to 1e-9;
- the browser collision check against Python MuJoCo on the same collision model, with
  the same number of penetrating contacts at thousands of random postures per arm;
- that collision model against the full source model, with the same verdict,
  colliding or free, at every one of those postures. The model keeps only the collision
  geometry, and only the outer hull of each mesh, which is all MuJoCo collides; the
  number of contacts can differ where the hull's faces are merged differently;
- the first view's download size, for each arm, against a fixed budget.

The results are published with the page as
[`check.json`](https://personalrobotics.github.io/ssik/check.json).

## Building and reusing it

```sh
git clone --no-checkout https://github.com/TrossenRobotics/trossen_arm_mujoco.git trossen
git -C trossen checkout --detach e836cd308ad6e741597b27407623f16ac315d501
uv run python scripts/build_web.py --out site --trossen trossen
python -m http.server -d site 8000   # then open http://localhost:8000/
```

The build needs Emscripten, CMake, Git, Node, and npm; its first run compiles MuJoCo, which
takes a few minutes, and later runs reuse that build. The `Site` workflow runs the same
build on every change to the page and deploys it as the root of the site, with this
documentation under `/docs/`.

The page is two layers. A viewer for MuJoCo arms, with no ssik code in it, draws the arms,
the handle, and the collision check, and another project can reuse it as it is. The ssik
layer on top of it solves and decides what to draw.
[`web/README.md`](https://github.com/personalrobotics/ssik/blob/main/web/README.md)
describes the files in each layer, with a minimal example of the viewer on its own.
