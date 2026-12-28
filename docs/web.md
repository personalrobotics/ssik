# The interactive page

[The interactive page](https://personalrobotics.github.io/ssik/) shows what a complete IK
solution set looks like. It holds an arm's hand at a target and draws every posture that
reaches the target at once: the arm itself, and each other posture as a translucent ghost.
Drag the hand, and the set is solved again on every movement.

![The interactive page with the Franka Panda. A solid arm holds the target while translucent blue copies show other postures that reach the same hand pose within the joint limits.](figures/page.png)

## What it shows

The page has two arms, chosen to show the two kinds of answer.

The **Unitree Z1** is a six-joint arm. At a reachable pose it has finitely many solutions,
up to eight for its geometry, and the page draws each one. Most of them are outside the
Z1's joint limits, because its shoulder and elbow bend in only one direction.

The **Franka Panda** has seven joints, so at a reachable pose it can swing its elbow while
the hand holds still. Its solutions are curves rather than points
([self-motion charts](solutions.md#the-redundant-arms-other-answers-self-motion-charts)).
The page samples postures along every branch, and a slider moves the solid arm along its
own branch while the hand stays in place.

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

Nothing on the page is precomputed. ssik's generated C++ solvers for the two arms are
compiled to WebAssembly, and every movement of the handle calls them, as a Python program
would call `solve()`. The arms are drawn from the
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) models, posed by a
small JavaScript forward-kinematics routine. The collision-free view uses MuJoCo's own
collision pipeline, compiled to WebAssembly from the MuJoCo release the project is locked
to, and is downloaded only when that view is first chosen, so the first view does not
pay for it.

## How it is checked

The page is built by `scripts/build_web.py`, which refuses to produce it unless the
browser code agrees with the Python library and with MuJoCo:

- the WebAssembly solver against the Python prebuilts on seeded random targets: the same
  number of solutions for each target, every solution on its target to 1e-9, and for the
  Panda the same self-motion branches and in-limit arcs to 1e-6;
- the JavaScript forward kinematics against MuJoCo, for every drawn part, to 1e-9;
- the browser collision check against Python MuJoCo on the full Menagerie models, with
  the same number of penetrating contacts at thousands of random postures per arm;
- the first view's download size against a fixed budget.

The results are published with the page as
[`check.json`](https://personalrobotics.github.io/ssik/check.json).

## Building and reusing it

```sh
uv run python scripts/build_web.py --out site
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
