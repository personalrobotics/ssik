# The interactive page

`scripts/build_web.py --out <dir>` builds the page into a static site and checks it; pass the two pinned model checkouts with `--menagerie` and `--trossen` (see [building the page](../docs/web.md#building-and-reusing-it)). The code is two layers.

**The viewer** (`viewer/`, and `scripts/web_arm.py` to export arms) draws MuJoCo arms with three.js. It has no ssik code, so another project can copy it as is.

| File | What it does |
|---|---|
| `scripts/web_arm.py` | Exports a MuJoCo model to `arm.json` (kinematic tree and drawn geoms) and `arm.glb` (meshes). `geom_poses` gives MuJoCo's poses to check against; `snap_joints` moves a model's joint axes onto given lines (here, the solver's). |
| `viewer/kinematics.js` | Poses every geom at joint angles q, as `mj_kinematics` does for a tree of hinges. |
| `viewer/arm.js` | Loads an arm and makes drawn copies (a solid arm, ghosts), each posed with `copy.pose(q)`. |
| `viewer/stage.js` | Renderer, camera, lights and floor, with a z-up `world` group. |
| `viewer/gizmo.js` | A draggable end-effector target, restyled to a palette. |
| `viewer/materials.js` | The solid and ghost materials. |
| `viewer/collision.js` | Self-collision through MuJoCo itself (`collide.wasm`, about 440 KB gzipped, built from `mujoco_collide.cc`), on the `collision.mjb` that `web_arm.export_collision` writes. Load it only when it's needed. |

A minimal page:

```js
const stage = createStage(document.getElementById('view'));
const { meta, glb } = await fetchArm('arms/panda/');
const arm = await loadArm(meta, glb);
const solid = arm.copy(stage.world, () => porcelain(), { shadow: true });
solid.pose(new Array(arm.dof).fill(0));
stage.frame(solid.meshes);
stage.start();
```

**The ssik page**:
- `ssik_web.cc` is one arm's generated solver as a C ABI, compiled once per arm to `arms/<key>/ssik.wasm`, so the page loads only the solvers of the arms it shows.
- `solver.js` wraps that ABI in plain arrays.
- `app.js` is the page itself.
- `hero.mjs` records the README clip from the page, and `scripts/encode_hero.py` encodes it (see `docs/figures/README.md`).
- `check_mobile.mjs` checks that the phone arm picker receives a trusted touch at its screen
  coordinates in portrait and landscape (run against the built page with Chrome).
- `check.mjs` runs `solver.js` and `viewer/kinematics.js` under Node, so the build can compare them with the Python prebuilts and with MuJoCo.

To show another solver, replace this layer and keep the viewer.
