"""Build MuJoCo Live scenes that show ssik's IK solutions on MuJoCo Menagerie arms.

    uv run python scripts/build_live_scenes.py --out <dir>

For each arm, this writes <dir>/<arm>.zip: one self-contained MJCF scene with
its meshes, which MuJoCo Live (https://live.mujoco.org) opens by drag-and-drop
or by URL. Every posture in a scene is ssik output for one fixed target pose:

- ``z1`` (6R, ikgeo.three_parallel): one ghost arm per geometric IK branch,
  green when inside the joint limits and red when not, and a solid arm that
  steps through the in-limit branches, one keyframe each.
- ``panda`` (7R, seven_r.spherical_shoulder): ghost arms spread along one
  in-limit arc of the self-motion manifold, and a solid arm that sweeps that
  arc, one keyframe per sample. The hand stays on the target the whole way.

The arm geometry is Menagerie's (meshes and link frames); the postures come
from the matching ssik prebuilt. Before writing a scene the script checks that
the two agree: Menagerie's forward kinematics, with a constant tool offset,
must equal the prebuilt's to 1e-9 on random configurations, and every
rendered posture must put the end-effector body on the target to 1e-6. It
refuses an arm that fails either check.

Physics is set so a scene holds still when MuJoCo Live steps it, from any
starting posture: no gravity, no contacts, no actuators and no joint limits.
The script has already checked that every solid-arm posture is inside the
limits; a red ghost is outside them on purpose. Keyframes set the postures;
open a scene with ``&keyframe=<name>`` to start on one.
"""

from __future__ import annotations

import argparse
import importlib
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

import ssik

MENAGERIE = Path.home() / ".cache/robot_descriptions/mujoco_menagerie"
KIN_TOL = 1e-9
POSE_TOL = 1e-6
IN_LIMITS = (0.25, 0.8, 0.4, 0.22)
OUT_LIMITS = (0.9, 0.3, 0.25, 0.16)
SWEEP = (0.4, 0.6, 1.0, 0.16)


@dataclass(frozen=True)
class Arm:
    name: str
    prebuilt: str
    menagerie: str  # model file inside the Menagerie checkout
    kind: str  # "branches" (6R) or "self_motion" (7R)
    seed: int


ARMS = [
    Arm("z1", "z1_ik", "unitree_z1/z1.xml", "branches", 0),
    Arm("panda", "franka_panda_ik", "franka_emika_panda/panda_nohand.xml", "self_motion", 0),
]


def _pose(d: mujoco.MjData, body: int) -> np.ndarray:
    t = np.eye(4)
    t[:3, :3] = d.xmat[body].reshape(3, 3)
    t[:3, 3] = d.xpos[body]
    return t


class MenagerieFk:
    """Menagerie's FK from the arm's base body to the last arm joint's body."""

    def __init__(self, model: Path | mujoco.MjModel, dof: int) -> None:
        if not isinstance(model, mujoco.MjModel):
            model = mujoco.MjModel.from_xml_path(str(model))
        self.model = model
        self.data = mujoco.MjData(self.model)
        hinges = [
            j
            for j in range(self.model.njnt)
            if self.model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
        ]
        self.joints = hinges[:dof]
        self.adr = [int(self.model.jnt_qposadr[j]) for j in self.joints]
        self.base = int(self.model.body_parentid[self.model.jnt_bodyid[self.joints[0]]])
        self.ee = int(self.model.jnt_bodyid[self.joints[-1]])

    def elbow(self, q: np.ndarray) -> np.ndarray:
        """Position of the body the middle joint moves, in the base frame."""
        self(q)
        body = int(self.model.jnt_bodyid[self.joints[len(self.joints) // 2]])
        return (np.linalg.inv(_pose(self.data, self.base)) @ np.r_[self.data.xpos[body], 1.0])[:3]

    def __call__(self, q: np.ndarray) -> np.ndarray:
        self.data.qpos[:] = 0.0
        self.data.qpos[self.adr] = q
        mujoco.mj_kinematics(self.model, self.data)
        return np.linalg.inv(_pose(self.data, self.base)) @ _pose(self.data, self.ee)


def check_kinematics(m, mfk: MenagerieFk) -> np.ndarray:
    """The tool offset B with ssik.fk(q) == menagerie_fk(q) @ B; raise if none fits."""
    q0 = np.zeros(m.DOF)
    tool = np.linalg.inv(mfk(q0)) @ np.asarray(m.fk(q0))
    rng = np.random.default_rng(12345)
    worst = max(
        float(np.abs(mfk(q) @ tool - np.asarray(m.fk(q))).max())
        for q in rng.uniform(-np.pi, np.pi, (200, m.DOF))
    )
    if worst > KIN_TOL:
        raise SystemExit(f"{m.__name__}: Menagerie and ssik FK differ by {worst:.1e} > {KIN_TOL}")
    return tool


def _in_limits(m, q: np.ndarray) -> bool:
    return all(lo - 1e-9 <= v <= hi + 1e-9 for v, (lo, hi) in zip(q, m._JOINT_LIMITS, strict=True))


def branch_postures(m, seed: int) -> tuple[np.ndarray, list[np.ndarray], list[bool]]:
    """A target whose geometric branches include the most in-limit ones."""
    rng = np.random.default_rng(seed)
    lo, hi = np.array(m._JOINT_LIMITS).T
    best = None
    for _ in range(100):
        target = np.asarray(m.fk(rng.uniform(lo, hi)))
        sols = m.solve(target, respect_limits=False, enumerate_windings=False)
        qs = [np.asarray(s.q) for s in sols]
        ok = [_in_limits(m, q) for q in qs]
        score = (sum(ok), len(qs))
        if best is None or score > best[0]:
            best = (score, target, qs, ok)
    _, target, qs, ok = best
    order = sorted(range(len(qs)), key=lambda i: not ok[i])
    return target, [qs[i] for i in order], [ok[i] for i in order]


def self_motion_postures(
    m, mfk: MenagerieFk, prebuilt: str, seed: int, n: int = 48
) -> tuple[np.ndarray, np.ndarray]:
    """A target and n postures along the in-limit self-motion arc where the elbow moves most."""
    arm = ssik.Manipulator.from_prebuilt(prebuilt.removesuffix("_ik").removeprefix("franka_"))
    rng = np.random.default_rng(seed)
    lo, hi = np.array(m._JOINT_LIMITS).T
    best = None
    for _ in range(100):
        target = np.asarray(m.fk(rng.uniform(0.8 * lo, 0.8 * hi)))
        for chart in arm.self_motion(target).charts:
            for a, b in chart.in_limits():
                qs = _into_limits(m, [chart.q(t) for t in np.linspace(a, b, n + 2)[1:-1]])
                if qs is None:  # chart.q gave NaN inside its domain: skip the arc
                    continue
                elbow = np.array([mfk.elbow(q) for q in qs])
                travel = float(np.linalg.norm(np.diff(elbow, axis=0), axis=1).sum())
                if best is None or travel > best[0]:
                    best = (travel, target, qs)
    _, target, qs = best
    return target, qs


def _into_limits(m, qs: list[np.ndarray]) -> np.ndarray | None:
    """Shift each joint by a multiple of 2*pi into its limits (chart.q does not)."""
    lo, _ = np.array(m._JOINT_LIMITS).T
    out = []
    for q in qs:
        k = np.ceil((lo - q) / (2 * np.pi) - 1e-12)
        w = q + 2 * np.pi * k
        if not np.all(np.isfinite(w)) or not _in_limits(m, w):
            return None
        out.append(w)
    return np.array(out)


def build_scene(arm: Arm, out: Path) -> dict:
    m = importlib.import_module(f"ssik.prebuilt.{arm.prebuilt}")
    path = MENAGERIE / arm.menagerie
    mfk = MenagerieFk(path, m.DOF)
    tool = check_kinematics(m, mfk)

    if arm.kind == "branches":
        target, hero_qs, ok = branch_postures(m, arm.seed)
        ghosts = list(zip(hero_qs, [IN_LIMITS if g else OUT_LIMITS for g in ok], strict=True))
        hero_qs = [q for q, g in zip(hero_qs, ok, strict=True) if g]
    else:
        target, sweep = self_motion_postures(m, mfk, arm.prebuilt, arm.seed)
        ghosts = [(q, SWEEP) for q in sweep[:: max(1, len(sweep) // 8)]]
        hero_qs = list(sweep)

    for q, _ in ghosts:
        err = np.abs(mfk(q) @ tool - target).max()
        if err > POSE_TOL:
            raise SystemExit(f"{arm.name}: a posture misses the target by {err:.1e}")

    spec = mujoco.MjSpec()
    spec.modelname = f"ssik_{arm.name}"
    spec.option.gravity = [0, 0, 0]
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 960
    spec.stat.center = [0.3, 0, 0.35]
    spec.stat.extent = 1.0
    world = spec.worldbody
    world.add_light(pos=[0, 0, 3], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    spec.add_texture(
        name="grid",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=[0.16, 0.18, 0.2],
        rgb2=[0.12, 0.13, 0.15],
        width=300,
        height=300,
        mark=mujoco.mjtMark.mjMARK_EDGE,
        markrgb=[0.3, 0.32, 0.35],
    )
    spec.add_material(name="grid", textures=["", "grid"], texrepeat=[8, 8], reflectance=0.1)
    world.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, 0.05], material="grid")

    # The target: ssik's tool frame at the pose every posture reaches. The arm
    # base sits at the world origin, so base-frame poses are world poses.
    tgt = target
    mark = world.add_body(name="target", mocap=True, pos=tgt[:3, 3])
    mark.quat = _quat(tgt[:3, :3])
    for axis, rgba in zip(
        np.eye(3), ([1, 0.2, 0.2, 1], [0.2, 1, 0.2, 1], [0.3, 0.5, 1, 1]), strict=True
    ):
        mark.add_geom(
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            fromto=np.r_[0, 0, 0, 0.08 * axis],
            size=[0.006, 0, 0],
            rgba=rgba,
            contype=0,
            conaffinity=0,
        )

    copies = [("arm_", None)] + [(f"ghost{i}_", rgba) for i, (_, rgba) in enumerate(ghosts)]
    for prefix, rgba in copies:
        child = mujoco.MjSpec.from_file(str(path))
        for act in list(child.actuators):
            child.delete(act)
        for key in list(child.keys):
            child.delete(key)
        for g in child.geoms:
            g.contype = g.conaffinity = 0
            if rgba is not None:
                g.material = ""
                g.rgba = rgba
        # No joint limits on any copy: a red ghost is outside them on purpose,
        # and a viewer starts at qpos0 (all zeros), which can be outside them
        # too (Panda joint 4), where a limit force would drag the solid arm.
        for j in child.joints:
            j.limited = mujoco.mjtLimited.mjLIMITED_FALSE
        frame = world.add_frame()
        frame.attach_body(child.bodies[1], prefix, "")

    model = spec.compile()
    names = [mujoco.mj_id2name(mfk.model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in mfk.joints]
    adr = {p: [int(model.jnt_qposadr[model.joint(p + n).id]) for n in names] for p, _ in copies}
    for k, q in enumerate(hero_qs):
        qpos = np.zeros(model.nq)
        qpos[adr["arm_"]] = q
        for i, (gq, _) in enumerate(ghosts):
            qpos[adr[f"ghost{i}_"]] = gq
        spec.add_key(
            name=f"{'branch' if arm.kind == 'branches' else 'elbow'}_{k}",
            qpos=qpos,
            mpos=tgt[:3, 3],
            mquat=_quat(tgt[:3, :3]),
        )
    model = spec.compile()

    # Check the scene as MuJoCo will show it: each keyframe puts the solid arm's
    # end-effector body and every ghost's on the target.
    data = mujoco.MjData(model)
    ee_name = mujoco.mj_id2name(mfk.model, mujoco.mjtObj.mjOBJ_BODY, mfk.ee)
    want = tgt @ np.linalg.inv(tool)
    for k in range(model.nkey):
        mujoco.mj_resetDataKeyframe(model, data, k)
        mujoco.mj_kinematics(model, data)
        for p, _ in copies:
            err = np.abs(_pose(data, model.body(p + ee_name).id) - want).max()
            if err > POSE_TOL:
                raise SystemExit(f"{arm.name}: keyframe {k} {p} misses the target by {err:.1e}")

    # MjSpec.to_zip leaves the meshes out, so write the scene directory and its
    # zip directly: the XML names each mesh by bare file name, next to it.
    menagerie_meshdir = path.parent / mujoco.MjSpec.from_file(str(path)).meshdir
    scene_dir = out / arm.name
    if scene_dir.exists():
        shutil.rmtree(scene_dir)
    scene_dir.mkdir(parents=True)
    xml = spec.to_xml()
    (scene_dir / "scene.xml").write_text(xml)
    for f in sorted({mesh.file for mesh in spec.meshes}):
        shutil.copyfile(menagerie_meshdir / f, scene_dir / f)
    zip_path = out / f"{arm.name}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(scene_dir.iterdir()):
            z.write(f, f.name)

    # Load what was written, from disk, as MuJoCo Live will.
    loaded = mujoco.MjModel.from_xml_path(str(scene_dir / "scene.xml"))
    if (loaded.nq, loaded.nkey, loaded.nmesh) != (model.nq, model.nkey, model.nmesh):
        raise SystemExit(f"{arm.name}: the written scene does not reload to the same model")
    return {
        "arm": arm.name,
        "keyframes": model.nkey,
        "ghosts": len(ghosts),
        "zip": str(zip_path),
        "dir": scene_dir,
    }


def _quat(r: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(r).ravel())
    return q


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    for arm in ARMS:
        r = build_scene(arm, args.out)
        print(f"{r['arm']}: {r['ghosts']} ghosts, {r['keyframes']} keyframes -> {r['zip']}")


if __name__ == "__main__":
    main()
