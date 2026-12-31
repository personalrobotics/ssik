"""Export a MuJoCo arm for the web viewer in web/viewer/: arm.json and arm.glb.

This file holds no ssik-specific code, so other projects can reuse it with
web/viewer/. scripts/build_web.py is its ssik user.

``arm.json`` is what web/viewer/kinematics.js reads:

- ``joints``: the MuJoCo joint names, in the order of the viewer's q.
- ``bodies[b]`` for every MuJoCo body b (0 is the world): ``parent``, ``pos``
  and ``quat`` (MuJoCo's [w, x, y, z]) relative to the parent; ``joint``, the
  index into q of the body's hinge (-1 for none), with its ``jpos`` and ``axis``
  in the body frame.
- ``geoms``: the drawn (non-collision) geoms, each with ``body``, ``pos``,
  ``quat``, ``dark`` (a dark material), and either ``mesh`` (a node name in
  arm.glb) or ``shape`` and ``size`` (a MuJoCo primitive).
- whatever the caller adds through ``extra`` (ssik adds its tool offset and a
  home pose).

``collision.mjb`` (export_collision) is the model with only its collision
geoms, compiled, for the page's collision check: MuJoCo's own collision
pipeline, so the model's contype/conaffinity, excludes and parent filtering
all apply. penetrations() is the reference it must match.

``arm.glb`` holds one node per MuJoCo mesh, in the mesh's own frame, simplified
and compressed by gltfpack. The viewer's kinematics are only correct for a tree
of hinge joints, so export_arm refuses any other joint; check them against
MuJoCo with geom_poses.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import mujoco
import numpy as np

# 25% of Menagerie's triangles looks the same at page scale; 10% visibly broke
# the Panda's base link.
MESH_RATIO = 0.25
LUMINANCE_DARK = 0.35
PRIMITIVES = {
    mujoco.mjtGeom.mjGEOM_SPHERE: "sphere",
    mujoco.mjtGeom.mjGEOM_CAPSULE: "capsule",
    mujoco.mjtGeom.mjGEOM_CYLINDER: "cylinder",
    mujoco.mjtGeom.mjGEOM_BOX: "box",
}


def _f(a) -> list[float]:
    return [float(x) for x in a]


def _geom_pose(model: mujoco.MjModel, g: int) -> tuple[np.ndarray, np.ndarray]:
    """Body-local pose used by mj_kinematics for a nearly aligned geom."""
    same = mujoco.mjtSameFrame
    frame = model.geom_sameframe[g]
    pos = model.geom_pos[g]
    if frame == same.mjSAMEFRAME_NONE:
        return pos, model.geom_quat[g]

    # A rotation-only match keeps the geom's own translation.
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    if frame == same.mjSAMEFRAME_BODY:
        return np.zeros(3), identity
    if frame == same.mjSAMEFRAME_BODYROT:
        return pos, identity

    # The inertia frame can itself reuse the body's pose or rotation.
    body = model.geom_bodyid[g]
    inertia = model.body_sameframe[body]
    if frame == same.mjSAMEFRAME_INERTIA:
        pos = np.zeros(3) if inertia == same.mjSAMEFRAME_BODY else model.body_ipos[body]
    quat = model.body_iquat[body] if inertia == same.mjSAMEFRAME_NONE else identity
    return pos, quat


def export_arm(
    model: mujoco.MjModel, joints: list[int], out: Path, gltfpack: Path, extra: dict
) -> list[int]:
    """Write out/arm.json and out/arm.glb; return the drawn geom ids, in arm.json's order.

    joints are MuJoCo joint ids in the order of the viewer's q; they must be
    all of the model's joints, all hinges, one per body. out must not exist.
    """
    if model.njnt != len(joints) or sorted(joints) != list(range(model.njnt)):
        raise SystemExit(f"the arm's {len(joints)} joints must be all {model.njnt} in the model")
    if any(model.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE for j in joints):
        raise SystemExit("the viewer handles hinge joints only")
    joint_of_body = {int(model.jnt_bodyid[j]): i for i, j in enumerate(joints)}
    if len(joint_of_body) != len(joints):
        raise SystemExit("the viewer handles one joint per body only")

    bodies = []
    for b in range(model.nbody):
        i = joint_of_body.get(b, -1)
        j = joints[i] if i >= 0 else None
        bodies.append({
            "parent": int(model.body_parentid[b]),
            "pos": _f(model.body_pos[b]),
            "quat": _f(model.body_quat[b]),
            "joint": i,
            "jpos": _f(model.jnt_pos[j]) if j is not None else [0.0, 0.0, 0.0],
            "axis": _f(model.jnt_axis[j]) if j is not None else [0.0, 0.0, 1.0],
        })  # fmt: skip

    import trimesh

    geoms, drawn, meshes = [], [], {}
    for g in range(model.ngeom):
        gtype = model.geom_type[g]
        if model.geom_group[g] > 2:  # Menagerie puts collision geoms in group 3
            continue
        if gtype != mujoco.mjtGeom.mjGEOM_MESH and gtype not in PRIMITIVES:
            continue
        mat = model.geom_matid[g]
        rgba = model.mat_rgba[mat] if mat >= 0 else model.geom_rgba[g]
        pos, quat = _geom_pose(model, g)
        geom = {
            "body": int(model.geom_bodyid[g]),
            "pos": _f(pos),
            "quat": _f(quat),
            "dark": bool(rgba[:3] @ [0.2126, 0.7152, 0.0722] <= LUMINANCE_DARK),
        }
        if gtype == mujoco.mjtGeom.mjGEOM_MESH:
            i = int(model.geom_dataid[g])
            va, vn = model.mesh_vertadr[i], model.mesh_vertnum[i]
            fa, fn = model.mesh_faceadr[i], model.mesh_facenum[i]
            meshes[f"m{i}"] = trimesh.Trimesh(
                model.mesh_vert[va : va + vn].copy(),
                model.mesh_face[fa : fa + fn].copy(),
                process=False,
            )
            geom["mesh"] = f"m{i}"
        else:
            geom["shape"] = PRIMITIVES[gtype]
            geom["size"] = _f(model.geom_size[g])
        geoms.append(geom)
        drawn.append(g)

    out.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "raw.glb"
        scene = trimesh.Scene()
        for name, mesh in meshes.items():
            scene.add_geometry(mesh, node_name=name, geom_name=name)
        scene.export(raw)
        cmd = [str(gltfpack), "-i", str(raw), "-o", str(out / "arm.glb"), "-si", str(MESH_RATIO)]
        subprocess.run([*cmd, "-cc", "-kn"], check=True, capture_output=True)

    name = mujoco.mj_id2name
    meta = {
        **extra,
        "joints": [name(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in joints],
        "bodies": bodies,
        "geoms": geoms,
    }
    (out / "arm.json").write_text(json.dumps(meta, separators=(",", ":")))
    glb_kb = (out / "arm.glb").stat().st_size / 1e3
    print(f"{out.name}: {len(geoms)} geoms, {len(meshes)} meshes, arm.glb {glb_kb:.0f} KB")
    return drawn


def geom_poses(
    model: mujoco.MjModel, joints: list[int], drawn: list[int], q: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """MuJoCo's world positions (n, 3) and row-major rotations (n, 9) of the drawn geoms at q.

    The reference web/viewer/kinematics.js must match.
    """
    data = mujoco.MjData(model)
    data.qpos[[int(model.jnt_qposadr[j]) for j in joints]] = q
    mujoco.mj_kinematics(model, data)
    return data.geom_xpos[drawn].copy(), data.geom_xmat[drawn].copy()


def _rotation_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The smallest rotation taking unit vector a onto unit vector b (a . b > 0)."""
    v, c = np.cross(a, b), float(a @ b)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1.0 + c)


def _pose(data: mujoco.MjData, body: int) -> np.ndarray:
    t = np.eye(4)
    t[:3, :3] = data.xmat[body].reshape(3, 3)
    t[:3, 3] = data.xpos[body]
    return t


def snap_joints(
    spec: mujoco.MjSpec,
    joints: list[str],
    lines: list[tuple[np.ndarray, np.ndarray]],
    max_shift: float,
    max_tilt: float,
) -> list[dict]:
    """Move each joint's body so the joint's axis lies on the given line; return the moves.

    For a model whose kinematics are close to, but not exactly, another
    description of the same arm (say a URDF with unrounded link lengths): after
    the snap, every joint axis at q = 0 lies on its line, so the model's
    forward kinematics are the other description's, up to a constant tool
    offset, while each link's geoms stay where they were on the link.

    joints are joint names in chain order (each on its own body, the first
    body's parent being the arm's base). lines[i] is (a point, a unit
    direction) for joint i at q = 0, in the base body's frame. Each joint's
    body is rotated about the joint's anchor until its axis is parallel to the
    line, then translated onto the nearest point of the line; the body's
    descendants come along, and are snapped in turn. A move larger than
    max_shift (metres) or max_tilt (radians) means the line is not this
    joint's, and is refused. spec is edited in place.
    """
    moves = []
    for i, (name, (p_t, a_t)) in enumerate(zip(joints, lines, strict=True)):
        model = spec.compile()
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        body = int(model.jnt_bodyid[j])
        if i == 0:
            base_body = int(model.body_parentid[body])
        base = _pose(data, base_body)
        to_base = np.linalg.inv(base)
        p = to_base[:3, :3] @ data.xanchor[j] + to_base[:3, 3]
        a = to_base[:3, :3] @ data.xaxis[j]
        a_t = np.asarray(a_t, float) / np.linalg.norm(a_t)
        if a @ a_t <= 0:
            raise SystemExit(f"joint {name}: its axis points away from its line")
        r = _rotation_between(a, a_t)
        p_new = p_t + a_t * ((p - p_t) @ a_t)  # the line's point nearest the anchor
        move = np.eye(4)  # in the base frame: rotate about the anchor, then translate
        move[:3, :3] = r
        move[:3, 3] = p_new - r @ p
        shift = float(np.linalg.norm(p_new - p))
        tilt = float(np.arccos(np.clip(a @ a_t, -1.0, 1.0)))
        if shift > max_shift or tilt > max_tilt:
            raise SystemExit(
                f"joint {name}: snapping it moves {shift:.2e} m and {np.degrees(tilt):.3f} deg, "
                f"more than {max_shift:.1e} m / {np.degrees(max_tilt):.2f} deg"
            )
        world = base @ move @ to_base @ _pose(data, body)
        parent = _pose(data, int(model.body_parentid[body]))
        rel = np.linalg.inv(parent) @ world
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, rel[:3, :3].ravel())
        b = spec.body(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body))
        b.pos = rel[:3, 3]
        b.alt.type = mujoco.mjtOrientation.mjORIENTATION_QUAT
        b.quat = quat
        moves.append({"joint": name, "shift_m": shift, "tilt_rad": tilt})
    return moves


def _hull_meshes(spec: mujoco.MjSpec) -> None:
    """Give each mesh geom in spec a mesh of only its convex hull's vertices.

    MuJoCo collides a mesh by its convex hull, so contacts do not change, but
    the model stops carrying the rest of the mesh (the Rizon 4's full-detail
    collision meshes are 38k vertices, 4.5 MB gzipped). The hull vertices are
    taken from the compiled model, in the frame the compiler moved the mesh
    to, and the geom is given that frame's pose in its body.
    """
    model = spec.compile()
    for g in [g for g in spec.geoms if g.type == mujoco.mjtGeom.mjGEOM_MESH]:
        mesh = int(model.geom_dataid[g.id])
        adr = int(model.mesh_graphadr[mesh])
        if adr < 0:
            raise SystemExit(f"mesh geom {g.id} has no convex hull to collide with")
        nvert = int(model.mesh_graph[adr])
        hull = model.mesh_graph[adr + 2 + nvert : adr + 2 + 2 * nvert]
        verts = model.mesh_vert[model.mesh_vertadr[mesh] + hull]
        name = f"hull_{g.id}"
        spec.add_mesh(name=name, uservert=verts.ravel().tolist())
        g.meshname = name
        g.pos = model.geom_pos[g.id].copy()
        g.alt.type = mujoco.mjtOrientation.mjORIENTATION_QUAT
        g.quat = model.geom_quat[g.id].copy()


def export_collision(spec: mujoco.MjSpec, joints: list[int], out: Path) -> Path:
    """Write out/collision.mjb: the model in spec with only its collision geoms.

    Drawn-only geoms (contype and conaffinity both 0), the meshes only they
    use, textures and materials are removed, and each collision mesh is cut
    to its convex hull (_hull_meshes); everything else, joints and
    collision filtering included, is kept. joints are the arm's MuJoCo joint
    ids in the order of its q, which must also be its qpos order. spec is not
    changed.
    """
    spec = spec.copy()
    for g in list(spec.geoms):
        if g.contype == 0 and g.conaffinity == 0:
            spec.delete(g)
    _hull_meshes(spec)
    used = {g.meshname for g in spec.geoms if g.type == mujoco.mjtGeom.mjGEOM_MESH}
    for mesh in list(spec.meshes):
        if mesh.name not in used:
            spec.delete(mesh)
    for item in [*spec.geoms, *spec.sites]:
        item.material = ""
    for item in [*spec.textures, *spec.materials]:
        spec.delete(item)
    model = spec.compile()
    if [int(model.jnt_qposadr[j]) for j in joints] != list(range(len(joints))) or model.nq != len(
        joints
    ):
        raise SystemExit("the collision model's qpos is not the arm's q in order")
    path = out / "collision.mjb"
    mujoco.mj_saveModel(model, str(path), None)
    return path


def penetrations(model: mujoco.MjModel, joints: list[int], q: np.ndarray) -> int:
    """How many of MuJoCo's contacts penetrate (dist < 0) at q: the reference
    the page's collision check must match."""
    data = mujoco.MjData(model)
    data.qpos[[int(model.jnt_qposadr[j]) for j in joints]] = q
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    mujoco.mj_collision(model, data)
    return int(sum(c.dist < 0 for c in data.contact[: data.ncon]))
