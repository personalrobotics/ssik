"""Build the interactive web page in web/ into a static site directory.

    uv run python scripts/build_web.py --out <dir>
    python -m http.server -d <dir> 8000     # then open http://localhost:8000/

The page (web/index.html, web/app.js) solves IK in the browser with ssik's
generated C++ compiled to WebAssembly, and draws MuJoCo Menagerie arms. It is
built to load fast: this script assembles everything it loads:

- ``ssik.js`` / ``ssik.wasm``: web/ssik_web.cc and the generated headers in
  cpp/gen, compiled with em++ (Emscripten) against the pinned Eigen.
- ``app.js``: web/app.js with three.js and web/kinematics.js, bundled and
  minified by esbuild.
- ``arms/<key>/arm.json``: the arm's kinematic tree and visual geoms from
  Menagerie (body and geom offsets, joint axes), ssik's tool offset and a home
  pose. The page computes link poses from it with web/kinematics.js, so it
  needs no MuJoCo at runtime. Menagerie must be at the pinned commit, and its
  kinematics must match the ssik prebuilt to 1e-9
  (see build_live_scenes.check_kinematics), or the arm is refused.
- ``arms/<key>/arm.glb``: the arm's visual meshes, one node per Menagerie mesh,
  simplified to 25% of the triangles, quantized and compressed by gltfpack.

The build tools (esbuild, gltfpack, three.js) are pinned in web/package.json
and installed with ``npm ci``. The build then checks, under Node:

- ssik in WebAssembly against the Python prebuilts on seeded random targets:
  the same number of solutions per target, every solution on the target to
  1e-9, and (Panda) the same in-limit self-motion arcs to 1e-6;
- web/kinematics.js against MuJoCo: every drawn geom's world pose to 1e-9 on
  seeded random configurations;
- the first-view download (page, bundle, ssik, one arm) against a gzip budget.

The result is written to ``<dir>/check.json``; any failure exits non-zero.
Needs em++, node and npm on PATH.
"""

from __future__ import annotations

import argparse
import gzip
import importlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import mujoco
import numpy as np

import ssik

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_live_scenes as scenes
import fetch_eigen

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
MENAGERIE_COMMIT = "feadf76d42f8a2162426f7d226a3b539556b3bf5"
# key: (wasm arm id, prebuilt, Menagerie model, home q in ssik's joint order)
ARMS = {
    "z1": (0, "z1_ik", "unitree_z1/z1.xml", [0.0, 1.2, -1.3, 0.1, 0.0, 0.0]),
    "panda": (
        1,
        "franka_panda_ik",
        "franka_emika_panda/panda_nohand.xml",
        [0.0, -0.3, 0.0, -2.2, 0.0, 2.0, 0.8],
    ),
}
EXPORTS = [
    "ssik_solve",
    "ssik_dof",
    "ssik_limits",
    "ssik_panda_charts",
    "ssik_panda_locate",
    "ssik_panda_in_limits",
    "ssik_panda_q",
    "malloc",
    "free",
]
FK_TOL = 1e-9
ARC_TOL = 1e-6
N_CHECK = 20
# 25% of Menagerie's triangles looks the same at page scale; 10% visibly broke
# the Panda's base link.
MESH_RATIO = 0.25
# Gzipped bytes the page needs before its first interactive frame.
FIRST_VIEW_BUDGET = 600_000
LUMINANCE_DARK = 0.35
PRIMITIVES = {
    mujoco.mjtGeom.mjGEOM_SPHERE: "sphere",
    mujoco.mjtGeom.mjGEOM_CAPSULE: "capsule",
    mujoco.mjtGeom.mjGEOM_CYLINDER: "cylinder",
    mujoco.mjtGeom.mjGEOM_BOX: "box",
}


def _f(a) -> list[float]:
    return [float(x) for x in a]


def export_arm(key: str, menagerie: Path, out: Path) -> tuple[mujoco.MjModel, list[int]]:
    """Write arms/<key>/arm.json and arm.glb; return the model and its drawn geoms."""
    import trimesh

    _, prebuilt, rel, home = ARMS[key]
    m = importlib.import_module(f"ssik.prebuilt.{prebuilt}")
    mfk = scenes.MenagerieFk(menagerie / rel, m.DOF)
    tool = scenes.check_kinematics(m, mfk)
    q = np.array(home)
    if not scenes._in_limits(m, q):
        raise SystemExit(f"{key}: home q is outside the joint limits")
    target = np.asarray(m.fk(q))
    model = mfk.model

    # The page's kinematics handle one ssik hinge per body and nothing else, with
    # the arm's base at the world origin (ssik targets are in the base frame).
    joint_of_body = {int(model.jnt_bodyid[j]): i for i, j in enumerate(mfk.joints)}
    if model.njnt != len(mfk.joints) or len(joint_of_body) != len(mfk.joints):
        raise SystemExit(f"{key}: the model has joints beyond the arm's {len(mfk.joints)} hinges")
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    base = (data.xpos[mfk.base], data.xmat[mfk.base].reshape(3, 3))
    if np.abs(base[0]).max() > 1e-12 or np.abs(base[1] - np.eye(3)).max() > 1e-12:
        raise SystemExit(f"{key}: the arm's base body is not at the world origin")

    bodies = []
    for b in range(model.nbody):
        i = joint_of_body.get(b, -1)
        j = mfk.joints[i] if i >= 0 else None
        bodies.append({
            "parent": int(model.body_parentid[b]),
            "pos": _f(model.body_pos[b]),
            "quat": _f(model.body_quat[b]),
            "joint": i,
            "jpos": _f(model.jnt_pos[j]) if j is not None else [0.0, 0.0, 0.0],
            "axis": _f(model.jnt_axis[j]) if j is not None else [0.0, 0.0, 1.0],
        })  # fmt: skip

    geoms, drawn, meshes = [], [], {}
    for g in range(model.ngeom):
        gtype = model.geom_type[g]
        if model.geom_group[g] > 2:  # Menagerie puts collision geoms in group 3
            continue
        if gtype != mujoco.mjtGeom.mjGEOM_MESH and gtype not in PRIMITIVES:
            continue
        mat = model.geom_matid[g]
        rgba = model.mat_rgba[mat] if mat >= 0 else model.geom_rgba[g]
        geom = {
            "body": int(model.geom_bodyid[g]),
            "pos": _f(model.geom_pos[g]),
            "quat": _f(model.geom_quat[g]),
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

    d = out / "arms" / key
    d.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "raw.glb"
        scene = trimesh.Scene()
        for name, mesh in meshes.items():
            scene.add_geometry(mesh, node_name=name, geom_name=name)
        scene.export(raw)
        gltfpack = WEB / "node_modules/.bin/gltfpack"
        cmd = [str(gltfpack), "-i", str(raw), "-o", str(d / "arm.glb"), "-si", str(MESH_RATIO)]
        subprocess.run([*cmd, "-cc", "-kn"], check=True, capture_output=True)

    name = mujoco.mj_id2name
    meta = {
        "source": f"MuJoCo Menagerie {rel} @ {MENAGERIE_COMMIT[:7]}",
        "joints": [name(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in mfk.joints],
        "tool": tool.ravel().tolist(),
        "home_q": q.tolist(),
        "home_T": target.ravel().tolist(),
        "bodies": bodies,
        "geoms": geoms,
    }
    (d / "arm.json").write_text(json.dumps(meta, separators=(",", ":")))
    glb_kb = (d / "arm.glb").stat().st_size / 1e3
    print(f"{key}: {len(geoms)} geoms, {len(meshes)} meshes, arm.glb {glb_kb:.0f} KB")
    return model, drawn


def bundle(out: Path) -> None:
    esbuild = WEB / "node_modules/.bin/esbuild"
    cmd = [str(esbuild), str(WEB / "app.js"), "--bundle", "--format=esm", "--minify"]
    cmd += ["--target=es2022", "--external:./ssik.js", f"--outfile={out / 'app.js'}"]
    subprocess.run(cmd, check=True)


def compile_wasm(out: Path) -> None:
    eigen = fetch_eigen.ensure_eigen()
    cmd = [
        "em++", "-std=c++17", "-O2", "-DNDEBUG",
        "-I", str(ROOT / "cpp/include"), "-I", str(ROOT / "cpp/gen"), "-I", str(eigen),
        str(WEB / "ssik_web.cc"), "-o", str(out / "ssik.js"),
        "-sMODULARIZE", "-sEXPORT_ES6", "-sEXPORT_NAME=loadSsik", "-sALLOW_MEMORY_GROWTH",
        "-sENVIRONMENT=web,node",
        "-sEXPORTED_FUNCTIONS=" + ",".join("_" + f for f in EXPORTS),
        "-sEXPORTED_RUNTIME_METHODS=HEAPF64",
    ]  # fmt: skip
    subprocess.run(cmd, check=True)
    print(f"ssik.wasm: {(out / 'ssik.wasm').stat().st_size / 1e3:.0f} KB")


def check_site(out: Path, kin: dict[str, tuple[mujoco.MjModel, list[int]]]) -> dict:
    rng = np.random.default_rng(20261225)
    cases: dict = {"solve": [], "charts": []}
    expect = []
    for wasm_id, prebuilt, _, _ in ARMS.values():
        m = importlib.import_module(f"ssik.prebuilt.{prebuilt}")
        lo, hi = np.array(m._JOINT_LIMITS).T
        for _ in range(N_CHECK):
            T = np.asarray(m.fk(rng.uniform(lo, hi)))
            cases["solve"].append({"arm": wasm_id, "T": T.ravel().tolist()})
            n = len(m.solve(T, respect_limits=False, enumerate_windings=False))
            expect.append((m, T, n))
    panda = importlib.import_module("ssik.prebuilt.franka_panda_ik")
    arm = ssik.Manipulator.from_prebuilt("panda")
    lo, hi = np.array(panda._JOINT_LIMITS).T
    chart_expect = []
    for _ in range(N_CHECK):
        q = rng.uniform(0.8 * lo, 0.8 * hi)
        T = np.asarray(panda.fk(q))
        cases["charts"].append({"T": T.ravel().tolist(), "q": q.tolist()})
        chart_expect.append((T, [c.in_limits() for c in arm.self_motion(T).charts]))
    cases["kinematics"] = []
    kin_expect = []
    for key, (model, drawn) in kin.items():
        data = mujoco.MjData(model)
        for _ in range(N_CHECK):
            q = rng.uniform(-np.pi, np.pi, model.nq)
            data.qpos[:] = q
            mujoco.mj_kinematics(model, data)
            cases["kinematics"].append({"arm": key, "q": q.tolist()})
            kin_expect.append((data.geom_xpos[drawn].copy(), data.geom_xmat[drawn].copy()))

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "cases.json"
        path.write_text(json.dumps(cases))
        run = subprocess.run(
            ["node", str(WEB / "check.mjs"), str(out), str(path)],
            check=True, capture_output=True, text=True,
        )  # fmt: skip
    got = json.loads(run.stdout)

    count_mismatch, worst_fk = 0, 0.0
    for (m, T, n), qs in zip(expect, got["solve"], strict=True):
        count_mismatch += len(qs) != n
        for q in qs:
            worst_fk = max(worst_fk, float(np.abs(np.asarray(m.fk(np.array(q))) - T).max()))
    unlocated, arc_mismatch, worst_chart_fk, samples = 0, 0, 0.0, 0
    for (T, py_arcs), g in zip(chart_expect, got["charts"], strict=True):
        if g["chart"] < 0:
            unlocated += 1
            continue
        wasm_arcs = np.array(g["arcs"]).reshape(-1, 2)
        match = any(
            len(a) == len(wasm_arcs)
            and np.abs(np.array(a).reshape(-1, 2) - wasm_arcs).max(initial=0) < ARC_TOL
            for a in py_arcs
        )
        arc_mismatch += not match
        for q in g["samples"]:
            samples += 1
            err = float(np.abs(np.asarray(panda.fk(np.array(q))) - T).max())
            worst_chart_fk = max(worst_chart_fk, err)
    worst_kin = 0.0
    for (xpos, xmat), poses in zip(kin_expect, got["kinematics"], strict=True):
        p, r = np.array([g["p"] for g in poses]), np.array([g["R"] for g in poses])
        worst_kin = max(worst_kin, float(np.abs(p - xpos).max()), float(np.abs(r - xmat).max()))
    first_view = {
        key: sum(
            len(gzip.compress((out / f).read_bytes(), 9))
            for f in (
                "index.html",
                "app.js",
                "ssik.js",
                "ssik.wasm",
                f"arms/{key}/arm.json",
                f"arms/{key}/arm.glb",
            )
        )
        for key in ARMS
    }
    report = {
        "solve_targets": len(expect),
        "solve_count_mismatches": count_mismatch,
        "solve_worst_fk": worst_fk,
        "chart_poses": len(chart_expect),
        "chart_unlocated": unlocated,
        "chart_arc_mismatches": arc_mismatch,
        "chart_samples": samples,
        "chart_worst_fk": worst_chart_fk,
        "kinematics_configs": len(kin_expect),
        "kinematics_worst": worst_kin,
        "first_view_gzip_bytes": first_view,
        "first_view_budget": FIRST_VIEW_BUDGET,
    }
    report["pass"] = (
        count_mismatch == 0 and worst_fk < FK_TOL and unlocated == 0
        and arc_mismatch == 0 and worst_chart_fk < FK_TOL and worst_kin < FK_TOL
        and max(first_view.values()) <= FIRST_VIEW_BUDGET
    )  # fmt: skip
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True, help="site directory (must not exist)")
    ap.add_argument("--menagerie", type=Path, default=scenes.MENAGERIE)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; pass a new directory")
    head = subprocess.run(
        ["git", "-C", str(args.menagerie), "rev-parse", "HEAD"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()  # fmt: skip
    if head != MENAGERIE_COMMIT:
        raise SystemExit(f"Menagerie at {args.menagerie} is {head}, not {MENAGERIE_COMMIT}")

    out = args.out
    out.mkdir(parents=True)
    subprocess.run(
        ["npm", "ci", "--ignore-scripts", "--no-audit", "--no-fund"], cwd=WEB, check=True
    )
    shutil.copyfile(WEB / "index.html", out / "index.html")
    bundle(out)
    kin = {key: export_arm(key, args.menagerie, out) for key in ARMS}
    compile_wasm(out)
    report = check_site(out, kin)
    (out / "check.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    if not report["pass"]:
        raise SystemExit("the site failed its checks; see check.json")


if __name__ == "__main__":
    main()
