"""Build the interactive web page in web/ into a static site directory.

    uv run python scripts/build_web.py --out <dir>
    python -m http.server -d <dir> 8000     # then open http://localhost:8000/

The page is two layers, so the viewer can be reused without ssik:

- web/viewer/ and scripts/web_arm.py: a three.js viewer for MuJoCo arms, with
  no ssik code. web_arm.py exports an arm (``arms/<key>/arm.json``, its
  kinematic tree and drawn geoms, and ``arms/<key>/arm.glb``, its meshes
  simplified to 25% and compressed by gltfpack); web/viewer/kinematics.js
  poses it the way MuJoCo would, so the page needs no MuJoCo to draw.
  For the collision-free view, web_arm.py also writes
  ``arms/<key>/collision.mjb`` (the model with only its collision geoms), and
  web/mujoco_collide.cc is linked against MuJoCo, built with Emscripten from
  the release matching the Python mujoco and cached under ~/.cache/ssik-web,
  into ``collide.js`` / ``collide.wasm``; web/viewer/collision.js loads them
  when that view is first picked.
- web/app.js, web/solver.js and web/ssik_web.cc: the ssik page. ssik_web.cc
  and the generated headers in cpp/gen are compiled with em++ (Emscripten)
  against the pinned Eigen once per arm, into ``arms/<key>/ssik.js`` /
  ``ssik.wasm``, so the page loads only the solver of the arm on show;
  solver.js wraps them; app.js is the page, bundled with three.js and the viewer into
  ``app.js`` by esbuild.

Each arm comes from Menagerie or Trossen at a pinned commit, and its kinematics must
match the ssik prebuilt's to 1e-9 (see build_live_scenes.check_kinematics), or
it is refused. Its arm.json also carries ssik's tool offset and a home pose.

The build tools (esbuild, gltfpack, three.js) and the page's fonts (Fontsource
packages, OFL) are pinned in web/package.json and installed with ``npm ci``.
The build then checks, under Node:

- ssik in WebAssembly against the Python prebuilts on seeded random targets:
  the same number of solutions per target, every solution on the target to
  1e-9, and (Panda, iiwa14) the same self-motion charts (each one's domain and
  in-limit arcs) to 1e-6;
- web/viewer/kinematics.js against MuJoCo: every drawn geom's world pose to
  1e-9 on seeded random configurations;
- collide.wasm against Python MuJoCo on the arm's collision.mjb: the same
  number of penetrating contacts at every one of N_COLLIDE random in-limit
  postures per arm, of which at least MIN_COLLIDING must collide; and
  collision.mjb (collision geoms only, meshes cut to their convex hulls)
  against the full source model: the same verdict, colliding or free, at
  every one (the contact count can differ where the hull's faces merge
  differently);
- the first-view download (page, bundle, ssik, one arm, fonts) against a gzip
  budget.

The result is written to ``<dir>/check.json``; any failure exits non-zero.
Needs em++, emcmake, cmake, git, node and npm on PATH; the first build compiles
MuJoCo (a few minutes).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib
import json
import os
import re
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
import web_arm

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
MENAGERIE_COMMIT = "feadf76d42f8a2162426f7d226a3b539556b3bf5"
TROSSEN_COMMIT = "e836cd308ad6e741597b27407623f16ac315d501"
# key: (self-motion charts, prebuilt, model, home q in ssik's joint order).
# The charts are the ssik_cpp/chart.hpp family ssik_web.cc builds for the arm
# (SSIK_ARM_CHARTS): 0 none, 1 spherical shoulder, 2 SRS.
MENAGERIE_ARMS = {
    "z1": (0, "z1_ik", "unitree_z1/z1.xml", [0.0, 1.2, -1.3, 0.1, 0.0, 0.0]),
    "panda": (
        1,
        "franka_panda_ik",
        "franka_emika_panda/panda_nohand.xml",
        [0.0, -0.3, 0.0, -2.2, 0.0, 2.0, 0.8],
    ),
    "iiwa14": (2, "iiwa14_ik", "kuka_iiwa_14/iiwa14.xml", [0.0, 0.6, 0.0, -1.4, 0.0, 1.0, 0.0]),
    "yam": (0, "yam_ik", "i2rt_yam/yam.xml", [0.0, 1.0, 1.0, 0.0, 0.0, 0.0]),
    "rizon4": (
        0,
        "rizon4_ik",
        "flexiv_rizon4/flexiv_rizon4.xml",
        [0.0, -0.7, 0.0, 1.6, 0.0, 0.8, 0.0],
    ),
    "ur5e": (
        0,
        "ur5e_ik",
        "universal_robots_ur5e/ur5e.xml",
        [0.0, -1.57, 1.57, -1.57, -1.57, 0.0],
    ),
    "wx250s": (0, "widowx250s_ik", "trossen_wx250s/wx250s.xml", [0.0, 0.2, -0.6, 0.2, 0.9, 0.0]),
    "vx300s": (0, "viperx300s_ik", "trossen_vx300s/vx300s.xml", [0.0, 0.2, -0.6, 0.2, 0.9, 0.0]),
}
TROSSEN_ARMS = {
    "wxcore": (0, "widowx_core_ik", "wxcore/wxcore.xml", [0.0, 2.0, 1.7, -0.8, 0.2, 0.0]),
    "wxpro": (0, "widowx_pro_ik", "wxpro/wxpro.xml", [0.0, 2.0, 1.7, -0.8, 0.2, 0.0]),
    "wxheavy": (0, "widowx_heavy_ik", "wxheavy/wxheavy.xml", [0.0, 2.0, 1.7, -0.8, 0.2, 0.0]),
    "wxai": (0, "widowx_ai_ik", "wxai/wxai_follower.xml", [0.0, 2.0, 1.7, -0.8, 0.2, 0.0]),
    "glide_left": (
        0,
        "glide_left_ik",
        "glide_left/glide_left.xml",
        [0.0, 2.0, 1.7, -0.5, 0.2, 0.0],
    ),
    "glide_right": (
        0,
        "glide_right_ik",
        "glide_right/glide_right.xml",
        [0.0, 2.0, 1.7, -0.5, 0.2, 0.0],
    ),
}
ARMS = MENAGERIE_ARMS | TROSSEN_ARMS
EXPORTS = [
    "ssik_solve",
    "ssik_dof",
    "ssik_limits",
    "ssik_charts",
    "ssik_charts_locate",
    "ssik_charts_domain",
    "ssik_charts_in_limits",
    "ssik_charts_q",
    "malloc",
    "free",
]
FK_TOL = 1e-9
# How far web_arm.snap_joints may move a Menagerie joint onto the prebuilt's axis.
# The UR5e needs 0.7 mm (Menagerie rounds it to the millimetre); a larger move
# means the model is not the prebuilt's arm.
SNAP_SHIFT = 2e-3
SNAP_TILT = np.radians(0.1)
ARC_TOL = 1e-6
N_CHECK = 20
# Random in-limit postures per arm for the collision check, and how many of
# them must collide for the check to mean anything. The iiwa14 rarely collides
# with itself (Menagerie models it with spheres; about 0.3% of postures).
N_COLLIDE = {"iiwa14": 12_000}
N_COLLIDE_DEFAULT = 2000
MIN_COLLIDING = 20
# Gzipped bytes the page needs before its first interactive frame.
FIRST_VIEW_BUDGET = 600_000
# The page's fonts, self-hosted from the pinned Fontsource packages (latin
# subset, woff2): package -> files. Each package's OFL license ships with them.
FONTS = {
    "instrument-serif": ["latin-400-normal", "latin-400-italic"],
    "inter": ["latin-400-normal", "latin-500-normal"],
    "jetbrains-mono": ["latin-400-normal", "latin-500-normal"],
}


def prebuilt_key(module: str) -> str:
    """The ssik.Manipulator.from_prebuilt key of a prebuilt module."""
    return module.removesuffix("_ik").removeprefix("franka_")


def joint_lines(key: str) -> list[tuple[np.ndarray, np.ndarray]]:
    """Each joint's axis at q = 0 as (point, unit direction) in the arm's base frame,
    from the ssik prebuilt's own chain (the same chain its fk() multiplies)."""
    kb = ssik.Manipulator.from_prebuilt(key).kinbody
    t, lines = np.eye(4), []
    for joint in sorted(kb.joints, key=lambda j: j.dof_index):
        frame = t @ np.asarray(joint.T_left)
        axis = frame[:3, :3] @ np.asarray(joint.axis, float)
        lines.append((frame[:3, 3].copy(), axis / np.linalg.norm(axis)))
        t = frame @ np.asarray(joint.T_right)
    return lines


def freeze_other_joints(spec: mujoco.MjSpec, keep: list[str]) -> None:
    """Delete every joint not in keep (the YAM's gripper fingers), with the actuators
    and equalities that use it, so its body stays fixed at its default pose. The
    model's keyframes, sized for the old joints, go too."""
    gone = {j.name for j in spec.joints if j.name not in keep}
    if not gone:
        return
    for eq in list(spec.equalities):
        if {eq.name1, eq.name2} & gone:
            spec.delete(eq)
    for act in list(spec.actuators):
        if act.target in gone:
            spec.delete(act)
    for j in list(spec.joints):
        if j.name in gone:
            spec.delete(j)
    for key in list(spec.keys):
        spec.delete(key)


def export_arm(
    key: str, menagerie: Path, out: Path, trossen: Path
) -> tuple[mujoco.MjModel, list[int], list[int], list[dict]]:
    """Write arms/<key>/ for the viewer; return the model, its joints, its drawn geoms and
    the snap's moves.

    The source model is first snapped to the ssik prebuilt (web_arm.snap_joints):
    each joint axis is moved onto the prebuilt's, by at most SNAP_SHIFT and
    SNAP_TILT, so the drawn arm is the solved arm. Menagerie rounds some arms'
    dimensions (the UR5e's to the millimetre); the move is recorded in check.json.
    The arm's base body, which must hang from the world, is put at the world
    origin (ssik targets are in the base frame; the page puts them in the world).
    Then the kinematics must match the prebuilt's to 1e-9, beyond a constant tool
    offset, or the arm is refused.
    """
    _, prebuilt, rel, home = ARMS[key]
    m = importlib.import_module(f"ssik.prebuilt.{prebuilt}")
    if key in TROSSEN_ARMS:
        folder = trossen / "src/trossen_arm_mujoco/assets"
        source = f"TrossenRobotics/trossen_arm_mujoco {rel} @ {TROSSEN_COMMIT[:7]}"
    else:
        folder = menagerie
        source = f"MuJoCo Menagerie {rel} @ {MENAGERIE_COMMIT[:7]}"
    spec = mujoco.MjSpec.from_file(str(folder / rel))
    joints = scenes.MenagerieFk(spec.compile(), m.DOF).joints
    model = spec.compile()
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in joints]
    # Zero is outside both X-Series finger ranges. Fix the opposing slides
    # halfway open, in their bodies' local axes, before dropping the joints.
    if key in ("wx250s", "vx300s"):
        for finger in ("left_finger", "right_finger"):
            slide = spec.joint(finger)
            offset = np.empty(3)
            mujoco.mju_rotVecQuat(offset, slide.axis, slide.parent.quat)
            slide.parent.pos += offset * np.mean(slide.range)
    freeze_other_joints(spec, names)
    base_id = int(model.body_parentid[model.jnt_bodyid[joints[0]]])
    if base_id == 0 or model.body_parentid[base_id] != 0:
        raise SystemExit(f"{key}: the arm's base body does not hang from the world")
    base = spec.body(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, base_id))
    base.pos = [0.0, 0.0, 0.0]
    base.alt.type = mujoco.mjtOrientation.mjORIENTATION_QUAT
    base.quat = [1.0, 0.0, 0.0, 0.0]
    lines = joint_lines(prebuilt_key(prebuilt))
    moves = web_arm.snap_joints(spec, names, lines, SNAP_SHIFT, SNAP_TILT)
    model = spec.compile()
    mfk = scenes.MenagerieFk(model, m.DOF)
    tool = scenes.check_kinematics(m, mfk)
    q = np.array(home)
    if not scenes._in_limits(m, q):
        raise SystemExit(f"{key}: home q is outside the joint limits")
    extra = {
        "source": f"{source}, joints snapped to ssik's {prebuilt}",
        "tool": tool.ravel().tolist(),
        "home_q": q.tolist(),
        "home_T": np.asarray(m.fk(q)).ravel().tolist(),
    }
    gltfpack = WEB / "node_modules/.bin/gltfpack"
    dest = out / "arms" / key
    drawn = web_arm.export_arm(model, mfk.joints, dest, gltfpack, extra)
    web_arm.export_collision(spec, mfk.joints, dest)
    if key in TROSSEN_ARMS:
        shutil.copyfile(trossen / "LICENSE", dest / "LICENSE.txt")
    elif key in ("wx250s", "vx300s"):
        shutil.copyfile((menagerie / rel).parent / "LICENSE", dest / "LICENSE.txt")
    return model, mfk.joints, drawn, moves


def copy_fonts(out: Path) -> None:
    """Copy the page's fonts and their licenses into out/fonts."""
    (out / "fonts").mkdir()
    for family, files in FONTS.items():
        package = WEB / "node_modules/@fontsource" / family
        shutil.copyfile(package / "LICENSE", out / "fonts" / f"{family}-LICENSE.txt")
        for f in files:
            name = f"{family}-{f}.woff2"
            shutil.copyfile(package / "files" / name, out / "fonts" / name)


def bundle(out: Path) -> None:
    esbuild = WEB / "node_modules/.bin/esbuild"
    cmd = [str(esbuild), str(WEB / "app.js"), "--bundle", "--format=esm", "--minify"]
    cmd += ["--target=es2022", f"--outfile={out / 'app.js'}"]
    subprocess.run(cmd, check=True)


def compile_wasm(out: Path) -> None:
    """Compile ssik_web.cc once per arm, into arms/<key>/ssik.{js,wasm}, in parallel."""
    eigen = fetch_eigen.ensure_eigen()
    jobs = {}
    failed = []
    for key, (charts, prebuilt, _, _) in ARMS.items():
        m = importlib.import_module(f"ssik.prebuilt.{prebuilt}")
        cmd = [
            "em++", "-std=c++17", "-O2", "-DNDEBUG",
            f'-DSSIK_ARM_HEADER="{prebuilt}.hpp"', f"-DSSIK_ARM_NS={prebuilt}",
            f"-DSSIK_ARM_DOF={m.DOF}", f"-DSSIK_ARM_CHARTS={charts}",
            "-I", str(ROOT / "cpp/include"), "-I", str(ROOT / "cpp/gen"), "-I", str(eigen),
            str(WEB / "ssik_web.cc"), "-o", str(out / "arms" / key / "ssik.js"),
            "-sMODULARIZE", "-sEXPORT_ES6", "-sEXPORT_NAME=loadSsik", "-sALLOW_MEMORY_GROWTH",
            "-sENVIRONMENT=web,node",
            "-sEXPORTED_FUNCTIONS=" + ",".join("_" + f for f in EXPORTS),
            "-sEXPORTED_RUNTIME_METHODS=HEAPF64",
            # The polished solvers (YAM, Rizon 4) need 80-96 KB of stack on random
            # targets, past Emscripten's 64 KB default, which faults out of bounds.
            "-sSTACK_SIZE=512KB",
        ]  # fmt: skip
        jobs[key] = subprocess.Popen(cmd)
        # Bound peak compiler memory as the picker grows.
        if len(jobs) >= 4:
            oldest = next(iter(jobs))
            if jobs.pop(oldest).wait() != 0:
                failed.append(oldest)
    failed.extend(key for key, job in jobs.items() if job.wait() != 0)
    if failed:
        raise SystemExit(f"em++ failed for {', '.join(failed)}")
    for key in ARMS:
        size = (out / "arms" / key / "ssik.wasm").stat().st_size
        print(f"{key}: ssik.wasm {size / 1e3:.0f} KB")


# MuJoCo for the collision check, built with Emscripten from the release that
# matches the Python mujoco (collision.mjb files are tied to a version). The
# static libraries are cached under CACHE, keyed by MuJoCo and Emscripten
# versions and these flags; link-time optimisation then keeps only what
# web/mujoco_collide.cc reaches.
CACHE = Path(os.environ.get("SSIK_WEB_CACHE", Path.home() / ".cache/ssik-web"))
MUJOCO_FLAGS = [
    "-DCMAKE_BUILD_TYPE=MinSizeRel", "-DBUILD_SHARED_LIBS=OFF",
    "-DMUJOCO_BUILD_TESTS_WASM=OFF", "-DMUJOCO_WASM_THREADS=OFF", "-DMUJOCO_BUILD_STUDIO=OFF",
    "-DCMAKE_C_FLAGS=-Oz -flto", "-DCMAKE_CXX_FLAGS=-Oz -flto",
]  # fmt: skip


def mujoco_wasm() -> Path:
    """MuJoCo's source and static libraries for Emscripten, built once per key."""
    em = subprocess.run(["em++", "--version"], check=True, capture_output=True, text=True)
    found = re.search(r"\) (\d+\.\d+\.\d+)", em.stdout)
    if not found:
        raise SystemExit(f"cannot read the Emscripten version from: {em.stdout.splitlines()[0]}")
    em_version = found.group(1)
    flags = hashlib.sha256("\n".join(MUJOCO_FLAGS).encode()).hexdigest()[:8]
    root = CACHE / f"mujoco-{mujoco.__version__}-em{em_version}-{flags}"
    if (root / "built").exists():
        return root
    print(f"Building MuJoCo {mujoco.__version__} with Emscripten {em_version} into {root}")
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    repo = "https://github.com/google-deepmind/mujoco.git"
    clone = ["git", "clone", "-q", "--depth", "1", "--branch", mujoco.__version__, repo]
    subprocess.run([*clone, str(root / "src")], check=True)
    cmake = ["emcmake", "cmake", "-S", str(root / "src"), "-B", str(root / "build")]
    subprocess.run([*cmake, *MUJOCO_FLAGS], check=True, capture_output=True)
    jobs = str(os.cpu_count() or 2)
    build = ["cmake", "--build", str(root / "build"), "--target", "mujoco", "-j", jobs]
    subprocess.run(build, check=True, capture_output=True)
    (root / "built").write_text(mujoco.__version__ + "\n")
    return root


def compile_collide(out: Path) -> None:
    """Link web/mujoco_collide.cc into collide.js / collide.wasm."""
    root = mujoco_wasm()
    libs = sorted(str(p) for p in (root / "build/lib").glob("*.a"))
    cmd = [
        "em++", "-std=c++17", "-Oz", "-flto", "-DNDEBUG", "-I", str(root / "src/include"),
        str(WEB / "mujoco_collide.cc"), *libs, "-o", str(out / "collide.js"),
        "-sMODULARIZE", "-sEXPORT_ES6", "-sEXPORT_NAME=loadCollide", "-sALLOW_MEMORY_GROWTH",
        "-sENVIRONMENT=web,node", "-sFILESYSTEM=0",
        "-sEXPORTED_FUNCTIONS=_collide_load,_collide_count,_malloc,_free",
        "-sEXPORTED_RUNTIME_METHODS=HEAPF64,HEAPU8",
    ]  # fmt: skip
    subprocess.run(cmd, check=True)
    print(f"collide.wasm: {(out / 'collide.wasm').stat().st_size / 1e3:.0f} KB")


def same_branches(py: list, wasm: list[dict]) -> bool:
    """Whether the WebAssembly charts' domains and in-limit arcs equal Python's
    (to ARC_TOL), as a set of charts: the two may number them differently, and
    the C++ chart set also lists charts whose branch is empty, which Python's
    ``charts`` leaves out."""

    def key(domain, arcs) -> np.ndarray:
        return np.array([x for iv in (*domain, (np.nan, np.nan), *arcs) for x in iv])

    left = [key(d, a) for d, a in py]
    right = [key(c["domain"], c["arcs"]) for c in wasm if c["domain"]]
    if len(left) != len(right):
        return False
    for k in left:
        i = next(
            (
                i
                for i, r in enumerate(right)
                if r.shape == k.shape and np.allclose(r, k, atol=ARC_TOL, equal_nan=True)
            ),
            None,
        )
        if i is None:
            return False
        right.pop(i)
    return True


def check_site(
    out: Path, kin: dict[str, tuple[mujoco.MjModel, list[int], list[int], list[dict]]]
) -> dict:
    rng = np.random.default_rng(20261225)
    cases: dict = {"solve": [], "charts": []}
    expect = []
    for key, (_, prebuilt, _, _) in ARMS.items():
        m = importlib.import_module(f"ssik.prebuilt.{prebuilt}")
        lo, hi = np.array(m._JOINT_LIMITS).T
        for _ in range(N_CHECK):
            T = np.asarray(m.fk(rng.uniform(lo, hi)))
            cases["solve"].append({"arm": key, "T": T.ravel().tolist()})
            n = len(m.solve(T, respect_limits=False, enumerate_windings=False))
            expect.append((m, T, n))
    chart_expect = []
    for key in [k for k, (charts, *_) in ARMS.items() if charts]:
        _, prebuilt, _, _ = ARMS[key]
        m = importlib.import_module(f"ssik.prebuilt.{prebuilt}")
        arm = ssik.Manipulator.from_prebuilt(prebuilt_key(prebuilt))
        lo, hi = np.array(m._JOINT_LIMITS).T
        for _ in range(N_CHECK):
            q = rng.uniform(0.8 * lo, 0.8 * hi)
            T = np.asarray(m.fk(q))
            cases["charts"].append({"arm": key, "T": T.ravel().tolist(), "q": q.tolist()})
            cs = arm.self_motion(T).charts
            arcs = [c.in_limits() for c in cs]
            all_ = [(c.domain, a) for c, a in zip(cs, arcs, strict=True)]
            chart_expect.append((m, T, arcs, all_))
    cases["kinematics"] = []
    kin_expect = []
    for key, (model, joints, drawn, _) in kin.items():
        for _ in range(N_CHECK):
            q = rng.uniform(-np.pi, np.pi, len(joints))
            cases["kinematics"].append({"arm": key, "q": q.tolist()})
            kin_expect.append(web_arm.geom_poses(model, joints, drawn, q))

    cases["collision"] = []
    collide_expect = []
    for key, (model, joints, _, _) in kin.items():
        reduced = mujoco.MjModel.from_binary_path(str(out / "arms" / key / "collision.mjb"))
        limited = model.jnt_limited[joints].astype(bool)
        lo = np.where(limited, model.jnt_range[joints, 0], -np.pi)
        hi = np.where(limited, model.jnt_range[joints, 1], np.pi)
        for q in rng.uniform(lo, hi, (N_COLLIDE.get(key, N_COLLIDE_DEFAULT), len(joints))):
            cases["collision"].append({"arm": key, "q": q.tolist()})
            full = web_arm.penetrations(model, joints, q)
            collide_expect.append((key, full, web_arm.penetrations(reduced, joints, q)))

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "cases.json"
        path.write_text(json.dumps(cases))
        run = subprocess.run(
            ["node", str(WEB / "check.mjs"), str(out), str(path)],
            check=False, capture_output=True, text=True,
        )  # fmt: skip
    if run.returncode != 0:
        raise SystemExit(f"web/check.mjs failed:\n{run.stderr}")
    got = json.loads(run.stdout)

    count_mismatch, worst_fk = 0, 0.0
    for (m, T, n), qs in zip(expect, got["solve"], strict=True):
        count_mismatch += len(qs) != n
        for q in qs:
            worst_fk = max(worst_fk, float(np.abs(np.asarray(m.fk(np.array(q))) - T).max()))
    unlocated, arc_mismatch, worst_chart_fk, samples, branch_mismatch = 0, 0, 0.0, 0, 0
    for (m, T, py_arcs, py_all), g in zip(chart_expect, got["charts"], strict=True):
        branch_mismatch += not same_branches(py_all, g["all"])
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
            err = float(np.abs(np.asarray(m.fk(np.array(q))) - T).max())
            worst_chart_fk = max(worst_chart_fk, err)
    worst_kin = 0.0
    for (xpos, xmat), poses in zip(kin_expect, got["kinematics"], strict=True):
        p, r = np.array([g["p"] for g in poses]), np.array([g["R"] for g in poses])
        worst_kin = max(worst_kin, float(np.abs(p - xpos).max()), float(np.abs(r - xmat).max()))
    got_collision = got["collision"]
    collide_mismatch = sum(
        n != g for (_, _, n), g in zip(collide_expect, got_collision, strict=True)
    )
    reduce_mismatch = sum((full > 0) != (n > 0) for _, full, n in collide_expect)
    colliding = {key: sum(n > 0 for k, n, _ in collide_expect if k == key) for key in kin}

    def gz(*files: str) -> int:
        return sum(len(gzip.compress((out / f).read_bytes(), 9)) for f in files)

    collision_bytes = {"collide": gz("collide.js", "collide.wasm")}
    collision_bytes |= {key: gz(f"arms/{key}/collision.mjb") for key in ARMS}
    first_view = {
        key: sum(
            len(gzip.compress((out / f).read_bytes(), 9))
            for f in (
                "index.html",
                "app.js",
                f"arms/{key}/ssik.js",
                f"arms/{key}/ssik.wasm",
                f"arms/{key}/arm.json",
                f"arms/{key}/arm.glb",
                *(f"fonts/{f.name}" for f in sorted((out / "fonts").glob("*.woff2"))),
            )
        )
        for key in ARMS
    }
    report = {
        "snap": {
            key: {
                "max_shift_m": max(mv["shift_m"] for mv in moves),
                "max_tilt_deg": float(np.degrees(max(mv["tilt_rad"] for mv in moves))),
            }
            for key, (*_, moves) in kin.items()
        },
        "solve_targets": len(expect),
        "solve_count_mismatches": count_mismatch,
        "solve_worst_fk": worst_fk,
        "chart_poses": len(chart_expect),
        "chart_unlocated": unlocated,
        "chart_arc_mismatches": arc_mismatch,
        "chart_samples": samples,
        "chart_worst_fk": worst_chart_fk,
        "chart_branch_mismatches": branch_mismatch,
        "collision_configs": len(collide_expect),
        "collision_mismatches": collide_mismatch,
        "collision_reduction_mismatches": reduce_mismatch,
        "collision_colliding": colliding,
        "collision_gzip_bytes": collision_bytes,
        "kinematics_configs": len(kin_expect),
        "kinematics_worst": worst_kin,
        "first_view_gzip_bytes": first_view,
        "first_view_budget": FIRST_VIEW_BUDGET,
    }
    report["pass"] = (
        count_mismatch == 0 and worst_fk < FK_TOL and unlocated == 0
        and arc_mismatch == 0 and worst_chart_fk < FK_TOL and worst_kin < FK_TOL
        and branch_mismatch == 0 and collide_mismatch == 0 and reduce_mismatch == 0
        and min(colliding.values()) >= MIN_COLLIDING
        and max(first_view.values()) <= FIRST_VIEW_BUDGET
    )  # fmt: skip
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True, help="site directory (must not exist)")
    ap.add_argument("--menagerie", type=Path, default=scenes.MENAGERIE)
    ap.add_argument("--trossen", type=Path, default=scenes.MENAGERIE.parent / "trossen_arm_mujoco")
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; pass a new directory")
    for repo, pin in [(args.menagerie, MENAGERIE_COMMIT), (args.trossen, TROSSEN_COMMIT)]:
        head = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()  # fmt: skip
        if head != pin:
            raise SystemExit(f"{repo} is {head}, expected {pin}")

    out = args.out
    out.mkdir(parents=True)
    subprocess.run(
        ["npm", "ci", "--ignore-scripts", "--no-audit", "--no-fund"], cwd=WEB, check=True
    )
    shutil.copyfile(WEB / "index.html", out / "index.html")
    copy_fonts(out)
    bundle(out)
    kin = {key: export_arm(key, args.menagerie, out, args.trossen) for key in ARMS}
    compile_wasm(out)
    compile_collide(out)
    report = check_site(out, kin)
    (out / "check.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    if not report["pass"]:
        raise SystemExit("the site failed its checks; see check.json")


if __name__ == "__main__":
    main()
