"""Build the interactive web page in web/ into a static site directory.

    uv run python scripts/build_web.py --out <dir>
    python -m http.server -d <dir> 8000     # then open http://localhost:8000/

The page (web/index.html, web/app.js) solves IK in the browser with ssik's
generated C++ compiled to WebAssembly, and draws MuJoCo Menagerie arms posed
by MuJoCo's own WebAssembly build. This script assembles everything it loads:

- ``ssik.js`` / ``ssik.wasm``: web/ssik_web.cc and the generated headers in
  cpp/gen, compiled with em++ (Emscripten) against the pinned Eigen.
- ``vendor/mujoco/``: the pinned @mujoco/mujoco release from npm, sha256-checked.
- ``arms/<key>/``: each arm's unmodified Menagerie model and meshes, plus an
  ``arm.json`` with its joints, ssik's tool offset and a home pose. Menagerie
  must be at the pinned commit, and its kinematics must match the ssik prebuilt
  to 1e-9 (see build_live_scenes.check_kinematics), or the arm is refused.

It then runs the built module under Node on seeded random targets and compares
it with the Python prebuilts: the same number of solutions per target, every
solution on the target to 1e-9, and (Panda) the same in-limit self-motion arcs
to 1e-6. The result is written to ``<dir>/check.json``; any failure exits
non-zero. Needs em++ and node on PATH.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import shutil
import subprocess
import sys
import tempfile
import urllib.request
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
MUJOCO_JS = "3.9.0"
MUJOCO_JS_FILES = {
    "mujoco.js": "1b74d494f7b0c8aa42629d105de4707a361c7b01065e47d3a100790d2951e008",
    "mujoco.wasm": "9eb895c79cb4d4a6d88bf2d9a449081a5a5c132e6a705ed90252a14b7f21ade8",
}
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


def export_arm(key: str, menagerie: Path, out: Path) -> None:
    _, prebuilt, rel, home = ARMS[key]
    m = importlib.import_module(f"ssik.prebuilt.{prebuilt}")
    path = menagerie / rel
    mfk = scenes.MenagerieFk(path, m.DOF)
    tool = scenes.check_kinematics(m, mfk)
    q = np.array(home)
    if not scenes._in_limits(m, q):
        raise SystemExit(f"{key}: home q is outside the joint limits")
    target = np.asarray(m.fk(q))

    d = out / "arms" / key
    d.mkdir(parents=True)
    shutil.copyfile(path, d / path.name)
    spec = mujoco.MjSpec.from_file(str(path))
    files = [path.name]
    for f in sorted({mesh.file for mesh in spec.meshes}):
        rel_f = str(Path(spec.meshdir or "") / f)
        (d / rel_f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path.parent / rel_f, d / rel_f)
        files.append(rel_f)
    name = mujoco.mj_id2name
    meta = {
        "model": path.name,
        "files": files,
        "joints": [name(mfk.model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in mfk.joints],
        "ee_body": name(mfk.model, mujoco.mjtObj.mjOBJ_BODY, mfk.ee),
        "base_body": name(mfk.model, mujoco.mjtObj.mjOBJ_BODY, mfk.base),
        "tool": tool.ravel().tolist(),
        "home_q": q.tolist(),
        "home_T": target.ravel().tolist(),
        "source": f"MuJoCo Menagerie {rel} @ {MENAGERIE_COMMIT[:7]}",
    }
    (d / "arm.json").write_text(json.dumps(meta, indent=1))
    size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
    print(f"{key}: {len(files)} files, {size / 1e6:.1f} MB")


def fetch_mujoco_js(out: Path) -> None:
    d = out / "vendor" / "mujoco"
    d.mkdir(parents=True)
    for f, sha in MUJOCO_JS_FILES.items():
        url = f"https://cdn.jsdelivr.net/npm/@mujoco/mujoco@{MUJOCO_JS}/{f}"
        with urllib.request.urlopen(url, timeout=120) as r:
            data = r.read()
        if hashlib.sha256(data).hexdigest() != sha:
            raise SystemExit(f"{url}: sha256 does not match the pinned {sha}")
        (d / f).write_bytes(data)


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


def check_wasm(out: Path) -> dict:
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

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "cases.json"
        path.write_text(json.dumps(cases))
        run = subprocess.run(
            ["node", str(WEB / "check.mjs"), str(out / "ssik.js"), str(path)],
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
    report = {
        "solve_targets": len(expect),
        "solve_count_mismatches": count_mismatch,
        "solve_worst_fk": worst_fk,
        "chart_poses": len(chart_expect),
        "chart_unlocated": unlocated,
        "chart_arc_mismatches": arc_mismatch,
        "chart_samples": samples,
        "chart_worst_fk": worst_chart_fk,
    }
    report["pass"] = (
        count_mismatch == 0 and worst_fk < FK_TOL and unlocated == 0
        and arc_mismatch == 0 and worst_chart_fk < FK_TOL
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
    for f in ("index.html", "app.js"):
        shutil.copyfile(WEB / f, out / f)
    fetch_mujoco_js(out)
    for key in ARMS:
        export_arm(key, args.menagerie, out)
    compile_wasm(out)
    report = check_wasm(out)
    (out / "check.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    if not report["pass"]:
        raise SystemExit("the WebAssembly build disagrees with the Python prebuilts")


if __name__ == "__main__":
    main()
