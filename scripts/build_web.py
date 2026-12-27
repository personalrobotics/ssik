"""Build the interactive web page in web/ into a static site directory.

    uv run python scripts/build_web.py --out <dir>
    python -m http.server -d <dir> 8000     # then open http://localhost:8000/

The page is two layers, so the viewer can be reused without ssik:

- web/viewer/ and scripts/web_arm.py: a three.js viewer for MuJoCo arms, with
  no ssik code. web_arm.py exports an arm (``arms/<key>/arm.json``, its
  kinematic tree and drawn geoms, and ``arms/<key>/arm.glb``, its meshes
  simplified to 25% and compressed by gltfpack); web/viewer/kinematics.js
  poses it the way MuJoCo would, so the page needs no MuJoCo at runtime.
- web/app.js, web/solver.js and web/ssik_web.cc: the ssik page. ssik_web.cc
  and the generated headers in cpp/gen are compiled with em++ (Emscripten)
  against the pinned Eigen into ``ssik.js`` / ``ssik.wasm``; solver.js wraps
  them; app.js is the page, bundled with three.js and the viewer into
  ``app.js`` by esbuild.

Each arm comes from Menagerie at the pinned commit, and its kinematics must
match the ssik prebuilt's to 1e-9 (see build_live_scenes.check_kinematics), or
it is refused. Its arm.json also carries ssik's tool offset and a home pose.

The build tools (esbuild, gltfpack, three.js) and the page's fonts (Fontsource
packages, OFL) are pinned in web/package.json and installed with ``npm ci``.
The build then checks, under Node:

- ssik in WebAssembly against the Python prebuilts on seeded random targets:
  the same number of solutions per target, every solution on the target to
  1e-9, and (Panda) the same self-motion charts (each one's domain and
  in-limit arcs) to 1e-6;
- web/viewer/kinematics.js against MuJoCo: every drawn geom's world pose to
  1e-9 on seeded random configurations;
- the first-view download (page, bundle, ssik, one arm, fonts) against a gzip
  budget.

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
import web_arm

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
    "ssik_panda_domain",
    "ssik_panda_in_limits",
    "ssik_panda_q",
    "malloc",
    "free",
]
FK_TOL = 1e-9
ARC_TOL = 1e-6
N_CHECK = 20
# Gzipped bytes the page needs before its first interactive frame.
FIRST_VIEW_BUDGET = 600_000
# The page's fonts, self-hosted from the pinned Fontsource packages (latin
# subset, woff2): package -> files. Each package's OFL license ships with them.
FONTS = {
    "instrument-serif": ["latin-400-normal", "latin-400-italic"],
    "inter": ["latin-400-normal", "latin-500-normal"],
    "jetbrains-mono": ["latin-400-normal", "latin-500-normal"],
}


def export_arm(key: str, menagerie: Path, out: Path) -> tuple[mujoco.MjModel, list[int], list[int]]:
    """Write arms/<key>/ for the viewer; return the model, its joints and its drawn geoms.

    Refuses an arm whose Menagerie kinematics differ from the ssik prebuilt's
    (beyond a constant tool offset), or whose base body is not at the world
    origin (ssik targets are in the base frame; the page puts them in the world).
    """
    _, prebuilt, rel, home = ARMS[key]
    m = importlib.import_module(f"ssik.prebuilt.{prebuilt}")
    mfk = scenes.MenagerieFk(menagerie / rel, m.DOF)
    tool = scenes.check_kinematics(m, mfk)
    q = np.array(home)
    if not scenes._in_limits(m, q):
        raise SystemExit(f"{key}: home q is outside the joint limits")
    model = mfk.model
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    base = (data.xpos[mfk.base], data.xmat[mfk.base].reshape(3, 3))
    if np.abs(base[0]).max() > 1e-12 or np.abs(base[1] - np.eye(3)).max() > 1e-12:
        raise SystemExit(f"{key}: the arm's base body is not at the world origin")
    extra = {
        "source": f"MuJoCo Menagerie {rel} @ {MENAGERIE_COMMIT[:7]}",
        "tool": tool.ravel().tolist(),
        "home_q": q.tolist(),
        "home_T": np.asarray(m.fk(q)).ravel().tolist(),
    }
    gltfpack = WEB / "node_modules/.bin/gltfpack"
    drawn = web_arm.export_arm(model, mfk.joints, out / "arms" / key, gltfpack, extra)
    return model, mfk.joints, drawn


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


def check_site(out: Path, kin: dict[str, tuple[mujoco.MjModel, list[int], list[int]]]) -> dict:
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
        cs = arm.self_motion(T).charts
        arcs = [c.in_limits() for c in cs]
        chart_expect.append((T, arcs, [(c.domain, a) for c, a in zip(cs, arcs, strict=True)]))
    cases["kinematics"] = []
    kin_expect = []
    for key, (model, joints, drawn) in kin.items():
        for _ in range(N_CHECK):
            q = rng.uniform(-np.pi, np.pi, len(joints))
            cases["kinematics"].append({"arm": key, "q": q.tolist()})
            kin_expect.append(web_arm.geom_poses(model, joints, drawn, q))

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
    unlocated, arc_mismatch, worst_chart_fk, samples, branch_mismatch = 0, 0, 0.0, 0, 0
    for (T, py_arcs, py_all), g in zip(chart_expect, got["charts"], strict=True):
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
                *(f"fonts/{f.name}" for f in sorted((out / "fonts").glob("*.woff2"))),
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
        "chart_branch_mismatches": branch_mismatch,
        "kinematics_configs": len(kin_expect),
        "kinematics_worst": worst_kin,
        "first_view_gzip_bytes": first_view,
        "first_view_budget": FIRST_VIEW_BUDGET,
    }
    report["pass"] = (
        count_mismatch == 0 and worst_fk < FK_TOL and unlocated == 0
        and arc_mismatch == 0 and worst_chart_fk < FK_TOL and worst_kin < FK_TOL
        and branch_mismatch == 0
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
    copy_fonts(out)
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
