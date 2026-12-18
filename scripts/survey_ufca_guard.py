"""Measure the near-singular guard of the UFCA general_6r path (#738).

Near a singular configuration UFCA can report a target as regular and still
miss roots, so ``ssik.solvers.ikgeo.general_6r_ufca`` takes its answer only
when it is non-empty and every solution's spatial Jacobian has a smallest
singular value of at least ``SIGMA_MIN``; otherwise Raghavan-Roth (RR) solves
the target. This script is the measurement behind that threshold.

For every ``ikgeo.general_6r`` prebuilt arm and every pose of the native-parity
gate (uniform, near_limit, at_pi, near_singular and pinned; the committed
tests/data/native_parity_poses.json), it solves the target with UFCA alone
(the frozen vendored solver, no guard) and with RR (a tight policy with
refinement, and the default policy; the union of their genuine roots, FK below
1e-9 and distinct by 1e-5 rad, is the oracle). It records UFCA's verdict, the
smallest sigma_min over UFCA's solutions, and every oracle root UFCA misses.

It prints the regular targets where UFCA misses a root, and for each candidate
threshold, how many targets the guard keeps on UFCA (overall and per stratum)
and how many of those miss a root. The shipped SIGMA_MIN must show zero.

    uv run python scripts/survey_ufca_guard.py --out /tmp/ufca_guard_survey.json

The JSON is deterministic (fixed poses, no timing), so a rerun on the same
platform reproduces it byte for byte. It exits 1 if a target the shipped
SIGMA_MIN keeps on UFCA misses a root. Rerun it after a UFCA update
(third_party/ufca_ik/README.md).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

from tests import _native_parity as npar  # noqa: E402

from ssik.core.tolerances import DEFAULT_TOLERANCE_POLICY  # noqa: E402
from ssik.refinement import kinbody_fk_jacobian_batch  # noqa: E402
from ssik.solvers.ikgeo import general_6r  # noqa: E402
from ssik.solvers.ikgeo.general_6r_ufca import SIGMA_MIN, _cached_solver  # noqa: E402

_GENUINE = 1e-9
_SAME = 1e-5
_TIGHT = replace(DEFAULT_TOLERANCE_POLICY, subproblem_numerical=1e-11)
_THRESHOLDS = (1e-6, 1e-5, 1e-4, 3e-4, SIGMA_MIN, 3e-3)


def _dist(a: Any, b: Any) -> float:
    d = (np.asarray(a) - np.asarray(b) + np.pi) % (2.0 * np.pi) - np.pi
    return float(np.max(np.abs(d)))


def _sigma_min(kb: Any, qs: list[np.ndarray]) -> list[float]:
    if not qs:
        return []
    _, jac = kinbody_fk_jacobian_batch(kb, np.array(qs))
    return [float(s) for s in np.linalg.svd(jac, compute_uv=False)[:, -1]]


def survey_arm(arm: str) -> list[dict[str, Any]]:
    m = npar.module(arm)
    kb = m._KB
    ik = _cached_solver(kb)
    rows = []
    for stratum, qs in npar._full_poses(arm).items():
        for i, q in enumerate(qs):
            t = np.asarray(m.fk(q))
            info: dict[str, Any] = {}
            got = [np.asarray(u) for u in ik.ik_frozen(t, info)]
            row: dict[str, Any] = {"arm": arm, "pose": f"{stratum}/{i}"}
            row["regular"] = bool(info["regular"])
            if not row["regular"]:
                rows.append(row)
                continue
            sols = [
                *general_6r.solve(kb, t, _TIGHT, allow_refinement=True, ufca=False)[0],
                *general_6r.solve(kb, t, DEFAULT_TOLERANCE_POLICY, ufca=False)[0],
            ]
            want: list[np.ndarray] = []
            for s in sols:
                qq = np.asarray(s.q)
                if np.linalg.norm(m.fk(qq) - t) < _GENUINE and all(
                    _dist(qq, w) > _SAME for w in want
                ):
                    want.append(qq)
            missed = [w for w in want if all(_dist(w, g) > _SAME for g in got)]
            row["returned"] = len(got)
            row["oracle"] = len(want)
            row["sigma_min_returned"] = min(_sigma_min(kb, got), default=None)
            row["missed_sigma_min"] = _sigma_min(kb, missed)
            rows.append(row)
    return rows


def _kept(row: dict[str, Any], tau: float) -> bool:
    """Whether the guard at ``tau`` takes UFCA's answer for this target."""
    s = row.get("sigma_min_returned")
    return bool(row["regular"]) and row["returned"] > 0 and s is not None and s >= tau


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True, help="where to write the JSON record")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    arms = [a for a in npar.arm_names() if npar.family(a) == "ikgeo.general_6r"]
    with Pool(args.workers) as pool:
        rows = [r for rs in pool.map(survey_arm, arms) for r in rs]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"arms": arms, "rows": rows}, indent=1) + "\n")

    regular = [r for r in rows if r["regular"]]
    misses = [r for r in regular if r["missed_sigma_min"]]
    print(
        f"{len(arms)} arms, {len(rows)} poses, {len(regular)} UFCA-regular, "
        f"{len(misses)} with a missed root"
    )
    for r in misses:
        ret = r["sigma_min_returned"]
        print(
            f"  {r['arm']:20s} {r['pose']:20s} returned {r['returned']} of {r['oracle']}; "
            f"sigma_min returned {'none' if ret is None else f'{ret:.1e}'}, "
            f"missed {[f'{s:.1e}' for s in r['missed_sigma_min']]}"
        )
    by_stratum: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_stratum.setdefault(r["pose"].split("/")[0], []).append(r)
    for tau in _THRESHOLDS:
        kept = [r for r in rows if _kept(r, tau)]
        bad = sum(bool(r["missed_sigma_min"]) for r in kept)
        per = Counter(r["pose"].split("/")[0] for r in kept)
        strata = ", ".join(f"{k} {per[k]}/{len(v)}" for k, v in by_stratum.items())
        mark = "  <- SIGMA_MIN" if tau == SIGMA_MIN else ""
        print(f"tau {tau:.0e}: UFCA {len(kept)}/{len(rows)}, missing a root {bad}; {strata}{mark}")
    shipped_bad = sum(bool(r["missed_sigma_min"]) for r in rows if _kept(r, SIGMA_MIN))
    print(f"wrote {args.out}")
    return 1 if shipped_bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
