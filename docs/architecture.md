# Architecture

## Solver tier catalog

ssik dispatches to one of 14 analytical solvers based on the arm's kinematic topology. The dispatcher (`ssik.core.dispatcher.dispatch`) classifies the chain via topology predicates (`three_consecutive_parallel`, `three_consecutive_intersecting`, `is_srs_7r`, etc.) and picks the highest-tier solver that matches.

| Tier | Solver modules | Typical IK time | Algorithm |
|---|---|---|---|
| 0 — closed-form 6R | `three_parallel`, `spherical_two_parallel`, `spherical_two_intersecting`, `spherical` | ~1 ms | SP1–SP6 composition; one branch per Pieper specialisation |
| 0 — approximate spherical wrist + polish | `spherical_two_parallel_polished` | ~0.04-0.08 ms native | For a 6R arm whose wrist axes miss a common point by at most 1e-4 m (a URDF that writes pi/2 as `1.5708`): `spherical_two_parallel` on the idealized wrist, Newton-polished on the original chain; `general_6r` within a miss-scaled distance of the wrist singularity, or whenever the closed form returns fewer than 8 candidates ([#729](https://github.com/personalrobotics/ssik/issues/729)) |
| 0 — closed-form 7R (SRS) | `seven_r.srs` | ~5 ms full sweep | Singh-Kreutz 1989 parameterised by elbow swivel angle; 8 branches × 16 swivel samples = 128 IKs (vectorised inner loop, [#217](https://github.com/personalrobotics/ssik/issues/217)). Per-candidate FK verify deferred to post-dedup (#246). |
| 0 — approximate SRS + LM polish | `seven_r.srs_polished` | ~13 ms full sweep | Relaxed Singh-Kreutz (small-drift arms) + batched LM polish (batched FK+Jacobian over the candidate set) to machine precision against the original URDF FK |
| 1 — univariate search | `two_parallel`, `two_intersecting` | ~100 ms – 2 s | tan-half-angle reduction + 200-sample search + Newton polish |
| 1 — 7R joint-lock wrapper | `jointlock.seven_r` | ~0.4-0.9 ms native with UFCA per sample ([#738](https://github.com/personalrobotics/ssik/issues/738)); ~5-30 ms tier-0 inner | lock one joint, sweep 16 lock samples; each sample tries UFCA (near-singular guard) and falls back to its inner 6R solver, with Raghavan-Roth pre-baked at codegen for non-Pieper sub-chains |
| 2 — UFCA, then Raghavan–Roth + Manocha–Canny | `ikgeo.general_6r` | ~0.05-0.1 ms native | UFCA (vendored, MIT) for a regular target away from singular configurations; numeric RR resultant with AE-3 leftvar selection otherwise ([#738](https://github.com/personalrobotics/ssik/issues/738)); **production tier-2** |
| 2 — Husty-Pfurner universal fallback | `husty_pfurner.general_6r` | ~25-200 ms | Study-quaternion algebra; perturbation path ([#176](https://github.com/personalrobotics/ssik/issues/176)) handles symmetric-DH singularities; backstops RR on ill-conditioned arms |

## Dispatch flow

1. **Load**: `Manipulator.from_urdf(path, base, ee)` parses the URDF, resolves the kinematic chain between `base` and `ee`, and POE-normalises every joint frame so axes live in the base frame at q=0.

2. **Classify**: `dispatch(kinbody, policy)` evaluates topology predicates in tier order (closed-form first). The first matching predicate determines the solver; ties broken by specialisation ranking (e.g. spherical_two_parallel vs spherical_two_intersecting).

3. **Solve**: `arm.ik(T_target, **kwargs)` looks up the dispatched solver module, filters kwargs by its signature (so `q_seed` is silently ignored on solvers that don't accept it), and calls `solve()`. The result `(list[Solution], is_ls)` flows back unchanged.

4. **(Optional) Refine**: with `allow_refinement=True`, candidates whose algebraic FK closure misses the policy threshold are run through one Levenberg-Marquardt iteration on the spatial Jacobian. Off by default — the analytical path is exact for well-conditioned poses.

## How a solver is picked

`dispatch()` searches from specialized to general representations: a solver is eligible only when its structural assumptions hold, and among eligible solvers ssik prefers the one that avoids unnecessary algebraic complexity. When no convenient Pieper-style geometry exists, dispatch falls through to general algebraic machinery rather than interpreting the geometry as analytically unsolvable. The same classifier runs whether you load a URDF with `Manipulator.from_urdf` or bake an artifact with `ssik build`.

```mermaid
flowchart TD
    START(["T_target<br/>POE-normalized chain"]) --> DOF{"6R or 7R?"}

    %% 7R: concurrent-shoulder closed-form by family, else jointlock
    DOF -->|7R| SH{"shoulder axes<br/>concurrent?<br/>within drift"}
    SH -->|yes| WR{"wrist axes<br/>concurrent?"}
    WR -->|"yes · SRS"| A0["seven_r.srs<br/>+ srs_polished for drift<br/>KUKA iiwa · Kinova Gen3"]:::cf
    WR -->|"no · offset wrist"| A1["seven_r.spherical_shoulder<br/>+ polished for drift<br/>Franka / FR3 · xArm7"]:::cf
    SH -->|no| JL["jointlock.seven_r<br/>lock 1 joint · sweep 16 · inner 6R"]:::fb
    JL --> BUILT{"artifact built?"}
    BUILT -->|"yes · ssik build"| CRR["UFCA per lock sample<br/>cached RR / HP fallback<br/>~0.4–0.9 ms native · Rizon · Kassow"]:::rr
    BUILT -->|"no · from_urdf"| HP["Husty–Pfurner backstop<br/>symmetric-DH safe · slower"]:::fb

    %% 6R: Pieper-class closed-form, else Raghavan–Roth
    DOF -->|6R| P3{"3 parallel axes<br/>at joints 1·2·3?"}
    P3 -->|yes| B0["ikgeo.three_parallel<br/>UR3 / UR5 / UR10"]:::cf
    P3 -->|no| WM{"spherical wrist?<br/>axes 3·4·5 meet"}
    WM -->|yes| B1["ikgeo.spherical_*<br/>shoulder specialisation picks the variant<br/>Puma · Fanuc · IRB120 · xArm6"]:::cf
    WM -->|no| NW{"within 1e-4 m?<br/>e.g. π/2 written 1.5708"}
    NW -->|yes| B5["ikgeo.spherical_two_parallel_polished<br/>closed form on the idealized wrist + polish<br/>RM65 · M1013 · PiPER"]:::cf
    NW -->|no| B4["ikgeo.general_6r<br/>UFCA · Raghavan–Roth + AE-3 near singular<br/>JACO 2 · FANUC CRX"]:::rr

    classDef cf fill:#e8f0f6,stroke:#2f5d7e,color:#17212b;
    classDef rr fill:#fef0dc,stroke:#b45309,color:#17212b;
    classDef fb fill:#edf1f5,stroke:#64748b,color:#17212b;
```

Every solver returns algebraic candidates that pass through one shared tail: an optional Levenberg–Marquardt polish, an empty-result rescue, then limit / seed / truncate finalisation.

```mermaid
flowchart LR
    C["algebraic IK<br/>candidates"] --> R{"allow_refinement<br/>or *_polished solver?"}
    R -->|yes| LM["lm_refine<br/>LM on spatial Jacobian<br/>to FK tolerance"]:::post
    R -->|no| E{"empty<br/>result?"}
    LM --> E
    E -->|"yes · allow_rescue"| RS["T-perturbation<br/>rescue + LM polish"]:::post
    E -->|no| F["finalize_solutions<br/>limits → seed-sort → truncate"]:::post
    RS --> F
    F --> OUT(["list of Solution"])

    classDef post fill:#e3f3f0,stroke:#0f766e,color:#17212b;
```

In the first chart, blue marks closed-form solvers, amber the general algebraic ones, and grey the fallbacks; in the second, teal marks the shared certification tail. The tree folds a few details for readability:

- **Exact vs `_polished`.** The `_polished` 7R solvers cover arms whose shoulder or wrist axes only *nearly* meet (Kinova Gen3's 12 mm / 0.4 mm drift, xArm7's near-concurrent wrist): the exact recipe seeds candidates, then LM polish recovers machine precision against the true FK. Exact solvers require true concurrence; the split is a drift threshold (≤ 40 mm for the SRS family).
- **The three 6R spherical-wrist variants.** `ikgeo.spherical_*` is one of `spherical_two_parallel` (axes 1 ∥ 2: Puma / Fanuc / KUKA KR), `spherical_two_intersecting` (‖p₁‖ ≈ 0, shared shoulder origin: ABB IRB120 / xArm6), or plain `spherical` (generic). All are closed-form; the shoulder geometry picks the tightest-conditioned one.
- **Tier-1 search solvers.** `two_parallel` / `two_intersecting` are importable but never auto-dispatched: Raghavan–Roth handles the same chains 50–200× faster.
- **When `lm_refine` runs.** `_polished` solvers (and the T-perturbation rescue) run it unconditionally as part of their algorithm; every other solver runs it only under `allow_refinement=True`, and only on candidates that miss the FK tolerance.

## Per-arm artifact pipeline (`ssik build`)

For production deployment, `ssik build` emits a self-contained `.py` file per arm:

```
ssik build my_arm.urdf --base base_link --ee tool0
# → my_arm_ik.py
```

The artifact contains:
- The KinBody constants (joint axes, T_left/T_right transforms) inlined as numpy literals
- The dispatch decision baked at build time (no runtime classification)
- For non-Pieper sub-chains: cached Raghavan-Roth symbolic derivations as base85-encoded zlib-compressed pickle blobs (#210 Phase 2 / #220)
- A `solve(T_target, **kwargs)` function with the same signature as `Manipulator.ik()`

Module-init time loads the cached derivations and primes the runtime cache (~5 seconds for typical 7R arms). Every subsequent `solve()` call hits warm-cache speed.

## Algorithmic lineage

ssik's solver code is clean-room from published math. Algorithmic credits (already cited in module docstrings):

- **IK-Geo** (Elias-Wen 2022, [arXiv:2211.05737](https://arxiv.org/abs/2211.05737)) — BSD-3 Rust reference. Source for the SP1-SP6 subproblem family and the spherical-class composition (`spherical_two_parallel`, `spherical_two_intersecting`, `three_parallel`, `spherical`).
- **Raghavan–Roth 1990** + **Manocha–Canny 1994** — non-Pieper 6R via 24×24 companion matrix eigendecomposition. Foundation of `ikgeo.general_6r`.
- **UFCA** (Wan–Harada 2026, [arXiv:2612.20644](https://arxiv.org/abs/2612.20644)) — every isolated 6R solution from a real 16×16 eigenvalue problem. Vendored (MIT, `third_party/ufca_ik/`), not clean-room: `ikgeo.general_6r` solves a regular target with it and keeps Raghavan–Roth for a degenerate or near-singular one ([#738](https://github.com/personalrobotics/ssik/issues/738)).
- **AE-3 leftvar selection** (ssik-original; [#70](https://github.com/personalrobotics/ssik/issues/70)) — pick the spectral parameter that puts pathological joints out of the linearity variable. Drops cond(m_quad) from 3.75e16 → 127 on JACO 2 (14 orders of magnitude).
- **Singh–Kreutz 1989** — closed-form 7R for SRS-class arms. Foundation of `seven_r.srs`.
- **Husty–Pfurner 2007** + **Capco-Manongsong** giac code (Zenodo 3157441, MIT) — universal 6R fallback via Study-quaternion algebra. Foundation of `husty_pfurner.general_6r`.

## Internal modules

```
src/ssik/
├── __init__.py              # public exports (Manipulator, Solution, KinBody, ...)
├── manipulator.py           # the v1.0 entry point
├── _kinbody.py              # KinBody / Joint / Link dataclasses (private impl)
├── _urdf.py                 # urchin → KinBody bridge (private impl)
├── _pencil.py               # numerical pencil eigsolve (private)
├── cli.py                   # `ssik build`, `ssik add-arm`
├── core/                    # dispatch, tolerances, Solution, codegen
├── kinematics/              # POE-FK, POE→DH, predicates, reverse-chain
├── subproblems/             # SP1-SP6 closed-form primitives + _rotation
├── solvers/
│   ├── ikgeo/               # tier-0/1/2 ikgeo family
│   ├── seven_r/             # SRS strict + polished
│   ├── jointlock/           # 7R joint-locking wrapper
│   └── husty_pfurner/       # universal 6R fallback
├── refinement/              # opt-in Newton polish layer
└── codegen/                 # `ssik build` artifact emitter
```

The leading underscore on `_kinbody`, `_urdf`, `_pencil` signals "implementation detail; use `ssik.X` instead". Internal modules are not part of the public API contract.
