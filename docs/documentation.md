# Documentation guide

ssik's documentation should give a reader the right model of the library before it lists
its interfaces. The README introduces that model and routes the reader onward; the pages
of this site carry the operational and reference detail, each topic in one place. This
guide records the order of ideas, the ownership of each topic, the writing voice, the
visual language, and the checks a documentation change needs.

## Conceptual order

The explanation follows four ideas.

1. **A pose has a set of answers.** Inverse kinematics returns every configuration that
   reaches a pose: finitely many for a six-joint arm, curves of them for a seven-joint
   arm. Choosing one is the application's decision, and it needs the whole set.
2. **Solvability is not recovery.** Exact derivations exist for general arms; whether a
   floating-point solver actually finds every solution depends on its representation.
   ssik constructs solvers for recovery and checks every returned configuration against
   the robot's forward kinematics.
3. **Robot-dependent work happens once.** An artifact holds a robot's specialized solver,
   so a call to `solve()` is purely numerical. Prebuilt arms are artifacts, and
   `ssik build` makes new ones.
4. **The result needs reading.** Windings, sampled self-motion, joint limits, seeds, and
   empty results each change what a list of solutions means.

The README opens with what ssik is, shows the interactive page, then installation and one
complete example a reader can run and change. It then presents the ideas above, an honest
statement of current capabilities, and a table routing each task to its document. A new
README section should strengthen that sequence rather than interrupt it; reference
material belongs on a page of this site.

## Document ownership

Each explanation has one owner. Other documents summarize only what their readers need
and link to the owner for the rest.

| Document | Owns |
| --- | --- |
| `README.md` | The argument, the first example, the supported arms by class, current capabilities, and routing. It is also the PyPI long description |
| `docs/quickstart.md` | A first session: install, a prebuilt arm, trajectory tracking, an empty result, a first build |
| `docs/artifacts.md` | The artifact model, the prebuilt arms and their provenance, and when and how to run `ssik build` |
| `docs/setting_up_your_robot.md` | Preparing a URDF: links, tools, calibration, and verifying the build |
| `docs/solutions.md` | What `solve()` returns: counts, limits, seeds, windings, self-motion charts, and `explain=True` |
| `docs/tuning.md` | `TolerancePolicy`, `fk_residual`, `ssik.postprocess`, and the native backend |
| `docs/teleop.md` | Driving an arm from a device with `ssik.Tracker` and `ssik.teleop` |
| `docs/cpp.md` | Using the solvers from C++; `cpp/README.md` owns the detail |
| `docs/web.md` | What the interactive page shows, what runs in the browser, and how it is checked |
| `docs/api.md` | Normative behaviour of the public API |
| `docs/architecture.md` | The solver tiers, dispatch, the build pipeline, lineage, and internal modules |
| `docs/reliability.md` | Solvability against recovery, FK certification, conditioning, and how recovery is tested |
| `docs/comparison.md` | The measured comparison with EAIK, how to read it, and related libraries |
| `docs/arm_coverage.md` | Per-arm fixtures, speeds, FK floors, and fixture provenance |
| `docs/specs/` | Derivations and investigations behind individual solvers |
| `docs/adr/` | The reasons for durable design choices |
| `docs/figures/README.md` | Figure sources, colour roles, ownership, and how to reproduce the screenshot |
| `web/README.md` | The files of the interactive page and how to reuse its viewer |

Tables of arms are generated from `src/ssik/prebuilt/MANIFEST.toml` by
`scripts/regen_docs.py`, which CI runs with `--check`. Edit the manifest and regenerate;
do not edit inside an `AUTOGEN` region by hand.

## Writing voice

The prose should be measured, technical, and explanatory. Begin with the problem or
physical situation, state the principle, then introduce the interface that realizes it.
A reader should understand why an option exists before learning its parameters.

Use direct section names such as "Joints that can turn more than once" or "How a solver
is picked". Avoid slogans, repeated antitheses, and promotional claims. State the
tradeoff where one exists: a solver that is faster on a structured arm, or a numerical
library that is the better choice when one nearby configuration is enough. Describe
ssik's contribution as a careful realization of established mathematics, not as a
replacement for it, and credit the methods it builds on.

Use ssik's terms consistently:

- a **branch** is one continuous family of solutions; for a six-joint arm it is a single
  configuration;
- a **winding** is the same posture at a joint coordinate a full turn away;
- a **chart** is a parameterized branch of a seven-joint arm's self-motion;
- a solution is **certified** when its forward kinematics reproduce the target within
  tolerance;
- an **artifact** is a built solver for one robot; a **prebuilt** is an artifact shipped
  in the wheel.

## Figures

A figure should answer one technical question that prose would make hard to hold in mind.
It should not repeat its paragraph or decorate a section. Structured figures are plain
SVG under `docs/figures/`, written by hand or by a short one-off script, and committed as
the source. Each has an accessible `title` and `desc` and a narrow variant for phones.
Colours have fixed roles. The rules, the ownership of each figure, and the reproduction
of the page screenshot are in the [figure guide](figures/README.md).

Diagrams that are naturally trees, such as the dispatch chart in
[Architecture](architecture.md#how-a-solver-is-picked), may stay in Mermaid, using the
same colour roles.

## Current and planned behaviour

Distinguish implemented behaviour from planned work, and say which arms or solver
families a claim covers. An issue number may identify a current limitation, but the
sentence should make sense without following it; remove the reference when the
limitation is resolved. Numbers in prose (speeds, residuals, counts) should come from a
generated table or a named measurement, so they can be reproduced.

## Verification

A documentation change is complete when what a reader sees and what a reader runs have
both been checked.

- Run every changed runnable example the way its reader would. The scripts in
  `examples/` run in CI against the built wheel; run the README's example by hand from an
  installed wheel.
- Run `uv run python scripts/regen_docs.py --check` and
  `uv run --group docs python -m mkdocs build --strict`.
- Resolve every relative link and anchor in the README and the docs.
- Render each changed SVG at the documentation's normal width and at 360 pixels, and
  check alignment, clipping, overlap, and legibility in both.
- Check the README on GitHub at desktop and narrow widths. Before a release, check its
  long description on PyPI as well.

The last check is a question: does the document help a new reader form the right model
of ssik without reading every reference page?
