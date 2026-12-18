# UFCA (vendored)

ssik's `ikgeo.general_6r` arms solve a regular target with UFCA (#738):
W. Wan and K. Harada, *Unified, fast, and complete algebraic inverse kinematics
for 6R manipulators*, [arXiv:2612.20644](https://arxiv.org/abs/2612.20644).

| | |
|---|---|
| Upstream | https://github.com/wanweiwei07/ufca_ik |
| Version | 0.2.2 |
| Commit | `e37c1f2a452b5648053964272f273ca5e4bb8cd2` |
| License | MIT ([LICENSE](LICENSE)) |

Two upstream files are vendored. Each copy carries the license and lists ssik's
edits in its header:

| Upstream file | ssik copy |
|---|---|
| `ufca_ik/cpp/ufca_ik.cpp` | `cpp/include/ssik_cpp/third_party/ufca_ik.hpp` |
| `ufca_ik/ufca_ik.py` | `src/ssik/_vendor/ufca_ik.py` |

The copies are generated, not edited by hand. The pinned upstream files are
committed under [`upstream/`](upstream/). `scripts/vendor_ufca.py` checks each
one against its SHA-256 and applies the edits. `tests/test_vendor_ufca.py`
fails if either copy differs from the script's output:

```bash
uv run python scripts/vendor_ufca.py --check   # what the test checks
uv run python scripts/vendor_ufca.py           # regenerate the copies
```

To move to a new upstream release:

1. Copy the new `LICENSE`, `ufca_ik/ufca_ik.py` and `ufca_ik/cpp/ufca_ik.cpp`
   into `upstream/`.
2. Update `UPSTREAM_VERSION`, `UPSTREAM_COMMIT` and `PINS` in the script, and
   rerun it. An edit whose upstream line has changed stops the script and names
   the line, so adapt that edit. The edits rely on UFCA internals
   (`solve(..., force16, tally)`, `settle`, `first_set`, and `_solve`/`_kept`
   in Python), which upstream has rewritten before.
3. Rerun the near-singular guard survey,
   `uv run python scripts/survey_ufca_guard.py --out <json>`. It exits 1 if
   a target the shipped threshold keeps on UFCA misses a root. The guard threshold
   `SIGMA_MIN` was measured against 0.2.2, and a new version can miss roots in
   different places.
4. Rerun `uv run python scripts/bench_ufca_triple.py --out <json>`, which
   compares the fixed retained-joint choice with upstream's adaptive one, in
   case the new version changes which choice is better.
5. Rerun the general-6R tests (`tests/test_general_6r_ufca.py`), regenerate the
   native-parity data on both platforms (`scripts/regen_native_parity.py`; for
   Linux, `slow.yml` with `regen=true`), and refresh the benchmark numbers.

The edits leave the mathematics unchanged:

- The C++ file becomes header-only, so ssik's header-only C++ package can
  ship it.
- Both copies fix the set of retained joints once per arm. A solve then
  depends only on the arm and the target, and one robot can be shared across
  threads.
