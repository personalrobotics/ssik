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

The copies are generated, not edited by hand. `scripts/vendor_ufca.py` checks
each upstream file against its pinned SHA-256 and applies the edits:

```bash
git clone https://github.com/wanweiwei07/ufca_ik /tmp/ufca_ik
git -C /tmp/ufca_ik checkout e37c1f2a452b5648053964272f273ca5e4bb8cd2
uv run python scripts/vendor_ufca.py /tmp/ufca_ik
git diff --exit-code cpp/include/ssik_cpp/third_party src/ssik/_vendor
```

To move to a new upstream release, update the commit and the hashes in the
script, rerun it, and rerun the `general_6r` tests.

The edits leave the mathematics unchanged:

- The C++ file becomes header-only, so ssik's header-only C++ package can
  ship it.
- Both copies fix the set of retained joints once per arm. A solve then
  depends only on the arm and the target, and one robot can be shared across
  threads.
