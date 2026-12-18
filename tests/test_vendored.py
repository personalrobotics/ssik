"""Every vendored third-party copy is exactly its script's output (#738, #740).

The script turns the pinned upstream files under third_party/ufca_ik/upstream/
(each checked against its SHA-256) into cpp/include/ssik_cpp/third_party/ufca_ik.hpp
and src/ssik/_vendor/ufca_ik.py. A hand edit of either copy, or of an upstream
file, would make the shipped solver differ from the recorded upstream version
plus the recorded edits; this fails instead. Fix by rerunning the script, or by
changing its edits. Reproduce with ``uv run python scripts/vendor_ufca.py --check`` and
``uv run python scripts/vendor_eigen_real_qz.py --check``. The Eigen RealQZ copy
(cpp/include/ssik_cpp/third_party/eigen_real_qz.hpp) comes the same way from
the pinned Eigen 3.4.0 RealQZ.h under third_party/eigen_real_qz/upstream/.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.mark.parametrize("script", ["vendor_ufca", "vendor_eigen_real_qz"])
def test_vendored_copy_is_the_scripts_output(script: str) -> None:
    spec = importlib.util.spec_from_file_location(script, _SCRIPTS / f"{script}.py")
    assert spec is not None
    assert spec.loader is not None
    vendor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vendor)
    for path, text in vendor.render().items():
        assert path.read_text() == text, f"{path} differs from scripts/{script}.py's output"
