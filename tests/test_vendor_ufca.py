"""The vendored UFCA copies are exactly scripts/vendor_ufca.py's output (#738).

The script turns the pinned upstream files under third_party/ufca_ik/upstream/
(each checked against its SHA-256) into cpp/include/ssik_cpp/third_party/ufca_ik.hpp
and src/ssik/_vendor/ufca_ik.py. A hand edit of either copy, or of an upstream
file, would make the shipped solver differ from the recorded upstream version
plus the recorded edits; this fails instead. Fix by rerunning the script, or by
changing its edits. Reproduce with ``uv run python scripts/vendor_ufca.py --check``.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "vendor_ufca.py"


def test_vendored_ufca_is_the_scripts_output() -> None:
    spec = importlib.util.spec_from_file_location("vendor_ufca", _SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    vendor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vendor)
    for path, text in vendor.render().items():
        assert path.read_text() == text, f"{path} differs from scripts/vendor_ufca.py's output"
