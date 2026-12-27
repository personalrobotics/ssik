"""Assemble the GitHub Pages site: the interactive page at the root, mkdocs under docs/.

    uv run python scripts/assemble_site.py --web <build_web.py out> --docs <mkdocs out> --out <dir>

The docs used to be the site root, so every old docs URL gets a redirect stub
at its old path that forwards to the same page under docs/, keeping the query
and #fragment. Links from the README, PyPI and papers keep working.

Also, from the docs build:
- ``404.html`` goes to the root, where Pages serves it for any missing path.
- ``objects.inv`` is copied to the root. Other projects' API docs fetch it from
  there to link to ours, and a redirect stub can't stand in for a binary file.

Refuses to write if any docs path would collide with a file of the page. The
output directory must not exist.
"""

from __future__ import annotations

import argparse
import html
import shutil
from pathlib import Path

STUB = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Moved to {target}</title>
<link rel="canonical" href="{target}">
<meta name="robots" content="noindex">
<meta http-equiv="refresh" content="0; url={target}">
<script>location.replace({target_js} + location.search + location.hash);</script>
</head>
<body><p>This page moved to <a href="{target}">{target}</a>.</p></body>
</html>
"""
# Docs files that also stay at the root, copied as they are.
ROOT_COPIES = ("404.html", "objects.inv")


def redirect_stub(page: str) -> str:
    """The stub for the old docs page at <page>/ (relative, so the site can move)."""
    depth = page.count("/") + 1
    target = "../" * depth + f"docs/{page}/"
    return STUB.format(target=html.escape(target), target_js=repr(target))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--web", type=Path, required=True)
    ap.add_argument("--docs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; pass a new directory")
    if not (args.web / "index.html").is_file() or not (args.docs / "index.html").is_file():
        raise SystemExit("--web and --docs must each be a built site with an index.html")

    pages = sorted(
        p.parent.relative_to(args.docs).as_posix()
        for p in args.docs.rglob("index.html")
        if p.parent != args.docs
    )
    taken = {p.name for p in args.web.iterdir()} | {"docs"}
    clashes = sorted(
        {p.split("/")[0] for p in pages} & taken | {name for name in ROOT_COPIES if name in taken}
    )
    if clashes:
        raise SystemExit(f"docs paths collide with the page's files: {clashes}")

    shutil.copytree(args.web, args.out)
    shutil.copytree(args.docs, args.out / "docs")
    for name in ROOT_COPIES:
        shutil.copyfile(args.docs / name, args.out / name)
    for page in pages:
        (args.out / page).mkdir(parents=True, exist_ok=True)
        (args.out / page / "index.html").write_text(redirect_stub(page))
    print(f"{args.out}: page at /, docs at /docs/, {len(pages)} redirect stubs")


if __name__ == "__main__":
    main()
