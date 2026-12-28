# Documentation figures

The repository-wide writing conventions are in the
[documentation guide](../documentation.md). This file records the additional rules for
figures.

The SVG files in this directory are both the editable sources and the published
artifacts. They are plain XML, with embedded styles and no external resources, so every
label, position, and colour can be changed in a text editor and reviewed as an ordinary
diff. Visible text uses Palatino, with Palatino Linotype, Book Antiqua, and Georgia as
fallbacks. The SVG `title` and `desc` elements are accessibility metadata, not visible
titles; the owning document's caption gives the figure its context.

Each figure has one owner and answers one question:

| Figure | Owner | Question it answers |
| --- | --- | --- |
| `page.png` | `README.md`, `docs/web.md` | What does the interactive page show? |
| `recovery.svg` | `README.md`, `docs/reliability.md` | What decides whether a solution is found, and whether it is returned? |
| `artifact-pipeline.svg` | `docs/artifacts.md` | What happens once per robot, and what on every call? |
| `solution-sets.svg` | `docs/solutions.md` | What does the number of solutions mean for six- and seven-joint arms? |

Colours have fixed roles, and are always paired with a label or position:

- deep blue: the robot and its description;
- violet: work done once per robot, when a solver is constructed;
- warm amber: numerical computation and the checks applied to it;
- teal: solutions returned to the caller;
- slate: rejected candidates, annotations, and phases.

The interactive page uses its own palette for its postures (blue within the limits, red
outside them, amber in self-collision), defined in `web/app.js`.

## Narrow variants

A wide figure scaled to a phone's width shrinks its text to a few pixels. Each SVG figure
therefore has a narrow variant, `<name>-narrow.svg`, with the same claim, `title`, and
`desc`, drawn 400 units wide so its text renders near its nominal size. The owning
document selects it with a `picture` element:

```html
<picture>
  <source media="(max-width: 600px)" srcset="<path>/<name>-narrow.svg">
  <img alt="..." src="<path>/<name>.svg">
</picture>
```

A host that ignores `picture`, such as PyPI, shows the wide figure. Change a figure and its
variant together, and render both, at the documentation's normal width and at 360 pixels,
before committing. The README refers to figures by absolute
`raw.githubusercontent.com` URLs on `main`, because it is also the PyPI long description,
where relative paths do not resolve; the docs pages use relative paths.

## The page screenshot

`page.png` is the interactive page as it first opens in a 1280 × 800 desktop window: the
Panda at its home target, showing the postures within its joint limits. Reproduce it from
the repository root by building the page, serving it, and running the capture script:

```sh
uv run python scripts/build_web.py --out site
python -m http.server -d site 8801 &
node web/shot.mjs http://127.0.0.1:8801/ docs/figures/page.png
```

The script waits for the first frame and the fonts, hides the solve time (which differs
between runs), and prints the page's caption; it fails on any page error. The committed
image came from ssik `2c26161`, rendered by headless Chrome 159 on macOS 26.6 (Apple
silicon), and its caption read "52 postures here, 8 within the joint limits". Three
captures on that host gave two identical files and a third that differed in one pixel by
one intensity level; another browser or GPU may differ more. The caption's counts must
match.
