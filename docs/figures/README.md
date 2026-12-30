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
| `hero.webp`, `hero.jpg` | `README.md` | What does ssik compute, for which arms, and how fast? |
| `page.png` | `docs/web.md` | What does the interactive page show? |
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
image came from ssik `91e30a5`, rendered by headless Chrome 159 on macOS 26.6 (Apple
silicon), and its caption read "52 postures here, 8 within the joint limits". Three
captures on that host gave identical files; another browser or GPU may differ. The
caption's counts must match.

## The README clip

`hero.webp` is the interactive page in the same 1280 × 800 window, showing each arm in the
picker's order. Each arm's hand traces a figure eight from its home target and back,
while the camera swings 10° each way about the vertical. The 7R arms show their postures
within the joint limits, and the 6R arms show all their branches. A 0.4 s crossfade joins
each arm to the next, including the loop back to the first. `hero.jpg` is the clip's first
frame, which the README shows to readers who prefer reduced motion. The README uses absolute,
commit-pinned asset URLs so the animation works in PR previews and on PyPI; update all three
hero URLs to the new asset commit when regenerating the clip. Reproduce both from
the repository root:

```sh
uv run python scripts/build_web.py --out site
python -m http.server -d site 8801 &
node web/hero.mjs http://127.0.0.1:8801/ frames
uv run python scripts/encode_hero.py frames docs/figures
```

The recorder steps the page through `window.__page` (in `web/app.js`) one frame at a time
at 15 frames per second, so the clip does not depend on how fast the host runs. It fails
on any page error, or if the hand leaves the reach of the joint limits at any frame. The
loops and camera distance are set in `web/hero.mjs`; at the widest point of every loop,
the arm and its ghosts stay clear of the page's text. The encoder needs Pillow and
libwebp's `img2webp`.

The committed clip came from the page at ssik `0a48ad7`, rendered by headless Chrome 159
on macOS 26.6 (Apple silicon), and encoded at 1024 pixels wide and WebP quality 70 into
412 frames (27.5 s, 4.8 MiB). The solve time printed under the tally is measured during the
recording, so a new recording differs there and in the encoder's output bytes.
