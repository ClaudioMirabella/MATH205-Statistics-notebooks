# MATH 205 student site

The course notebooks and their data, running in the browser (JupyterLite): no installation, no account.
Copied from the MATH 331 site and adapted (pandas instead of SymPy, the data folder, the weeks of MATH 205).

| File | What it is |
|---|---|
| `build_site.py` | builds the site into `_output/` from `../notebooks/` (notebooks, `statlib.py`, `data/`) |
| `serve_site.py` | serves `_output/` from this computer (testing, or a classroom without internet) |
| `landing.html` | the home page: list of notebooks by week and the student guide |
| `check_site.py` | runs every notebook of the built site in a headless browser and fails on any error |
| `test_build_site.py` | tests of the home page, the corrections and the data allow-list |
| `requirements-site.txt` | the build tools, pinned |
| `revisions.json` | corrections published after the students have started (see the file) |
| `.venv/`, `.cache/`, `_output/` | created by the steps below; not in git |

## Build

Once:

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-site.txt
```

Every time the notebooks or the data change:

```
.venv\Scripts\python build_site.py
```

The script (1) runs the tests of `statlib` and of the data and stops if one fails; (2) copies **only** the
numbered notebooks, `statlib.py` and the public data files with `SOURCES.md` and `catalog.json` (an
allow-list; a data file that is not public in the catalog, or that differs from its SHA-256, stops the
build); (3) downloads, once, the Python runtime (Pyodide 314.0.6) and the packages the notebooks need
(numpy 2.4.6, scipy 1.18.0, pandas 3.0.2, matplotlib 3.10.8 and their dependencies: 28 packages), checking
each file against its published SHA-256; (4) builds JupyterLite; (5) makes the site self-contained (runtime
and packages served by the site, fall-back to PyPI switched off); (6) writes the home page. Result on
2026-11-27: 128 MB of static files (2 notebooks, 9 data files).

The data are served in `files/data/`, next to the notebooks, exactly as in the repository: a notebook reads
`data/<name>.csv` (through `sl.load("name")`) in the browser, in Jupyter and on GitHub alike.

Stop `serve_site.py` before rebuilding: on Windows a running server keeps the folder locked.

## Try it, and use it in class without internet

```
python serve_site.py            # http://localhost:8000, this computer only
python serve_site.py --lan      # also for the laptops on the same network or hotspot
```

## Publish

The site is online at https://claudiomirabella.github.io/MATH205-Statistics-notebooks/ (repository https://github.com/ClaudioMirabella/MATH205-Statistics-notebooks, first published
2026-11-28 with notebooks 00-15).

The whole site is the folder `_output/`. In the public repository the workflow `.github/workflows/site.yml`
installs `requirements-site.txt` (with numpy, scipy, pandas and matplotlib, so that the library and data
tests run before every build), builds the site and publishes it with GitHub Pages at every push to `main`
(once, in the settings of the repository: *Pages > Source: GitHub Actions*).

## Correct a notebook after the students have started

Give the notebook a higher revision in `revisions.json` and build again (as MATH 331): it is published
under a new name (`..._r2.ipynb`), the links to it are updated, and the home page says what changed.

## Automatic check

```
.venv\Scripts\python check_site.py            # all notebooks, with Microsoft Edge
.venv\Scripts\python check_site.py --browser chrome
```

Every notebook is opened in a fresh browser profile (a first visit), all cells are run by the Python in the
browser, every slider is moved one step with the keyboard, and the check fails if a cell stops with an error, if
a notebook does not finish, if the page asks another host for a file, if a file of the site is missing (for
example a data file), or if a notebook reads a data file that the site does not serve.

## The JupyterLite smoke test (Block 0, 2026-11-27)

Headless Microsoft Edge, Windows 11, served by `serve_site.py`, a fresh profile for each notebook:

| Notebook | Code cells | Plots | Sliders | Run all | Downloaded on the first visit |
|---|---|---|---|---|---|
| 00 Start here | 4 | 1 | 1 (moved) | 12-14 s | 71 MB |
| 03 Center and spread (prototype) | 8 | 2 | 1 (moved) | 11-14 s | 72 MB |

In the browser, notebook 03 printed `numpy 2.4.6 | scipy 1.18.0 | pandas 3.0.2 | matplotlib 3.10.8 |
statlib from /drive | emscripten`, read `data/michelson_1879.csv` with pandas through `sl.load` (100 rows,
units and source printed), drew the histogram and the slider plot, and drew 10^5 samples of size 5 in
0.02 s. The first visit downloads about 71 MB (MATH 331: about 60 MB; pandas adds about 11 MB); later
visits use the browser's cache. "Run all" includes the start of Python and the loading of the packages.

## Block 1 (notebooks 00-07, 2026-11-28)

Headless Microsoft Edge, Windows 11, a fresh profile for each notebook; every slider moved one step (its
plot drawn again, no red message):

| Notebook | Code cells | Plots | Sliders | Run all | First visit |
|---|---|---|---|---|---|
| 00 Start here | 4 | 1 | 1 | 17 s | 59 MB |
| 01 First steps with data | 20 | 3 | 1 | 17 s | 73 MB |
| 02 The calculus you need (run only) | 21 | 10 | 5 | 18 s | 73 MB |
| 03 Center and spread | 17 | 5 | 2 | 16 s | 73 MB |
| 04 Pictures, outliers, scatter | 21 | 11 | 3 | 15 s | 74 MB |
| 05 Probability by simulation | 20 | 9 | 3 | 16 s | 73 MB |
| 06 Conditional probability, reliability | 18 | 6 | 2 | 15 s | 73 MB |
| 07 Bayes: detection and diagnosis | 15 | 5 | 2 | 15 s | 73 MB |

8 of 8 run without errors. Notebook 05 is listed twice on the home page (Week 2, and Week 3 with
"(Part 2: counting)"): `LISTED_TWICE` in `build_site.py`.

After the corrections of the three reviews (2026-11-28) `check_site.py` proves each redraw: a slider
counts as moved only if the value it shows changed (one step to the left from its maximum) and a picture
with other content appeared within 20 s, with no red message. Again 8 of 8, every slider moved:

| Notebook | Code cells | Plots | Sliders | Run all | First visit |
|---|---|---|---|---|---|
| 00 Start here | 4 | 1 | 1 | 14 s | 73 MB |
| 01 First steps with data | 20 | 3 | 1 | 15 s | 73 MB |
| 02 The calculus you need (run only) | 21 | 10 | 5 | 19 s | 73 MB |
| 03 Center and spread | 20 | 5 | 2 | 17 s | 73 MB |
| 04 Pictures, outliers, scatter | 22 | 10 | 3 | 18 s | 74 MB |
| 05 Probability by simulation | 23 | 9 | 3 | 18 s | 73 MB |
| 06 Conditional probability, reliability | 21 | 6 | 2 | 18 s | 73 MB |
| 07 Bayes: detection and diagnosis | 19 | 5 | 2 | 17 s | 73 MB |

(More code cells: the data of an exercise now has its own cell above the answer cell. Fewer plots in 04:
its Exercise 1 draws the histogram only after the answer.)

## Still to check (by the instructor, on real devices)

As for MATH 331: Chrome, Edge, Firefox and Safari; a Windows laptop, a Mac, a Chromebook, a tablet, a
phone; a private window (the browser file system that reads `data/` may be blocked there); a slow
connection; `serve_site.py --lan` with the internet switched off.
