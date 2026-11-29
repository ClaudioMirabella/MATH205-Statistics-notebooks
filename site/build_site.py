"""
Build the MATH 205 student site: the course notebooks and their data, running in the browser (JupyterLite).

    .venv/Scripts/python build_site.py              # -> _output/   (the whole site, static files)
    .venv/Scripts/python build_site.py --no-checks  # skip the tests of statlib and of the data

Copied from the MATH 331 site builder and adapted. What the script guarantees:

* **allow-list**: only the numbered notebooks, statlib.py and the PUBLIC data files of ../notebooks/data
  (with SOURCES.md and catalog.json) are copied; nothing else of the repository can reach the site;
  a data file whose catalog entry is not public stops the build;
* **self-contained**: the Python runtime (Pyodide), the scientific libraries (numpy, scipy, pandas,
  matplotlib) and the slider package are downloaded once into .cache/ and served by the site itself;
  every file is checked against a SHA-256, also when it is taken from the cache: the Pyodide core
  tarball against PYODIDE_CORE_SHA256 (the digest GitHub publishes for the release asset), its packages
  against pyodide-lock.json (inside that tarball), the slider wheels against PIPLITE_WHEELS (the digests
  PyPI publishes); the fall-back to PyPI is switched off, so a browser contacts no third party;
* **same files everywhere**: two cells are added to the copies (a reminder to download your work, and a
  guard that installs the sliders in the browser); in an ordinary Jupyter both do nothing;
* the data are served in files/data/, next to the notebooks, as in the repository: a notebook reads
  data/<name>.csv everywhere;
* a landing page (index.html) lists the notebooks by week and explains the site to the students.

Serve the result with:  python serve_site.py
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import pathlib
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
NOTEBOOKS = HERE.parent / "notebooks"
DATA = NOTEBOOKS / "data"
sys.path.insert(0, str(NOTEBOOKS))
import statlib as guide  # noqa: E402  (the text of the student guide: GUIDE_START, GUIDE_TYPING, ...)

CACHE = HERE / ".cache"
OUTPUT = HERE / "_output"
LANDING = HERE / "landing.html"
REVISIONS = (
    HERE / "revisions.json"
)  # which notebooks were corrected after the students started (see the file)

# --- what goes on the site (the allow-list) ---------------------------------------------------
NOTEBOOK_PATTERN = "[0-9][0-9]*_*.ipynb"
NOTEBOOK_NAME = re.compile(r"\d\d(E?)_\w+\.ipynb")  # 03_Name.ipynb, or 03E_Name.ipynb (optional)
NUMBER_DIGITS = 2  # 03 of 03E
OPTIONAL_LABEL = "Optional."
# The home page follows the calendar of the course (30 sessions, 15 weeks), not the numbers of the files.
# Each entry: heading, then the notebooks by the first part of their file name. A notebook of the plan
# that is not built yet is left out of its week; a name outside the plan stops the build.
READING_ORDER = (
    ("Before you start - how to use the notebooks", ("00",)),
    ("Week 1 - Welcome; the calculus of statistics (Sessions 1-2)", ("02",)),
    ("Week 2 - Probability foundations; describing data (Sessions 3-4)", ("05", "01", "03")),
    ("Week 3 - Pictures of data; counting (Sessions 5-6)", ("04", "05")),
    ("Week 4 - Conditional probability, reliability, Bayes (Sessions 7-8)", ("06", "07")),
    ("Week 5 - Random variables; sums and error propagation (Sessions 9-10)", ("08", "09")),
    ("Week 6 - Discrete distributions (Sessions 11-12)", ("10",)),
    ("Week 7 - Continuous distributions; the normal and the CEP (Sessions 13-14)", ("11",)),
    ("Week 9 - Sampling distributions; estimation (Sessions 17-18)", ("12", "13")),
    ("Week 10 - Confidence intervals (Sessions 19-20)", ("14",)),
    ("Week 11 - Hypothesis tests and power (Sessions 21-22)", ("15",)),
    ("Week 12 - Simple linear regression (Sessions 23-24)", ("16",)),
    ("Week 13 - Correlation; chi-square tests (Sessions 25-26)", ("17", "18")),
    ("Week 14 - One-way ANOVA; control charts (Sessions 27-28)", ("19", "20")),
    # one line per week (the plan check reads the line so): longer than the usual 110 characters
    ("Week 15 - Attribute charts and capability; simulation and the bootstrap (Sessions 29-30)", ("20", "21")),  # noqa: E501
)
PLANNED = {f"{number:02d}" for number in range(22)}  # notebooks 00-21 of the plan
# A notebook used in two weeks (one notebook, two parts): listed again in the later week, with this label
# after its title. Any other number listed twice in READING_ORDER stops the build.
LISTED_TWICE = {"05": "(Part 2: counting)", "20": "(Part 2: attribute charts and capability)"}
UNPLACED_HEADING = "More notebooks"  # anything new that READING_ORDER does not mention yet
EXTRA_FILES = ("statlib.py",)
DATA_FOLDER = "data"
DATA_EXTRA = ("SOURCES.md", "catalog.json")  # the provenance travels with the data
START_HERE = "01_First_Steps_with_Data.ipynb"  # marked on the home page once it exists
START_LABEL = "The first lesson with code (Session 4)."
GUIDE_NOTEBOOK = "00_Index.ipynb"  # the student guide as a notebook; it gets no reminder cell
CORRECTED_NOTE = (
    "This is a new copy, without what you had typed: your earlier copy is still in your browser "
    "(menu File > Open...), under the old name."
)

# --- the Python runtime ---------------------------------------------------------------------------
PYODIDE_VERSION = "314.0.6"  # the version jupyterlite-pyodide-kernel 0.8.7 expects
PYODIDE_CORE = (
    f"https://github.com/pyodide/pyodide/releases/download/{PYODIDE_VERSION}/"
    f"pyodide-core-{PYODIDE_VERSION}.tar.bz2"
)
# the digest of the release asset as published by GitHub (api.github.com .../releases/tags/314.0.6),
# checked on 2026-11-27; the cached copy has the same digest
PYODIDE_CORE_SHA256 = "1016c31e39ce3764d9a418cbb491a392c802c1b86ccc1367f009f5c59bf8f5fd"
PYODIDE_FILES = f"https://cdn.jsdelivr.net/pyodide/v{PYODIDE_VERSION}/full/"
# Packages of the Pyodide distribution the notebooks and the kernel need; their dependencies are
# added from pyodide-lock.json. No SymPy (Decision 7); pandas added (Section 6 of the plan).
PYODIDE_PACKAGES = (
    "numpy",
    "scipy",
    "pandas",
    "matplotlib",
    "ipython",
    "traitlets",
    "micropip",
    "jedi",
)  # jedi (and parso): code completion, asked for by the kernel
# Pure-Python wheels served by the site's own package index (piplite): file name -> SHA-256, as published
# by PyPI (pypi.org/pypi/<name>/<version>/json, checked on 2026-11-27). A wheel in the cache is used only
# if its digest is the one written here (the cache is matched by digest, not by package name).
PIPLITE_WHEELS = {
    "ipywidgets-8.1.9-py3-none-any.whl": "f2b8cbcaae10252b809fbe4d7470db75c09b769a32cbf816d20e5ca6d3c5a79d",
    "jupyterlab_widgets-3.0.17-py3-none-any.whl": (
        "40ac1e9955acf116c4d995d9bfa082d86ad9ec6d91c4f134827cf5e0a5eb75e0"
    ),
    "comm-0.2.3-py3-none-any.whl": "c615d91d75f7f04f095b30d1c1711babd43bdc6419c1be9886a85f2f4e489417",
}

KERNEL_PLUGIN = "@jupyterlite/pyodide-kernel-extension:kernel"
SETUP_MARKER = "import sys"  # the guard goes just before this line of the setup cell

GUARD = [
    "# In the browser version of the course (JupyterLite) the sliders are installed on first use.\n",
    "try:\n",
    "    import ipywidgets  # noqa: F401\n",
    "except ModuleNotFoundError:\n",
    "    import piplite\n",
    '    await piplite.install("ipywidgets")\n',
    "\n",
]
REMINDER = [
    "> **New here?** First run everything: the `>>` button in the bar above, then **Confirm Kernel\n",
    "> Restart**; or the menu **Run > Run All Cells** (the first start takes about a minute). What you\n",
    "> see before that was stored when the notebook was made.  \n",
    "> **Stuck?** Open [00 - Start here](00_Index.ipynb), the guide of the course (five steps, how to\n",
    "> type mathematics, what the red messages mean). Or, after the notebook has run: click `+` in the\n",
    "> bar above, type `sl.guide()` in the new grey box and press Shift+Enter.  \n",
    "> **Your copy.** Your changes are saved only in this browser, on this computer. To keep your work:\n",
    "> **File > Download**.\n",
]
WIDGET_MIME = "application/vnd.jupyter.widget-view+json"
SLIDER_NOTE = (
    "[Sliders appear here after the notebook has run: the >> button at the top, then "
    "Confirm Kernel Restart; or the menu Run > Run All Cells.]\n"
)


# ================================================================================================
LF = "\n"                         # the line end of every staged file, on every system (code review C9)


def log(message: str) -> None:
    print(message, flush=True)


def sha256_of(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(url: str, dest: pathlib.Path, sha256: str) -> pathlib.Path:
    """Download once into the cache; the file (cached or new) must have the SHA-256 given."""
    if dest.exists() and sha256_of(dest) != sha256:
        log(f"  {dest.name} in the cache has another SHA-256: downloaded again")
        dest.unlink()
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        log(f"  download {url}")
        request = urllib.request.Request(url, headers={"User-Agent": "course-site-build"})
        with urllib.request.urlopen(request) as response, open(dest, "wb") as out:
            shutil.copyfileobj(response, out)
    found = sha256_of(dest)
    if found != sha256:
        dest.unlink()
        raise RuntimeError(f"checksum mismatch for {dest.name}: expected {sha256}, found {found}")
    return dest


def pyodide_closure(lock: dict, seeds) -> list[str]:
    """The seeds and everything they depend on, by the names of pyodide-lock.json."""
    packages, todo, seen = lock["packages"], list(seeds), []
    while todo:
        name = todo.pop()
        key = name if name in packages else name.replace("_", "-").lower()
        if key not in packages:
            raise KeyError(f"{name} is not in the Pyodide distribution")
        if key not in seen:
            seen.append(key)
            todo.extend(packages[key].get("depends", []))
    return sorted(seen)


def pyodide_runtime(extra_packages=()) -> pathlib.Path:
    """The Pyodide runtime with only the packages we need, in the cache."""
    root = CACHE / f"pyodide-{PYODIDE_VERSION}"
    runtime = root / "pyodide"
    tarball = fetch(PYODIDE_CORE, CACHE / f"pyodide-core-{PYODIDE_VERSION}.tar.bz2", PYODIDE_CORE_SHA256)
    with tarfile.open(tarball) as tar:  # the lock file is the source of every other digest: from the tarball
        member = next(m for m in tar.getmembers() if m.name.endswith("pyodide-lock.json"))
        packed_lock = tar.extractfile(member).read()
    lock_path = runtime / "pyodide-lock.json"
    if not lock_path.exists() or lock_path.read_bytes() != packed_lock:
        shutil.rmtree(root, ignore_errors=True)
        root.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tarball) as tar:
            tar.extractall(root, filter="data")
    lock = json.loads((runtime / "pyodide-lock.json").read_text(encoding="utf-8"))
    names = pyodide_closure(lock, [*PYODIDE_PACKAGES, *extra_packages])
    for name in names:
        entry = lock["packages"][name]
        fetch(PYODIDE_FILES + entry["file_name"], runtime / entry["file_name"], entry["sha256"])
    log(f"  Pyodide {PYODIDE_VERSION}: {len(names)} packages")
    return runtime


def wheel_spec(file_name: str) -> str:
    """ipywidgets-8.1.9-py3-none-any.whl -> ipywidgets==8.1.9"""
    name, version = file_name.split("-")[:2]
    return f"{name}=={version}"


def piplite_wheels() -> list[pathlib.Path]:
    """The wheels of PIPLITE_WHEELS, each with its SHA-256 (a cached wheel with another one is replaced)."""
    wheels = CACHE / "wheels"
    wheels.mkdir(parents=True, exist_ok=True)
    for path in wheels.glob("*.whl"):
        if PIPLITE_WHEELS.get(path.name) != sha256_of(path):
            log(f"  {path.name}: not a pinned wheel, or another SHA-256: removed from the cache")
            path.unlink()
    missing = [wheel_spec(name) for name in PIPLITE_WHEELS if not (wheels / name).exists()]
    if missing:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "download",
                "--no-deps",
                "--only-binary=:all:",
                "--disable-pip-version-check",
                "--quiet",
                "-d",
                str(wheels),
                *missing,
            ],
            check=True,
        )
    for name, digest in PIPLITE_WHEELS.items():
        path = wheels / name
        if not path.exists() or sha256_of(path) != digest:
            raise RuntimeError(f"{name}: missing after the download, or SHA-256 not {digest}")
    return [wheels / name for name in sorted(PIPLITE_WHEELS)]


# ================================================================================================
# Corrections after the students have started. A browser that has run a notebook keeps its own copy
# under the notebook's file name and shows it instead of the one of the site. A corrected notebook
# is therefore published under a new name, and every link to it is rewritten.
def read_revisions(path: pathlib.Path = REVISIONS) -> dict:
    """{"10": {"revision": 2, "date": "2027-02-03", "note": "..."}}, checked; {} if there is no file."""
    if not path.exists():
        return {}
    entries = json.loads(path.read_text(encoding="utf-8")).get("notebooks", {})
    for prefix, entry in entries.items():
        revision = entry.get("revision")
        if not isinstance(revision, int) or isinstance(revision, bool) or revision < 1:
            raise SystemExit(
                f"{path.name}: the revision of notebook {prefix} must be a whole number, 1 or more"
            )
        if revision > 1 and not (str(entry.get("date", "")).strip() and str(entry.get("note", "")).strip()):
            raise SystemExit(
                f'{path.name}: notebook {prefix} has revision {revision}: say when ("date") and what '
                'changed ("note"), for the students'
            )
    return entries


def published_name(name: str, revisions: dict) -> str:
    """The published file name: 10_Name.ipynb, or 10_Name_r2.ipynb once corrected."""
    revision = revisions.get(number_of(name), {}).get("revision", 1)
    return name if revision == 1 else f"{name[: -len('.ipynb')]}_r{revision}.ipynb"


def with_published_links(nb: dict, names: dict) -> dict:
    """The notebook with its links to other notebooks, "](10_Name.ipynb)", pointing to the published files."""
    changed = {old: new for old, new in names.items() if old != new}
    for cell in nb["cells"]:
        if cell["cell_type"] != "markdown" or not changed:
            continue
        source = "".join(cell["source"])
        for old, new in changed.items():
            source = source.replace(f"]({old})", f"]({new})")
        cell["source"] = source.splitlines(keepends=True)
    return nb


def student_notebook(source: pathlib.Path) -> dict:
    """A copy of a course notebook with the reminder cell and the slider guard."""
    nb = json.loads(source.read_text(encoding="utf-8"))
    cells = nb["cells"]
    code = [c for c in cells if c["cell_type"] == "code"]
    if code:
        setup = code[0]
        lines = (
            setup["source"]
            if isinstance(setup["source"], list)
            else setup["source"].splitlines(keepends=True)
        )
        at = next((k for k, line in enumerate(lines) if line.startswith(SETUP_MARKER)), None)
        if at is None:
            raise ValueError(f"{source.name}: no '{SETUP_MARKER}' line in the first code cell")
        setup["source"] = lines[:at] + GUARD + lines[at:]
        for cell in code:  # a stored slider is only the words "Loading widget..."
            cell["outputs"] = [
                {"output_type": "stream", "name": "stdout", "text": [SLIDER_NOTE]}
                if WIDGET_MIME in output.get("data", {})
                else output
                for output in cell.get("outputs", [])
            ]
        if source.name != GUIDE_NOTEBOOK:
            reminder = {"cell_type": "markdown", "metadata": {}, "source": REMINDER}
            cells.insert(cells.index(setup), reminder)
    return nb


def describe(source: pathlib.Path) -> dict:
    """Title and sessions of a notebook, read from its first cell."""
    nb = json.loads(source.read_text(encoding="utf-8"))
    first = "".join(nb["cells"][0]["source"])
    title = re.search(r"^#\s+(.*)$", first, re.M)
    sessions = re.search(r"Lecture plan:\s*([^.\n]*)", first)
    return {
        "file": source.name,
        "source": source.name,
        "title": title.group(1).strip() if title else source.stem,
        "sessions": sessions.group(1).strip() if sessions else "",
        "correction": None,
    }


BOOK_WORDS = re.compile(r"\b(Ross|Devore)\b")  # no catalog field may name a course book


def public_data_files(data: pathlib.Path = DATA) -> list[pathlib.Path]:
    """The CSV files of data/ with their provenance. The build stops if a file is not public or has no
    entry, or if any catalog entry is not public, has no CSV, has a licence not allowed or names a course
    book (the catalog itself is published with the data)."""
    entries = json.loads((data / "catalog.json").read_text(encoding="utf-8"))["datasets"]
    catalog = {e.get("name"): e for e in entries}
    for entry in entries:
        name = entry.get("name")
        if (
            entry.get("public") is not True
            or entry.get("licence") not in guide.ALLOWED_LICENCES
            or not (data / f"{name}.csv").is_file()
            or BOOK_WORDS.search(json.dumps(entry))
        ):
            raise SystemExit(
                f"catalog.json: entry {name} is not public, has no CSV, has a licence not allowed or names "
                "a course book: the site is not built"
            )
    files = sorted(data.glob("*.csv"))
    for path in files:
        entry = catalog.get(path.stem)
        if (
            entry is None
            or entry.get("public") is not True
            or entry.get("licence") not in guide.ALLOWED_LICENCES
        ):
            raise SystemExit(
                f"data/{path.name} is not a public data set of catalog.json: the site is not built"
            )
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise SystemExit(f"data/{path.name} differs from its catalog entry: rebuild the data")
    return files + [data / name for name in DATA_EXTRA]


def stage_contents() -> tuple[pathlib.Path, list[dict]]:
    stage = CACHE / "stage"
    shutil.rmtree(stage, ignore_errors=True)
    (stage / DATA_FOLDER).mkdir(parents=True)
    listing = []
    sources = course_notebooks()
    revisions = read_revisions()
    unknown = set(revisions) - {source.name.split("_")[0] for source in sources}
    if unknown:
        raise SystemExit(f"{REVISIONS.name} names notebooks that do not exist: {sorted(unknown)}")
    names = {source.name: published_name(source.name, revisions) for source in sources}
    for source in sources:
        copy = with_published_links(student_notebook(source), names)
        (stage / names[source.name]).write_text(json.dumps(copy, indent=1), encoding="utf-8",
                                                newline=LF)        # LF on every system (code review C9)
        entry = revisions.get(source.name.split("_")[0], {})
        listing.append(
            {
                **describe(source),
                "file": names[source.name],
                "correction": entry if entry.get("revision", 1) > 1 else None,
            }
        )
    for name in EXTRA_FILES:
        shutil.copyfile(NOTEBOOKS / name, stage / name)
    data_files = public_data_files()
    for path in data_files:
        shutil.copyfile(path, stage / DATA_FOLDER / path.name)
    staged = sorted(p.relative_to(stage).as_posix() for p in stage.rglob("*") if p.is_file())
    allowed = sorted(
        [d["file"] for d in listing] + list(EXTRA_FILES) + [f"{DATA_FOLDER}/{p.name}" for p in data_files]
    )
    if staged != allowed:  # belt and braces: nothing but the allow-list
        raise RuntimeError(f"unexpected files staged: {set(staged) ^ set(allowed)}")
    return stage, listing


def number_of(name: str) -> str:
    """The number of a notebook file: "03" for 03_Name.ipynb, "03E" for the optional 03E_Name.ipynb."""
    return name.split("_")[0]


def week_number(name: str) -> str:
    """The number that places a notebook in READING_ORDER: an optional 03E goes with 03."""
    return number_of(name)[:NUMBER_DIGITS]


def course_notebooks(folder: pathlib.Path = NOTEBOOKS) -> list[pathlib.Path]:
    """The notebooks that go on the site, in order: 02 before its optional companion 02E.
    Two notebooks with the same number (03_A, 03_B) stop the build: each number is one notebook."""
    found = [p for p in folder.glob(NOTEBOOK_PATTERN) if NOTEBOOK_NAME.fullmatch(p.name)]
    numbers: dict[str, list[str]] = {}
    for path in found:
        numbers.setdefault(number_of(path.name), []).append(path.name)
    twice = {number: names for number, names in numbers.items() if len(names) > 1}
    if twice:
        raise SystemExit(f"two notebooks with the same number: {twice}")
    return sorted(found, key=lambda p: (week_number(p.name), number_of(p.name), p.name))


def landing_page(listing: list[dict]) -> str:
    rows = []
    placed = [prefix for _, prefixes in READING_ORDER for prefix in prefixes]
    unknown = [prefix for prefix in placed if prefix not in PLANNED]
    if unknown:
        raise RuntimeError(f"READING_ORDER names notebooks that are not in the plan: {unknown}")
    repeated = sorted({prefix for prefix in placed if placed.count(prefix) > 1})
    if any(placed.count(prefix) > 2 or prefix not in LISTED_TWICE for prefix in repeated):
        raise RuntimeError(f"READING_ORDER lists notebooks more than once: {repeated} (only those of "
                           f"LISTED_TWICE, {sorted(LISTED_TWICE)}, may appear twice)")
    once = sorted(prefix for prefix in LISTED_TWICE if placed.count(prefix) != 2)
    if once:                                   # a label that would never be shown
        raise RuntimeError(f"LISTED_TWICE names {once}, which READING_ORDER does not list exactly twice")
    numbers = [number_of(item["source"]) for item in listing]
    if len(set(numbers)) != len(numbers):
        raise RuntimeError(f"two notebooks with the same number: {sorted(numbers)}")

    def in_week(prefixes):  # the notebooks of a week, in its order; an optional NNE right after NN
        chosen = [item for item in listing if week_number(item["source"]) in prefixes]
        return sorted(chosen, key=lambda item: (prefixes.index(week_number(item["source"])),
                                                number_of(item["source"])))

    groups = [(heading, in_week(prefixes)) for heading, prefixes in READING_ORDER]
    groups = [(heading, items) for heading, items in groups if items]  # weeks whose notebooks exist
    unplaced = [item for item in listing if week_number(item["source"]) not in placed]
    if unplaced:
        groups.append((UNPLACED_HEADING, unplaced))
    shown: set[str] = set()
    for heading, items in groups:
        rows.append(f'<li class="week">{html.escape(heading)}</li>')
        for item in items:
            number = number_of(item["source"])
            if number in shown and number in LISTED_TWICE:  # the second listing: say which part
                item = {**item, "title": f"{item['title']} {LISTED_TWICE[number]}"}
            shown.add(number)
            rows.append(notebook_row(item))
    page = LANDING.read_text(encoding="utf-8")
    guide_file = next(item["file"] for item in listing if item["source"] == GUIDE_NOTEBOOK)
    page = page.replace("?path=" + GUIDE_NOTEBOOK, "?path=" + guide_file)  # the link of the quick start
    parts = {"NOTEBOOKS": "\n".join(rows), **guide_parts()}
    for name, content in parts.items():
        marker = f"<!--{name}-->"
        if page.count(marker) != 1:
            raise RuntimeError(f"landing.html must contain {marker} exactly once")
        page = page.replace(marker, content)
    return page


def guide_parts() -> dict:
    """The quick start and the three tables of the guide as HTML, from the text of statlib."""

    def text(words: str) -> str:
        return html.escape(words)

    def python(words: str) -> str:  # "np.sqrt(2)   or   x": code, words, code
        pieces = words.split("   ")
        return " ".join(
            f"<code>{text(piece)}</code>" if number % 2 == 0 else text(piece)
            for number, piece in enumerate(pieces)
        )

    def table(header, rows) -> str:
        head = "".join(f"<th>{text(title)}</th>" for title in header)
        body = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>\n" for row in rows)
        return f"<table>\n<tr>{head}</tr>\n{body}</table>"

    steps = "\n".join(
        f"      <li><b>{text(step)}.</b> {text(words)}</li>" for step, words in guide.GUIDE_START
    )
    typing = table(
        ("On paper", "In Python", "The usual mistake"),
        [(text(paper), python(code), text(mistake)) for paper, code, mistake in guide.GUIDE_TYPING],
    )
    errors = table(
        ("The last line of the red message", "What it means", "What to do"),
        [(python(message), text(meaning), text(remedy)) for message, meaning, remedy in guide.GUIDE_ERRORS],
    )
    words = table(
        ("Word", "Meaning"), [(f"<b>{text(word)}</b>", text(meaning)) for word, meaning in guide.GUIDE_WORDS]
    )
    how = "\n".join(
        f"      <li><b>... {text(question)}?</b> {text(answer[:1].upper() + answer[1:])}</li>"
        for question, answer in guide.GUIDE_HOW
    )
    return {
        "QUICK_START": steps,
        "TYPING": typing,
        "TYPING_RULE": text(guide.GUIDE_TYPING_RULE),
        "HOW": how,
        "ERRORS": errors.replace("<td><code>", '<td class="wrap"><code>'),
        "WORDS": words,
    }


def notebook_row(item: dict) -> str:
    """One line of the home page: the title as a link, and a note (sessions, optional, start here)."""
    link = "notebooks/index.html?path=" + item["file"]
    sessions = item["sessions"]
    if NOTEBOOK_NAME.fullmatch(item["file"]).group(1):  # an optional notebook
        note = OPTIONAL_LABEL + " " + sessions[:1].upper() + sessions[1:]
    else:
        note = " ".join(
            part for part in (START_LABEL if item["source"] == START_HERE else "", sessions) if part
        )
    when = f'<span class="when">{html.escape(note)}</span>' if note else ""
    if item["correction"]:
        correction = item["correction"]
        when += (
            '<span class="when corrected">'
            + html.escape(f"Corrected on {correction['date']}: {correction['note']} ")
            + html.escape(CORRECTED_NOTE)
            + "</span>"
        )
    return f'<li><a href="{link}">{html.escape(item["title"])}</a>{when}</li>'


ICON_SIZE = 32  # pixels
ICON_BACKGROUND = (0x00, 0x20, 0x60)  # navy (red, green, blue)
ICON_CURVE = (0xD9, 0x5F, 0x02)  # orange
ICON_SPREAD = 0.18  # the bell curve: exp(-(x - 1/2)^2 / (2 ICON_SPREAD^2)) on 0 <= x <= 1
ICON_LINE = 1.5  # half-width of the drawn curve, in pixels


def favicon() -> bytes:
    """A small icon for the browser tab, drawn here: a bell curve on a navy square.

    Written by hand in the ICO format (one 32-bit image), so the build needs no image library.
    """
    n = ICON_SIZE
    rows = []
    for row in range(n):  # ICO stores the rows from the bottom
        pixels = bytearray()
        for column in range(n):
            x = column / (n - 1) - 0.5
            height = math.exp(-x * x / (2 * ICON_SPREAD**2)) * (n - 4) + 1
            red, green, blue = ICON_CURVE if abs(row - height) <= ICON_LINE else ICON_BACKGROUND
            pixels += bytes((blue, green, red, 0xFF))
        rows.append(bytes(pixels))
    image = b"".join(rows)
    mask = bytes(n * ((n + 31) // 32 * 4))  # nothing transparent
    header = struct.pack("<IiiHHIIiiII", 40, n, 2 * n, 1, 32, 0, len(image) + len(mask), 0, 0, 0, 0)
    data = header + image + mask
    directory = struct.pack("<HHH", 0, 1, 1) + struct.pack("<BBBBHHII", n, n, 0, 0, 1, 32, len(data), 6 + 16)
    return directory + data


def jupyter_lite() -> str:
    exe = pathlib.Path(sys.executable).parent / (
        "jupyter-lite.exe" if sys.platform == "win32" else "jupyter-lite"
    )
    if not exe.exists():
        raise FileNotFoundError("jupyter-lite not found: run this script with the site's .venv")
    return str(exe)


def site_size(root: pathlib.Path) -> float:
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file()) / 1e6


def build(checks: bool = True) -> pathlib.Path:
    if checks:
        log("1. tests of statlib and of the data")
        tests = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(NOTEBOOKS / "tests")],
            cwd=NOTEBOOKS,
        )
        if tests.returncode:
            raise SystemExit("the tests of statlib or of the data fail: the site is not built")
    log("2. student files (allow-list): notebooks, statlib.py, public data")
    stage, listing = stage_contents()
    log("3. Python runtime and packages")
    runtime = pyodide_runtime()
    wheels = piplite_wheels()
    log("4. JupyterLite")
    try:
        if OUTPUT.exists():
            shutil.rmtree(OUTPUT)
    except PermissionError:
        raise SystemExit(
            f"cannot replace {OUTPUT}: a program is using it. Stop the local web server "
            "(serve_site.py) and close any file open from that folder, then build again."
        ) from None
    work = CACHE / "lite"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    command = [jupyter_lite(), "build", "--contents", str(stage), "--output-dir", str(OUTPUT)]
    for wheel in wheels:
        command += ["--piplite-wheels", str(wheel)]
    result = subprocess.run(command, cwd=work, capture_output=True, text=True)
    if result.returncode:
        raise SystemExit("jupyter lite build failed:\n" + (result.stdout + result.stderr)[-3000:])
    log("5. self-contained: runtime served by the site, no fall-back to PyPI")
    shutil.copytree(runtime, OUTPUT / "static" / "pyodide")
    config_path = OUTPUT / "jupyter-lite.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    kernel = config["jupyter-config-data"].setdefault("litePluginSettings", {}).setdefault(KERNEL_PLUGIN, {})
    kernel["pyodideUrl"] = "./static/pyodide/pyodide.mjs"  # the kernel imports Pyodide as a module
    kernel["disablePyPIFallback"] = True
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    log("6. landing page")
    (OUTPUT / "index.html").write_text(landing_page(listing), encoding="utf-8")
    (OUTPUT / "favicon.ico").write_bytes(favicon())
    log(f"-> {OUTPUT}  ({len(listing)} notebooks, {site_size(OUTPUT):.0f} MB)")
    return OUTPUT


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the MATH 205 student site.")
    parser.add_argument("--no-checks", action="store_true", help="skip the tests of statlib and of the data")
    build(checks=not parser.parse_args().no_checks)
