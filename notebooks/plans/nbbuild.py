"""Shared by the make_NN.py scripts: build a MATH 205 notebook from readable cell sources.

Copied from MATH 331 (ode/ode/notebooks/plans/nbbuild.py, read only) and adapted: the cell ids are
nb205-NN-.., the note for beginners points to sl.guide(), and the long lines are wrapped.

    nb = Builder("03_Center_and_Spread.ipynb", __doc__)
    nb.md(r'''...''')          # a text cell
    nb.code(r'''...''')        # a code cell
    nb.main()                  # write and execute (--no-run: write only)

Rules enforced here: plain ASCII sources and plain ASCII file; fixed cell ids, fixed widget ids,
no timestamps and the printed text of a cell in one block (so a rebuild changes only what was edited:
building twice gives the same bytes); the "Before you start" note under every heading "N. Exercises";
in an answer cell the lines my_... = None come first, then the dashed marker; the notebook is executed
and its outputs are stored, as for notebooks 01-07, so the plots can be read without a running kernel.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import textwrap
import uuid

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

NOTEBOOKS = pathlib.Path(__file__).resolve().parent.parent
TIMEOUT_SECONDS = 600
ELLIPSIS = chr(0x2026)          # ipywidgets describes a slider with an ellipsis
LF = "\n"                       # the line end of every file written (LF on every system)


# --- help for a student who has never used a notebook (reviews of 2026-11-17 and 2026-11-28) -------
# Under every heading "N. Exercises" (anywhere in a text cell): what to do before the first answer.
EXERCISES_FOUND = re.compile(r"^## \d+\. Exercises", re.M)
EXERCISES_HEADING = re.compile(r"^## \d+\. Exercises[^\n]*\n\n.+?(?:\n\n|\Z)", re.M | re.S)  # + 1st paragraph
RUN_ONLY_WORDS = "(run only)"   # in the heading of exercises with nothing to type (Part 1 of 05)
NOTE_START = "**Before you start:**"
RUN_ALL_WORDS = ("run the whole notebook (the `>>` button at the top, then *Confirm Kernel Restart*; or the "
                 "menu *Run > Run All Cells*), every time you open it: the exercises use what the cells "
                 "above define.")
EXERCISES_NOTE = (f"{NOTE_START} {RUN_ALL_WORDS} In an answer cell change only the lines above the line that "
                  "starts with `# ----`, then press Shift+Enter. A word or a letter that is an answer is "
                  "typed in quotes: `\"yes\"`, `\"D\"`. If Python does not accept what you type, see \"How "
                  "to type mathematics\" in notebook 00, or click `+` at the top, type "
                  "`sl.guide(\"typing\")` in the new cell and press Shift+Enter.")
RUN_ONLY_NOTE = (f"{NOTE_START} {RUN_ALL_WORDS} There is nothing to type here: do (a), (b) and (d) on paper, "
                 "and run the cell under each exercise to check (b).")
# In an answer cell: where the student's lines end and the checking code begins.
ANSWER_LINE = re.compile(r"my_\w+ = None\s*(#.*)?")      # the whole line
COMMENT_LINE = re.compile(r"\s*#.*")                     # a comment that continues the one above it
ANSWER_MARKER = "# ---- your answers go above this line; the lines below check them (nothing to change) ----"


def with_exercises_note(text: str, run_only: bool = False) -> str:
    """The text of a cell, with the note for beginners after the first paragraph of each "N. Exercises"
    heading (the short note of a run-only part when the notebook or the heading says "(run only)")."""
    pieces, start = [], 0
    for found in EXERCISES_HEADING.finditer(text):
        heading = found.group(0).split("\n", 1)[0]
        note = RUN_ONLY_NOTE if run_only or RUN_ONLY_WORDS in heading else EXERCISES_NOTE
        pieces.append(text[start:found.end()].rstrip("\n") + "\n\n" + note
                      + ("\n\n" if found.end() < len(text) else ""))
        start = found.end()
    return "".join(pieces) + text[start:]


def with_answer_marker(source: str) -> str:
    """The source of a code cell, with a dashed comment after its first lines "my_... = None".

    The lines a student changes come first, all of them: a line "my_... = None" further down (after a
    line of data or code) is refused, because the marker could not say which lines are the student's."""
    lines = source.split("\n")
    count = 0                                            # my_ lines, and comment lines that continue them
    while count < len(lines) and (ANSWER_LINE.fullmatch(lines[count])
                                  or (count and COMMENT_LINE.fullmatch(lines[count]))):
        count += 1
    if any(ANSWER_LINE.fullmatch(line) for line in lines[count:]):
        raise ValueError("an answer cell must start with ALL its lines my_... = None (move the other lines "
                         "to the cell above):\n" + source)
    if count == 0 or not any(line.strip() for line in lines[count:]):
        return source                                    # not an answer cell, or nothing is checked in it
    return "\n".join(lines[:count] + [ANSWER_MARKER] + lines[count:])


WIDGET_STATE = "application/vnd.jupyter.widget-state+json"
WIDGET_VIEW = "application/vnd.jupyter.widget-view+json"
WIDGET_ID = re.compile(r"[0-9a-f]{32}")


def merged_streams(outputs: list) -> list:
    """Consecutive printed outputs of the same stream joined in one (the kernel splits them at random)."""
    merged: list = []
    for output in outputs:
        last = merged[-1] if merged else None
        if (output.get("output_type") == "stream" and last is not None
                and last.get("output_type") == "stream" and last.get("name") == output.get("name")):
            last["text"] = "".join(last["text"]) + "".join(output["text"])
        else:
            merged.append(output)
    return merged


def fixed_widget_ids(nb: nbformat.NotebookNode, prefix: str) -> nbformat.NotebookNode:
    """The random ids of the slider models replaced by ids made from the notebook and their order of first
    appearance (outputs first, then the stored widget state)."""
    state = nb.metadata.get("widgets", {}).get(WIDGET_STATE, {}).get("state", {})
    order: list[str] = []
    for cell in nb.cells:
        for output in cell.get("outputs", []):
            view = output.get("data", {}).get(WIDGET_VIEW)
            if view and view["model_id"] not in order:
                order.append(view["model_id"])
    for key, value in state.items():
        for found in [key, *WIDGET_ID.findall(json.dumps(value))]:
            if found in state and found not in order:
                order.append(found)
    text = nbformat.writes(nb)
    for number, old in enumerate(order):
        text = text.replace(old, uuid.uuid5(uuid.NAMESPACE_URL, f"{prefix}-widget-{number}").hex)
    return nbformat.reads(text, as_version=4)


class Builder:
    def __init__(self, file_name: str, description: str = "", run_only: bool = False):
        self.target = NOTEBOOKS / file_name
        self.run_only = run_only
        self.description = description
        self.cell_id = "nb205-" + file_name.split("_")[0] + "-{:02d}"      # nb205-03-00, ...
        self.cells: list[tuple[str, str]] = []
        self.no_output: set[int] = set()                 # cells whose output is not stored

    def md(self, text: str) -> None:
        self.cells.append(("markdown", with_exercises_note(textwrap.dedent(text).strip("\n"), self.run_only)))

    def code(self, text: str, keep_output: bool = True) -> None:
        """A code cell. ``keep_output=False``: its output is not stored (it would give an answer away)."""
        if not keep_output:
            self.no_output.add(len(self.cells))
        self.cells.append(("code", with_answer_marker(textwrap.dedent(text).strip("\n"))))

    def build(self) -> nbformat.NotebookNode:
        nb = new_notebook()
        nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
        nb.metadata["language_info"] = {"name": "python"}
        for index, (kind, source) in enumerate(self.cells):
            if not source.isascii():
                raise ValueError(f"cell {index} is not plain ASCII")
            if kind == "markdown" and len(EXERCISES_FOUND.findall(source)) != source.count(NOTE_START):
                raise ValueError(f"cell {index}: a heading 'N. Exercises' without the note (its first "
                                 "paragraph is missing?)")
            cell = new_markdown_cell(source) if kind == "markdown" else new_code_cell(source)
            cell["id"] = self.cell_id.format(index)
            nb.cells.append(cell)
        return nb

    def main(self) -> None:
        parser = argparse.ArgumentParser(description=self.description,
                                         formatter_class=argparse.RawDescriptionHelpFormatter)
        parser.add_argument("--no-run", action="store_true", help="write the notebook without executing it")
        args = parser.parse_args()
        self.write(run=not args.no_run)

    def write(self, run: bool = True) -> None:
        """Build the notebook, execute it (``run``) and write it to ``self.target``."""
        nb = self.build()
        if run:
            from nbclient import NotebookClient
            NotebookClient(nb, timeout=TIMEOUT_SECONDS, kernel_name="python3", record_timing=False,
                           resources={"metadata": {"path": str(NOTEBOOKS)}}).execute()
        for index in self.no_output:
            nb.cells[index]["outputs"] = []
            nb.cells[index]["execution_count"] = None
        for cell in nb.cells:
            cell.metadata.pop("execution", None)
            if cell.cell_type == "code":
                cell["outputs"] = merged_streams(cell["outputs"])
            for output in cell.get("outputs", []):
                plain = output.get("data", {}).get("text/plain")
                if plain is not None:
                    output["data"]["text/plain"] = plain.replace(ELLIPSIS, "...")
        nb = fixed_widget_ids(nb, self.cell_id.split("-{")[0])
        nbformat.validate(nb)
        text = nbformat.writes(nb)
        if not text.endswith(LF):
            text += LF                                   # as nbformat.write does
        # LF on every system (code review of Block 3, C3): nbformat.write uses the system's line ends
        self.target.write_text(text, encoding="utf-8", newline=LF)
        if not self.target.read_text(encoding="utf-8").isascii():
            raise ValueError(f"{self.target.name} is not plain ASCII")
        print(f"wrote {self.target.name}: {len(nb.cells)} cells" + (", executed" if run else ""))


SEED_BASE = 20500               # the seed of notebook NN is SEED_BASE + NN (the plan of notebooks 01-07)
# The turning process of shaft_diameters, as its generator states it (gen_shaft_diameters.py; the test
# tests/test_data.py checks that the two agree): notebooks 12-15 type these lines in their cells from here,
# so that one place holds them (code review of Block 3, C10)
SHAFT_TARGET_MM, SHAFT_SD_MM, SHAFT_SHIFT_MM = 25.000, 0.010, 0.012
SHAFT_DECIMALS = 3
SHAFT_PROCESS_LINE = (f"TARGET, PROCESS_SD = {SHAFT_TARGET_MM:.{SHAFT_DECIMALS}f}, "
                      f"{SHAFT_SD_MM:.{SHAFT_DECIMALS}f}             # mm: the process (catalog)")
SHAFT_SHIFT_LINE = (f"SHIFT = {SHAFT_SHIFT_MM:.{SHAFT_DECIMALS}f}                                   "
                    "# mm: the generator's shift from subgroup 19 on (catalog)")
# The course library, with plain words when the browser could not give Python the course files (a private
# window, or a browser that blocks the site's service worker): review of 2026-11-28, G9.
STATLIB_IMPORT = """try:
    import statlib as sl
except ModuleNotFoundError:
    raise SystemExit("The course files could not be reached. Open the site in a normal (not "
                     "private) window of Chrome, Edge or Firefox, reload the page and run everything "
                     "again. (On your own laptop: keep this notebook next to statlib.py.)") from None"""


def setup_code(number: int, imports: str = "") -> str:
    """The setup cell of a notebook: the line `import sys` (the site puts its slider guard before it),
    the tools every notebook loads, statlib as sl, and SEED = SEED_BASE + the notebook's number."""
    extra = ("\n" + imports.strip("\n")) if imports else ""
    return f'''
# --- Setup: run this cell first (it loads the tools) ---------------------------
import sys
import pathlib
sys.path.insert(0, str(pathlib.Path.cwd()))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.stats as stats                                # noqa: F401  (not used in every notebook)
from ipywidgets import FloatSlider, IntSlider, interact    # noqa: F401{extra}

{STATLIB_IMPORT}

SEED = {SEED_BASE + number}                    # the start of the random numbers of this notebook
FIGURE_SIZE = (7.0, 3.4)
plt.rcParams.update({{"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3,
                     "font.size": 11, "legend.fontsize": 9}})
print("ready: numpy", np.__version__, "| pandas", pd.__version__)
'''
