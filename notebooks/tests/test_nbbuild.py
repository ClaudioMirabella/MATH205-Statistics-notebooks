"""Tests of plans/nbbuild.py, the builder of the notebooks (code review of 2026-11-28, SF-5; beginner
review, G1 and G2). Run from the notebooks folder:

    python -m pytest tests/test_nbbuild.py
"""

import pathlib
import subprocess
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "plans"))
import nbbuild  # noqa: E402


def test_the_note_goes_under_an_exercises_heading_in_the_middle_of_a_cell():
    text = "The static plot shows x.\n\n## 6. Exercises\n\nFour steps.\n\n**Exercise 1.** Do it."
    noted = nbbuild.with_exercises_note(text)
    assert noted.count(nbbuild.NOTE_START) == 1
    assert noted.index("Four steps.") < noted.index(nbbuild.NOTE_START) < noted.index("**Exercise 1.**")


def test_a_run_only_part_gets_the_short_note():
    noted = nbbuild.with_exercises_note("## 6. Exercises of Part 1 (run only)\n\nFour steps.")
    assert nbbuild.RUN_ONLY_NOTE in noted and nbbuild.EXERCISES_NOTE not in noted


def test_a_heading_without_its_first_paragraph_stops_the_build():
    builder = nbbuild.Builder("99_Test.ipynb")
    builder.cells.append(("markdown", "## 6. Exercises"))
    with pytest.raises(ValueError, match="without the note"):
        builder.build()


def test_the_marker_follows_the_answer_lines_and_their_comments():
    source = "my_a = None   # a\nmy_b = None   # b,\n#               continued\n\nsl.check('a', my_a, 1)"
    lines = nbbuild.with_answer_marker(source).split("\n")
    assert lines[3] == nbbuild.ANSWER_MARKER


def test_an_answer_line_after_other_code_is_refused():
    with pytest.raises(ValueError, match="must start with ALL its lines"):
        nbbuild.with_answer_marker("data = 1\nmy_a = None\n\nsl.check('a', my_a, 1)")


def test_printed_text_is_merged_into_one_block():
    outputs = [{"output_type": "stream", "name": "stdout", "text": "a\n"},
               {"output_type": "stream", "name": "stdout", "text": ["b\n"]},
               {"output_type": "stream", "name": "stderr", "text": "c\n"}]
    merged = nbbuild.merged_streams(outputs)
    assert [o["text"] for o in merged] == ["a\nb\n", "c\n"]


CELLS = (
    "import ipywidgets\nfor k in range(3):\n    print(k, flush=True)\n",
    "ipywidgets.IntSlider(value=1)",
)


def test_building_twice_gives_the_same_bytes(tmp_path):
    pytest.importorskip("nbclient")
    pytest.importorskip("ipywidgets")
    kernels = pytest.importorskip("jupyter_client.kernelspec").KernelSpecManager().find_kernel_specs()
    if "python3" not in kernels:
        pytest.skip("no Python kernel here (the site's build environment)")
    written = []
    for attempt in range(2):
        builder = nbbuild.Builder("99_Test.ipynb")
        builder.target = tmp_path / f"build_{attempt}.ipynb"
        for source in CELLS:
            builder.code(source)
        builder.write(run=True)
        written.append(builder.target.read_bytes())
    assert written[0] == written[1]
    assert b"iopub" not in written[0]                      # no timestamps
    assert CR not in written[0]                           # LF on every system (code review of Block 3, C3)


# Every text file of the course is stored with LF line ends, in the repository and in the working tree, on
# every system (code review of Block 3, C3: `* -text` keeps the bytes as they are, so a CR written by a tool
# would reach a commit). Git-ignored and third-party folders are not looked at.
COURSE = pathlib.Path(__file__).resolve().parent.parent.parent
CR = bytes([13])
TEXT_SUFFIXES = {".py", ".ipynb", ".md", ".json", ".csv", ".txt", ".ini", ".toml", ".yml", ".yaml", ".html",
                 ".css", ".js", ".cfg", ".sh"}
TEXT_NAMES = {".gitignore", ".gitattributes"}
SKIPPED_FOLDERS = {".git", ".venv", "_output", "__pycache__", ".pytest_cache", ".ruff_cache", "node_modules",
                   ".ipynb_checkpoints", ".cache"}       # .cache: the site's build cache (code review C9)


def course_text_files() -> list:
    """The text files of the course folder: git's list (tracked, and untracked but not ignored) when git
    is there, otherwise every file outside the skipped folders."""
    try:
        listed = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                                cwd=COURSE, capture_output=True, check=True).stdout.decode("utf-8")
        paths = [COURSE / name for name in listed.split("\0") if name]
    except (OSError, subprocess.CalledProcessError):
        paths = list(COURSE.rglob("*"))
    return [path for path in paths
            if path.is_file() and not SKIPPED_FOLDERS & set(path.relative_to(COURSE).parts)
            and (path.suffix in TEXT_SUFFIXES or path.name in TEXT_NAMES)]


def test_every_text_file_of_the_course_has_lf_line_ends():
    files = course_text_files()
    assert files, "no text file found"
    with_cr = [str(path.relative_to(COURSE)) for path in files if CR in path.read_bytes()]
    assert not with_cr, f"CR line ends (write with newline=LF): {with_cr}"
