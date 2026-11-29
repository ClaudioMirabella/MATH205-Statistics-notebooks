"""Generate the course data set defects_by_shift (400 defects classified by shift and by type).

    python datasets/generate/gen_defects_by_shift.py   (from statistics/stats/; writes notebooks/data/)

A made-up quality record of a factory: the defects found in a month, classified by the shift that made
the part (day, evening, night) and by the type of defect (scratch, dimension, porosity, assembly). The
model and every parameter are stated here, so the "true" answers are known:

    the day shift made 150 defects, the evening 130, the night 120; the types of a shift's defects are a
    multinomial draw with shares (0.40, 0.25, 0.20, 0.15) for day and evening and (0.30, 0.40, 0.15, 0.15)
    for night: the stated association is MORE DIMENSION DEFECTS AT NIGHT.

The file is a long table of 12 rows (one per shift and type); notebook 18 makes the 3 x 4 table.

The seed is not arbitrary: it is the FIRST seed from SEED_SEARCH_START whose three shifts' shares of
dimension defects lie within SEED_RULE_SD binomial standard errors of their model shares, so that
notebook 18 is not distracted by an unusual draw (the catalog says so; seed_rule_holds() is the rule, and
the data build checks that no earlier seed meets it).

Generated for the course (CC0): not data of any real factory. The same numpy version regenerates the
file byte for byte (tests/test_data.py checks it).
"""

from __future__ import annotations

import csv
import io
import math
import pathlib

import numpy as np

SEED = 20270633  # the first seed from SEED_SEARCH_START that meets the rule of seed_rule_holds()
SEED_SEARCH_START = 20270601
SEED_RULE_SD = 0.5  # binomial standard errors allowed between a drawn share and the model's share
SHIFTS = ("day", "evening", "night")
TYPES = ("scratch", "dimension", "porosity", "assembly")
TOTALS = (150, 130, 120)  # defects made by each shift
SHARES = {
    "day": (0.40, 0.25, 0.20, 0.15),
    "evening": (0.40, 0.25, 0.20, 0.15),
    "night": (0.30, 0.40, 0.15, 0.15),
}
RULE_TYPE = TYPES.index("dimension")  # the seed rule looks at the dimension defects
HEADER = ("shift", "defect type", "count")

PARAMETERS = {
    "seed": SEED,
    "seed rule": (
        f"the first seed from {SEED_SEARCH_START} whose three shifts' shares of dimension defects lie within "
        f"{SEED_RULE_SD:g} binomial standard errors of their model shares"
    ),
    "defects of each shift": ", ".join(f"{s} {n}" for s, n in zip(SHIFTS, TOTALS, strict=True)),
    "shares of the types": "; ".join(
        f"{s}: " + ", ".join(f"{t} {p:.2f}" for t, p in zip(TYPES, SHARES[s], strict=True)) for s in SHIFTS
    ),
    "association": "more dimension defects at night (0.40 against 0.25)",
}


def table(seed: int = SEED) -> np.ndarray:
    """The 3 x 4 table of counts (rows: shifts; columns: types)."""
    rng = np.random.default_rng(seed)
    return np.array([rng.multinomial(n, SHARES[s]) for s, n in zip(SHIFTS, TOTALS, strict=True)])


def seed_rule_holds(seed: int) -> bool:
    """Each shift's share of dimension defects within SEED_RULE_SD binomial standard errors."""
    for row, shift, n in zip(table(seed), SHIFTS, TOTALS, strict=True):
        p = SHARES[shift][RULE_TYPE]
        if abs(row[RULE_TYPE] / n - p) > SEED_RULE_SD * math.sqrt(p * (1 - p) / n):
            return False
    return True


def rows() -> list[list[str]]:
    counts = table()
    return [[shift, kind, str(int(counts[i, j]))]
            for i, shift in enumerate(SHIFTS) for j, kind in enumerate(TYPES)]


def as_csv(lines: list[list[str]]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(HEADER)
    writer.writerows(lines)
    return buffer.getvalue()


def generate() -> dict[str, str]:
    """{file name: text} of the file."""
    return {"defects_by_shift.csv": as_csv(rows())}


if __name__ == "__main__":
    target = pathlib.Path(__file__).resolve().parents[2] / "notebooks" / "data"
    for name, text in generate().items():
        (target / name).write_text(text, encoding="ascii", newline="\n")
        print(f"wrote {name}")
