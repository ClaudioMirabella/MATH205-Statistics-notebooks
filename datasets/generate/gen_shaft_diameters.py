"""Generate the course data set shaft_diameters (a turning process: 25 subgroups of 5 shafts).

    python datasets/generate/gen_shaft_diameters.py   (from statistics/stats/; writes notebooks/data/)

Made-up diameters [mm] of shafts turned to the target 25.000 mm (specification 25.000 +- 0.025 mm),
measured in 25 subgroups of 5 consecutive shafts. The model and every parameter are stated here:

    diameter = mean + e,   e ~ N(0, PROCESS_SD^2)        (SD 0.010 mm),
    mean     = TARGET for subgroups 1-18, TARGET + SHIFT after subgroup 18   (a shift of 0.012 mm),

the 125 errors drawn at once from one random stream BEFORE the shift is added (so a later notebook may
change the shift without changing subgroups 1-18, the only ones notebook 11 uses); rounded to 0.001 mm.

The seed is the FIRST seed from SEED_SEARCH_START whose first 90 values (subgroups 1-18) have a mean and
an SD within SEED_RULE_SD standard errors of 25.000 and 0.010 (seed_rule_holds(); the data build checks
that no earlier seed meets it).

Generated for the course (CC0): not measurements of any real shaft. The same numpy version regenerates
the file byte for byte (tests/test_data.py checks it).
"""

from __future__ import annotations

import csv
import io
import math
import pathlib

import numpy as np

SEED = 20270322  # the first seed from SEED_SEARCH_START that meets the rule of seed_rule_holds()
SEED_SEARCH_START = 20270315
SEED_RULE_SD = 0.5  # standard errors allowed between a sample value and the model's value
SUBGROUPS, SUBGROUP_SIZE = 25, 5
IN_CONTROL = 18  # subgroups 1-18 at the target; the shift starts after them
TARGET = 25.000  # mm
PROCESS_SD = 0.010  # mm
SHIFT = 0.012  # mm, after subgroup 18 (used by notebooks 14, 15 and 20)
DIAMETER_DECIMALS = 3
ROUNDING_STEP = f"{10.0 ** -DIAMETER_DECIMALS:.{DIAMETER_DECIMALS}f}"  # "0.001" (mm)
SPEC = 0.025  # mm: the specification is TARGET +- SPEC (notebook 11)
HEADER = ("subgroup", "item", "diameter [mm]")

PARAMETERS = {
    "seed": SEED,
    "seed rule": (
        f"the first seed from {SEED_SEARCH_START} whose first {IN_CONTROL * SUBGROUP_SIZE} values have a "
        f"mean and an SD within {SEED_RULE_SD:g} standard errors of {TARGET:.3f} and {PROCESS_SD:.3f} mm"
    ),
    "subgroups": SUBGROUPS,
    "shafts per subgroup": SUBGROUP_SIZE,
    "process": f"normal, mean {TARGET:.3f} mm, SD {PROCESS_SD:.3f} mm",
    "shift": f"+{SHIFT:.3f} mm from subgroup {IN_CONTROL + 1} on (errors drawn before the shift is added)",
    "rounding": f"to {ROUNDING_STEP} mm",
}


def diameters(seed: int = SEED) -> np.ndarray:
    """The 125 rounded diameters, subgroup by subgroup."""
    rng = np.random.default_rng(seed)
    total = SUBGROUPS * SUBGROUP_SIZE
    errors = rng.normal(0.0, PROCESS_SD, total)
    mean = np.where(np.arange(total) < IN_CONTROL * SUBGROUP_SIZE, TARGET, TARGET + SHIFT)
    return np.round(mean + errors, DIAMETER_DECIMALS)


def seed_rule_holds(seed: int) -> bool:
    """The first 90 values: mean and SD within SEED_RULE_SD standard errors of the model's."""
    x = diameters(seed)[:IN_CONTROL * SUBGROUP_SIZE]
    n = x.size
    return bool(abs(x.mean() - TARGET) <= SEED_RULE_SD * PROCESS_SD / math.sqrt(n)
                and abs(x.std(ddof=1) - PROCESS_SD) <= SEED_RULE_SD * PROCESS_SD / math.sqrt(2 * (n - 1)))


def rows() -> list[list[str]]:
    return [[str(index // SUBGROUP_SIZE + 1), str(index % SUBGROUP_SIZE + 1),
             f"{value:.{DIAMETER_DECIMALS}f}"] for index, value in enumerate(diameters())]


def as_csv(table: list[list[str]]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(HEADER)
    writer.writerows(table)
    return buffer.getvalue()


def generate() -> dict[str, str]:
    """{file name: text} of the file."""
    return {"shaft_diameters.csv": as_csv(rows())}


if __name__ == "__main__":
    target = pathlib.Path(__file__).resolve().parents[2] / "notebooks" / "data"
    for name, text in generate().items():
        (target / name).write_text(text, encoding="ascii", newline="\n")
        print(f"wrote {name}")
