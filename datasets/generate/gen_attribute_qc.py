"""Generate the course data sets attribute_qc_welds and attribute_qc_panels (attribute control charts).

    python datasets/generate/gen_attribute_qc.py   (from statistics/stats/; writes notebooks/data/)

Two made-up records of a factory's quality inspection, for the p chart and the c chart of notebook 20:

    welds:  on each of 20 days, 250 welds are inspected; each is defective with probability 0.04, except
            on day 14, when a new batch of welding wire raised it to 0.10 (a special cause, stated);
    panels: 32 painted panels; the scratches on a panel are a Poisson count of mean 2.5.

Both are drawn from one random stream: first the 20 days (binomial counts), then the 32 panels.

The seed is not arbitrary: it is the FIRST seed from SEED_SEARCH_START for which the share defective of
the 19 ordinary days lies within SEED_RULE_SD binomial standard errors of 0.04, day 14 is the ONLY day
outside the p chart's 3-sigma limits, no ordinary day is outside the limits computed again without day 14,
the panels' mean lies within SEED_RULE_SD standard errors (sqrt(2.5 / 32)) of 2.5, and no panel is above
the c chart's upper limit (the catalog says so; seed_rule_holds() is the rule, and the data build checks
that no earlier seed meets it). The designs (20 days of 250 welds; 32 panels) are the course's own.

Generated for the course (CC0): not data of any real factory, weld or panel. The same numpy version
regenerates the files byte for byte (tests/test_data.py checks it).
"""

from __future__ import annotations

import csv
import io
import math
import pathlib

import numpy as np

SEED = 20270705  # the first seed from SEED_SEARCH_START that meets the rule of seed_rule_holds()
SEED_SEARCH_START = 20270701
SEED_RULE_SD = 0.5  # standard errors allowed between the draw and the model
DAYS = 20
WELDS_PER_DAY = 250
DEFECT_SHARE = 0.04  # the share of defective welds on an ordinary day
SPECIAL_DAY = 14  # a new batch of welding wire (a special cause)
SPECIAL_SHARE = 0.10
PANELS = 32
SCRATCH_MEAN = 2.5  # scratches per painted panel (Poisson)
SIGMA_LIMITS = 3  # the charts' limits: center +- 3 SD
WELD_HEADER = ("day", "inspected", "defective")
PANEL_HEADER = ("panel", "scratches")

PARAMETERS = {
    "seed": SEED,
    "seed rule": (
        f"the first seed from {SEED_SEARCH_START} for which the {DAYS - 1} ordinary days' share defective "
        f"lies within {SEED_RULE_SD:g} binomial standard errors of {DEFECT_SHARE:g}, day {SPECIAL_DAY} is "
        f"the only day outside the p chart's limits, no ordinary day is outside the limits computed "
        f"without day {SPECIAL_DAY}, the panels' mean lies within {SEED_RULE_SD:g} standard errors "
        f"(sqrt({SCRATCH_MEAN:g} / {PANELS})) of {SCRATCH_MEAN:g}, and no panel is above the c chart's "
        "upper limit"
    ),
    "welds": (f"{DAYS} days, {WELDS_PER_DAY} welds inspected a day; binomial, share defective "
              f"{DEFECT_SHARE:g}, except day {SPECIAL_DAY}: {SPECIAL_SHARE:g} (a new batch of welding wire)"),
    "panels": f"{PANELS} painted panels; scratches Poisson with mean {SCRATCH_MEAN:g} per panel",
    "order": "first the days, then the panels, from one random stream",
}


def draws(seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """The defective welds of the 20 days and the scratches of the 32 panels."""
    rng = np.random.default_rng(seed)
    share = np.full(DAYS, DEFECT_SHARE)
    share[SPECIAL_DAY - 1] = SPECIAL_SHARE
    defective = rng.binomial(WELDS_PER_DAY, share)
    scratches = rng.poisson(SCRATCH_MEAN, PANELS)
    return defective, scratches


def p_limits(defective: np.ndarray) -> tuple[float, float, float]:
    """p-bar and the p chart's limits (a negative lower limit replaced by 0)."""
    pbar = float(defective.sum()) / (defective.size * WELDS_PER_DAY)
    half = SIGMA_LIMITS * math.sqrt(pbar * (1 - pbar) / WELDS_PER_DAY)
    return pbar, max(0.0, pbar - half), pbar + half


def seed_rule_holds(seed: int) -> bool:
    """The rule of the module docstring."""
    defective, scratches = draws(seed)
    others = np.delete(defective, SPECIAL_DAY - 1)
    se = math.sqrt(DEFECT_SHARE * (1 - DEFECT_SHARE) / (WELDS_PER_DAY * others.size))
    if abs(others.mean() / WELDS_PER_DAY - DEFECT_SHARE) > SEED_RULE_SD * se:
        return False
    share = defective / WELDS_PER_DAY
    _, low, high = p_limits(defective)
    if list(np.flatnonzero((share > high) | (share < low)) + 1) != [SPECIAL_DAY]:
        return False
    _, low, high = p_limits(others)
    if ((others / WELDS_PER_DAY > high) | (others / WELDS_PER_DAY < low)).any():
        return False
    cbar = float(scratches.mean())
    if abs(cbar - SCRATCH_MEAN) > SEED_RULE_SD * math.sqrt(SCRATCH_MEAN / PANELS):
        return False
    return bool(not (scratches > cbar + SIGMA_LIMITS * math.sqrt(cbar)).any())


def as_csv(header: tuple, table: list[list[str]]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(table)
    return buffer.getvalue()


def generate() -> dict[str, str]:
    """{file name: text} of the two files."""
    defective, scratches = draws()
    welds = [[str(day), str(WELDS_PER_DAY), str(int(count))] for day, count in enumerate(defective, 1)]
    panels = [[str(panel), str(int(count))] for panel, count in enumerate(scratches, 1)]
    return {"attribute_qc_welds.csv": as_csv(WELD_HEADER, welds),
            "attribute_qc_panels.csv": as_csv(PANEL_HEADER, panels)}


if __name__ == "__main__":
    target = pathlib.Path(__file__).resolve().parents[2] / "notebooks" / "data"
    for name, text in generate().items():
        (target / name).write_text(text, encoding="ascii", newline="\n")
        print(f"wrote {name}")
