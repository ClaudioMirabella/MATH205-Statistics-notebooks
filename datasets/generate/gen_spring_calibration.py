"""Generate the course data set spring_calibration (a spring balance calibrated with known loads).

    python datasets/generate/gen_spring_calibration.py   (from statistics/stats/; writes notebooks/data/)

A made-up calibration of a spring: ten known loads, 0.5, 1.0, ..., 5.0 N, each hung twice in a row, and
the extension of the spring read on a ruler to 0.1 mm. The model and every parameter are stated here, so
the "true" answers are known:

    extension = OFFSET + RATE x load + a normal reading error of SD READING_SD,

with OFFSET = 1.5 mm (the pointer's zero offset), RATE = 4.8 mm per N (a spring of 1000 / 4.8 = 208.33
N/m: Hooke's law) and READING_SD = 0.3 mm; the extensions are rounded to 0.1 mm. The maker's nominal rate
of 5.0 mm per N (200 N/m) is NOT the model: notebook 16 tests it.

The seed is not arbitrary: it is the FIRST seed from SEED_SEARCH_START whose fitted slope lies within
SEED_RULE_SD standard errors (READING_SD / sqrt(Sxx)) of RATE and whose residual SD lies within
SEED_RULE_SD standard errors (READING_SD / sqrt(2 (n - 2))) of READING_SD, so that notebook 16 is not
distracted by an unusual draw (the catalog says so; seed_rule_holds() is the rule, and the data build
checks that no earlier seed meets it).

Generated for the course (CC0): not data of any real spring or balance. The same numpy version
regenerates the file byte for byte (tests/test_data.py checks it).
"""

from __future__ import annotations

import csv
import io
import math
import pathlib

import numpy as np

SEED = 20270528  # the first seed from SEED_SEARCH_START that meets the rule of seed_rule_holds()
SEED_SEARCH_START = 20270523
SEED_RULE_SD = 0.5  # standard errors allowed between the fit and the model
LOAD_STEP_N = 0.5  # N: the loads 0.5, 1.0, ..., 5.0
LOADS = 10
REPEATS = 2  # each load hung twice in a row
OFFSET_MM = 1.5  # mm: the pointer's zero offset
RATE_MM_PER_N = 4.8  # mm per N (Hooke's law: a spring of 208.33 N/m)
READING_SD_MM = 0.3  # mm: the SD of one reading
DECIMALS = 1  # the extensions are read to 0.1 mm (the loads are written with one decimal too)
MM_PER_M = 1000.0
FIT_TERMS = 2  # a straight line has two coefficients: n - 2 degrees of freedom for the residual SD
HEADER = ("reading", "load [N]", "extension [mm]")

PARAMETERS = {
    "seed": SEED,
    "seed rule": (
        f"the first seed from {SEED_SEARCH_START} whose fitted slope lies within {SEED_RULE_SD:g} standard "
        f"errors ({READING_SD_MM:g} / sqrt(Sxx)) of {RATE_MM_PER_N:g} mm per N and whose residual SD lies "
        f"within {SEED_RULE_SD:g} standard errors ({READING_SD_MM:g} / sqrt(2 (n - 2))) of "
        f"{READING_SD_MM:g} mm"
    ),
    "loads": (f"{LOAD_STEP_N:g}, {2 * LOAD_STEP_N:g}, ..., {LOADS * LOAD_STEP_N:g} N, each {REPEATS} "
              "times in a row"),
    "extension": (f"{OFFSET_MM:g} + {RATE_MM_PER_N:g} x load + normal error with SD {READING_SD_MM:g} mm, "
                  f"rounded to {10.0 ** -DECIMALS:g} mm"),
    "spring": (f"{RATE_MM_PER_N:g} mm per N, that is {MM_PER_M / RATE_MM_PER_N:.2f} N/m; zero offset "
               f"{OFFSET_MM:g} mm"),
}


def loads() -> np.ndarray:
    """The 20 loads in N, in the order they were hung."""
    return np.repeat(np.round(LOAD_STEP_N * np.arange(1, LOADS + 1), DECIMALS), REPEATS)


def extensions(seed: int = SEED) -> np.ndarray:
    """The 20 extensions in mm, rounded to 0.1 mm, in the order of the loads."""
    rng = np.random.default_rng(seed)
    x = loads()
    return np.round(OFFSET_MM + RATE_MM_PER_N * x + rng.normal(0.0, READING_SD_MM, x.size), DECIMALS)


def seed_rule_holds(seed: int) -> bool:
    """The fitted slope and the residual SD both within SEED_RULE_SD standard errors of the model."""
    x, y = loads(), extensions(seed)
    sxx = float(((x - x.mean()) ** 2).sum())
    b1 = float(((x - x.mean()) * (y - y.mean())).sum()) / sxx
    b0 = y.mean() - b1 * x.mean()
    s = math.sqrt(float(((y - b0 - b1 * x) ** 2).sum()) / (x.size - FIT_TERMS))
    slope_ok = abs(b1 - RATE_MM_PER_N) <= SEED_RULE_SD * READING_SD_MM / math.sqrt(sxx)
    sd_ok = abs(s - READING_SD_MM) <= SEED_RULE_SD * READING_SD_MM / math.sqrt(2 * (x.size - FIT_TERMS))
    return bool(slope_ok and sd_ok)


def rows() -> list[list[str]]:
    return [[str(index + 1), f"{load:.{DECIMALS}f}", f"{value:.{DECIMALS}f}"]
            for index, (load, value) in enumerate(zip(loads(), extensions(), strict=True))]


def as_csv(table: list[list[str]]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(HEADER)
    writer.writerows(table)
    return buffer.getvalue()


def generate() -> dict[str, str]:
    """{file name: text} of the file."""
    return {"spring_calibration.csv": as_csv(rows())}


if __name__ == "__main__":
    target = pathlib.Path(__file__).resolve().parents[2] / "notebooks" / "data"
    for name, text in generate().items():
        (target / name).write_text(text, encoding="ascii", newline="\n")
        print(f"wrote {name}")
