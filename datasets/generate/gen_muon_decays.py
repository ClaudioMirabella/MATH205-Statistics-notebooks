"""Generate the course data set muon_decays (decay times of muons stopped in a detector, idealised).

    python datasets/generate/gen_muon_decays.py   (from statistics/stats/; writes notebooks/data/)

A made-up series of 300 decay times: each muon stops in the detector and decays after an exponential
time with mean MEAN_LIFETIME (2.197 microseconds: the muon's mean lifetime as tabulated by the Particle
Data Group, rounded; a physical constant, cited as such). The times are rounded to 0.001 us. The model is
idealised on purpose: no background, no time window, every decay recorded (notebook 13 shows what a time
window does to the estimate).

The seed is not arbitrary: it is the FIRST seed from SEED_SEARCH_START whose sample mean lies within
SEED_RULE_SD standard errors (MEAN_LIFETIME / sqrt(300)) of MEAN_LIFETIME, so that notebook 13 is not
distracted by an unusual draw (the catalog says so; seed_rule_holds() is the rule, and the data build
checks that no earlier seed meets it).

Generated for the course (CC0): not data of any real detector. The same numpy version regenerates the
file byte for byte (tests/test_data.py checks it).
"""

from __future__ import annotations

import csv
import io
import math
import pathlib

import numpy as np

SEED = 20270511  # the first seed from SEED_SEARCH_START that meets the rule of seed_rule_holds()
SEED_SEARCH_START = 20270510
SEED_RULE_SD = 0.5  # standard errors allowed between the sample mean and the model's mean lifetime
MUONS = 300
MEAN_LIFETIME = 2.197  # us: the muon's mean lifetime (Particle Data Group, rounded)
DECIMALS = 3  # the times are rounded to 0.001 us
HEADER = ("muon", "decay time [us]")

PARAMETERS = {
    "seed": SEED,
    "seed rule": (
        f"the first seed from {SEED_SEARCH_START} whose sample mean lies within {SEED_RULE_SD:g} "
        f"standard errors ({MEAN_LIFETIME:g} / sqrt({MUONS})) of the mean lifetime {MEAN_LIFETIME:g} us"
    ),
    "muons": MUONS,
    "decay time": (f"exponential, mean {MEAN_LIFETIME:g} us (the muon's mean lifetime, Particle Data "
                   f"Group, rounded), rounded to {10.0 ** -DECIMALS:g} us"),
    "idealised": "no background, no time window: every decay is recorded",
}


def times(seed: int = SEED) -> np.ndarray:
    """The 300 decay times, rounded to 0.001 us, in the order they are drawn."""
    rng = np.random.default_rng(seed)
    return np.round(rng.exponential(MEAN_LIFETIME, MUONS), DECIMALS)


def seed_rule_holds(seed: int) -> bool:
    """The sample mean within SEED_RULE_SD standard errors of the mean lifetime."""
    return bool(abs(times(seed).mean() - MEAN_LIFETIME) <= SEED_RULE_SD * MEAN_LIFETIME / math.sqrt(MUONS))


def rows() -> list[list[str]]:
    return [[str(index + 1), f"{value:.{DECIMALS}f}"] for index, value in enumerate(times())]


def as_csv(table: list[list[str]]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(HEADER)
    writer.writerows(table)
    return buffer.getvalue()


def generate() -> dict[str, str]:
    """{file name: text} of the file."""
    return {"muon_decays.csv": as_csv(rows())}


if __name__ == "__main__":
    target = pathlib.Path(__file__).resolve().parents[2] / "notebooks" / "data"
    for name, text in generate().items():
        (target / name).write_text(text, encoding="ascii", newline="\n")
        print(f"wrote {name}")
