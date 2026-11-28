"""Generate the course data set photon_counts (a photon-counting camera: empty sky and a faint star).

    python datasets/generate/gen_photon_counts.py   (from statistics/stats/; writes notebooks/data/)

A made-up series of 1-s exposures of a photon-counting camera: 200 exposures of empty sky, then 200
with a faint star in the aperture. The model and every parameter are stated here, so the "true" answers
are known:

    sky exposure     = a Poisson count of mean SKY_RATE      (4 photons per 1-s exposure),
    star exposure    = a Poisson count of mean STAR_SKY_RATE (10: the star's 6 plus the sky's 4),

drawn in that order from one random stream (all sky counts, then all star counts).

The seed is not arbitrary: it is the FIRST seed from SEED_SEARCH_START whose two sample means lie within
SEED_RULE_SD standard errors (sqrt(rate / 200)) of 4 and 10, so that notebook 10 is not distracted by an
unusual draw (the catalog says so; seed_rule_holds() is the rule, and the data build checks that no
earlier seed meets it).

Generated for the course (CC0): not data of any real camera or star. The same numpy version regenerates
the file byte for byte (tests/test_data.py checks it).
"""

from __future__ import annotations

import csv
import io
import math
import pathlib

import numpy as np

SEED = 20270307  # the first seed from SEED_SEARCH_START that meets the rule of seed_rule_holds()
SEED_SEARCH_START = 20270301
SEED_RULE_SD = 0.5  # standard errors allowed between a sample mean and the model's rate
EXPOSURES = 200  # exposures of each kind
SKY_RATE = 4.0  # photons per 1-s exposure of empty sky
STAR_SKY_RATE = 10.0  # photons per 1-s exposure with the star (star 6 + sky 4)
TARGETS = ("sky", "star")
HEADER = ("exposure", "target", "counts [photons]")

PARAMETERS = {
    "seed": SEED,
    "seed rule": (
        f"the first seed from {SEED_SEARCH_START} whose two sample means lie within {SEED_RULE_SD:g} "
        f"standard errors (sqrt(rate / {EXPOSURES})) of the rates {SKY_RATE:g} and {STAR_SKY_RATE:g}"
    ),
    "exposures of each target": EXPOSURES,
    "sky": f"Poisson, mean {SKY_RATE:g} photons per 1-s exposure",
    "star": (f"Poisson, mean {STAR_SKY_RATE:g} photons per 1-s exposure "
             f"(star {STAR_SKY_RATE - SKY_RATE:g} + sky)"),
}


def counts(seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """The sky counts and the star counts (200 each), in the order they are drawn."""
    rng = np.random.default_rng(seed)
    sky = rng.poisson(SKY_RATE, EXPOSURES)
    star = rng.poisson(STAR_SKY_RATE, EXPOSURES)
    return sky, star


def seed_rule_holds(seed: int) -> bool:
    """Both sample means within SEED_RULE_SD standard errors of their rates."""
    for values, rate in zip(counts(seed), (SKY_RATE, STAR_SKY_RATE), strict=True):
        if abs(values.mean() - rate) > SEED_RULE_SD * math.sqrt(rate / EXPOSURES):
            return False
    return True


def rows() -> list[list[str]]:
    sky, star = counts()
    return [[str(index + 1), TARGETS[index // EXPOSURES], str(int(value))]
            for index, value in enumerate(np.concatenate([sky, star]))]


def as_csv(table: list[list[str]]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(HEADER)
    writer.writerows(table)
    return buffer.getvalue()


def generate() -> dict[str, str]:
    """{file name: text} of the file."""
    return {"photon_counts.csv": as_csv(rows())}


if __name__ == "__main__":
    target = pathlib.Path(__file__).resolve().parents[2] / "notebooks" / "data"
    for name, text in generate().items():
        (target / name).write_text(text, encoding="ascii", newline="\n")
        print(f"wrote {name}")
