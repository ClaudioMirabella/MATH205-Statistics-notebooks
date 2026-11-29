"""Generate the course data set machining_processes (surface roughness of parts from three processes).

    python datasets/generate/gen_machining_processes.py   (from statistics/stats/; writes notebooks/data/)

A made-up comparison of three machining processes, A, B and C: the surface roughness Ra of 10 parts from
each, measured in micrometres. The model and every parameter are stated here, so the "true" answers are
known:

    roughness of a part of process A, B, C = a normal value with mean 1.60, 1.50, 1.85 um and the same
    SD 0.20 um (one-way ANOVA's model: equal variances), rounded to 0.01 um,

drawn in the order A, B, C from one random stream.

The seed is not arbitrary: it is the FIRST seed from SEED_SEARCH_START whose three group means lie within
SEED_RULE_SD standard errors (SD / sqrt(10)) of the model's means AND whose pooled SD lies within
SEED_RULE_SD standard errors (SD / sqrt(2 x 27)) of the model's SD, so that notebook 19 is not distracted
by an unusual draw (the catalog says so; seed_rule_holds() is the rule, and the data build checks that no
earlier seed meets it).

Generated for the course (CC0): not data of any real machine or workshop. The same numpy version
regenerates the file byte for byte (tests/test_data.py checks it).
"""

from __future__ import annotations

import csv
import io
import math
import pathlib

import numpy as np

SEED = 20270641  # the first seed from SEED_SEARCH_START that meets the rule of seed_rule_holds()
SEED_SEARCH_START = 20270615
SEED_RULE_SD = 0.5  # standard errors allowed between the draw and the model
PROCESSES = ("A", "B", "C")
MEANS_UM = (1.60, 1.50, 1.85)  # um: the mean roughness Ra of each process
SD_UM = 0.20  # um: the same SD for the three processes
PARTS = 10  # parts measured from each process
DECIMALS = 2  # Ra rounded to 0.01 um
HEADER = ("process", "part", "roughness Ra [um]")

PARAMETERS = {
    "seed": SEED,
    "seed rule": (
        f"the first seed from {SEED_SEARCH_START} whose three group means lie within {SEED_RULE_SD:g} "
        f"standard errors ({SD_UM:g} / sqrt({PARTS})) of the model's means and whose pooled SD lies within "
        f"{SEED_RULE_SD:g} standard errors ({SD_UM:g} / sqrt(2 x {len(PROCESSES) * (PARTS - 1)})) of "
        f"{SD_UM:g} um"
    ),
    "parts of each process": PARTS,
    "roughness": (
        ", ".join(f"{name}: normal, mean {mean:.2f} um"
                  for name, mean in zip(PROCESSES, MEANS_UM, strict=True))
        + f"; SD {SD_UM:g} um for all three; rounded to {10.0 ** -DECIMALS:g} um"
    ),
}


def groups(seed: int = SEED) -> list[np.ndarray]:
    """The roughness of the 10 parts of A, B and C, in the order they are drawn."""
    rng = np.random.default_rng(seed)
    return [np.round(rng.normal(mean, SD_UM, PARTS), DECIMALS) for mean in MEANS_UM]


def seed_rule_holds(seed: int) -> bool:
    """The three means and the pooled SD within SEED_RULE_SD standard errors of the model."""
    drawn = groups(seed)
    se_mean = SD_UM / math.sqrt(PARTS)
    if any(abs(g.mean() - mean) > SEED_RULE_SD * se_mean for g, mean in zip(drawn, MEANS_UM, strict=True)):
        return False
    pooled = math.sqrt(float(np.mean([g.var(ddof=1) for g in drawn])))
    return bool(abs(pooled - SD_UM) <= SEED_RULE_SD * SD_UM / math.sqrt(2 * len(drawn) * (PARTS - 1)))


def rows() -> list[list[str]]:
    return [[name, str(part), f"{value:.{DECIMALS}f}"]
            for name, values in zip(PROCESSES, groups(), strict=True)
            for part, value in enumerate(values, 1)]


def as_csv(table: list[list[str]]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(HEADER)
    writer.writerows(table)
    return buffer.getvalue()


def generate() -> dict[str, str]:
    """{file name: text} of the file."""
    return {"machining_processes.csv": as_csv(rows())}


if __name__ == "__main__":
    target = pathlib.Path(__file__).resolve().parents[2] / "notebooks" / "data"
    for name, text in generate().items():
        (target / name).write_text(text, encoding="ascii", newline="\n")
        print(f"wrote {name}")
