"""Generate the course data set pendulum_lab (and its raw version with planted problems).

    python datasets/generate/gen_pendulum_lab.py        (from statistics/stats/; writes notebooks/data/)

A made-up laboratory session: three operators time 10 swings of a simple pendulum, twice, at eight
lengths. The model and every parameter are stated here, so the "true" answer is known:

    period of 10 swings = SWINGS * 2 pi sqrt(L / g) + delay of the operator + timing error,

with g = 9.81 m/s^2, a timing error that is normal with standard deviation TIMING_SD_S, operator C
stopping the watch late by OPERATOR_DELAY_S["C"] on average (a systematic error to be found), and
the stopwatch reading to 0.01 s. Small swings: the amplitude correction is neglected.

The raw file has, on purpose, the problems that notebook 01 teaches to find and log: decimal commas,
a missing value written "n/a", a unit written in a cell, a length typed in centimetres among metres,
and a time with a wrong sign. Both files are CC0 (generated for the course). The same numpy version
regenerates them byte for byte (tests/test_data.py checks it).
"""

from __future__ import annotations

import csv
import io
import pathlib

import numpy as np

SEED = 20270205  # fixed: the data set is reproducible
G = 9.81  # m/s^2, the course value
LENGTHS_M = (0.20, 0.35, 0.50, 0.65, 0.80, 0.95, 1.10, 1.25)
OPERATORS = ("A", "B", "C")
REPEATS = 2  # each operator times each length twice
SWINGS = 10
TIMING_SD_S = 0.10  # s, the spread of one timing (reaction at start and stop)
OPERATOR_DELAY_S = {"A": 0.0, "B": 0.0, "C": 0.12}  # s, a late stop of operator C
STOPWATCH_DECIMALS = 2  # the watch reads 0.01 s
LENGTH_DECIMALS = 3  # lengths written in m to the millimetre
CM_PER_M = 100

HEADER = ("trial", "operator", "length [m]", "period of 10 swings [s]")
# The planted problems of the raw file: (problem, how many)
DECIMAL_COMMAS = 2
PLANTED = ("n/a", "unit in cell", "centimetres", "negative time")

PARAMETERS = {
    "seed": SEED,
    "g [m/s^2]": G,
    "lengths [m]": list(LENGTHS_M),
    "operators": list(OPERATORS),
    "repeats": REPEATS,
    "swings": SWINGS,
    "timing sd [s]": TIMING_SD_S,
    "operator delay [s]": OPERATOR_DELAY_S,
    "stopwatch resolution [s]": 10**-STOPWATCH_DECIMALS,
}


def rows() -> list[list[str]]:
    """The clean data, as text, in the order of the session (operator by operator, length by length)."""
    rng = np.random.default_rng(SEED)
    out, trial = [], 0
    for operator in OPERATORS:
        for length in LENGTHS_M:
            for _ in range(REPEATS):
                trial += 1
                period = SWINGS * 2 * np.pi * np.sqrt(length / G)
                timed = period + OPERATOR_DELAY_S[operator] + rng.normal(0.0, TIMING_SD_S)
                out.append(
                    [str(trial), operator, f"{length:.{LENGTH_DECIMALS}f}", f"{timed:.{STOPWATCH_DECIMALS}f}"]
                )
    return out


def raw_rows() -> list[list[str]]:
    """The clean rows with the planted problems, at rows chosen with a second stream of the same seed."""
    table = [list(row) for row in rows()]
    rng = np.random.default_rng([SEED, 1])
    chosen = rng.choice(len(table), size=DECIMAL_COMMAS + len(PLANTED), replace=False)
    commas, (missing, with_unit, in_cm, negative) = chosen[:DECIMAL_COMMAS], chosen[DECIMAL_COMMAS:]
    for index in commas:
        table[index][3] = table[index][3].replace(".", ",")
    table[missing][3] = "n/a"
    table[with_unit][2] = table[with_unit][2] + " m"
    table[in_cm][2] = f"{float(table[in_cm][2]) * CM_PER_M:g}"
    table[negative][3] = "-" + table[negative][3]
    return table


def as_csv(table: list[list[str]]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(HEADER)
    writer.writerows(table)
    return buffer.getvalue()


def generate() -> dict[str, str]:
    """{file name: text} of the two files."""
    return {"pendulum_lab.csv": as_csv(rows()), "raw_pendulum_lab.csv": as_csv(raw_rows())}


if __name__ == "__main__":
    target = pathlib.Path(__file__).resolve().parents[2] / "notebooks" / "data"
    for name, text in generate().items():
        (target / name).write_text(text, encoding="ascii", newline="\n")
        print(f"wrote {name}")
