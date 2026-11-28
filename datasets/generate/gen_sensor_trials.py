"""Generate the course data set sensor_trials (a search-and-rescue radar looking for a life raft).

    python datasets/generate/gen_sensor_trials.py   (from statistics/stats/; writes notebooks/data/)

A made-up calibration of a search radar: 1000 passes over a test area at sea; in 500 of them, chosen
at random, a life raft is present. The radar's signal is measured in standard deviations of the sea
noise. The model and every parameter are stated here, so the "true" answers are known:

    signal = a standard normal noise + SEPARATION x (1 if the raft is present, else 0),

rounded to 0.01. The alarm rule of notebook 07 is "signal > THRESHOLD" (THRESHOLD = 1.5, not stored
in the file: the notebook computes the alarms); under the model the probability of detection is
P(Z > 1.5 - 2.5) = 0.8413 and the probability of a false alarm P(Z > 1.5) = 0.0668.

The seed is the FIRST seed from SEED_SEARCH_START whose detection and false-alarm shares at THRESHOLD
lie within SEED_RULE_SD binomial standard deviations of the model's values (seed_rule_holds(); the
data build checks that no earlier seed meets it), so that the worked example is not distracted by an
unusual draw.

Generated for the course (CC0): textbook-level numbers, not data of any real radar or system. The same
numpy version regenerates the file byte for byte (tests/test_data.py checks it).
"""

from __future__ import annotations

import csv
import io
import math
import pathlib

import numpy as np
from scipy import stats

SEED = 20270229  # the first seed from SEED_SEARCH_START that meets the rule of seed_rule_holds()
SEED_SEARCH_START = 20270225
SEED_RULE_SD = 0.5  # binomial standard deviations allowed between a data share and the model's value
N_PRESENT = 500
N_ABSENT = 500
SEPARATION = 2.5  # mean signal with the raft present [noise sd]
THRESHOLD = 1.5  # the alarm threshold of notebook 07 [noise sd] (used by the seed rule only)
SIGNAL_DECIMALS = 2
PRESENT, ABSENT = 1, 0
HEADER = ("trial", "raft present", "signal [noise sd]")

PARAMETERS = {
    "seed": SEED,
    "seed rule": (
        f"the first seed from {SEED_SEARCH_START} whose shares of alarms (signal > {THRESHOLD:g}) with "
        f"and without the raft both lie within {SEED_RULE_SD:g} binomial standard deviations of the "
        "model's values"
    ),
    "passes with the raft": N_PRESENT,
    "passes without the raft": N_ABSENT,
    "separation [noise sd]": SEPARATION,
    "threshold of notebook 07 [noise sd]": THRESHOLD,
    "signal": "standard normal noise + separation x raft present, rounded to 0.01",
}


def draw(seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """(raft present 1/0, signal [noise sd]) of the 1000 passes."""
    rng = np.random.default_rng(seed)
    present = rng.permutation(np.repeat([PRESENT, ABSENT], [N_PRESENT, N_ABSENT]))
    signal = np.round(rng.normal(0.0, 1.0, present.size) + SEPARATION * present, SIGNAL_DECIMALS)
    return present, signal


def model_rates() -> dict[str, float]:
    """Probability of detection and of a false alarm at THRESHOLD under the model."""
    return {"detection": float(stats.norm.sf(THRESHOLD - SEPARATION)),
            "false alarm": float(stats.norm.sf(THRESHOLD))}


def seed_rule_holds(seed: int) -> bool:
    present, signal = draw(seed)
    alarm = signal > THRESHOLD
    shares = {"detection": (alarm[present == PRESENT].mean(), N_PRESENT),
              "false alarm": (alarm[present == ABSENT].mean(), N_ABSENT)}
    for name, rate in model_rates().items():
        share, n = shares[name]
        if abs(share - rate) > SEED_RULE_SD * math.sqrt(rate * (1 - rate) / n):
            return False
    return True


def rows() -> list[list[str]]:
    present, signal = draw()
    # + 0.0 writes a rounded -0.0 as 0.00
    return [[str(trial), str(int(p)), f"{s + 0.0:.{SIGNAL_DECIMALS}f}"]
            for trial, (p, s) in enumerate(zip(present, signal, strict=True), start=1)]


def as_csv(table: list[list[str]]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(HEADER)
    writer.writerows(table)
    return buffer.getvalue()


def generate() -> dict[str, str]:
    """{file name: text} of the file."""
    return {"sensor_trials.csv": as_csv(rows())}


if __name__ == "__main__":
    target = pathlib.Path(__file__).resolve().parents[2] / "notebooks" / "data"
    for name, text in generate().items():
        (target / name).write_text(text, encoding="ascii", newline="\n")
        print(f"wrote {name}")
