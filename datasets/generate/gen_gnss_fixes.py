"""Generate the course data set gnss_fixes (horizontal errors of two satellite-navigation receivers).

    python datasets/generate/gen_gnss_fixes.py   (from statistics/stats/; writes notebooks/data/)

Made-up horizontal position errors [m] of 500 fixes of each of two GNSS receivers placed on a surveyed
point. The model and every parameter are stated here, so the "true" answers are known:

    receiver A: east ~ N(0, 1.5^2), north ~ N(0, 1.5^2)          (circular, centred),
    receiver B: east ~ N(0, 1.0^2), north ~ N(1.0, 2.0^2)        (a long ellipse, 1 m bias north),

all independent; drawn from one random stream in the order A east, A north, B east, B north (500
each); rounded to 0.01 m. Real fixes of a receiver are correlated in time; these are not.

The seed is the FIRST seed from SEED_SEARCH_START whose share of A's fixes within the CEP of the model,
1.5 sqrt(2 ln 2) = 1.766 m, lies within SEED_RULE_SD binomial standard deviations of 0.5
(seed_rule_holds(); the data build checks that no earlier seed meets it).

Generated for the course (CC0): not fixes of any real receiver. The same numpy version regenerates the
file byte for byte (tests/test_data.py checks it).
"""

from __future__ import annotations

import csv
import io
import math
import pathlib

import numpy as np

SEED = 20270324  # the first seed from SEED_SEARCH_START that meets the rule of seed_rule_holds()
SEED_SEARCH_START = 20270322
SEED_RULE_SD = 0.5  # binomial standard deviations allowed between the share within the CEP and 0.5
FIXES = 500  # fixes of each receiver
SD_A = 1.5  # m, receiver A, per axis
B_EAST_SD, B_NORTH_SD, B_NORTH_BIAS = 1.0, 2.0, 1.0  # m, receiver B
CEP_SHARE = 0.5  # the CEP holds half of the fixes
ERROR_DECIMALS = 2
ROUNDING_STEP = f"{10.0 ** -ERROR_DECIMALS:.{ERROR_DECIMALS}f}"  # "0.01" (m)
RECEIVERS = ("A", "B")
HEADER = ("receiver", "fix", "east error [m]", "north error [m]")

PARAMETERS = {
    "seed": SEED,
    "seed rule": (
        f"the first seed from {SEED_SEARCH_START} whose share of receiver A's fixes within the model's CEP "
        f"lies within {SEED_RULE_SD:g} binomial standard deviations of {CEP_SHARE:g}"
    ),
    "fixes per receiver": FIXES,
    "receiver A": f"east and north errors normal, mean 0, SD {SD_A:g} m, independent",
    "receiver B": (f"east normal, mean 0, SD {B_EAST_SD:g} m; north normal, mean {B_NORTH_BIAS:g} m, "
                   f"SD {B_NORTH_SD:g} m; independent"),
    "rounding": f"to {ROUNDING_STEP} m",
}


def cep_model() -> float:
    """The CEP of receiver A's model: SD_A sqrt(-2 ln(1 - CEP_SHARE)) = SD_A sqrt(2 ln 2)."""
    return SD_A * math.sqrt(-2 * math.log(1 - CEP_SHARE))


def errors(seed: int = SEED) -> np.ndarray:
    """The 1000 x 2 rounded errors (east, north): receiver A's 500 fixes, then B's."""
    rng = np.random.default_rng(seed)
    east_a, north_a = rng.normal(0.0, SD_A, FIXES), rng.normal(0.0, SD_A, FIXES)
    east_b, north_b = rng.normal(0.0, B_EAST_SD, FIXES), rng.normal(B_NORTH_BIAS, B_NORTH_SD, FIXES)
    east, north = np.concatenate([east_a, east_b]), np.concatenate([north_a, north_b])
    return np.round(np.column_stack([east, north]), ERROR_DECIMALS) + 0.0   # + 0.0: no "-0.00"


def seed_rule_holds(seed: int) -> bool:
    """A's share within the model's CEP within SEED_RULE_SD binomial SDs of one half."""
    a = errors(seed)[:FIXES]
    share = float(np.mean(np.hypot(a[:, 0], a[:, 1]) <= cep_model()))
    return abs(share - CEP_SHARE) <= SEED_RULE_SD * math.sqrt(CEP_SHARE * (1 - CEP_SHARE) / FIXES)


def rows() -> list[list[str]]:
    return [[RECEIVERS[index // FIXES], str(index % FIXES + 1)] + [f"{v:.{ERROR_DECIMALS}f}" for v in pair]
            for index, pair in enumerate(errors())]


def as_csv(table: list[list[str]]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(HEADER)
    writer.writerows(table)
    return buffer.getvalue()


def generate() -> dict[str, str]:
    """{file name: text} of the file."""
    return {"gnss_fixes.csv": as_csv(rows())}


if __name__ == "__main__":
    target = pathlib.Path(__file__).resolve().parents[2] / "notebooks" / "data"
    for name, text in generate().items():
        (target / name).write_text(text, encoding="ascii", newline="\n")
        print(f"wrote {name}")
