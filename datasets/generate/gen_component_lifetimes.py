"""Generate the course data set component_lifetimes (pumps and valves of a pump station).

    python datasets/generate/gen_component_lifetimes.py   (from statistics/stats/; writes notebooks/data/)

A made-up life test: 150 pumps and 150 valves of a pumping station run until they fail. The model
and every parameter are stated here, so the "true" answers are known:

    pump lifetime  = PUMP_SCALE_H x a Weibull variable of shape PUMP_SHAPE   (Weibull, scale 3000 h),
    valve lifetime = an exponential variable of mean VALVE_MEAN_H             (mean 4000 h),

drawn in that order from one random stream, rounded to the hour (at least 1 h). At the mission time
of notebook 06 (MISSION_H = 1000 h) the model's reliabilities are exp(-(1000/3000)^1.5) = 0.8249 for a
pump and exp(-1000/4000) = 0.7788 for a valve.

The seed is not arbitrary: it is the FIRST seed from SEED_SEARCH_START whose two shares of units
lasting beyond MISSION_H lie within SEED_RULE_SD binomial standard deviations of the model's values,
so that the worked example of notebook 06 is not distracted by an unusual draw (the catalog says so;
seed_rule_holds() is the rule, and the data build checks that no earlier seed meets it).

Generated for the course (CC0): textbook-level numbers, not measurements of any real pump or valve.
The same numpy version regenerates the file byte for byte (tests/test_data.py checks it).
"""

from __future__ import annotations

import csv
import io
import math
import pathlib

import numpy as np

SEED = 20270222  # the first seed from SEED_SEARCH_START that meets the rule of seed_rule_holds()
SEED_SEARCH_START = 20270218
SEED_RULE_SD = 0.5  # binomial standard deviations allowed between a data share and the model's value
N_PER_COMPONENT = 150
PUMP_SHAPE = 1.5
PUMP_SCALE_H = 3000.0
VALVE_MEAN_H = 4000.0
MISSION_H = 1000.0  # the mission time of notebook 06 (used by the seed rule only)
MIN_LIFETIME_H = 1.0  # a lifetime is written in whole hours, at least one
COMPONENTS = ("pump", "valve")
HEADER = ("component", "unit", "lifetime [h]")

PARAMETERS = {
    "seed": SEED,
    "seed rule": (
        f"the first seed from {SEED_SEARCH_START} whose shares of pumps and of valves lasting beyond "
        f"{MISSION_H:g} h both lie within {SEED_RULE_SD:g} binomial standard deviations of the model's "
        "reliabilities"
    ),
    "units per component": N_PER_COMPONENT,
    "pump lifetime": f"Weibull, shape {PUMP_SHAPE:g}, scale {PUMP_SCALE_H:g} h",
    "valve lifetime": f"exponential, mean {VALVE_MEAN_H:g} h",
    "rounding": "to the hour, at least 1 h",
}


def lifetimes(seed: int = SEED) -> np.ndarray:
    """The 300 lifetimes [h]: 150 pumps, then 150 valves, rounded to the hour (at least 1 h)."""
    rng = np.random.default_rng(seed)
    pumps = PUMP_SCALE_H * rng.weibull(PUMP_SHAPE, N_PER_COMPONENT)
    valves = rng.exponential(VALVE_MEAN_H, N_PER_COMPONENT)
    return np.maximum(np.round(np.concatenate([pumps, valves])), MIN_LIFETIME_H)


def model_reliability() -> dict[str, float]:
    """P(lifetime > MISSION_H) under the model, by component."""
    return {
        "pump": math.exp(-((MISSION_H / PUMP_SCALE_H) ** PUMP_SHAPE)),
        "valve": math.exp(-MISSION_H / VALVE_MEAN_H),
    }


def seed_rule_holds(seed: int) -> bool:
    """Both shares beyond MISSION_H within SEED_RULE_SD binomial sd of the model's reliabilities."""
    life = lifetimes(seed).reshape(len(COMPONENTS), N_PER_COMPONENT)
    for row, (_, reliability) in zip(life, model_reliability().items(), strict=True):
        share = float(np.mean(row > MISSION_H))
        sd = math.sqrt(reliability * (1 - reliability) / N_PER_COMPONENT)
        if abs(share - reliability) > SEED_RULE_SD * sd:
            return False
    return True


def rows() -> list[list[str]]:
    life = lifetimes()
    out = []
    for index, value in enumerate(life):
        kind = COMPONENTS[index // N_PER_COMPONENT]
        out.append([kind, str(index % N_PER_COMPONENT + 1), str(int(value))])
    return out


def as_csv(table: list[list[str]]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(HEADER)
    writer.writerows(table)
    return buffer.getvalue()


def generate() -> dict[str, str]:
    """{file name: text} of the file."""
    return {"component_lifetimes.csv": as_csv(rows())}


if __name__ == "__main__":
    target = pathlib.Path(__file__).resolve().parents[2] / "notebooks" / "data"
    for name, text in generate().items():
        (target / name).write_text(text, encoding="ascii", newline="\n")
        print(f"wrote {name}")
