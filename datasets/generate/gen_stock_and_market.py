"""Generate the course data set stock_and_market (daily returns of a market index and two stocks).

    python datasets/generate/gen_stock_and_market.py   (from statistics/stats/; writes notebooks/data/)

Made-up daily returns [%] of a market index M and two stocks A and B over 500 trading days (no public-
domain stock index exists: infrastructure plan, Section 4.5). The model and every parameter are stated
here, so the "true" answers are known:

    M = N(MARKET_MEAN, MARKET_SD^2)                    (0.04 % and 1.0 % per day),
    A = 0.01 + 1.2 M + e_A,   e_A ~ N(0, 1.5^2)        (beta 1.2),
    B = 0.02 + 0.6 M + e_B,   e_B ~ N(0, 1.2^2)        (beta 0.6),

all independent; the 500 values of M are drawn first, then e_A, then e_B, from one random stream; each
return is rounded to 0.01 %. Hence SD(A) = sqrt(1.2^2 + 1.5^2) = 1.9209, SD(B) = sqrt(0.6^2 + 1.2^2) =
1.3416, Cov(A, B) = 1.2 x 0.6 = 0.72 and Corr(A, B) = 0.2794 (notebook 09; the betas serve notebook 17).

The seed is the FIRST seed from SEED_SEARCH_START whose market mean, both stock means, both stock SDs and
Corr(A, B) all lie within SEED_RULE_SD of their standard errors of the model's values (seed_rule_holds();
the data build checks that no earlier seed meets it).

Generated for the course (CC0): not returns of any real stock or index. The same numpy version
regenerates the file byte for byte (tests/test_data.py checks it).
"""

from __future__ import annotations

import csv
import io
import math
import pathlib

import numpy as np

SEED = 20270478  # the first seed from SEED_SEARCH_START that meets the rule of seed_rule_holds()
SEED_SEARCH_START = 20270308
SEED_RULE_SD = 0.5  # standard errors allowed between a sample value and the model's value
DAYS = 500
MARKET_MEAN, MARKET_SD = 0.04, 1.0  # % per day
STOCK_A = (0.01, 1.2, 1.5)  # intercept [%], beta, SD of its own noise [%]
STOCK_B = (0.02, 0.6, 1.2)
RETURN_DECIMALS = 2
ROUNDING_STEP = f"{10.0 ** -RETURN_DECIMALS:.{RETURN_DECIMALS}f}"  # "0.01" (%)
HEADER = ("day", "market return [%]", "stock A return [%]", "stock B return [%]")

PARAMETERS = {
    "seed": SEED,
    "seed rule": (
        f"the first seed from {SEED_SEARCH_START} whose market mean, both stock means, both stock SDs and "
        f"Corr(A, B) all lie within {SEED_RULE_SD:g} of their standard errors of the model's values"
    ),
    "days": DAYS,
    "market": f"normal, mean {MARKET_MEAN:g} %, SD {MARKET_SD:g} % per day",
    "stock A": f"{STOCK_A[0]:g} + {STOCK_A[1]:g} x market + normal noise of SD {STOCK_A[2]:g} %",
    "stock B": f"{STOCK_B[0]:g} + {STOCK_B[1]:g} x market + normal noise of SD {STOCK_B[2]:g} %",
    "rounding": f"to {ROUNDING_STEP} %",
}


def model() -> dict[str, float]:
    """The model's means, variances, covariance and correlation of A and B."""
    (a0, beta_a, sd_a), (b0, beta_b, sd_b) = STOCK_A, STOCK_B
    var_a = beta_a ** 2 * MARKET_SD ** 2 + sd_a ** 2
    var_b = beta_b ** 2 * MARKET_SD ** 2 + sd_b ** 2
    cov = beta_a * beta_b * MARKET_SD ** 2
    return {"mean_a": a0 + beta_a * MARKET_MEAN, "mean_b": b0 + beta_b * MARKET_MEAN, "var_a": var_a,
            "var_b": var_b, "cov": cov, "corr": cov / math.sqrt(var_a * var_b)}


def returns(seed: int = SEED) -> np.ndarray:
    """The 500 x 3 rounded returns: market, A, B."""
    rng = np.random.default_rng(seed)
    market = rng.normal(MARKET_MEAN, MARKET_SD, DAYS)
    noise_a = rng.normal(0.0, STOCK_A[2], DAYS)
    noise_b = rng.normal(0.0, STOCK_B[2], DAYS)
    a = STOCK_A[0] + STOCK_A[1] * market + noise_a
    b = STOCK_B[0] + STOCK_B[1] * market + noise_b
    return np.round(np.column_stack([market, a, b]), RETURN_DECIMALS) + 0.0   # + 0.0: no "-0.00"


def seed_rule_holds(seed: int) -> bool:
    """The six sample values within SEED_RULE_SD standard errors of the model's."""
    m, a, b = returns(seed).T
    want, n = model(), DAYS
    se_sd_a = math.sqrt(want["var_a"] / (2 * (n - 1)))     # standard error of a sample SD (normal data)
    se_sd_b = math.sqrt(want["var_b"] / (2 * (n - 1)))
    checks = [
        abs(m.mean() - MARKET_MEAN) <= SEED_RULE_SD * MARKET_SD / math.sqrt(n),
        abs(a.mean() - want["mean_a"]) <= SEED_RULE_SD * math.sqrt(want["var_a"] / n),
        abs(b.mean() - want["mean_b"]) <= SEED_RULE_SD * math.sqrt(want["var_b"] / n),
        abs(a.std(ddof=1) - math.sqrt(want["var_a"])) <= SEED_RULE_SD * se_sd_a,
        abs(b.std(ddof=1) - math.sqrt(want["var_b"])) <= SEED_RULE_SD * se_sd_b,
        abs(np.corrcoef(a, b)[0, 1] - want["corr"]) <= SEED_RULE_SD * (1 - want["corr"] ** 2) / math.sqrt(n),
    ]
    return all(checks)


def rows() -> list[list[str]]:
    return [[str(day)] + [f"{value:.{RETURN_DECIMALS}f}" for value in row]
            for day, row in enumerate(returns(), start=1)]


def as_csv(table: list[list[str]]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(HEADER)
    writer.writerows(table)
    return buffer.getvalue()


def generate() -> dict[str, str]:
    """{file name: text} of the file."""
    return {"stock_and_market.csv": as_csv(rows())}


if __name__ == "__main__":
    target = pathlib.Path(__file__).resolve().parents[2] / "notebooks" / "data"
    for name, text in generate().items():
        (target / name).write_text(text, encoding="ascii", newline="\n")
        print(f"wrote {name}")
