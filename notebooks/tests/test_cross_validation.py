"""statlib against independent routes (plan, Section 7): statsmodels (optional, instructor side only,
Decision 6: skipped where it is not installed) and plain numpy written out here.

Block 0 covers the descriptive part; the intervals, tests and regression (Blocks 3-4) add their own
cross-checks here. Run from the notebooks folder:  python -m pytest tests/test_cross_validation.py
"""

import numpy as np
import pytest
from scipy import stats

import statlib as sl

SEED = 331205
CASES = 100


def test_summary_against_statsmodels():
    descriptive = pytest.importorskip("statsmodels.stats.weightstats")
    rng = np.random.default_rng(SEED)
    for _ in range(CASES):
        x = rng.gamma(2.0, 3.0, size=rng.integers(2, 80))
        mine = sl.summary(x, show=False)
        theirs = descriptive.DescrStatsW(x)
        assert mine.mean == pytest.approx(theirs.mean)
        assert mine.variance == pytest.approx(theirs.var * x.size / (x.size - 1))


def test_quartiles_by_the_definition_written_out():
    # Ross: the 100p percentile has at least n p values <= it and at least n (1 - p) values >= it
    rng = np.random.default_rng(SEED)
    for _ in range(CASES):
        x = rng.integers(0, 30, size=rng.integers(2, 50)).astype(float)
        for p in sl.QUARTILE_PROBABILITIES:
            q = sl.percentile(x, p)
            candidates = [
                v
                for v in np.unique(x)
                if np.sum(x <= v) >= x.size * p - 1e-9 and np.sum(x >= v) >= x.size * (1 - p) - 1e-9
            ]
            assert q == pytest.approx(np.mean(candidates) if len(candidates) == 2 else candidates[0])


def test_normal_positions_against_scipy_probplot_with_the_same_rule():
    n = 25
    z = sl.normal_positions(n)
    assert np.allclose(stats.norm.cdf(z), (np.arange(1, n + 1) - sl.PLOT_POSITION_OFFSET) / n)
