"""Tests of the inference helpers of statlib (Block 3 of the notebooks: 12-15; Sessions 17-22).

Oracles (scipy's own intervals and tests, hand computations on two made-up samples, the printed table
values), the duality of tests and intervals on seeded cases, coverage and power against exact values,
sample sizes at the rounding boundary, the CLT and estimation helpers, the refusals in words and the house
rules. Every number is MADE UP for the tests (the tests are published: no example of Ross or Devore).
Run from the notebooks folder:

    python -m pytest tests/test_statlib_inference.py
"""

import math
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from scipy import stats  # noqa: E402

import statlib as sl  # noqa: E402

SEED = 2059
SD_BAND = 4                     # a simulated value lies within 4 standard errors of the exact one
EXACT = 1e-12                   # agreement of two exact computations
CLOSE = 1e-9
DUALITY_CASES = 200
# Two made-up samples (a gauge's readings in mm; a second batch)
SAMPLE_A = (10.2, 9.8, 10.5, 10.1, 9.6, 10.4, 10.0, 9.9)
SAMPLE_B = (4.1, 5.3, 3.8, 4.9, 5.5, 4.4, 5.0, 4.7, 5.2, 4.0, 4.6)
# made-up paired measurements: the same 9 parts on two instruments
BEFORE = (12.1, 11.8, 12.6, 12.0, 11.5, 12.3, 12.9, 11.7, 12.2)
AFTER = (12.4, 11.9, 12.5, 12.4, 11.9, 12.6, 13.1, 11.8, 12.6)
NEW_FUNCTIONS = ("sample_means", "clt_plot", "normal_approximation", "likelihood_grid", "mse_study",
                 "critical", "t_dist", "chi2_dist", "z_interval", "t_interval", "proportion_interval",
                 "variance_interval", "coverage", "interval_plot", "sample_size_mean",
                 "sample_size_proportion",
                 "z_test", "t_test", "proportion_test", "variance_test", "power_z", "power_curve",
                 "simulate_power", "sample_size_power", "two_sample_t", "paired_t")


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


# --- 1. oracles -------------------------------------------------------------------------------------
@pytest.mark.parametrize("name, area, df, table", [("z", 0.025, None, 1.960), ("z", 0.05, None, 1.645),
                                                   ("z", 0.005, None, 2.576), ("t", 0.025, 10, 2.228),
                                                   ("t", 0.05, 6, 1.943), ("chi2", 0.05, 5, 11.070),
                                                   ("chi2", 0.975, 8, 2.180)])
def test_critical_values_are_the_printed_table_values(name, area, df, table):
    value = sl.critical(name, area) if df is None else sl.critical(name, area, df=df)
    assert round(value, 3) == table              # standard table values, facts


def test_critical_is_the_upper_tail():
    assert sl.critical("z", 0.025) > 0 and sl.critical("z", 0.975) < 0
    assert stats.norm.sf(sl.critical("z", 0.1)) == pytest.approx(0.1, abs=EXACT)
    assert stats.t.sf(sl.critical("t", 0.01, df=7), 7) == pytest.approx(0.01, abs=EXACT)


def test_t_and_chi2_distributions_are_scipys():
    assert sl.t_dist(9).ppf(0.975) == pytest.approx(stats.t.ppf(0.975, 9), abs=EXACT)
    assert sl.chi2_dist(4).mean() == pytest.approx(4, abs=EXACT)


def test_z_interval_by_hand_and_against_scipy(capsys):
    a = np.array(SAMPLE_A)
    sigma = 0.3
    result = sl.z_interval(SAMPLE_A, sigma=sigma, unit="mm")
    z = stats.norm.isf(0.025)
    assert result.margin == pytest.approx(z * sigma / math.sqrt(a.size), abs=EXACT)
    low, high = stats.norm.interval(0.95, loc=a.mean(), scale=sigma / math.sqrt(a.size))
    assert (result.lower, result.upper) == pytest.approx((low, high), abs=CLOSE)
    assert result.estimate == pytest.approx(a.mean()) and result.df is None and result.conf == 0.95
    out = capsys.readouterr().out
    assert "z_0.025 = 1.960" in out and "95 % interval" in out and "mm" in out


def test_z_interval_from_summary_numbers_and_other_levels():
    result = sl.z_interval(n=25, xbar=50.0, sigma=5.0, conf=0.90, show=False)
    assert result.margin == pytest.approx(stats.norm.isf(0.05) * 1.0, abs=EXACT)
    assert result.critical == pytest.approx(1.6448536, abs=1e-6)


@pytest.mark.parametrize("conf", [0.90, 0.95, 0.99])
def test_t_interval_against_scipy(conf):
    a = np.array(SAMPLE_B)
    result = sl.t_interval(SAMPLE_B, conf=conf, show=False)
    low, high = stats.t.interval(conf, a.size - 1, loc=a.mean(), scale=stats.sem(a))
    assert (result.lower, result.upper) == pytest.approx((low, high), abs=CLOSE)
    assert result.df == a.size - 1


def test_t_interval_by_hand(capsys):
    # n = 4, x-bar = 20, s = 2: margin = t_(0.025, 3) x 2 / 2 = 3.182446
    result = sl.t_interval(n=4, xbar=20.0, s=2.0)
    assert result.margin == pytest.approx(stats.t.isf(0.025, 3), abs=EXACT)
    assert "t_(0.025, 3) = 3.182" in capsys.readouterr().out


def test_t_interval_uses_s_with_n_minus_1():
    data = [1.0, 2.0, 4.0]          # s = sqrt(7/3)
    result = sl.t_interval(data, show=False)
    assert result.margin == pytest.approx(stats.t.isf(0.025, 2) * math.sqrt(7 / 3) / math.sqrt(3), abs=EXACT)


def test_proportion_interval_by_hand(capsys):
    # 45 of 150: p-hat 0.3, SE sqrt(0.3 x 0.7 / 150) = 0.0374166
    result = sl.proportion_interval(45, 150)
    se = math.sqrt(0.3 * 0.7 / 150)
    assert result.estimate == pytest.approx(0.3)
    assert result.margin == pytest.approx(stats.norm.isf(0.025) * se)
    out = capsys.readouterr().out
    assert "p-hat = 45/150 = 0.3" in out and "the rule" in out and "WARNING" not in out


def test_proportion_interval_warns_when_the_rule_fails(capsys):
    sl.proportion_interval(3, 40)
    assert "WARNING" in capsys.readouterr().out


def test_variance_interval_against_chi2_quantiles(capsys):
    b = np.array(SAMPLE_B)
    result = sl.variance_interval(SAMPLE_B, unit="mm")
    df, s2 = b.size - 1, b.var(ddof=1)
    assert result.var_lower == pytest.approx(df * s2 / stats.chi2.ppf(0.975, df), abs=EXACT)
    assert result.var_upper == pytest.approx(df * s2 / stats.chi2.ppf(0.025, df), abs=EXACT)
    assert result.sd_lower == pytest.approx(math.sqrt(result.var_lower))
    assert result.var_lower < s2 < result.var_upper
    assert result.chi2_upper_tail > result.chi2_lower_tail and result.df == df
    out = capsys.readouterr().out
    assert "normal population" in out and "mm^2" in out and "not symmetric" in out


def test_variance_interval_from_summary_numbers():
    result = sl.variance_interval(n=10, s=2.0, conf=0.90, show=False)
    assert result.var_upper == pytest.approx(9 * 4.0 / stats.chi2.ppf(0.05, 9), abs=EXACT)


@pytest.mark.parametrize("alternative", ["two-sided", "greater", "less"])
def test_t_test_against_ttest_1samp(alternative):
    result = sl.t_test(SAMPLE_A, mu0=10.0, alternative=alternative, show=False)
    reference = stats.ttest_1samp(SAMPLE_A, 10.0, alternative=alternative)
    assert result.statistic == pytest.approx(reference.statistic, abs=CLOSE)
    assert result.p_value == pytest.approx(reference.pvalue, abs=CLOSE)
    assert result.df == len(SAMPLE_A) - 1 and result.alternative == alternative


@pytest.mark.parametrize("alternative", ["two-sided", "greater", "less"])
def test_z_test_against_the_normal(alternative):
    a = np.array(SAMPLE_A)
    sigma = 0.25
    z = (a.mean() - 9.85) / (sigma / math.sqrt(a.size))
    want = {"two-sided": 2 * stats.norm.sf(abs(z)), "greater": stats.norm.sf(z), "less": stats.norm.cdf(z)}
    result = sl.z_test(SAMPLE_A, sigma=sigma, mu0=9.85, alternative=alternative, show=False)
    assert result.statistic == pytest.approx(z, abs=CLOSE)
    assert result.p_value == pytest.approx(want[alternative], abs=CLOSE)


def test_z_test_from_summary_numbers_prints_the_five_steps(capsys):
    result = sl.z_test(n=16, xbar=51.0, sigma=4.0, mu0=50.0)        # z = 1, p = 0.3173
    assert result.statistic == pytest.approx(1.0) and not result.reject
    out = capsys.readouterr().out
    for step in ("1. H0: mu = 50", "2. z = ", "3. if H0 holds", "4. p-value = 0.3173", "5. decision"):
        assert step in out
    assert sl.DECISION_KEEP in out


def test_the_decision_follows_the_p_value():
    reject = sl.z_test(n=16, xbar=52.0, sigma=4.0, mu0=50.0, show=False)        # z = 2, p = 0.0455
    assert reject.reject and reject.p_value < 0.05
    assert not sl.z_test(n=16, xbar=52.0, sigma=4.0, mu0=50.0, alpha=0.01, show=False).reject


def test_critical_values_of_the_tests():
    two = sl.z_test(n=4, xbar=1.0, sigma=1.0, mu0=0.0, show=False)
    one = sl.z_test(n=4, xbar=1.0, sigma=1.0, mu0=0.0, alternative="greater", show=False)
    assert two.critical == pytest.approx(stats.norm.isf(0.025)) and one.critical == pytest.approx(
        stats.norm.isf(0.05))
    t = sl.t_test(n=10, xbar=1.0, s=1.0, mu0=0.0, alternative="less", show=False)
    assert t.critical == pytest.approx(-stats.t.isf(0.05, 9))       # signed for "less" (review C8)


def test_proportion_test_uses_p0_in_the_standard_error(capsys):
    # 60 of 100 against p0 = 0.5: z = 0.1 / sqrt(0.25 / 100) = 2.0 (with p-hat it would be 2.041)
    result = sl.proportion_test(60, 100, 0.5)
    assert result.statistic == pytest.approx(2.0, abs=EXACT)
    assert result.p_value == pytest.approx(2 * stats.norm.sf(2.0), abs=EXACT)
    assert "p-hat = 60/100 = 0.6" in capsys.readouterr().out


@pytest.mark.parametrize("alternative", ["greater", "less"])
def test_proportion_test_one_sided(alternative):
    result = sl.proportion_test(30, 80, 0.45, alternative=alternative, show=False)
    z = (30 / 80 - 0.45) / math.sqrt(0.45 * 0.55 / 80)
    want = stats.norm.sf(z) if alternative == "greater" else stats.norm.cdf(z)
    assert result.p_value == pytest.approx(want)


def test_proportion_test_warns_when_the_rule_fails(capsys):
    sl.proportion_test(2, 30, 0.1)
    assert "WARNING" in capsys.readouterr().out


@pytest.mark.parametrize("alternative", ["two-sided", "greater", "less"])
def test_variance_test_against_chi2(alternative):
    b = np.array(SAMPLE_B)
    chi = (b.size - 1) * b.var(ddof=1) / 0.4 ** 2
    dist = stats.chi2(b.size - 1)
    want = {"greater": dist.sf(chi), "less": dist.cdf(chi),
            "two-sided": 2 * min(dist.sf(chi), dist.cdf(chi))}
    result = sl.variance_test(SAMPLE_B, sigma0=0.4, alternative=alternative, show=False)
    assert result.statistic == pytest.approx(chi, abs=CLOSE)
    assert result.p_value == pytest.approx(want[alternative], abs=CLOSE)


def test_variance_test_from_summary_numbers(capsys):
    # n = 11, s = 3, sigma0 = 2: chi-square = 10 x 9 / 4 = 22.5
    result = sl.variance_test(n=11, s=3.0, sigma0=2.0, alternative="greater")
    assert result.statistic == pytest.approx(22.5, abs=EXACT)
    assert result.critical == pytest.approx(stats.chi2.isf(0.05, 10))
    assert "normal population" in capsys.readouterr().out


def test_paired_t_against_ttest_rel(capsys):
    result = sl.paired_t(AFTER, BEFORE)
    reference = stats.ttest_rel(AFTER, BEFORE)
    assert result.statistic == pytest.approx(reference.statistic, abs=CLOSE)
    assert result.p_value == pytest.approx(reference.pvalue, abs=CLOSE)
    out = capsys.readouterr().out
    assert "differences d = x - y" in out and "mu_d" in out


@pytest.mark.parametrize("alternative", ["greater", "less"])
def test_paired_t_one_sided(alternative):
    result = sl.paired_t(AFTER, BEFORE, alternative=alternative, show=False)
    assert result.p_value == pytest.approx(stats.ttest_rel(AFTER, BEFORE, alternative=alternative).pvalue)


def test_two_sample_t_is_welch_by_default(capsys):
    result = sl.two_sample_t(SAMPLE_A, SAMPLE_B)
    welch = stats.ttest_ind(SAMPLE_A, SAMPLE_B, equal_var=False)
    assert result.statistic == pytest.approx(welch.statistic, abs=CLOSE)
    assert result.p_value == pytest.approx(welch.pvalue, abs=CLOSE)
    assert result.df == pytest.approx(welch.df, abs=CLOSE)
    out = capsys.readouterr().out
    assert "Welch" in out and f"rounded down for a table: {math.floor(welch.df)}" in out
    assert "interval for mu_x - mu_y" in out


def test_two_sample_t_welch_df_differs_from_the_pooled_df():
    # unequal sizes and spreads: Welch's df is far from n + m - 2
    x, y = (1.0, 2.0, 3.0, 4.0), (0.0, 10.0, 20.0, 5.0, 15.0, 12.0, 8.0, 3.0)
    result = sl.two_sample_t(x, y, show=False)
    assert result.df < len(x) + len(y) - 2 - 1
    assert result.p_value == pytest.approx(stats.ttest_ind(x, y, equal_var=False).pvalue, abs=CLOSE)


@pytest.mark.parametrize("alternative", ["two-sided", "greater", "less"])
def test_two_sample_t_pooled_against_scipy(alternative):
    result = sl.two_sample_t(SAMPLE_A, SAMPLE_B, pooled=True, alternative=alternative, show=False)
    pooled = stats.ttest_ind(SAMPLE_A, SAMPLE_B, equal_var=True, alternative=alternative)
    assert result.p_value == pytest.approx(pooled.pvalue, abs=CLOSE)
    assert result.df == len(SAMPLE_A) + len(SAMPLE_B) - 2


def test_paired_differs_from_independent():
    paired = sl.paired_t(AFTER, BEFORE, show=False)
    independent = sl.two_sample_t(AFTER, BEFORE, show=False)
    assert paired.p_value < independent.p_value


# --- 2. duality of tests and intervals ---------------------------------------------------------------
def test_two_sided_tests_reject_exactly_when_the_interval_misses_mu0():
    rng = np.random.default_rng(SEED)
    for _ in range(DUALITY_CASES):
        n = int(rng.integers(3, 30))
        x = rng.normal(0.0, 1.0, n)
        mu0 = float(rng.normal(0.0, 0.6))
        alpha = float(rng.choice([0.01, 0.05, 0.10]))
        t_int = sl.t_interval(x, conf=1 - alpha, show=False)
        t_res = sl.t_test(x, mu0=mu0, alpha=alpha, show=False)
        assert t_res.reject == (not t_int.lower <= mu0 <= t_int.upper)
        z_int = sl.z_interval(x, sigma=1.0, conf=1 - alpha, show=False)
        z_res = sl.z_test(x, sigma=1.0, mu0=mu0, alpha=alpha, show=False)
        assert z_res.reject == (not z_int.lower <= mu0 <= z_int.upper)


def test_one_sided_tests_against_one_sided_bounds():
    rng = np.random.default_rng(SEED + 1)
    for _ in range(DUALITY_CASES):
        n = int(rng.integers(3, 30))
        x = rng.normal(0.0, 1.0, n)
        mu0 = float(rng.normal(0.0, 0.6))
        alpha = 0.05
        lower_bound = x.mean() - stats.t.isf(alpha, n - 1) * x.std(ddof=1) / math.sqrt(n)
        upper_bound = x.mean() + stats.t.isf(alpha, n - 1) * x.std(ddof=1) / math.sqrt(n)
        assert sl.t_test(x, mu0=mu0, alternative="greater", show=False).reject == (mu0 < lower_bound)
        assert sl.t_test(x, mu0=mu0, alternative="less", show=False).reject == (mu0 > upper_bound)


# --- 3. coverage and power ---------------------------------------------------------------------------
def test_t_coverage_is_near_the_level(capsys):
    result = sl.coverage("t", sl.normal(5.0, 2.0), n=8, reps=8000, seed=SEED)
    se = math.sqrt(0.95 * 0.05 / 8000)
    assert abs(result.share - 0.95) <= SD_BAND * se
    assert result.reps == 8000 and result.hits == round(result.share * 8000)
    assert result.se == pytest.approx(math.sqrt(result.share * (1 - result.share) / 8000))
    assert "coverage" in capsys.readouterr().out


def test_z_with_s_at_n_5_against_the_exact_t_coverage():
    exact = 2 * stats.t.cdf(stats.norm.isf(0.025), 4) - 1
    result = sl.coverage("z with s", sl.normal(0.0, 1.0), n=5, reps=20000, seed=SEED, show=False)
    assert abs(result.share - exact) <= SD_BAND * math.sqrt(exact * (1 - exact) / 20000)
    assert result.share < 0.92


def test_z_coverage_with_sigma_known():
    result = sl.coverage("z", sl.exponential(1.0), n=40, reps=6000, seed=SEED, show=False)
    assert abs(result.share - 0.95) < 0.02


def test_proportion_coverage_against_exact_enumeration():
    n, p = 20, 0.3
    k = np.arange(n + 1)
    ph = k / n
    covered = np.abs(ph - p) <= stats.norm.isf(0.025) * np.sqrt(ph * (1 - ph) / n)
    exact = float((stats.binom(n, p).pmf(k) * covered).sum())
    result = sl.coverage("proportion", sl.bernoulli(p), n=n, reps=20000, seed=SEED, show=False)
    assert abs(result.share - exact) <= SD_BAND * math.sqrt(exact * (1 - exact) / 20000)


def test_interval_plot_draws_count_intervals_and_marks_the_misses():
    fig, ax = plt.subplots()
    sl.interval_plot(ax, "t", sl.normal(0.0, 1.0), n=6, count=30, seed=SEED)
    segments = [line for line in ax.lines if len(line.get_xdata()) == 2 and line.get_ydata()[0] >= 1]
    assert len(segments) == 30
    dashed = [line for line in segments if line.get_linestyle() == "--"]
    assert str(len(dashed)) in ax.get_title()
    for line in segments:
        lo, hi = line.get_xdata()
        assert (line.get_linestyle() == "--") == (not lo <= 0.0 <= hi)


def test_power_z_against_the_closed_form_with_both_tails():
    k = 0.004 * math.sqrt(9) / 0.01            # a shift of 0.004 with sigma 0.01, n = 9
    z = stats.norm.isf(0.025)
    want = stats.norm.cdf(k - z) + stats.norm.cdf(-k - z)
    assert sl.power_z(10.004, mu0=10.0, sigma=0.01, n=9, show=False) == pytest.approx(want, abs=EXACT)


def test_power_z_at_the_null_is_alpha():
    for alternative in ("two-sided", "greater", "less"):
        assert sl.power_z(3.0, mu0=3.0, sigma=1.0, n=10, alpha=0.05, alternative=alternative,
                          show=False) == pytest.approx(0.05, abs=EXACT)


@pytest.mark.parametrize("alternative, sign", [("greater", 1), ("less", -1)])
def test_power_z_one_sided(alternative, sign):
    k = 0.5 * math.sqrt(16) / 2.0
    want = stats.norm.cdf(k - stats.norm.isf(0.05))
    got = sl.power_z(sign * 0.5, mu0=0.0, sigma=2.0, n=16, alternative=alternative, show=False)
    assert got == pytest.approx(want, abs=EXACT)


def test_power_z_prints_beta(capsys):
    sl.power_z(1.0, mu0=0.0, sigma=2.0, n=16)
    out = capsys.readouterr().out
    assert "both tails" in out and "beta = 1 - power" in out


def test_simulate_power_is_near_power_z(capsys):
    want = sl.power_z(0.4, mu0=0.0, sigma=1.0, n=20, show=False)
    got = sl.simulate_power(0.4, mu0=0.0, sigma=1.0, n=20, reps=8000, seed=SEED)
    assert abs(got - want) <= SD_BAND * math.sqrt(want * (1 - want) / 8000)
    assert "simulated samples" in capsys.readouterr().out


@pytest.mark.parametrize("alternative", ["greater", "less"])
def test_simulate_power_one_sided(alternative):
    shift = 0.5 if alternative == "greater" else -0.5
    want = sl.power_z(shift, mu0=0.0, sigma=1.0, n=10, alternative=alternative, show=False)
    got = sl.simulate_power(shift, mu0=0.0, sigma=1.0, n=10, alternative=alternative, reps=8000, seed=SEED,
                            show=False)
    assert abs(got - want) <= SD_BAND * math.sqrt(want * (1 - want) / 8000)


def test_power_curve_draws_the_power_and_alpha():
    fig, ax = plt.subplots()
    sl.power_curve(ax, mu0=0.0, sigma=1.0, n=4)
    curve = ax.lines[0]
    x, y = np.asarray(curve.get_xdata()), np.asarray(curve.get_ydata())
    assert len(x) == sl.POWER_CURVE_POINTS and x[0] == pytest.approx(-sl.POWER_CURVE_SPAN * 0.5)
    assert y.min() == pytest.approx(0.05, abs=1e-3)
    assert y[0] == pytest.approx(sl.power_z(x[0], mu0=0.0, sigma=1.0, n=4, show=False))
    assert ax.lines[1].get_ydata()[0] == pytest.approx(0.05)


def test_power_curve_with_given_means():
    fig, ax = plt.subplots()
    sl.power_curve(ax, mu0=0.0, sigma=1.0, n=4, alternative="greater", mu_values=[0.0, 1.0])
    assert list(ax.lines[0].get_ydata()) == pytest.approx(
        [0.05, sl.power_z(1.0, mu0=0.0, sigma=1.0, n=4, alternative="greater", show=False)])


# --- 4. sample sizes at the boundary ----------------------------------------------------------------
def test_round_up_at_the_floating_point_boundary():
    raw = 1.96 ** 2 * 0.25 / 0.02 ** 2
    assert raw < 2401                                 # 2400.9999999999995 in floating point
    assert sl._round_up(raw) == 2401                  # not 2400 (truncation), not 2402
    assert sl._round_up(25.000000000000004) == 25     # a whole number stays that number
    assert sl._round_up(24.01) == 25 and sl._round_up(24.5) == 25 and sl._round_up(24.99) == 25


def test_sample_size_mean_rounds_up(capsys):
    # z = 1.959964, sigma 3, margin 1.2: (1.959964 x 2.5)^2 = 24.01 -> 25
    assert sl.sample_size_mean(3.0, 1.2) == 25
    out = capsys.readouterr().out
    assert "rounded UP: n = 25" in out and "table's z" in out


def test_sample_size_mean_at_99():
    raw = (stats.norm.isf(0.005) * 2.0 / 0.5) ** 2
    assert sl.sample_size_mean(2.0, 0.5, conf=0.99, show=False) == math.ceil(raw)


def test_sample_size_mean_of_an_exact_whole_number():
    z = stats.norm.isf(0.025)
    assert sl.sample_size_mean(1.0, z / 5, show=False) == 25


def test_sample_size_proportion_default_p_and_the_table_form(capsys):
    assert sl.sample_size_proportion(0.02) == 2401
    out = capsys.readouterr().out
    assert "with the table's z: 2401" in out and "rounded up: 2401" in out


def test_sample_size_proportion_with_a_planning_value():
    raw = stats.norm.isf(0.025) ** 2 * 0.2 * 0.8 / 0.03 ** 2
    assert sl.sample_size_proportion(0.03, p=0.2, show=False) == math.ceil(raw)


def test_sample_size_power_by_hand(capsys):
    # shift 1, sigma 2, two-sided 0.05, power 0.80: ((1.959964 + 0.841621) x 2)^2 = 31.40 -> 32
    assert sl.sample_size_power(1.0, sigma=2.0, power=0.80) == 32
    assert "far tail" in capsys.readouterr().out


def test_sample_size_power_one_sided_and_its_power():
    n = sl.sample_size_power(0.5, sigma=1.0, power=0.90, alternative="greater", show=False)
    assert n == math.ceil(((stats.norm.isf(0.05) + stats.norm.isf(0.10)) / 0.5) ** 2)
    assert sl.power_z(0.5, mu0=0.0, sigma=1.0, n=n, alternative="greater", show=False) >= 0.90
    assert sl.power_z(0.5, mu0=0.0, sigma=1.0, n=n - 1, alternative="greater", show=False) < 0.90


# --- 5. CLT helpers ----------------------------------------------------------------------------------
def test_sample_means_shape_mean_and_sd():
    dist = sl.exponential(0.5)                  # mean 2, SD 2
    means = sl.sample_means(dist, 9, 6000, seed=SEED)
    assert means.shape == (6000,)
    se = 2.0 / 3.0
    assert abs(means.mean() - 2.0) <= SD_BAND * se / math.sqrt(6000)
    assert means.std() == pytest.approx(se, rel=0.05)


def test_sample_means_reproducible_and_rng():
    a = sl.sample_means(sl.poisson(3), 4, 50, seed=SEED)
    b = sl.sample_means(sl.poisson(3), 4, 50, seed=SEED)
    assert np.array_equal(a, b)
    rng = np.random.default_rng(SEED)
    c = sl.sample_means(sl.poisson(3), 4, 50, rng=rng)
    assert np.array_equal(a, c)


def test_normal_approximation_with_and_without_the_correction(capsys):
    # Bin(100, 0.4): mean 40, SD sqrt(24) = 4.898979; P(X <= 45)
    sd = math.sqrt(24)
    with_cc = sl.normal_approximation(100, 0.4, b=45)
    assert with_cc == pytest.approx(stats.norm.cdf((45.5 - 40) / sd), abs=EXACT)
    without = sl.normal_approximation(100, 0.4, b=45, correction=False, show=False)
    assert without == pytest.approx(stats.norm.cdf(5 / sd), abs=EXACT)
    out = capsys.readouterr().out
    assert "45.5" in out and "exact binomial" in out and f"{stats.binom(100, 0.4).cdf(45):.4f}" in out


def test_normal_approximation_two_ends_and_upper_tail():
    sd = math.sqrt(100 * 0.4 * 0.6)
    both = sl.normal_approximation(100, 0.4, a=35, b=45, show=False)
    assert both == pytest.approx(stats.norm.cdf(5.5 / sd) - stats.norm.cdf(-4.5 / sd), abs=EXACT)
    upper = sl.normal_approximation(100, 0.4, a=45, show=False)
    assert upper == pytest.approx(stats.norm.sf(5.5 / sd), abs=EXACT)


def test_normal_approximation_warns_when_the_rule_fails(capsys):
    sl.normal_approximation(30, 0.1, b=2)
    assert "WARNING" in capsys.readouterr().out


def test_clt_plot_draws_the_simulated_means_and_the_clt_curve():
    fig, ax = plt.subplots()
    dist = sl.exponential(1.0)
    sl.clt_plot(ax, dist, 16, reps=1500, seed=SEED)
    heights = [patch.get_height() for patch in ax.patches]
    widths = [patch.get_width() for patch in ax.patches]
    assert sum(h * w for h, w in zip(heights, widths, strict=True)) == pytest.approx(1.0)
    curve = ax.lines[0]
    se = 1.0 / 4.0
    assert max(curve.get_ydata()) == pytest.approx(1 / (se * math.sqrt(2 * math.pi)), rel=1e-3)
    means = sl.sample_means(dist, 16, 1500, seed=SEED)
    lefts = [patch.get_x() for patch in ax.patches]
    assert min(lefts) == pytest.approx(means.min())


# --- 6. estimation helpers ---------------------------------------------------------------------------
def test_likelihood_grid_finds_the_exponential_mle(capsys):
    times = np.array([0.4, 1.9, 0.7, 2.6, 1.1, 0.3])      # made up: 1/x-bar = 6/7.0
    result = sl.likelihood_grid(lambda lam: times.size * np.log(lam) - lam * times.sum(), 0.1, 3.0)
    assert abs(result.best - 1 / times.mean()) <= result.step
    assert result.step == pytest.approx(2.9 / (sl.GRID_POINTS - 1))
    assert result.value == pytest.approx(times.size * math.log(result.best) - result.best * times.sum())
    assert "largest at" in capsys.readouterr().out


def test_likelihood_grid_with_a_function_of_one_number_only():
    result = sl.likelihood_grid(lambda lam: -(lam - 2.0) ** 2 if lam > 0 else -math.inf, 0.0, 4.0, points=401,
                                show=False)
    assert result.best == pytest.approx(2.0, abs=0.01)


def test_likelihood_grid_says_when_the_maximum_is_at_an_end(capsys):
    sl.likelihood_grid(lambda x: x, 0.0, 1.0, points=11)
    assert "END of the grid" in capsys.readouterr().out


def test_likelihood_grid_draws_the_curve():
    fig, ax = plt.subplots()
    sl.likelihood_grid(lambda x: -(x - 1) ** 2, 0.0, 2.0, points=21, ax=ax, show=False)
    assert len(ax.lines[0].get_xdata()) == 21


def test_mse_study_against_the_exact_bias_and_variance(capsys):
    sigma, n, reps = 3.0, 5, 20000
    table = sl.mse_study({"s^2": "s2", "divisor n": "var_n"}, sl.normal(0.0, sigma), n=n,
                         true_value=sigma ** 2, reps=reps, seed=SEED)
    s4 = sigma ** 4
    var_s2, var_n = 2 * s4 / (n - 1), 2 * (n - 1) * s4 / n ** 2
    assert abs(table.loc["s^2", "bias"]) <= SD_BAND * math.sqrt(var_s2 / reps)
    band = SD_BAND * math.sqrt(var_n / reps)
    assert table.loc["divisor n", "bias"] == pytest.approx(-sigma ** 2 / n, abs=band)
    assert table.loc["s^2", "variance"] == pytest.approx(var_s2, rel=0.05)
    assert table.loc["divisor n", "variance"] == pytest.approx(var_n, rel=0.05)
    for row in table.index:
        variance, bias = table.loc[row, "variance"], table.loc[row, "bias"]
        assert table.loc[row, "MSE"] == pytest.approx(variance + bias ** 2)
    assert "MSE = variance + bias^2" in capsys.readouterr().out


def test_mse_equals_the_mean_squared_error_of_the_estimates():
    table = sl.mse_study(["mean"], sl.normal(1.0, 2.0), n=4, true_value=0.0, reps=3000, seed=SEED, show=False)
    rng = np.random.default_rng(SEED)
    samples = sl.normal(1.0, 2.0).rvs(size=(3000, 4), random_state=rng)
    assert table.loc["mean", "MSE"] == pytest.approx(np.mean(samples.mean(axis=1) ** 2))
    assert table.loc["mean", "bias"] == pytest.approx(samples.mean() - 0.0)


def test_mse_study_names_and_functions():
    table = sl.mse_study({"median": "median", "trimmed": "trimmed", "sd": "sd", "max": np.max},
                         sl.normal(0.0, 1.0), n=10, true_value=0.0, reps=400, seed=SEED, show=False)
    assert list(table.columns) == ["mean", "bias", "variance", "MSE"]
    assert list(table.index) == ["median", "trimmed", "sd", "max"]
    assert table.loc["max", "bias"] > 1.0


def test_the_median_is_less_efficient_than_the_mean_for_normal_data():
    table = sl.mse_study(["mean", "median"], sl.normal(0.0, 1.0), n=5, true_value=0.0, reps=20000, seed=SEED,
                         show=False)
    assert table.loc["median", "variance"] / table.loc["mean", "variance"] == pytest.approx(1.434, rel=0.05)


# --- 7. refusals in words ----------------------------------------------------------------------------
REFUSALS = [
    (lambda: sl.t_interval(SAMPLE_A, conf=95, show=False), "write 0.95"),
    (lambda: sl.z_interval(SAMPLE_A, sigma=1.0, conf=0.0, show=False), "between 0 and 1"),
    (lambda: sl.z_test(SAMPLE_A, sigma=1.0, mu0=10, alpha=5, show=False), "write 0.05"),
    (lambda: sl.t_test(SAMPLE_A, mu0=10, alternative="two-tailed", show=False), "alternative"),
    (lambda: sl.t_test(SAMPLE_A, mu0=10, alternative="bigger", show=False), "greater"),
    (lambda: sl.t_interval([3.0], show=False), "at least 2"),
    (lambda: sl.t_interval(n=1, xbar=3.0, s=1.0, show=False), "at least 2"),
    (lambda: sl.z_interval(SAMPLE_A, sigma=0.0, show=False), "standard deviation"),
    (lambda: sl.z_interval(SAMPLE_A, sigma=-1.0, show=False), "not a variance"),
    (lambda: sl.t_interval(n=10, xbar=3.0, s=-1.0, show=False), "standard deviation"),
    (lambda: sl.proportion_interval(12, 10, show=False), "cannot exceed n"),
    (lambda: sl.proportion_interval(-1, 10, show=False), "at least 0"),
    (lambda: sl.proportion_interval(2.5, 10, show=False), "whole number"),
    (lambda: sl.proportion_test(5, 10, 0.0, show=False), "strictly between 0 and 1"),
    (lambda: sl.proportion_test(5, 10, 1.5, show=False), "between 0 and 1"),
    (lambda: sl.critical("t", 0.025, df=0.5), "at least 1"),
    (lambda: sl.critical("t", 0.025), "degrees of freedom"),
    (lambda: sl.critical("z", 0.025, df=4), "no degrees of freedom"),
    (lambda: sl.critical("z", 1.5), "between 0 and 1"),
    (lambda: sl.critical("z", 2.5), "percentage"),
    (lambda: sl.critical("G", 0.05, df=3), "dist_name"),     # "F" is a name since Block 4 (Session 27)
    (lambda: sl.t_dist(0), "at least 1"),
    (lambda: sl.chi2_dist("3"), "number"),
    (lambda: sl.sample_means(sl.normal(0, 1), 3, 10, seed=1, rng=np.random.default_rng(1)), "not both"),
    (lambda: sl.sample_means(sl.normal(0, 1), 1000, 10_000, seed=1), "fewer"),
    (lambda: sl.sample_means([1, 2, 3], 3, 10), "distribution"),
    (lambda: sl.coverage("wald", sl.normal(0, 1), 5, show=False), "method"),
    (lambda: sl.coverage("proportion", sl.normal(0, 1), 5, show=False), "Bernoulli"),
    (lambda: sl.mse_study(["mode"], sl.normal(0, 1), 5, 0.0, show=False), "unknown estimator"),
    (lambda: sl.mse_study({"x": "average"}, sl.normal(0, 1), 5, 0.0, show=False), "unknown estimator"),
    (lambda: sl.mse_study("s2", sl.normal(0, 1), 5, 0.0, show=False), "dict"),
    (lambda: sl.likelihood_grid(lambda x: x, 2.0, 1.0), "low < high"),
    (lambda: sl.likelihood_grid(3.0, 1.0, 2.0), "function"),
    (lambda: sl.likelihood_grid(lambda x: np.full(np.shape(x), np.nan), 1.0, 2.0), "no finite value"),
    (lambda: sl.normal_approximation(10, 0.5, show=False), "give a, b or both"),
    (lambda: sl.normal_approximation(10, 0.0, b=3, show=False), "strictly between"),
    (lambda: sl.normal_approximation(10, 0.5, a=6, b=3, show=False), "must not exceed"),
    (lambda: sl.sample_size_mean(1.0, 0.0, show=False), "positive"),
    (lambda: sl.sample_size_proportion(0.02, p=1.2, show=False), "between 0 and 1"),
    (lambda: sl.sample_size_power(0.0, sigma=1.0, power=0.9, show=False), "must not be 0"),
    (lambda: sl.sample_size_power(1.0, sigma=1.0, power=90, show=False), "write 0.9"),
    (lambda: sl.paired_t([1.0, 2.0, 3.0], [1.0, 2.0], show=False), "same length"),
    (lambda: sl.z_test(SAMPLE_A, n=8, sigma=1.0, mu0=0.0, show=False), "not both"),
    (lambda: sl.t_test(n=8, xbar=1.0, mu0=0.0, show=False), "all the summary numbers"),
    (lambda: sl.variance_interval(n=8, show=False), "both summary numbers"),
    (lambda: sl.variance_test(SAMPLE_A, s=1.0, sigma0=1.0, show=False), "not both"),
    (lambda: sl.variance_test(SAMPLE_A, sigma0=0.0, show=False), "standard deviation"),
    (lambda: sl.power_z(1.0, mu0=0.0, sigma=1.0, n=0, show=False), "at least 1"),
]


@pytest.mark.parametrize("call, words", REFUSALS, ids=[w for _, w in REFUSALS])
def test_refusals_in_words(call, words):
    with pytest.raises(sl.StatlibError, match=words):
        call()


# --- 8. reproducibility and house rules -------------------------------------------------------------
def test_same_seed_same_draws_and_rng_used():
    a = sl.coverage("t", sl.normal(0, 1), n=5, reps=500, seed=SEED, show=False)
    b = sl.coverage("t", sl.normal(0, 1), n=5, reps=500, seed=SEED, show=False)
    assert a == b
    rng = np.random.default_rng(SEED)
    assert sl.coverage("t", sl.normal(0, 1), n=5, reps=500, rng=rng, show=False) == a
    assert sl.simulate_power(0.5, mu0=0, sigma=1, n=5, reps=300, seed=SEED, show=False) == sl.simulate_power(
        0.5, mu0=0, sigma=1, n=5, reps=300, seed=SEED, show=False)


def test_nothing_touches_the_global_random_state():
    before = np.random.get_state()[1].copy()
    sl.sample_means(sl.normal(0, 1), 3, 10, seed=1)
    sl.coverage("z", sl.normal(0, 1), n=3, reps=10, seed=1, show=False)
    sl.mse_study(["mean"], sl.normal(0, 1), 3, 0.0, reps=10, seed=1, show=False)
    sl.simulate_power(0.1, mu0=0, sigma=1, n=3, reps=10, seed=1, show=False)
    assert np.array_equal(before, np.random.get_state()[1])


@pytest.mark.parametrize("name", NEW_FUNCTIONS)
def test_every_new_function_is_listed_and_cites_the_course(name):
    assert name in sl.__doc__.split("Exercises")[0], f"{name} is not in the Contents of statlib"
    doc = getattr(sl, name).__doc__
    assert "Ross" in doc and "Devore" in doc and "Session" in doc, name


def test_the_code_is_ascii_and_returns_named_tuples():
    assert pathlib.Path(sl.__file__).read_text(encoding="utf-8").isascii()
    for kind in (sl.GridMax, sl.Interval, sl.VarianceInterval, sl.Coverage, sl.TestResult):
        assert issubclass(kind, tuple) and kind._fields
    assert sl.TestResult._fields == ("statistic", "p_value", "critical", "reject", "alternative", "df")
    assert sl.Interval._fields == ("estimate", "lower", "upper", "margin", "critical", "df", "conf")


def test_the_constants_of_the_block():
    assert (sl.TWO_SIDED, sl.GREATER, sl.LESS) == ("two-sided", "greater", "less")
    assert sl.NORMAL_RULE_COUNT == 10 and sl.CONTINUITY == 0.5
    assert sl.DEFAULT_REPS == 10_000 and sl.CLT_REPS == 2_000 and sl.GRID_POINTS == 1001
    assert sl.INTERVALS_SHOWN == 50
    assert sl.ESTIMATOR_NAMES == ("mean", "median", "trimmed", "s2", "var_n", "sd")


def test_p_values_are_printed_with_a_floor(capsys):
    sl.z_test(n=100, xbar=10.0, sigma=1.0, mu0=0.0)
    assert "p-value = below 0.0001" in capsys.readouterr().out


def test_mse_study_returns_a_dataframe():
    table = sl.mse_study(["mean"], sl.normal(0, 1), 3, 0.0, reps=10, seed=1, show=False)
    assert isinstance(table, pd.DataFrame) and table.index.name == "estimator"


def test_no_name_of_the_module_is_defined_twice():
    # a second definition silently replaces the first (a private helper of Block 1 was once shadowed)
    import ast
    from collections import Counter
    tree = ast.parse(pathlib.Path(sl.__file__).read_text(encoding="ascii"))
    names = Counter(node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef)))
    assert [name for name, count in names.items() if count > 1] == []


def test_two_sample_t_pooled_statistic_weights_the_variances_by_their_df():
    # made-up samples of different sizes and spreads whose means are close (the p-value is not tiny)
    x, y = (5.1, 4.8, 5.6, 5.0, 4.7, 5.3), (5.2, 6.1, 4.2, 5.9, 4.4, 6.3, 4.9, 5.8, 4.5, 5.6)
    result = sl.two_sample_t(x, y, pooled=True, show=False)
    reference = stats.ttest_ind(x, y, equal_var=True)
    assert result.statistic == pytest.approx(reference.statistic, rel=1e-9)
    assert result.p_value == pytest.approx(reference.pvalue, rel=1e-9)
