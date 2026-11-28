"""Tests of the corrections of statlib after the three reviews of Block 3 (notebooks 12-15; 2026-11-28).

The answer checker's typical mistakes and its replies to a whole result (beginner review B1, B3, B5, B6), the
refusals in words (code review C1, C4, C6, C7, C9, C12), the signed critical value (C8), the printed lines
the notebooks rely on (C2, M13, M14, M17) and the test gaps that the code review's mutants showed (C2). Every
number is MADE UP or computed here with scipy and numpy (the tests are published: no example of Ross or
Devore). Run from the notebooks folder:

    python -m pytest tests/test_statlib_block3_corrections.py
"""

import math
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from scipy import stats  # noqa: E402

import statlib as sl  # noqa: E402

SEED = 2061
SD_BAND = 4                     # a simulated value lies within 4 standard errors of the exact one
EXACT = 1e-12
ALPHA, CONF = 0.05, 0.95
SAMPLE = (10.2, 9.8, 10.5, 10.1, 9.6, 10.4, 10.0, 9.9)             # made up (mm)
OTHER = (4.1, 5.3, 3.8, 4.9, 5.5, 4.4, 5.0, 4.7, 5.2, 4.0, 4.6)
SPREAD_LOW = (1.02, 0.98, 1.01, 0.99, 1.00, 1.03, 0.97, 1.00)       # s far below sigma_0 = 0.1


def said(capsys) -> str:
    return capsys.readouterr().out


# --- the typical mistakes (B1) ---------------------------------------------------------------------------
def test_a_mistake_gets_its_own_reply_and_never_the_answer(capsys):
    assert sl.check("SD(X-bar_4)", 2, 1.0, atol=5e-5, mistakes=[(2.0, sl.MISTAKE_SD_FOR_SE)]) is False
    out = said(capsys)
    assert out.startswith("SD(X-bar_4): not yet (that uses the SD of ONE value") and "1.0" not in out


def test_a_rounding_of_a_mistake_gets_its_reply(capsys):
    lower_tail = stats.norm.cdf(-0.46)                                    # 0.3228 for P(Z >= -0.46)
    sl.check("p", 0.32, stats.norm.sf(-0.46), mistakes=[(lower_tail, sl.MISTAKE_COMPLEMENT)])
    assert "that is the other side" in said(capsys)


def test_an_accepted_value_is_correct_even_near_a_mistake(capsys):
    assert sl.check("x", 1.08, 1.0, atol=0.1, mistakes=[(1.15, "a mistake")]) is True
    assert said(capsys) == "x: correct\n"


def test_a_mistake_that_the_check_accepts_is_refused():
    with pytest.raises(sl.StatlibError, match="accepts as the answer"):
        sl.check("x", 1.0, 1.0, mistakes=[(1.0 + 1e-9, "a mistake")])
    with pytest.raises(sl.StatlibError, match="accepts as the answer"):
        sl.check_interval("i", (1, 2), (1.0, 2.0), atol=0.1, mistakes=[((1.05, 2.05), "a mistake")])


@pytest.mark.parametrize("mistakes", ["one tail", {1.0: "r"}, [(1.0,)], [(1.0, "")], [("a", "r")],
                                      [((1.0, 2.0), "r")], [(np.nan, "r")], 3.0])
def test_a_malformed_list_of_mistakes_is_refused(mistakes):
    with pytest.raises(sl.StatlibError):
        sl.check("x", 5.0, 1.0, mistakes=mistakes)


def test_no_mistakes_leaves_the_replies_as_before(capsys):
    sl.check("x", 0.6, 0.55)
    assert said(capsys) == "x: not yet (your value 0.6, try again)\n"


# the beginner review's cases (B1), with the values each mistake gives computed here
def test_the_reviewers_cases_get_their_replies(capsys):
    se14 = 11.8 / math.sqrt(14)
    t95 = stats.t.isf(0.025, 13)
    cases = [
        ("12 E1", 2, 1.0, 5e-5, [(2.0, sl.MISTAKE_SD_FOR_SE)], "SD of ONE value"),
        ("14 E1 z", 6.181218, t95 * se14, 2e-3, [(stats.norm.isf(0.025) * se14, sl.MISTAKE_Z_FOR_T)],
         "normal's z"),
        ("15 E1 beta", 0.6915, stats.norm.cdf(-0.5), 5e-5, [(stats.norm.sf(-0.5), sl.MISTAKE_POWER_BETA)],
         "swapped"),
        ("15 E2 one tail", 0.058768011, 2 * stats.norm.sf(1.5652), 2e-3,
         [(stats.norm.sf(1.5652), sl.MISTAKE_ONE_TAIL)], "ONE tail"),
        ("15 E3 two tails", 0.0244, stats.norm.sf(2.25), 5e-5,
         [(2 * stats.norm.sf(2.25), sl.MISTAKE_TWO_TAILS)], "BOTH tails"),
        ("15 E4 z", 1.645, stats.t.isf(0.05, 9), 5e-4,
         [(stats.norm.isf(0.05), sl.MISTAKE_Z_FOR_T), (stats.t.isf(0.025, 9), sl.MISTAKE_TWO_SIDED_CRITICAL)],
         "normal's z"),
        ("15 E4 two-sided", 2.262, stats.t.isf(0.05, 9), 5e-4,
         [(stats.norm.isf(0.05), sl.MISTAKE_Z_FOR_T), (stats.t.isf(0.025, 9), sl.MISTAKE_TWO_SIDED_CRITICAL)],
         "two-sided critical value"),
        ("15 E5 lower tail", 0.32275811, stats.norm.sf(-0.46), 5e-4,
         [(stats.norm.cdf(-0.46), sl.MISTAKE_COMPLEMENT)], "other side"),
        ("14 E4 rounded down", 2238, 2239, 0.0, [(2238, sl.MISTAKE_ROUNDED_DOWN)], "rounded UP"),
    ]
    for label, value, expected, atol, mistakes, words in cases:
        assert sl.check(label, value, expected, atol=atol, mistakes=mistakes) is False
        assert words in said(capsys), label


def test_an_interval_mistake_gets_its_reply(capsys):
    sigma2, sigma = (1.108, 3.517), (math.sqrt(1.108), math.sqrt(3.517))
    sl.check_interval("sigma", sigma2, sigma, atol=2e-3, mistakes=[(sigma2, sl.MISTAKE_VARIANCE_INTERVAL)])
    assert "that is the interval for sigma^2" in said(capsys)
    assert sl.check_interval("sigma", sigma, sigma, atol=2e-3, mistakes=[(sigma2, "x")]) is True


# --- percentages (B5) ----------------------------------------------------------------------------------
def test_a_percentage_with_few_digits_is_named(capsys):
    sl.check("days", 6.00, 125 / 2085, atol=5e-4)
    assert "looks like a percentage" in said(capsys)
    sl.check("small", 0.5, 0.006)                         # not 100 times the share: no "percentage"
    assert "try again" in said(capsys)


def test_an_interval_in_percentages_is_named(capsys):
    sl.check_interval("poll", (33.65, 40.35), (0.3365, 0.4035), atol=5e-4)
    assert "your ends look like percentages" in said(capsys)


# --- a whole result typed (B3) ---------------------------------------------------------------------------
def test_a_whole_result_gets_the_names_of_its_fields(capsys):
    result = sl.t_test(list(SAMPLE), mu0=10.0, show=False)
    sl.check("p", result, result.p_value)
    out = said(capsys)
    assert "(TestResult)" in out and ".statistic, .p_value, .critical" in out
    grid = sl.likelihood_grid(lambda lam: 10 * np.log(lam) - 20 * lam, 0.1, 1.0, show=False)
    sl.check("best", grid, grid.best)
    assert "(GridMax)" in said(capsys)
    interval = sl.t_interval(list(SAMPLE), show=False)
    sl.check_interval("i", interval, (interval.lower, interval.upper))
    assert "type its two ends, (r.lower, r.upper)" in said(capsys)
    spread = sl.variance_interval(list(SAMPLE), show=False)
    sl.check_interval("s", spread, (spread.sd_lower, spread.sd_upper))
    assert "(r.sd_lower, r.sd_upper)" in said(capsys)
    sl.check("share", sl.coverage("z", sl.normal(0, 1), n=4, reps=50, seed=SEED, show=False), 0.95)
    assert "(Coverage)" in said(capsys)


# --- word answers (B6) ------------------------------------------------------------------------------------
@pytest.mark.parametrize("typed", ["Type 2", "II", "type II error", "a miss", "Type-II", "type 2 error"])
def test_the_forms_of_type_ii_are_accepted(typed, capsys):
    assert sl.check_choice("e", typed, sl.ERROR_TYPE_II, sl.ERROR_WORDS, sl.ERROR_SYNONYMS) is True


def test_no_error_and_type_i_are_words_of_their_own(capsys):
    assert sl.check_choice("e", "the decision is right", sl.ERROR_NONE, sl.ERROR_WORDS, sl.ERROR_SYNONYMS)
    assert not sl.check_choice("e", "Type I", sl.ERROR_NONE, sl.ERROR_WORDS, sl.ERROR_SYNONYMS)
    assert said(capsys).endswith("e: not yet, try again\n")


@pytest.mark.parametrize("typed", ["do not reject the null hypothesis", "fail to reject the null hypothesis",
                                   "H0 is not rejected", "we do not reject H0"])
def test_the_long_decisions_are_accepted(typed):
    assert sl.check_choice("d", typed, sl.DECISION_KEEP, sl.DECISION_WORDS, sl.DECISION_SYNONYMS)


@pytest.mark.parametrize("typed", ["H0 is true", "H_0 true", "keep H0"])
def test_h0_is_true_gets_the_never_accepted_reply(typed, capsys):
    assert not sl.check_choice("d", typed, sl.DECISION_KEEP, sl.DECISION_WORDS, sl.DECISION_SYNONYMS)
    assert "H0 is never accepted" in said(capsys)


def test_np_var_on_groups_gets_a_hint():
    groups = pd.Series([1.0, 2.0, 3.0, 4.0]).groupby([1, 1, 2, 2])
    with pytest.raises(TypeError) as error:
        np.var(groups)
    assert sl.hint_for(error.value) == sl.GROUPBY_ADVICE


# --- refusals in words (C1, C4, C6, C7, C12) ---------------------------------------------------------------
@pytest.mark.parametrize("call, words", [
    (lambda: sl.t_test([5.0] * 6, mu0=4), "all the values are equal"),
    (lambda: sl.two_sample_t([1, 1, 1], [2, 2, 2]), "both samples have s = 0"),
    (lambda: sl.two_sample_t([1, 1, 1], [2, 2, 2], pooled=True), "both samples have s = 0"),
    (lambda: sl.paired_t([2, 3, 4], [1, 2, 3]), "every difference is the same"),
    (lambda: sl.paired_t(SAMPLE, SAMPLE), "every difference is the same"),
    (lambda: sl.variance_test([3.0, 3.0, 3.0], sigma0=1), "all the values are equal"),
    (lambda: sl.sample_size_proportion(0.02, p=0), "strictly between 0 and 1"),
    (lambda: sl.sample_size_proportion(0.02, p=1), "strictly between 0 and 1"),
    (lambda: sl.sample_size_power(1, sigma=1, power=0.01), "not above alpha"),
    (lambda: sl.sample_size_power(1, sigma=1, power=ALPHA), "not above alpha"),
    (lambda: sl.sample_size_power(-1, sigma=1, power=0.9, alternative="greater"), "the other way"),
    (lambda: sl.sample_size_power(1, sigma=1, power=0.9, alternative="less"), "the other way"),
    (lambda: sl.normal_approximation(150, 0.4, b=50.5), "whole endpoints"),
    (lambda: sl.normal_approximation(150, 0.4, a=2.5), "whole endpoints"),
    (lambda: sl.likelihood_grid(lambda lam: [lam, lam], 0.1, 1.0), "one number"),
    (lambda: sl.likelihood_grid(lambda lam: "big", 0.1, 1.0), "one number"),
    (lambda: sl.likelihood_grid(lambda lam: -lam, 0.0, 1.0, points=2), "points"),
    (lambda: sl.mse_study([lambda x: x.mean(), lambda x: np.median(x)], sl.normal(0, 1), n=3, true_value=0,
                          reps=10, seed=SEED), "the same label"),
    (lambda: sl.mse_study(["mean", "mean"], sl.normal(0, 1), n=3, true_value=0, reps=10, seed=SEED),
     "the same label"),
    (lambda: sl.mse_study({"two": lambda x: x[:2]}, sl.normal(0, 1), n=3, true_value=0, reps=10, seed=SEED),
     "one number per sample"),
    (lambda: sl.mse_study(["mean"], sl.normal(0, 1), n=1, true_value=0, reps=10, seed=SEED), "n"),
    (lambda: sl.variance_interval(n=1, s=1.0), "n"),
    (lambda: sl.coverage("t", sl.normal(0, 1), n=1, reps=10, seed=SEED), "n"),
    (lambda: sl.power_curve(plt.subplots()[1], mu0=0, sigma=1, n=4, mu_values=1.0), "at least 2"),
])
def test_refusals_in_words(call, words):
    with pytest.raises(sl.StatlibError, match=words):
        call()
    plt.close("all")


def test_what_the_refusals_still_allow(capsys):
    assert sl.two_sample_t([1, 1, 1], [1, 2, 3], show=False).df > 0           # one constant sample is fine
    assert sl.sample_size_power(-1, sigma=1, power=0.9, alternative="less", show=False) >= 1
    assert sl.normal_approximation(150, 0.4, b=50.5, correction=False, show=False) > 0
    assert sl.coverage("proportion", sl.bernoulli(0.3), n=1, reps=20, seed=SEED, show=False).reps == 20
    share = sl.coverage("proportion", sl.binomial(1, 0.3), n=30, reps=200, seed=SEED, show=False).share
    assert 0 <= share <= 1                                                     # Bin(1, p) is a Bernoulli
    assert sl._round_up(0.0) == 1 and sl._round_up(25.000001) == 26 and sl._round_up(25 + 1e-12) == 25


def test_a_value_outside_the_range_of_loglik_counts_as_minus_infinity():
    grid = sl.likelihood_grid(lambda lam: 10 * math.log(lam) - 20 * lam, 0.0, 2.0, points=201, show=False)
    assert grid.best == pytest.approx(0.5)


def test_likelihood_grid_skips_nan_and_infinite_values():
    def loglik(lam):
        return np.where(lam < 0.5, np.nan, np.where(np.isclose(lam, 0.6), np.inf, -(lam - 1.5) ** 2))

    grid = sl.likelihood_grid(loglik, 0.0, 2.0, points=201, show=False)
    assert grid.best == pytest.approx(1.5) and grid.value == pytest.approx(0.0)


# --- the signed critical value (C8) ----------------------------------------------------------------------
def test_critical_is_signed_on_the_side_of_h1(capsys):
    z_less = sl.z_test(n=4, xbar=-1.0, sigma=1.0, mu0=0.0, alternative="less")
    assert z_less.critical == pytest.approx(-stats.norm.isf(ALPHA))
    assert "reject when z < -1.645" in said(capsys)
    p_less = sl.proportion_test(40, 100, 0.5, alternative="less", show=False)
    assert p_less.critical == pytest.approx(-stats.norm.isf(ALPHA))
    v_less = sl.variance_test(SPREAD_LOW, sigma0=0.1, alternative="less", show=False)
    assert v_less.critical == pytest.approx(stats.chi2.ppf(ALPHA, len(SPREAD_LOW) - 1))
    v_two = sl.variance_test(SAMPLE, sigma0=0.1, show=False)
    assert v_two.critical == pytest.approx(stats.chi2.isf(ALPHA / 2, len(SAMPLE) - 1))
    assert all(r.statistic < r.critical for r in (z_less, p_less, v_less)) == all(
        r.reject for r in (z_less, p_less, v_less))


def test_the_two_sided_variance_test_uses_the_lower_tail_when_s_is_small():
    result = sl.variance_test(SPREAD_LOW, sigma0=0.1, show=False)
    df = len(SPREAD_LOW) - 1
    chi = df * np.var(SPREAD_LOW, ddof=1) / 0.1 ** 2
    assert result.p_value == pytest.approx(2 * stats.chi2.cdf(chi, df), rel=EXACT)


# --- the proportion interval outside [0, 1] (C9) ----------------------------------------------------------
def test_an_end_outside_zero_one_is_said(capsys):
    interval = sl.proportion_interval(2, 30)
    assert interval.lower < 0 and "an end lies outside [0, 1]" in said(capsys)
    sl.proportion_interval(15, 30)
    assert "outside [0, 1]" not in said(capsys)


# --- printed lines the notebooks rely on (C2, M13, M14, M17) ----------------------------------------------
def test_step_5_says_the_decision_in_the_course_words(capsys):
    sl.z_test(n=25, xbar=1.0, sigma=1.0, mu0=0.0)
    assert "5. decision at alpha = 0.05: reject H0 (the p-value is at most alpha)" in said(capsys)
    sl.z_test(n=4, xbar=0.1, sigma=1.0, mu0=0.0)
    assert ("5. decision at alpha = 0.05: do not reject H0 (the p-value is above alpha; this does not show "
            "that H0 is true)") in said(capsys)


@pytest.mark.parametrize("alternative, words", [("two-sided", "H1: mu is not 0"), ("greater", "H1: mu > 0"),
                                                ("less", "H1: mu < 0")])
def test_the_hypotheses_line(alternative, words, capsys):
    sl.t_test(list(SAMPLE), mu0=0, alternative=alternative)
    assert f"1. H0: mu = 0, {words} ({alternative})" in said(capsys)


def test_the_printouts_write_mu_0_p_0_sigma_0_and_d_bar(capsys):
    sl.z_test(n=4, xbar=1.0, sigma=1.0, mu0=0.0, unit="mm")
    out = said(capsys)
    assert "z = (x-bar - mu_0) / (sigma / sqrt(n))" in out and out.splitlines()[1].endswith("[mm]")
    sl.t_test(list(SAMPLE), mu0=10)
    assert "t = (x-bar - mu_0) / (s / sqrt(n))" in said(capsys)
    sl.proportion_test(40, 100, 0.5)
    out = said(capsys)
    assert "z = (p-hat - p_0) / sqrt(p_0 (1 - p_0) / n)" in out and "n p_0 and n (1 - p_0)" in out
    sl.variance_test(list(SAMPLE), sigma0=0.3)
    assert "chi-square = (n - 1) s^2 / sigma_0^2" in said(capsys)
    sl.paired_t(list(SAMPLE), list(reversed(SAMPLE)))
    assert "t = (d-bar - mu_0) / (s_d / sqrt(n))" in said(capsys)
    value = sl.power_z(1.0, mu0=0.0, sigma=2.0, n=9)
    out = said(capsys)
    assert "k = (mu_1 - mu_0) sqrt(n) / sigma" in out and f"beta = 1 - power = {1 - value:.4f}" in out
    assert "mu0" not in out


def test_welch_df_is_printed_with_four_decimals_and_rounded_down(capsys):
    result = sl.two_sample_t(SAMPLE, OTHER)
    va, vb = np.var(SAMPLE, ddof=1) / len(SAMPLE), np.var(OTHER, ddof=1) / len(OTHER)
    df = (va + vb) ** 2 / (va ** 2 / (len(SAMPLE) - 1) + vb ** 2 / (len(OTHER) - 1))
    assert result.df == pytest.approx(df, rel=EXACT)
    assert (f"{df:.4f} degrees of freedom (Welch; rounded down for a table: {math.floor(df)})"
            in said(capsys))


def test_the_rule_line_of_the_proportion_interval_gives_both_counts(capsys):
    sl.proportion_interval(30, 100)
    assert "n p-hat and n (1 - p-hat) = 30 and 70 are both at least 10" in said(capsys)


def test_the_rule_holds_at_exactly_n_p_10(capsys):
    sl.normal_approximation(100, 0.1, b=10)
    out = said(capsys)
    assert "the rule: n p = 10" in out and "WARNING" not in out


@pytest.mark.parametrize("conf", [0.90, 0.99])
def test_the_two_sample_and_paired_intervals_use_their_level(conf, capsys):
    sl.two_sample_t(SAMPLE, OTHER, conf=conf)
    out = said(capsys)
    a, b = np.array(SAMPLE), np.array(OTHER)
    se = math.sqrt(a.var(ddof=1) / a.size + b.var(ddof=1) / b.size)
    df = sl.two_sample_t(SAMPLE, OTHER, show=False).df
    half = stats.t.isf((1 - conf) / 2, df) * se
    decimals = sl._decimals_of(half)
    difference = a.mean() - b.mean()
    assert f"[{difference - half:.{decimals}f}, {difference + half:.{decimals}f}]" in out
    sl.paired_t(SAMPLE, list(reversed(SAMPLE)), conf=conf)
    d = a - a[::-1]
    low, high = stats.t.interval(conf, d.size - 1, loc=d.mean(), scale=stats.sem(d))
    decimals = sl._decimals_of((high - low) / 2)
    assert f"interval for mu_d: [{low:.{decimals}f}, {high:.{decimals}f}]" in said(capsys)


def test_paired_t_cuts_a_long_list_of_differences(capsys):
    x = np.arange(25, dtype=float)
    sl.paired_t(x + np.linspace(0, 1, 25) ** 2, x)
    assert "... (25 in all)" in said(capsys)


def test_the_ends_of_an_interval_have_four_significant_digits_of_the_margin(capsys):
    assert [sl._decimals_of(m) for m in (0.003313, 49.11, 15.68, 0.0196)] == [6, 2, 2, 5]
    result = sl.z_interval(n=35, xbar=25.0117, sigma=0.010)
    assert f"[{result.lower:.6f}, {result.upper:.6f}]" in said(capsys)
    assert result.critical == pytest.approx(stats.norm.isf(0.025), rel=EXACT)


# --- simulations and estimators the tests did not reach (C2) ----------------------------------------------
def test_simulated_power_two_sided_below_mu_0():
    exact = sl.power_z(-0.5, mu0=0.0, sigma=1.0, n=20, show=False)
    reps = 4000
    share = sl.simulate_power(-0.5, mu0=0.0, sigma=1.0, n=20, reps=reps, seed=SEED, show=False)
    assert abs(share - exact) <= SD_BAND * math.sqrt(exact * (1 - exact) / reps)


def test_mse_study_sd_and_trimmed():
    n, reps = 4, 20000
    table = sl.mse_study(["sd"], sl.normal(0, 1), n=n, true_value=1.0, reps=reps, seed=SEED, show=False)
    c4 = math.sqrt(2 / (n - 1)) * math.gamma(n / 2) / math.gamma((n - 1) / 2)       # E[S] / sigma
    assert table.loc["sd", "mean"] == pytest.approx(c4, abs=0.01)
    samples = sl._draws(sl.normal(0, 1), 10, 300, SEED, None)
    trimmed = sl.mse_study(["trimmed"], sl.normal(0, 1), n=10, true_value=0.0, reps=300, seed=SEED,
                           show=False)
    expected = np.mean([sl.trimmed_mean(row) for row in samples])
    assert trimmed.loc["trimmed", "mean"] == pytest.approx(expected, rel=EXACT)


class _Constant:
    """A 'distribution' whose draws are all 0, with SD 1: the CLT curve must still span +- sigma/sqrt(n)."""

    def rvs(self, size, random_state):
        return np.zeros(size)

    def mean(self):
        return 0.0

    def std(self):
        return 1.0


def test_plots_span_the_standard_error():
    fig, ax = plt.subplots()
    sl.clt_plot(ax, _Constant(), 4, reps=10, seed=SEED)
    curve = ax.lines[0].get_xdata()
    assert curve.min() == pytest.approx(-0.5) and curve.max() == pytest.approx(0.5)
    fig2, ax2 = plt.subplots()
    sl.power_curve(ax2, mu0=10.0, sigma=2.0, n=4)
    x = ax2.lines[0].get_xdata()
    assert x.min() == pytest.approx(10.0 - sl.POWER_CURVE_SPAN * 1.0) and sl.POWER_CURVE_SPAN == 4.0
    plt.close("all")


def test_the_exact_value_of_a_non_whole_endpoint_without_the_correction(capsys):
    sl.normal_approximation(20, 0.5, a=8.5, b=11.5, correction=False)
    exact = stats.binom.cdf(11, 20, 0.5) - stats.binom.cdf(8, 20, 0.5)          # X takes whole values
    assert f"exact binomial {exact:.4f}" in said(capsys)


def test_the_duplicate_label_message_names_a_dict():
    with pytest.raises(sl.StatlibError) as error:
        sl.mse_study(["mean", "mean"], sl.normal(0, 1), n=3, true_value=0, reps=10, seed=SEED)
    assert "give a dict {label: name or function} with a different label" in str(error.value)


def test_the_boundaries_the_code_review_named():
    assert sl._decide(ALPHA, ALPHA) is True                       # p = alpha: reject (p <= alpha)
    assert sl._p_text(sl.P_FLOOR) == "0.0001" and sl._p_text(sl.P_FLOOR / 2) == "below 0.0001"
    assert sl._round_up(4e9 + 1e-3) == 4_000_000_000              # the whole-number tolerance is relative
    means = sl.sample_means(sl.normal(0, 1), 1000, sl.MAX_SIMULATIONS // 1000, seed=SEED)
    assert means.size == sl.MAX_SIMULATIONS // 1000               # exactly MAX_SIMULATIONS draws: allowed


# --- final pass of Block 3 (re-check R1, R2, R3, R6, R7, R9, R14) ----------------------------------------
ROUNDING_DIGITS = range(1, 8)   # significant digits of the roundings tried by the property test
PROPERTY_CASES = 400            # made-up answers of the property test
MISTAKE_OFFSETS = (0.004, 0.01, 0.03, 0.08)   # relative distances of the made-up mistakes from the answer


def _round_significant(value: float, digits: int) -> float:
    return float(f"{value:.{digits - 1}e}")


def test_a_coarse_rounding_of_the_answer_is_rounded_not_a_mistake(capsys):
    # 14 E4: 2240 is 2239 rounded (up); 2238 is the rounded-down mistake
    assert sl.check("n", 2240, 2239, round_up=True, mistakes=[(2238, sl.MISTAKE_ROUNDED_DOWN)]) is False
    assert "your value 2240 is the right one rounded" in said(capsys)
    sl.check("n", 2238, 2239, round_up=True, mistakes=[(2238, sl.MISTAKE_ROUNDED_DOWN)])
    assert "rounded UP, never down" in said(capsys)
    # 12 E1: 1.1 is 1.1184 rounded; 1.1071 (divisor n) is the mistake
    assert sl.check("sd", 1.1, 1.118365, atol=5e-5, mistakes=[(1.107124, sl.MISTAKE_DIVISOR_N)]) is False
    assert "your value 1.1 is the right one rounded" in said(capsys)
    sl.check("sd", 1.107, 1.118365, atol=5e-5, mistakes=[(1.107124, sl.MISTAKE_DIVISOR_N)])
    assert "divisor n" in said(capsys)


def test_no_rounding_of_the_answer_ever_gets_a_mistake_reply(capsys):
    rng = np.random.default_rng(SEED)
    replies = ("MISTAKE-ABOVE", "MISTAKE-BELOW")
    tried = 0
    for _ in range(PROPERTY_CASES):
        want = float(10.0 ** rng.uniform(-4, 4))
        offset = float(rng.choice(MISTAKE_OFFSETS))
        mistakes = [(want * (1 + offset), replies[0]), (want * (1 - offset), replies[1])]
        for digits in ROUNDING_DIGITS:
            typed = _round_significant(want, digits)
            if not sl._rounded(typed, want):
                continue
            if sl.check("x", typed, want, mistakes=mistakes):
                said(capsys)                                    # within the tolerance: correct
                continue
            tried += 1
            out = said(capsys)
            assert "the right one rounded" in out and not any(r in out for r in replies), (typed, want)
    assert tried > PROPERTY_CASES


def test_interval_ends_rounded_never_get_a_mistake_reply(capsys):
    sl.check_interval("i", (480.5, 494.1), (480.4869, 494.1131), atol=5e-4,
                      mistakes=[((480.5, 494.1), "MISTAKE")])
    assert "MISTAKE" not in said(capsys)
    sl.check_interval("i", (480.5, 494.1), (480.4869, 494.1131), atol=5e-4,
                      mistakes=[((480.49, 494.11), "MISTAKE")])
    assert "MISTAKE" not in said(capsys)
    sl.check_interval("i", (470.0, 500.0), (480.4869, 494.1131), atol=5e-4,
                      mistakes=[((470.0, 500.0), "MISTAKE")])
    assert "MISTAKE" in said(capsys)


def test_a_tie_rounds_half_away_from_zero(capsys):
    # 13 E4: 27 is the median of all 66, not 27.5 rounded; 28 is 27.5 rounded
    sl.check("median", 27, 27.5, atol=5e-3)
    assert said(capsys) == "median: not yet (your value 27, try again)\n"
    sl.check("median", 28, 27.5, atol=5e-3)
    assert "is the right one rounded" in said(capsys)
    assert sl._rounded(-28, -27.5) and not sl._rounded(-27, -27.5)


def test_a_tie_also_accepts_what_numpy_prints(capsys):
    # np.round(16.50625, 4) = 16.5062 (the stored float is just below the tie): a copied printout is rounded
    assert float(np.round(16.50625, 4)) == 16.5062
    assert sl._rounded(16.5063, 16.50625) and sl._rounded(16.5062, 16.50625)
    sl.check("mean", 16.5062, 16.50625)
    assert "is the right one rounded" in said(capsys)
    assert float(np.round(27.5)) == 28 and sl._rounded(28, 27.5) and not sl._rounded(27, 27.5)
    assert float(np.round(-27.5)) == -28 and sl._rounded(-28, -27.5) and not sl._rounded(-27, -27.5)
    assert sl._rounded(26, 26.5) and sl._rounded(27, 26.5)       # half to even (26) and away from 0 (27)
    assert not sl._rounded(25, 26.5) and not sl._rounded(28, 26.5)
    assert not sl._rounded(27, 27.5 + 1e-9) and sl._rounded(28, 27.5 - 1e-9)    # float noise at a tie


def test_mistakes_of_a_list_in_any_order_are_validated_sorted():
    with pytest.raises(sl.StatlibError, match="accepts as the answer"):
        sl.check("modes", None, [3.0, 1.0], any_order=True, mistakes=[([1.0, 3.0], "a mistake")])


def _no_number(reply: str) -> bool:
    return re.search(r"(?<![Hh])\d", reply) is None           # H0 and H1 are names, not numbers


def test_the_sd_for_se_reply_fits_a_z_a_probability_and_a_margin():
    reply = sl.MISTAKE_SD_FOR_SE
    assert "uses the SD of ONE value where the SD of the mean is needed" in reply
    assert "SE = SD / sqrt(n)" in reply and _no_number(reply) and not reply.startswith("that is the SD")


def test_the_two_tails_reply_does_not_need_a_p_value():
    reply = sl.MISTAKE_TWO_TAILS
    assert "the alarm side" in reply and "p-value" not in reply and _no_number(reply)


@pytest.mark.parametrize("typed", ["no", "yes"])
def test_no_and_yes_are_not_error_words(typed, capsys):
    assert not sl.check_choice("e", typed, sl.ERROR_NONE, sl.ERROR_WORDS, sl.ERROR_SYNONYMS)
    assert said(capsys) == "e: not yet (not one of the words: no error, Type I, Type II)\n"


@pytest.mark.parametrize("typed", ["we fail to reject H0", "fail to reject", "retain H0", "We retain H_0",
                                   "H0 is retained", "we fail to reject the null hypothesis"])
def test_more_decision_synonyms(typed):
    assert sl.check_choice("d", typed, sl.DECISION_KEEP, sl.DECISION_WORDS, sl.DECISION_SYNONYMS)


def test_a_malformed_list_of_mistakes_fails_before_any_answer():
    with pytest.raises(sl.StatlibError):
        sl.check("x", None, 1.0, mistakes=[(1.0,)])
    with pytest.raises(sl.StatlibError, match="accepts as the answer"):
        sl.check("x", None, 1.0, mistakes=[(1.0, "a mistake")])
    with pytest.raises(sl.StatlibError):
        sl.check("x", "1.0", 1.0, mistakes="one tail")


def test_a_list_rounded_in_part_is_rounded_not_a_mistake(capsys):
    want = [997 / 417, 5.0]                                   # 2.390887 and an exact entry
    sl.check("pair", [2.39, 5.0], want, mistakes=[([2.39, 5.0], "MISTAKE")])
    out = said(capsys)
    assert "your values are the right ones rounded" in out and "MISTAKE" not in out
