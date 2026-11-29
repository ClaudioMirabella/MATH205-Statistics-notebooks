"""Tests of the Block 4 helpers of statlib (notebooks 16-21; Sessions 23-30): regression, correlation, the
chi-square tests, one-way ANOVA, control charts and capability, the bootstrap.

Oracles (scipy's linregress, pearsonr, chisquare, chi2_contingency, f_oneway and bootstrap; numpy's lstsq;
the matrix formula of a prediction; numerical integration and the published three-decimal tables of the
control-chart constants), the pooling rule, the charts on hand-computed subgroups, the refusals in words, the
checker's new replies and words, and the house rules. Every number is MADE UP for the tests (the tests are
published: no example of Ross or Devore). Run from the notebooks folder:

    python -m pytest tests/test_statlib_block4.py
"""

import inspect
import json
import math
import pathlib
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from scipy import integrate, stats  # noqa: E402

import statlib as sl  # noqa: E402

SEED = 2063
EXACT = 1e-12
CLOSE = 1e-9
SD_BAND = 4                      # a simulated share lies within 4 binomial standard errors of the exact one
CONF, ALPHA = 0.95, 0.05
# made-up pairs: a strain gauge's reading (mV) against a known force (kN)
FORCE = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0)
READING = (2.9, 5.2, 6.8, 9.4, 10.7, 13.1, 15.2, 16.6)
# made-up groups: the hardness of three heat treatments
GROUP_A = (61.2, 60.8, 62.0, 61.5, 60.9)
GROUP_B = (63.1, 62.4, 63.8, 62.9)
GROUP_C = (60.1, 59.8, 60.6, 60.3, 59.9, 60.4)
# made-up subgroups of 4 (a gauge's readings, mm): hand-computed means 10.05, 10.025, 9.975, 10.025, 10.0
SUBGROUPS = ((10.1, 10.0, 10.0, 10.1), (10.0, 10.1, 10.0, 10.0), (9.9, 10.0, 10.0, 10.0),
             (10.0, 10.0, 10.1, 10.0), (10.0, 9.9, 10.1, 10.0))
HAND_MEANS = (10.05, 10.025, 9.975, 10.025, 10.0)
HAND_RANGES = (0.1, 0.1, 0.1, 0.1, 0.2)
# the published three-decimal table of the control-chart constants (standard table values, facts)
TABLE = {2: (1.128, 0.853, 0.7979), 3: (1.693, 0.888, 0.8862), 4: (2.059, 0.880, 0.9213),
         5: (2.326, 0.864, 0.9400), 6: (2.534, 0.848, 0.9515), 7: (2.704, 0.833, 0.9594),
         8: (2.847, 0.820, 0.9650), 9: (2.970, 0.808, 0.9693), 10: (3.078, 0.797, 0.9727)}
ROSS_C4_5 = 0.9399851            # Ross Table 13.1, c(5): its seventh decimal is off by 5 (gamma: 0.9399856)
NEW_FUNCTIONS = ("fit_line", "regression_table", "predict", "residual_plots", "correlation",
                 "correlation_test", "chisq_gof", "pool_cells", "chisq_independence", "f_dist",
                 "anova_oneway",
                 "control_constants", "xbar_r_chart", "xbar_s_chart", "run_rules", "average_run_length",
                 "p_chart", "np_chart", "c_chart", "capability", "bootstrap", "bootstrap_plot")
NEW_MISTAKES = ("MISTAKE_X_ON_Y", "MISTAKE_R_FOR_R2", "MISTAKE_R2_FOR_R", "MISTAKE_SLOPE_ZERO",
                "MISTAKE_MEAN_FOR_NEW", "MISTAKE_NEW_FOR_MEAN", "MISTAKE_DF_N_MINUS_2",
                "MISTAKE_DIVIDE_BY_OBSERVED", "MISTAKE_DF_CELLS", "MISTAKE_DF_NO_ESTIMATE", "MISTAKE_YATES",
                "MISTAKE_SD_FOR_VAR", "MISTAKE_RANGE_FOR_SIGMA", "MISTAKE_ARL", "MISTAKE_C_CHART",
                "MISTAKE_CP_FOR_CPK", "MISTAKE_SERIES_FOR_PARALLEL", "MISTAKE_CPK_FOR_CP",
                "MISTAKE_CI_FOR_PI_WIDTH",
                # corrections of 2026-11-28 (beginner review B3, B10, B20)
                "MISTAKE_Z_FOR_T_LINE", "MISTAKE_T_SIGN", "MISTAKE_OTHER_CHART")


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def said(capsys) -> str:
    return capsys.readouterr().out


# --- 1. oracles: regression and correlation ----------------------------------------------------------
def test_fit_line_against_linregress_and_lstsq():
    fit = sl.fit_line(FORCE, READING, show=False)
    ref = stats.linregress(FORCE, READING)
    assert (fit.b1, fit.b0) == pytest.approx((ref.slope, ref.intercept), abs=CLOSE)
    design = np.column_stack([np.ones(len(FORCE)), FORCE])
    (b0, b1), *_ = np.linalg.lstsq(design, np.array(READING), rcond=None)
    assert (fit.b0, fit.b1) == pytest.approx((b0, b1), abs=CLOSE)
    assert fit.r2 == pytest.approx(ref.rvalue ** 2, abs=CLOSE)


def test_fit_line_sums_residuals_and_s_by_hand():
    x, y = np.array(FORCE), np.array(READING)
    fit = sl.fit_line(x, y, show=False)
    assert fit.sxx == pytest.approx(((x - x.mean()) ** 2).sum(), abs=EXACT)
    assert fit.sxy == pytest.approx(((x - x.mean()) * (y - y.mean())).sum(), abs=CLOSE)
    assert fit.residuals.sum() == pytest.approx(0.0, abs=CLOSE)
    assert fit.s == pytest.approx(math.sqrt((fit.residuals ** 2).sum() / (x.size - 2)), abs=EXACT)
    assert fit.ybar == pytest.approx(fit.b0 + fit.b1 * fit.xbar, abs=CLOSE)     # through (x-bar, y-bar)
    assert fit.r2 == pytest.approx(1 - fit.sse / fit.syy, abs=EXACT)


def test_fit_line_prints_the_steps_with_units(capsys):
    sl.fit_line([1, 2, 3], [2, 4, 7], x_unit="kN", y_unit="mV")
    out = said(capsys)
    for line in ("Sxx = sum (x - x-bar)^2 = 2", "b1 = Sxy / Sxx = 5 / 2 = 2.5 mV per kN",
                 "residuals e = y - y-hat: ", "R^2 = 1 - SSE / Syy", "sqrt(SSE / (n - 2))"):
        assert line in out


def test_fit_line_takes_the_units_from_the_column_names(capsys):
    df = pd.DataFrame({"force [kN]": FORCE, "reading [mV]": READING})
    sl.fit_line(df["force [kN]"], df["reading [mV]"])
    assert "mV per kN" in said(capsys)


def test_fit_line_lists_at_most_twenty_residuals(capsys):
    x = np.arange(30.0)
    sl.fit_line(x, x + np.sin(x))
    assert "(30 in all)" in said(capsys)


def test_regression_table_against_linregress():
    fit = sl.fit_line(FORCE, READING, show=False)
    table = sl.regression_table(fit, show=False)
    ref = stats.linregress(FORCE, READING)
    assert table.rows.loc["b1", "SE"] == pytest.approx(ref.stderr, abs=CLOSE)
    assert table.rows.loc["b0", "SE"] == pytest.approx(ref.intercept_stderr, abs=CLOSE)
    assert table.rows.loc["b1", "p-value"] == pytest.approx(ref.pvalue, rel=1e-8)
    assert table.f == pytest.approx(table.rows.loc["b1", "t"] ** 2, rel=1e-10)     # F = t^2
    assert table.f_p == pytest.approx(table.rows.loc["b1", "p-value"], rel=1e-8)
    assert table.df == len(FORCE) - 2


def test_regression_table_intervals_use_t_with_n_minus_2():
    fit = sl.fit_line(FORCE, READING, show=False)
    table = sl.regression_table(fit, conf=0.90, show=False)
    t = stats.t.isf(0.05, len(FORCE) - 2)
    se = table.rows.loc["b1", "SE"]
    assert (table.rows.loc["b1", "lower"], table.rows.loc["b1", "upper"]) == pytest.approx(
        (fit.b1 - t * se, fit.b1 + t * se), abs=CLOSE)


def test_regression_table_prints_the_table_and_the_f_line(capsys):
    sl.regression_table(sl.fit_line(FORCE, READING, show=False))
    out = said(capsys)
    assert "t_(0.025, 6) = 2.447" in out and "b1 (slope)" in out and "F = SSR / (SSE / 6)" in out
    assert "t^2 of the slope" in out and "SE(b1) = s / sqrt(Sxx)" in out


@pytest.mark.parametrize("kind", ["mean", "new"])
def test_predict_against_the_matrix_formula(kind):
    x, y = np.array(FORCE), np.array(READING)
    fit = sl.fit_line(x, y, show=False)
    x0 = 3.7
    design = np.column_stack([np.ones(x.size), x])
    v = np.array([1.0, x0])
    leverage = v @ np.linalg.inv(design.T @ design) @ v
    extra = 1.0 if kind == "new" else 0.0
    margin = stats.t.isf(0.025, x.size - 2) * fit.s * math.sqrt(extra + leverage)
    result = sl.predict(fit, x0, kind=kind, show=False)
    assert result.estimate == pytest.approx(fit.b0 + fit.b1 * x0, abs=CLOSE)
    assert (result.lower, result.upper) == pytest.approx((result.estimate - margin, result.estimate + margin),
                                                         abs=CLOSE)


def test_the_prediction_interval_is_wider_and_narrowest_at_x_bar():
    fit = sl.fit_line(FORCE, READING, show=False)
    mean, new = sl.predict(fit, 2.0, show=False), sl.predict(fit, 2.0, kind="new", show=False)
    assert new.margin > mean.margin
    at_center = sl.predict(fit, fit.xbar, show=False)
    assert at_center.margin < mean.margin
    assert at_center.margin == pytest.approx(stats.t.isf(0.025, 6) * fit.s / math.sqrt(fit.n), abs=CLOSE)


def test_predict_prints_both_formulas_and_warns_outside_the_data(capsys):
    fit = sl.fit_line(FORCE, READING, show=False)
    sl.predict(fit, 4.0)
    out = said(capsys)
    assert "sqrt(1/n + (x0 - x-bar)^2 / Sxx)" in out and "sqrt(1 + 1/n" in out and "warning" not in out
    sl.predict(fit, 20.0, kind="new")
    out = said(capsys)
    assert "warning: x0 = 20 is outside the x values of the data (1 to 8)" in out
    assert "ONE NEW reading" in out


def test_predict_at_the_end_of_the_data_is_no_extrapolation(capsys):
    sl.predict(sl.fit_line(FORCE, READING, show=False), 8.0)
    assert "warning" not in said(capsys)


def test_residual_plots_draw_three_panels():
    fit = sl.fit_line(FORCE, READING, show=False)
    axes = sl.residual_plots(fit)
    assert len(axes) == 3
    xs = axes[0].lines[0].get_xdata()
    assert np.allclose(np.sort(xs), FORCE)
    assert np.allclose(axes[1].lines[0].get_ydata(), fit.residuals)


def test_correlation_by_hand_and_against_numpy(capsys):
    r = sl.correlation(FORCE, READING)
    assert r == pytest.approx(np.corrcoef(FORCE, READING)[0, 1], abs=CLOSE)
    assert r ** 2 == pytest.approx(sl.fit_line(FORCE, READING, show=False).r2, abs=CLOSE)      # r^2 = R^2
    assert "r = Sxy / sqrt(Sxx Syy)" in said(capsys)


def test_correlation_keeps_the_sign():
    assert sl.correlation(FORCE, -np.array(READING), show=False) < 0


def test_correlation_test_against_pearsonr_and_the_slope_t():
    result = sl.correlation_test(FORCE, READING, show=False)
    ref = stats.pearsonr(FORCE, READING)
    assert result.p_value == pytest.approx(ref.pvalue, rel=1e-8)
    table = sl.regression_table(sl.fit_line(FORCE, READING, show=False), show=False)
    assert result.statistic == pytest.approx(table.rows.loc["b1", "t"], rel=1e-10)
    assert result.df == len(FORCE) - 2


def test_correlation_test_from_the_sums_and_from_r():
    x, y = np.array(FORCE), np.array(READING)
    sxx, syy = ((x - x.mean()) ** 2).sum(), ((y - y.mean()) ** 2).sum()
    sxy = ((x - x.mean()) * (y - y.mean())).sum()
    from_sums = sl.correlation_test(n=x.size, sxx=sxx, syy=syy, sxy=sxy, show=False)
    from_r = sl.correlation_test(n=x.size, r=sxy / math.sqrt(sxx * syy), show=False)
    from_data = sl.correlation_test(x, y, show=False)
    assert from_sums.statistic == pytest.approx(from_data.statistic, rel=1e-10)
    assert from_r.statistic == pytest.approx(from_data.statistic, rel=1e-10)


def test_correlation_test_by_hand_uses_n_minus_2():
    r, n = 0.3, 20
    result = sl.correlation_test(n=n, r=r, show=False)
    assert result.statistic == pytest.approx(r * math.sqrt(n - 2) / math.sqrt(1 - r ** 2), abs=EXACT)
    assert result.p_value == pytest.approx(2 * stats.t.sf(result.statistic, n - 2), abs=EXACT)


def test_correlation_test_with_a_negative_r_and_one_sided():
    less = sl.correlation_test(n=30, r=-0.4, alternative="less", show=False)
    two = sl.correlation_test(n=30, r=-0.4, show=False)
    assert less.statistic < 0 and less.p_value == pytest.approx(two.p_value / 2, abs=EXACT)
    assert less.critical < 0


def test_correlation_test_prints_the_five_steps(capsys):
    sl.correlation_test(FORCE, READING)
    out = said(capsys)
    assert "H0: rho = 0" in out and "t = r sqrt(n - 2) / sqrt(1 - r^2)" in out and "s_x =" in out
    assert "5. decision at alpha = 0.05: reject H0" in out


# --- 1. oracles: chi-square and ANOVA ---------------------------------------------------------------
GOF_OBSERVED = (31, 22, 27, 20)                     # made up: four outcomes of 100 trials
GOF_PROBS = (0.25, 0.25, 0.30, 0.20)


def test_chisq_gof_against_scipy():
    result = sl.chisq_gof(GOF_OBSERVED, probs=GOF_PROBS, show=False)
    ref = stats.chisquare(GOF_OBSERVED, np.array(GOF_PROBS) * sum(GOF_OBSERVED))
    assert result.statistic == pytest.approx(ref.statistic, abs=CLOSE)
    assert result.p_value == pytest.approx(ref.pvalue, abs=CLOSE)
    assert result.df == 3 and result.critical == pytest.approx(stats.chi2.isf(0.05, 3), abs=EXACT)


def test_chisq_gof_with_an_estimated_parameter_loses_a_degree_of_freedom():
    expected = np.array(GOF_PROBS) * sum(GOF_OBSERVED)
    result = sl.chisq_gof(GOF_OBSERVED, expected=expected, estimated=1, show=False)
    ref = stats.chisquare(GOF_OBSERVED, expected, ddof=1)
    assert result.df == 2 and result.p_value == pytest.approx(ref.pvalue, abs=CLOSE)


def test_chisq_gof_table_and_printout(capsys):
    result = sl.chisq_gof(GOF_OBSERVED, probs=GOF_PROBS, labels=["a", "b", "c", "d"])
    out = said(capsys)
    assert list(result.table.columns) == ["O", "E", "(O - E)^2/E"]
    assert list(result.table.index) == list("abcd")
    assert "k - 1 = 3 degrees of freedom" in out and "chi-square_(0.05, 3) = 7.815" in out
    assert result.table["(O - E)^2/E"].sum() == pytest.approx(result.statistic, abs=EXACT)


def test_chisq_gof_names_every_small_expected_count(capsys):
    sl.chisq_gof([2, 9, 9], probs=[0.1, 0.45, 0.45])
    out = said(capsys)
    assert "warning: expected counts below 5: 0 (E = 2)" in out and "sl.pool_cells" in out


def test_chisq_gof_takes_the_labels_of_a_series():
    observed = pd.Series([12, 18, 20], index=["low", "mid", "high"])
    result = sl.chisq_gof(observed, probs=[0.2, 0.4, 0.4], show=False)
    assert list(result.table.index) == ["low", "mid", "high"]


def test_pool_cells_from_the_upper_end(capsys):
    o, e, labels = sl.pool_cells([10, 20, 15, 4, 1], [9.0, 21.0, 14.0, 4.5, 1.5])
    assert list(o) == [10, 20, 15, 5] and list(e) == pytest.approx([9.0, 21.0, 14.0, 6.0])
    assert labels == ["0", "1", "2", "3 or more"]
    assert "pooled (every E at least 5): 4 classes" in said(capsys)


def test_pool_cells_from_the_lower_end():
    o, e, labels = sl.pool_cells([1, 3, 12, 20], [2.0, 3.5, 13.0, 17.5], show=False)
    assert list(o) == [4, 12, 20] and labels == ["1 or fewer", "2", "3"]
    assert list(e) == pytest.approx([5.5, 13.0, 17.5])


def test_pool_cells_both_ends_upper_first():
    o, e, labels = sl.pool_cells([2, 10, 20, 10, 3], [3.0, 9.0, 20.0, 10.0, 3.0], show=False)
    assert labels == ["1 or fewer", "2", "3 or more"] and list(o) == [12, 20, 13]
    assert sum(e) == pytest.approx(45.0)


def test_pool_cells_keeps_a_table_that_needs_nothing(capsys):
    o, e, labels = sl.pool_cells([10, 12, 8], [10.0, 10.0, 10.0])
    assert list(o) == [10, 12, 8] and labels == ["0", "1", "2"]
    assert "nothing to pool" in said(capsys)


def test_pool_cells_labels_the_joined_upper_class_by_its_first_value():
    _, _, labels = sl.pool_cells([20, 15, 3, 2], [20.0, 14.0, 4.0, 2.0], labels=["0", "1", "2", "3 or more"],
                                 show=False)
    assert labels == ["0", "1", "2 or more"]


def test_pool_cells_joins_an_already_pooled_label():
    # code review C6: the class that is kept already holds two values ("1 or 2"): it is named by its first
    _, _, labels = sl.pool_cells([20, 15, 2], [20.0, 14.0, 2.0], labels=["0", "1 or 2", "3"], show=False)
    assert labels == ["0", "1 or more"]


def test_pool_cells_joins_word_labels_with_a_plus():
    # code review C6: "or more" and "or fewer" only for count classes
    _, _, labels = sl.pool_cells([1, 10, 10, 1], [1.0, 10.0, 10.0, 1.0], labels=["Mon", "Tue", "Wed", "Thu"],
                                 show=False)
    assert labels == ["Mon + Tue", "Wed + Thu"]


def test_pool_cells_refuses_one_class_left():
    with pytest.raises(sl.StatlibError, match="too few classes for a test"):
        sl.pool_cells([2, 1, 1], [2.0, 1.0, 1.0], show=False)


def test_pooled_counts_give_a_test_with_the_right_degrees_of_freedom():
    o, e, _ = sl.pool_cells([10, 20, 15, 4, 1], [9.0, 21.0, 14.0, 4.5, 1.5], show=False)
    result = sl.chisq_gof(o, expected=e, show=False)
    assert result.df == 3


def test_chisq_independence_against_scipy_without_correction():
    table = [[20, 15, 5], [10, 25, 25]]
    result = sl.chisq_independence(table, show=False)
    ref = stats.chi2_contingency(table, correction=False)
    assert result.statistic == pytest.approx(ref.statistic, abs=CLOSE)
    assert result.p_value == pytest.approx(ref.pvalue, abs=CLOSE) and result.df == ref.dof
    assert np.allclose(result.table.to_numpy(), ref.expected_freq)


def test_chisq_independence_2x2_has_no_continuity_correction(capsys):
    table = [[30, 20], [18, 32]]
    result = sl.chisq_independence(table)
    corrected = stats.chi2_contingency(table, correction=True).statistic
    assert result.statistic != pytest.approx(corrected)
    assert result.statistic == pytest.approx(stats.chi2_contingency(table, correction=False).statistic)
    out = said(capsys)
    assert "no continuity correction" in out and "row total x column total / n" in out


def test_chisq_independence_takes_a_crosstab():
    a = pd.Series(["x", "x", "y", "y", "y", "x", "y", "x"] * 5)
    b = pd.Series(["u", "v", "u", "u", "v", "v", "u", "u"] * 5)
    result = sl.chisq_independence(pd.crosstab(a, b), show=False)
    assert list(result.table.index) == ["x", "y"] and list(result.table.columns) == ["u", "v"]


def test_f_dist_and_the_f_critical_value():
    assert round(sl.critical("F", 0.05, df=(2, 9)), 2) == 4.26          # a standard table value, a fact
    assert round(sl.critical("F", 0.05, df=(3, 20)), 3) == 3.098
    assert sl.f_dist(2, 9).isf(0.05) == pytest.approx(sl.critical("F", 0.05, df=(2, 9)), abs=EXACT)
    assert sl.f_dist(4, 30).mean() == pytest.approx(30 / 28, abs=EXACT)


def test_critical_f_is_the_upper_tail():
    value = sl.critical("F", 0.01, df=(4, 15))
    assert stats.f.sf(value, 4, 15) == pytest.approx(0.01, abs=EXACT)


def test_anova_against_f_oneway_and_the_decomposition():
    result = sl.anova_oneway(GROUP_A, GROUP_B, GROUP_C, show=False)
    ref = stats.f_oneway(GROUP_A, GROUP_B, GROUP_C)
    assert result.f == pytest.approx(ref.statistic, rel=1e-10) and result.p_value == pytest.approx(ref.pvalue)
    everything = np.concatenate([GROUP_A, GROUP_B, GROUP_C])
    assert result.sst == pytest.approx(((everything - everything.mean()) ** 2).sum(), abs=CLOSE)
    assert (result.df_treatment, result.df_error) == (2, everything.size - 3)
    assert result.critical == pytest.approx(stats.f.isf(0.05, 2, everything.size - 3), abs=EXACT)


def test_anova_from_the_summary_equals_anova_from_the_data():
    groups = (GROUP_A, GROUP_B, GROUP_C)
    summary = ([len(g) for g in groups], [np.mean(g) for g in groups], [np.std(g, ddof=1) for g in groups])
    from_data = sl.anova_oneway(*groups, show=False)
    from_summary = sl.anova_oneway(summary=summary, show=False)
    assert from_summary.f == pytest.approx(from_data.f, rel=1e-10)
    assert from_summary.sse == pytest.approx(from_data.sse, rel=1e-10)


def test_anova_summary_with_one_size_for_all():
    result = sl.anova_oneway(summary=(5, [10.0, 12.0, 11.0], [1.0, 1.5, 1.2]), show=False)
    assert result.df_error == 12
    assert result.mse == pytest.approx((1 + 1.5 ** 2 + 1.2 ** 2) / 3, abs=EXACT)


def test_anova_takes_a_pandas_grouping_and_names_the_groups(capsys):
    df = pd.DataFrame({"treatment": ["A"] * 5 + ["B"] * 4, "hardness": GROUP_A + GROUP_B})
    result = sl.anova_oneway(df.groupby("treatment")["hardness"])
    assert list(result.means.index) == ["A", "B"]
    assert result.f == pytest.approx(stats.f_oneway(GROUP_A, GROUP_B).statistic, rel=1e-10)
    out = said(capsys)
    assert "largest SD / smallest SD" in out and "treatments" in out and "F = MSTr / MSE" in out


def test_anova_with_two_groups_is_the_pooled_t_squared():
    result = sl.anova_oneway(GROUP_A, GROUP_B, show=False)
    t = stats.ttest_ind(GROUP_A, GROUP_B).statistic
    assert result.f == pytest.approx(t ** 2, rel=1e-10)


# --- 2. constants --------------------------------------------------------------------------------------
@pytest.mark.parametrize("n", list(range(2, 11)))
def test_control_constants_against_the_published_table(n):
    constants = sl.control_constants(n, show=False)
    d2, d3, c4 = TABLE[n]
    assert round(constants.d2, 3) == d2 and round(constants.d3, 3) == d3 and round(constants.c4, 4) == c4


@pytest.mark.parametrize("n", [2, 4, 5, 8])
def test_control_constants_against_an_independent_integration(n):
    d2 = integrate.quad(lambda x: 1 - (1 - stats.norm.cdf(x)) ** n - stats.norm.cdf(x) ** n, -np.inf,
                        np.inf)[0]

    def joint(y, x):
        return n * (n - 1) * (stats.norm.cdf(y) - stats.norm.cdf(x)) ** (n - 2) * stats.norm.pdf(x) * \
            stats.norm.pdf(y)

    second = integrate.dblquad(lambda y, x: (y - x) ** 2 * joint(y, x), -8, 8, lambda x: x, lambda x: 8)[0]
    constants = sl.control_constants(n, show=False)
    assert constants.d2 == pytest.approx(d2, abs=1e-8)
    assert constants.d3 == pytest.approx(math.sqrt(second - d2 ** 2), abs=1e-6)


def test_c4_against_ross_and_the_gamma_function():
    c4 = sl.control_constants(5, show=False).c4
    assert c4 == pytest.approx(ROSS_C4_5, abs=1e-6)
    assert c4 == pytest.approx(math.sqrt(2 / 4) * math.gamma(2.5) / math.gamma(2.0), abs=EXACT)


def test_c4_is_the_mean_of_s_by_simulation():
    rng = np.random.default_rng(SEED)
    s = rng.normal(0, 1, (200_000, 4)).std(axis=1, ddof=1)
    assert s.mean() == pytest.approx(sl.control_constants(4, show=False).c4, abs=SD_BAND * s.std() / 447)


def test_control_constants_print_the_book_names(capsys):
    sl.control_constants(5)
    out = said(capsys)
    assert "d2 = 2.3259" in out and "d3 = 0.8641" in out and "c4 = 0.9400" in out
    assert "Devore's b_n" in out and "Ross's c(n)" in out


def test_the_constants_table_is_read_only():
    with pytest.raises(TypeError):
        sl.CONTROL_TABLE[5] = (1.0, 1.0, 1.0)


# --- 3. charts ----------------------------------------------------------------------------------------
def test_xbar_r_chart_on_hand_computed_subgroups():
    result = sl.xbar_r_chart(SUBGROUPS, show=False)
    d2, d3, _ = sl.CONTROL_TABLE[4]
    center, rbar = np.mean(HAND_MEANS), np.mean(HAND_RANGES)              # 10.015 and 0.12
    half = 3 * rbar / (d2 * 2)
    assert result.center == pytest.approx(center, abs=CLOSE) and result.r_center == pytest.approx(rbar)
    assert (result.lcl, result.ucl) == pytest.approx((center - half, center + half), abs=CLOSE)
    assert result.r_ucl == pytest.approx(rbar + 3 * d3 * rbar / d2, abs=CLOSE)
    assert result.r_lcl == 0.0                                               # negative: replaced by 0


def test_xbar_r_chart_phase1_and_signals(capsys):
    rows = [list(row) for row in SUBGROUPS] + [[10.3, 10.2, 10.3, 10.3]]
    result = sl.xbar_r_chart(rows, phase1=5)
    assert result.signals == [6] and result.r_signals == []
    assert result.center == pytest.approx(np.mean(HAND_MEANS), abs=CLOSE)      # from Phase I only
    out = said(capsys)
    assert "limits from subgroups 1-5 (Phase I); subgroups 6-6 checked" in out
    assert "signals on the X-bar chart (subgroup: mean): 6:" in out and "LCL = 0 (the formula gives" in out
    assert len(plt.gcf().axes) == 2


def test_xbar_r_chart_takes_a_pandas_grouping():
    df = pd.DataFrame({"subgroup": np.repeat(np.arange(1, 6), 4), "x": np.ravel(SUBGROUPS)})
    grouped = sl.xbar_r_chart(df.groupby("subgroup")["x"], show=False)
    assert grouped == sl.xbar_r_chart(SUBGROUPS, show=False)


def test_xbar_s_chart_by_hand():
    result = sl.xbar_s_chart(SUBGROUPS, show=False)
    c4 = sl.CONTROL_TABLE[4][2]
    sbar = np.mean([np.std(row, ddof=1) for row in SUBGROUPS])
    assert result.ucl == pytest.approx(np.mean(HAND_MEANS) + 3 * sbar / (c4 * 2), abs=CLOSE)
    assert result.r_ucl == pytest.approx(sbar + 3 * sbar * math.sqrt(1 - c4 ** 2) / c4, abs=CLOSE)


def test_an_in_control_process_signals_at_the_rate_0_0027():
    rng = np.random.default_rng(SEED)
    k, n = 40_000, 5
    data = rng.normal(0, 1, (k, n))
    result = sl.xbar_r_chart(data, show=False)
    share = len(result.signals) / k
    p = 2 * stats.norm.sf(3)
    assert abs(share - p) <= SD_BAND * math.sqrt(p * (1 - p) / k)


@pytest.mark.parametrize("length, found", [(8, [8]), (7, []), (9, [8, 9])])
def test_run_rules_at_exactly_eight(length, found):
    values = [1.0] * length + [-1.0]
    assert sl.run_rules(values, 0.0) == found


def test_run_rules_below_the_center_and_a_point_on_it():
    assert sl.run_rules([-1.0] * 8, 0.0) == [8]
    assert sl.run_rules([1.0] * 4 + [0.0] + [1.0] * 4, 0.0) == []


@pytest.mark.parametrize("shift", [0.0, 0.3, 1.0, 2.5])
def test_average_run_length_counts_both_tails(shift):
    n, sigma = 4, 2.0
    k = shift * math.sqrt(n) / sigma
    p = stats.norm.cdf(-3 + k) + stats.norm.cdf(-3 - k)
    assert sl.average_run_length(shift, sigma=sigma, n=n, show=False) == pytest.approx(1 / p, rel=1e-12)


def test_average_run_length_in_control_is_370(capsys):
    assert sl.average_run_length(0, sigma=1, n=5) == pytest.approx(1 / (2 * stats.norm.sf(3)))
    out = said(capsys)
    assert "ARL = 1 / P = 370.4 subgroups" in out and "Phi(-3 + k) + Phi(-3 - k)" in out


def test_average_run_length_far_tail_matters_at_a_small_shift():
    near_only = 1 / stats.norm.cdf(-3 + 0.2)
    assert sl.average_run_length(0.1, sigma=1, n=4, show=False) < near_only * (1 - 1e-3)


def test_p_chart_with_a_negative_lcl_cut_at_zero(capsys):
    result = sl.p_chart([2, 3, 1, 4, 2], n=50)
    pbar = 12 / 250
    assert result.center == pytest.approx(pbar, abs=EXACT) and result.lcl == 0.0
    assert result.ucl == pytest.approx(pbar + 3 * math.sqrt(pbar * (1 - pbar) / 50), abs=EXACT)
    assert "LCL = 0 (the formula gives" in said(capsys)


def test_p_chart_with_a_positive_lcl_and_a_signal():
    defective = [20, 22, 18, 21, 19, 45]
    result = sl.p_chart(defective, n=200, phase1=5, show=False)
    pbar = 100 / 1000
    assert result.lcl == pytest.approx(pbar - 3 * math.sqrt(pbar * (1 - pbar) / 200), abs=EXACT)
    assert result.lcl > 0 and result.signals == [6]


def test_np_chart_is_the_p_chart_in_counts():
    defective = [20, 22, 18, 21, 19, 45]
    p = sl.p_chart(defective, n=200, show=False)
    count = sl.np_chart(defective, n=200, show=False)
    assert count.ucl == pytest.approx(200 * p.ucl, abs=CLOSE) and count.signals == p.signals


def test_c_chart_by_hand():
    counts = [3, 5, 2, 4, 1, 3, 12]
    result = sl.c_chart(counts, phase1=6, show=False)
    cbar = 18 / 6
    assert result.ucl == pytest.approx(cbar + 3 * math.sqrt(cbar), abs=EXACT) and result.lcl == 0.0
    assert result.signals == [7]


def test_capability_by_hand_and_the_share_out(capsys):
    result = sl.capability(mean=10.02, sd=0.01, lsl=9.98, usl=10.04)
    assert result.cp == pytest.approx(0.06 / 0.06, abs=CLOSE)
    assert result.cpk == pytest.approx(min(0.02, 0.04) / 0.03, abs=CLOSE)
    assert result.share_out == pytest.approx(stats.norm.cdf(-4) + stats.norm.sf(2), abs=EXACT)
    assert "needs a process in control and normal data" in said(capsys).replace("Cp and Cpk need", "needs")


def test_capability_from_data_uses_x_bar_and_s():
    data = np.array([10.01, 10.03, 9.99, 10.02, 10.00, 10.04])
    result = sl.capability(data, lsl=9.95, usl=10.07, show=False)
    assert result.cp == pytest.approx(0.12 / (6 * data.std(ddof=1)), abs=CLOSE)


def test_cpk_is_never_above_cp_and_equal_when_centred():
    centred = sl.capability(mean=5.0, sd=0.1, lsl=4.6, usl=5.4, show=False)
    off = sl.capability(mean=5.1, sd=0.1, lsl=4.6, usl=5.4, show=False)
    assert centred.cpk == pytest.approx(centred.cp) and off.cpk < off.cp


# --- 1. the bootstrap ----------------------------------------------------------------------------------
BOOT_DATA = (12.1, 9.8, 11.4, 10.6, 13.2, 9.1, 10.9, 12.7, 11.8, 10.2, 9.5, 12.4, 11.1, 10.8, 13.6, 9.9,
             11.6, 10.4, 12.0, 11.2)


def test_bootstrap_se_of_a_mean_is_near_s_over_sqrt_n():
    result = sl.bootstrap(BOOT_DATA, seed=SEED, show=False)
    data = np.array(BOOT_DATA)
    formula = data.std(ddof=1) / math.sqrt(data.size) * math.sqrt((data.size - 1) / data.size)
    assert result.se == pytest.approx(formula, rel=0.05)
    assert result.estimate == pytest.approx(data.mean(), abs=EXACT)


def test_bootstrap_against_scipy_percentile_interval():
    result = sl.bootstrap(BOOT_DATA, np.median, seed=SEED, show=False)
    ref = stats.bootstrap((np.array(BOOT_DATA),), np.median, method="percentile", n_resamples=10_000,
                          random_state=np.random.default_rng(SEED + 1))
    width = ref.confidence_interval.high - ref.confidence_interval.low
    assert abs(result.lower - ref.confidence_interval.low) <= 0.25 * width
    assert abs(result.upper - ref.confidence_interval.high) <= 0.25 * width
    assert result.lower <= np.median(BOOT_DATA) <= result.upper


def test_bootstrap_draws_with_replacement():
    result = sl.bootstrap(BOOT_DATA, n_boot=500, seed=SEED, show=False)
    assert result.se > 0 and np.unique(result.replicates).size > 1


def test_bootstrap_percentiles_are_ordered_and_from_conf():
    result = sl.bootstrap(BOOT_DATA, conf=0.90, seed=SEED, show=False)
    assert (result.lower, result.upper) == pytest.approx(tuple(np.percentile(result.replicates, (5, 95))))
    assert result.lower < result.upper
    assert sl.BOOTSTRAP_PERCENT == pytest.approx((2.5, 97.5))


def test_bootstrap_takes_a_function_without_axis():
    result = sl.bootstrap(BOOT_DATA, lambda v: float(np.max(v) - np.min(v)), n_boot=200, seed=SEED,
                          show=False)
    assert result.replicates.shape == (200,)


def test_bootstrap_of_a_maximum_repeats_the_sample_maximum():
    n = 40
    data = np.arange(1.0, n + 1)
    result = sl.bootstrap(data, np.max, n_boot=20_000, seed=SEED, show=False)
    share = float(np.mean(result.replicates == data.max()))
    p = 1 - (1 - 1 / n) ** n
    assert abs(share - p) <= SD_BAND * math.sqrt(p * (1 - p) / 20_000)


def test_bootstrap_prints_simulated_and_plot_draws(capsys):
    result = sl.bootstrap(BOOT_DATA, np.median, n_boot=1000, seed=SEED)
    out = said(capsys)
    assert "(simulated)" in out and "percentile interval" in out and "bootstrap SE" in out
    fig, ax = plt.subplots()
    sl.bootstrap_plot(ax, result)
    assert len(ax.patches) == sl.BOOTSTRAP_BINS


# --- 5. refusals in words --------------------------------------------------------------------------
REFUSALS = [
    (lambda: sl.fit_line([1, 2, 3], [1, 2]), "same length"),
    (lambda: sl.fit_line([1, 2], [3, 4]), "at least 3 pairs"),
    (lambda: sl.fit_line([2, 2, 2], [1, 2, 3]), "Sxx = 0"),
    (lambda: sl.fit_line([1, 2, "x"], [1, 2, 3]), "must be numbers"),
    (lambda: sl.regression_table((1.0, 2.0)), "result of sl.fit_line"),
    (lambda: sl.regression_table(sl.fit_line(FORCE, READING, show=False), conf=95), "write 0.95"),
    (lambda: sl.predict(sl.fit_line(FORCE, READING, show=False), 3.0, kind="single"), "kind must be"),
    (lambda: sl.predict(sl.fit_line(FORCE, READING, show=False), "3"), "x0 must be"),
    (lambda: sl.residual_plots(sl.fit_line(FORCE, READING, show=False), axes=[plt.gca()]), "three axes"),
    (lambda: sl.correlation([1, 1, 1], [1, 2, 3]), "constant"),
    (lambda: sl.correlation_test(FORCE, READING, n=8), "not both"),
    (lambda: sl.correlation_test(n=10), "n with r"),
    (lambda: sl.correlation_test(n=10, r=1.0), "strictly between -1 and 1"),
    (lambda: sl.correlation_test(n=10, r=0.5, sxx=1, syy=1, sxy=0.5), "not both"),
    (lambda: sl.correlation_test(n=2, r=0.5), "n must be at least 3"),
    (lambda: sl.correlation_test(FORCE, READING, alternative="bigger"), "alternative must be"),
    (lambda: sl.chisq_gof([10, -2, 5], probs=[0.3, 0.3, 0.4]), "counts"),
    (lambda: sl.chisq_gof([10, 2.5, 5], probs=[0.3, 0.3, 0.4]), "whole numbers"),
    (lambda: sl.chisq_gof([10, 12, 8], probs=[0.3, 0.3, 0.38]), "add to 1"),
    (lambda: sl.chisq_gof([10, 12, 8], probs=[0.3, 0.7]), "one probability per class"),
    (lambda: sl.chisq_gof([10, 12, 8]), "one of the two"),
    (lambda: sl.chisq_gof([10, 12, 8], probs=[0.3, 0.3, 0.4], expected=[9, 9, 12]), "one of the two"),
    (lambda: sl.chisq_gof([10, 12, 8], expected=[10, 10, 9]), "whole upper tail"),
    (lambda: sl.chisq_gof([10, 12, 8], expected=[0, 15, 15]), "expected count is 0"),
    (lambda: sl.chisq_gof([10, 12, 8], probs=[0.3, 0.3, 0.4], estimated=2), "too few classes"),
    (lambda: sl.chisq_gof([10, 12, 8], probs=[0.3, 0.3, 0.4], labels=["a"]), "one label per class"),
    (lambda: sl.chisq_gof(["10", "12"], probs=[0.5, 0.5]), "without quotes"),
    (lambda: sl.chisq_gof([0, 0], probs=[0.5, 0.5]), "add to 0"),
    (lambda: sl.pool_cells([1, 2], [1.0]), "one expected count per class"),
    (lambda: sl.chisq_independence([[1, 2, 3]]), "at least 2 rows"),
    (lambda: sl.chisq_independence([[1, 0], [2, 0]]), "zero margin"),
    (lambda: sl.chisq_independence([[1, -2], [2, 3]]), "whole numbers"),
    (lambda: sl.chisq_independence(pd.crosstab(pd.Series(list("aabb")), pd.Series(list("xyxy")),
                                                margins=True)), "margins"),
    (lambda: sl.f_dist(0, 5), "at least 1"),
    (lambda: sl.critical("F", 0.05, df=4), "two degrees of freedom"),
    (lambda: sl.critical("F", 0.05), "needs its degrees of freedom"),
    (lambda: sl.critical("G", 0.05, df=4), "dist_name must be one of"),
    (lambda: sl.anova_oneway(GROUP_A), "at least 2 groups"),
    (lambda: sl.anova_oneway(GROUP_A, [5.0]), "group of 1"),
    (lambda: sl.anova_oneway(GROUP_A, GROUP_B, summary=(5, [1, 2], [1, 1])), "not both"),
    (lambda: sl.anova_oneway(summary=(5, [1, 2])), "summary must be"),
    (lambda: sl.anova_oneway(summary=([5, 5, 5], [1, 2], [1, 1])), "one n, one mean and one SD"),
    (lambda: sl.anova_oneway([1, 1], [2, 2]), "MSE = 0"),
    (lambda: sl.control_constants(1), "at least 2"),
    (lambda: sl.control_constants(11), "at most 10"),
    (lambda: sl.control_constants(4.5), "whole number"),
    (lambda: sl.xbar_r_chart([[1, 2, 3], [1, 2]]), "same size"),
    (lambda: sl.xbar_r_chart([1, 2, 3]), "one row per subgroup"),
    (lambda: sl.xbar_r_chart([[1.0] * 12, [2.0] * 12]), "at most 10"),
    (lambda: sl.xbar_r_chart(SUBGROUPS, phase1=9), "at most 5"),
    (lambda: sl.xbar_r_chart([[1, 2, 3]]), "at least 2 subgroups"),
    (lambda: sl.p_chart([3, 60], n=50), "above n"),
    (lambda: sl.p_chart([3, 6], n=0), "at least 1"),
    (lambda: sl.c_chart([3, -1, 2]), "counts"),
    (lambda: sl.average_run_length(0.1, sigma=-1, n=5), "positive"),
    (lambda: sl.capability(mean=1, sd=0.1, lsl=2, usl=1), "below the upper one"),
    (lambda: sl.capability([1.0, 2.0], mean=1, sd=0.1, lsl=0, usl=3), "not both"),
    (lambda: sl.capability(mean=1, lsl=0, usl=3), "both mean= and sd="),
    (lambda: sl.bootstrap(BOOT_DATA, seed=1, rng=np.random.default_rng(1)), "not both"),
    (lambda: sl.bootstrap(BOOT_DATA, n_boot=100_000), "more than"),
    (lambda: sl.bootstrap(BOOT_DATA, conf=95), "write 0.95"),
    (lambda: sl.bootstrap(BOOT_DATA, lambda v: v, n_boot=10), "one number per sample"),
    (lambda: sl.bootstrap_plot(plt.gca(), (1, 2)), "result of sl.bootstrap"),
]


@pytest.mark.parametrize("call, words", REFUSALS, ids=[w for _, w in REFUSALS])
def test_refused_in_words(call, words):
    with pytest.raises(sl.StatlibError, match=re.escape(words)):
        call()


# --- 6. the checker ------------------------------------------------------------------------------------
def _no_number(reply: str) -> bool:
    return re.search(r"(?<![Hh])\d", reply) is None           # H0 and H1 are names, not numbers


@pytest.mark.parametrize("name", NEW_MISTAKES)
def test_each_new_reply_has_no_number(name):
    reply = getattr(sl, name)
    assert isinstance(reply, str) and reply and _no_number(reply) and reply.isascii()


@pytest.mark.parametrize("name", NEW_MISTAKES)
def test_each_new_reply_is_given_to_its_mistake_and_never_to_the_answer(name, capsys):
    reply = getattr(sl, name)
    assert sl.check("x", 2.5, 1.7, atol=5e-4, mistakes=[(2.5, reply)]) is False
    assert reply in said(capsys)
    assert sl.check("x", 1.7, 1.7, atol=5e-4, mistakes=[(2.5, reply)]) is True


@pytest.mark.parametrize("result", [
    lambda: sl.fit_line(FORCE, READING, show=False),
    lambda: sl.regression_table(sl.fit_line(FORCE, READING, show=False), show=False),
    lambda: sl.chisq_gof(GOF_OBSERVED, probs=GOF_PROBS, show=False),
    lambda: sl.anova_oneway(GROUP_A, GROUP_B, show=False),
    lambda: sl.control_constants(5, show=False),
    lambda: sl.xbar_r_chart(SUBGROUPS, show=False),
    lambda: sl.capability(mean=1, sd=0.1, lsl=0.5, usl=1.5, show=False),
    lambda: sl.bootstrap(BOOT_DATA, n_boot=100, seed=SEED, show=False),
])
def test_a_whole_block4_result_gets_the_field_advice(result, capsys):
    value = result()
    assert sl.check("x", value, 1.0) is False
    out = said(capsys)
    assert f"({type(value).__name__})" in out and "one of ." in out


def test_a_bootstrap_typed_as_an_interval_gets_its_ends(capsys):
    boot = sl.bootstrap(BOOT_DATA, n_boot=100, seed=SEED, show=False)
    assert sl.check_interval("i", boot, (1.0, 2.0)) is False
    assert "(Bootstrap)" in said(capsys)


def test_predict_gives_an_interval_the_checker_knows(capsys):
    interval = sl.predict(sl.fit_line(FORCE, READING, show=False), 3.0, show=False)
    assert sl.check_interval("i", interval, (1.0, 2.0)) is False
    assert "(r.lower, r.upper)" in said(capsys)


@pytest.mark.parametrize("typed, word", [("anova", "one-way ANOVA"), ("One-way ANOVA", "one-way ANOVA"),
                                         ("analysis of variance", "one-way ANOVA"),
                                         ("chi-square test of independence", "chi-square independence"),
                                         ("goodness of fit", "chi-square goodness of fit"),
                                         ("one-sample t test", "t test"), ("t-test", "t test"),
                                         ("Pearson correlation test", "correlation test"),
                                         ("linear regression", "regression"), ("p chart", "control chart"),
                                         ("Chi square independence", "chi-square independence")])
def test_method_synonyms(typed, word, capsys):
    assert sl.check_choice("m", typed, word, sl.METHOD_WORDS, sl.METHOD_SYNONYMS) is True


def test_method_words_are_nine_and_map_to_themselves():
    assert len(sl.METHOD_WORDS) == 9
    assert set(sl.METHOD_SYNONYMS.values()) <= set(sl.METHOD_WORDS)


@pytest.mark.parametrize("typed", ["accept H0", "z test", "bootstrap"])
def test_other_words_are_not_methods(typed, capsys):
    assert sl.check_choice("m", typed, "t test", sl.METHOD_WORDS, sl.METHOD_SYNONYMS) is False
    assert "not one of the words" in said(capsys)


def test_a_wrong_method_gets_try_again(capsys):
    words, synonyms = sl.METHOD_WORDS, sl.METHOD_SYNONYMS
    assert sl.check_choice("m", "regression", "correlation test", words, synonyms) is False
    assert said(capsys) == "m: not yet, try again\n"


# --- 7. reproducibility and house rules --------------------------------------------------------------
def test_bootstrap_same_seed_same_draws_and_rng_used():
    a = sl.bootstrap(BOOT_DATA, n_boot=300, seed=SEED, show=False)
    b = sl.bootstrap(BOOT_DATA, n_boot=300, seed=SEED, show=False)
    assert np.array_equal(a.replicates, b.replicates)
    rng = np.random.default_rng(SEED)
    first = sl.bootstrap(BOOT_DATA, n_boot=300, rng=rng, show=False)
    second = sl.bootstrap(BOOT_DATA, n_boot=300, rng=rng, show=False)
    assert not np.array_equal(first.replicates, second.replicates)


def test_numpy_global_state_untouched():
    np.random.seed(SEED)
    before = np.random.get_state()[1].copy()
    sl.bootstrap(BOOT_DATA, n_boot=100, seed=1, show=False)
    sl.xbar_r_chart(SUBGROUPS, show=False)
    assert np.array_equal(np.random.get_state()[1], before)


@pytest.mark.parametrize("name", NEW_FUNCTIONS)
def test_every_new_function_is_in_the_contents_and_cites_the_course(name):
    function = getattr(sl, name)
    doc = inspect.getdoc(function)
    assert name in sl.__doc__
    assert doc and "Session" in doc and "notebook" in doc and doc.isascii()


def test_twenty_two_new_functions_and_the_constants():
    assert len(NEW_FUNCTIONS) == 22
    assert (sl.RUN_LENGTH, sl.CONSTANT_DECIMALS) == (8, 4)
    assert list(sl.CONSTANT_SIZES) == list(range(2, 11))
    assert "F" in sl.CRITICAL_NAMES


def test_the_new_result_types_are_named_tuples_with_their_fields():
    assert sl.LineFit._fields[:2] == ("b0", "b1")
    assert sl.GofResult._fields == ("statistic", "df", "p_value", "critical", "reject", "table")
    assert sl.ChartResult._fields[:3] == ("center", "lcl", "ucl")
    assert sl.Bootstrap._fields == ("estimate", "se", "lower", "upper", "replicates")
    for kind in (sl.LineFit, sl.RegressionTable, sl.GofResult, sl.AnovaResult, sl.ControlConstants,
                 sl.ChartResult, sl.Capability, sl.Bootstrap):
        assert kind in sl.RESULT_FIELDS


def test_the_printouts_are_plain_ascii(capsys):
    sl.fit_line(FORCE, READING)
    sl.regression_table(sl.fit_line(FORCE, READING, show=False))
    sl.chisq_independence([[20, 15], [10, 25]])
    sl.anova_oneway(GROUP_A, GROUP_B, GROUP_C)
    sl.xbar_r_chart(SUBGROUPS)
    sl.bootstrap(BOOT_DATA, n_boot=100, seed=SEED)
    assert said(capsys).isascii()


# --- 8. corrections of 2026-11-28 (code review C1-C6, C10 and the 24 surviving mutants of C2; mathematics
# review M14, M15; beginner review B2, B5) -----------------------------------------------------------------
NUMBER = r"(-?\d+(?:\.\d+)?(?:e-?\d+)?)"


def _number_after(text: str, words: str) -> float:
    found = re.search(re.escape(words) + r"\s*" + NUMBER, text)
    assert found, (words, text)
    return float(found.group(1))


def test_fit_line_refuses_a_constant_y():
    with pytest.raises(sl.StatlibError, match=r"Syy = 0, so R\^2 is not defined"):
        sl.fit_line([1, 2, 3, 4, 5], [5] * 5)


@pytest.mark.parametrize("call", [lambda fit: sl.regression_table(fit, show=False),
                                  lambda fit: sl.predict(fit, 3.0, show=False),
                                  lambda fit: sl.predict(fit, 3.0, kind="new", show=False)])
def test_inference_on_a_perfect_line_is_refused(call):
    # code review C1: y = 2x exactly: s = 0, so every SE is 0 (no "significant" intercept of 0)
    fit = sl.fit_line([1, 2, 3, 4, 5], [2, 4, 6, 8, 10], show=False)
    with pytest.raises(sl.StatlibError, match="every point lies on the line"):
        call(fit)


def test_a_nearly_perfect_line_still_has_its_table():
    fit = sl.fit_line(FORCE, [2.0 * f + 1e-3 * (-1) ** k for k, f in enumerate(FORCE)], show=False)
    table = sl.regression_table(fit, show=False)
    assert math.isfinite(table.f) and table.rows.loc["b1", "SE"] > 0


def test_line_fit_keeps_its_x_and_predict_warns_from_them(capsys):
    # code review C5: the x values are kept, not recovered from the fitted values
    big = [1e9 + 1e-3 * f + 1e-4 * (-1) ** k for k, f in enumerate(FORCE)]
    fit = sl.fit_line(FORCE, big, show=False)
    assert np.array_equal(fit.x, np.array(FORCE))
    sl.predict(fit, FORCE[0])
    assert "warning" not in said(capsys)
    flat = sl.fit_line(FORCE, [1.0, 2.0, 1.0, 2.0, 2.0, 1.0, 2.0, 1.0], show=False)
    assert flat.b1 == pytest.approx(0.0, abs=CLOSE)
    sl.predict(flat, 20.0)
    assert "extrapolation" in said(capsys)


def test_predict_returns_n_minus_2_degrees_of_freedom():
    fit = sl.fit_line(FORCE, READING, show=False)
    assert sl.predict(fit, 3.0, show=False).df == len(FORCE) - 2


def test_regression_table_shows_two_digits_of_a_small_se(capsys):
    x = np.arange(1.0, 9.0)
    y = 1 + 1e-3 * x + 1e-4 * np.array([1, -1, 1, -1, 1, -1, 1, -1])
    sl.regression_table(sl.fit_line(x, y, show=False))
    row = next(line for line in said(capsys).splitlines() if "b0 (intercept)" in line)
    estimate = re.search(r"estimate " + NUMBER, row).group(1)
    assert len(estimate.split(".")[1]) == 6                # SE about 9e-05: two digits need six decimals


def test_fit_line_lists_exactly_twenty_residuals(capsys):
    n = sl.RESIDUALS_SHOWN + 1
    x = np.arange(1.0, n + 1)
    sl.fit_line(x, x + np.sin(x))
    line = next(text for text in said(capsys).splitlines() if "residuals e" in text)
    shown = line.split(": ", 1)[1].split(", ...")[0].split(", ")
    assert len(shown) == sl.RESIDUALS_SHOWN and f"({n} in all)" in line


def test_correlation_prints_r_squared(capsys):
    r = sl.correlation(FORCE, READING)
    assert _number_after(said(capsys), "r^2 =") == pytest.approx(r * r, abs=5e-5)


def test_correlation_test_prints_the_sds_with_divisor_n_minus_1(capsys):
    # notebook 17, Exercise 2 computes beta from these two SDs
    sl.correlation_test(FORCE, READING)
    out = said(capsys)
    assert _number_after(out, "s_x =") == pytest.approx(np.std(FORCE, ddof=1), rel=1e-3)
    assert _number_after(out, "s_y =") == pytest.approx(np.std(READING, ddof=1), rel=1e-3)


@pytest.mark.parametrize("alternative, sign", [("greater", ">"), ("less", "<")])
def test_correlation_test_prints_a_one_sided_h1(alternative, sign, capsys):
    sl.correlation_test(FORCE, READING, alternative=alternative)
    assert f"H1: rho {sign} 0" in said(capsys)


def test_chisq_gof_names_the_estimated_parameter_in_its_df(capsys):
    sl.chisq_gof(GOF_OBSERVED, probs=GOF_PROBS, estimated=1)
    assert "k - 1 - 1 estimated = " in said(capsys)


def test_chisq_gof_and_pool_cells_keep_an_expected_count_of_exactly_5(capsys):
    sl.chisq_gof([5, 10, 15], expected=[5.0, 10.0, 15.0])
    assert "warning" not in said(capsys)
    _, e, labels = sl.pool_cells([5, 10, 5], [5.0, 10.0, 5.0], show=False)
    assert len(labels) == 3 and list(e) == [5.0, 10.0, 5.0]


def test_pool_cells_from_the_lower_end_down_to_one_class_is_refused():
    with pytest.raises(sl.StatlibError, match="only one class is left"):
        sl.pool_cells([1, 1, 10], [1.0, 1.0, 10.0], show=False)


def test_chisq_independence_warns_of_small_expected_counts(capsys):
    sl.chisq_independence([[3, 7], [6, 14]])
    assert "warning: 1 expected count(s) below 5" in said(capsys)


@pytest.mark.parametrize("table", [np.ones((2, 2, 2)), None, [[1, 2], [3]]])
def test_chisq_independence_refuses_a_table_that_is_not_two_way(table):
    with pytest.raises(sl.StatlibError, match="two-way table of counts"):
        sl.chisq_independence(table)


@pytest.mark.parametrize("df", [((1, 2), 3), (2, 9, 1)])
def test_critical_f_refuses_a_ragged_df(df):
    # (2, 9, 1): three numbers are refused, not read as (2, 9) (final pass, re-check N7)
    with pytest.raises(sl.StatlibError, match="two degrees of freedom"):
        sl.critical("F", 0.05, df=df)


def test_anova_prints_the_total_df_and_the_sd_ratio(capsys):
    sl.anova_oneway(GROUP_A, GROUP_B, GROUP_C)
    out = said(capsys)
    total = len(GROUP_A) + len(GROUP_B) + len(GROUP_C)
    assert re.search(rf"total\s+\S+\s+{total - 1}$", out, re.MULTILINE)
    sds = [np.std(group, ddof=1) for group in (GROUP_A, GROUP_B, GROUP_C)]
    ratio = float(re.search(r"smallest SD = \S+ / \S+ = " + NUMBER, out).group(1))
    assert ratio == pytest.approx(max(sds) / min(sds), rel=1e-3) and ratio > 1


@pytest.mark.parametrize("sizes", [None, "five", "5", 5.5])
def test_anova_summary_refuses_sizes_that_are_not_whole_numbers(sizes):
    with pytest.raises(sl.StatlibError, match="whole number"):
        sl.anova_oneway(summary=(sizes, [1.0, 2.0, 3.0], [1.0, 1.0, 1.0]), show=False)


def test_anova_summary_takes_a_size_typed_with_a_point():
    a = sl.anova_oneway(summary=(5.0, [1.0, 2.0, 3.0], [1.0, 1.0, 1.0]), show=False)
    b = sl.anova_oneway(summary=(5, [1.0, 2.0, 3.0], [1.0, 1.0, 1.0]), show=False)
    assert a.f == b.f


def test_anova_summary_refuses_a_negative_sd():
    with pytest.raises(sl.StatlibError, match="SD cannot be negative"):
        sl.anova_oneway(summary=(5, [1.0, 2.0], [1.0, -1.0]), show=False)


def test_a_chart_needs_two_phase1_subgroups():
    with pytest.raises(sl.StatlibError, match="at least 2"):
        sl.xbar_r_chart(SUBGROUPS, phase1=1, show=False)


def test_the_r_chart_signals_below_a_positive_lcl():
    # n = 7: the R chart's LCL is above 0; a subgroup without spread falls below it
    rng = np.random.default_rng(SEED)
    data = np.round(rng.normal(10.0, 0.1, (12, 7)), 3)
    data[5] = 10.0
    chart = sl.xbar_r_chart(data, show=False)
    assert chart.r_lcl > 0 and 6 in chart.r_signals


def test_a_chart_draws_the_line_between_phase_1_and_phase_2():
    _, axes = plt.subplots(2, 1)
    sl.xbar_r_chart(SUBGROUPS, phase1=3, ax=axes, show=False)
    for ax in axes:
        assert any(list(line.get_xdata()) == [3.5, 3.5] for line in ax.lines)


def test_a_chart_of_a_grouping_says_how_its_subgroups_are_numbered(capsys):
    frame = pd.DataFrame({"day": np.repeat([101, 102, 103], 4), "x": np.ravel(SUBGROUPS[:3])})
    chart = sl.xbar_r_chart(frame.groupby("day")["x"])
    assert "keys run from 101 to 103" in said(capsys)
    assert chart.center == pytest.approx(np.mean(SUBGROUPS[:3]))


def test_a_chart_refuses_a_column_of_subgroup_numbers():
    # code review C4: the id would be charted as a measurement
    frame = pd.DataFrame({"subgroup": [1, 2, 3], "x1": [10.0, 10.1, 9.9], "x2": [10.1, 10.0, 10.0]})
    with pytest.raises(sl.StatlibError, match="look like subgroup numbers"):
        sl.xbar_r_chart(frame, show=False)


def test_a_point_exactly_at_the_ucl_is_no_signal():
    # c-bar = 4, UCL = 4 + 3 x 2 = 10 exactly
    assert sl.c_chart([10, 1, 1], show=False).signals == []


def test_points_on_the_center_line_make_no_run():
    assert sl.run_rules([5.0] * (sl.RUN_LENGTH + 2), 5.0) == []


def test_average_run_length_of_an_individuals_chart():
    k = 0.5
    p = stats.norm.cdf(-sl.SPC_SIGMA_LIMITS + k) + stats.norm.cdf(-sl.SPC_SIGMA_LIMITS - k)
    assert sl.average_run_length(k, sigma=1.0, n=1, show=False) == pytest.approx(1 / p)


@pytest.mark.parametrize("call, words", [(lambda: sl.p_chart([0, 0, 0], n=50), "p-bar is 0"),
                                         (lambda: sl.np_chart([50, 50], n=50), "p-bar is 1"),
                                         (lambda: sl.c_chart([0, 0, 0]), "c-bar is 0")])
def test_attribute_charts_refuse_limits_that_collapse(call, words):
    # mathematics review M15
    with pytest.raises(sl.StatlibError, match=words):
        call()


def test_capability_refuses_equal_limits():
    with pytest.raises(sl.StatlibError, match="below the upper one"):
        sl.capability(mean=1.0, sd=0.1, lsl=1.0, usl=1.0)


def test_capability_prints_the_share_per_million(capsys):
    cap = sl.capability(mean=1.0, sd=0.1, lsl=0.75, usl=1.3)
    out = said(capsys)
    per_million = float(re.search(NUMBER + r" per million", out).group(1))
    assert per_million == pytest.approx(cap.share_out * 1e6, rel=1e-3)
    assert "outside the specification" not in out


def test_capability_says_when_the_mean_is_outside(capsys):
    cap = sl.capability(mean=10.0, sd=1.0, lsl=0.0, usl=5.0)
    assert cap.cpk < 0 and "the mean is outside the specification" in said(capsys)


def test_bootstrap_se_divides_by_b_minus_1():
    result = sl.bootstrap(BOOT_DATA, n_boot=50, seed=SEED, show=False)
    assert result.se == pytest.approx(np.std(result.replicates, ddof=1), abs=EXACT)


def test_bootstrap_refuses_a_statistic_of_the_wrong_shape():
    with pytest.raises(sl.StatlibError, match="one number per sample"):
        sl.bootstrap(BOOT_DATA, np.sort, n_boot=10, seed=SEED, show=False)


@pytest.mark.parametrize("statistic", [lambda v: 1 / 0, lambda v: v[500], pd.Series.median])
def test_bootstrap_says_when_the_statistic_fails(statistic):
    # code review C3: no raw ZeroDivisionError, IndexError or AttributeError
    with pytest.raises(sl.StatlibError, match="statistic failed"):
        sl.bootstrap(BOOT_DATA, statistic, n_boot=10, seed=SEED, show=False)


def test_bootstrap_names_a_lambda_and_notes_constant_data(capsys):
    sl.bootstrap([3.0, 3.0, 3.0, 3.0], lambda v: float(np.mean(v)), n_boot=10, seed=SEED)
    out = said(capsys)
    assert "bootstrap of the statistic" in out and "the data are all equal" in out


def test_bootstrap_plot_draws_both_ends_of_the_interval():
    boot = sl.bootstrap(BOOT_DATA, np.median, n_boot=500, seed=SEED, show=False)
    _, ax = plt.subplots()
    sl.bootstrap_plot(ax, boot)
    vertical = [line.get_xdata()[0] for line in ax.lines]
    assert boot.lower in vertical and boot.upper in vertical


def test_the_field_advice_of_a_chart_names_its_signals(capsys):
    assert sl.check("x", sl.xbar_r_chart(SUBGROUPS, show=False), 1.0) is False
    assert ".signals" in said(capsys)


def test_check_interval_says_rounded_ends_when_asked(capsys):
    # mathematics review M14, beginner review B5 (notebook 16, Exercise 6)
    assert sl.check_interval("i", (7.11, 7.52), (7.1052, 7.5156), atol=2e-3, say_rounded=True) is False
    assert "the right ones rounded" in said(capsys)
    assert sl.check_interval("i", (7.11, 7.52), (7.1052, 7.5156), atol=2e-3) is False
    assert said(capsys) == "i: not yet (try again)\n"            # the default keeps the old reply
    assert sl.check_interval("i", (7.2, 7.6), (7.1052, 7.5156), atol=2e-3, say_rounded=True) is False
    assert "rounded" not in said(capsys)


@pytest.mark.parametrize("line", ["my_decision = reject H0", "my_method_4 = one-way ANOVA",
                                  "my_decision = do not reject H0"])
def test_a_word_answer_without_quotes_gets_the_quote_hint(line):
    # beginner review B2
    with pytest.raises(SyntaxError) as error:
        compile(line + "\n", "<cell>", "exec")
    assert "typed in quotes" in sl.hint_for(error.value)


@pytest.mark.parametrize("name", ["correlation", "reject", "anova"])
def test_a_method_or_decision_word_without_quotes_gets_the_quote_hint(name):
    hint = sl.hint_for(NameError(f"name '{name}' is not defined"))
    assert f'"{name}"' in hint and "quotes" in hint


def test_a_syntax_error_in_code_keeps_its_old_hint():
    with pytest.raises(SyntaxError) as error:
        compile("my_x = 3 x\n", "<cell>", "exec")
    assert "Python cannot read the place marked" in sl.hint_for(error.value)


# --- Final pass of Block 4 (2026-11-28): the quote hint on the real answer lines (re-check N1, N3) ----------
NOTEBOOK_DIR = pathlib.Path(__file__).resolve().parent.parent
ANSWER_LINES = (            # (notebook, the answer line's name, the words typed in place of None)
    ("16_Simple_Linear_Regression", "my_decision_nominal", "reject H0"),
    ("17_Correlation", "my_decision_2000s", "do not reject H0"),
    ("18_Chi_Square_Tests", "my_decision_sky", "fail to reject H0"),
    ("19_One_Way_ANOVA", "my_decision_bolts", "reject H0"),
    ("21_Simulation_Bootstrap_Synthesis", "my_method_1", "correlation test"),
    ("21_Simulation_Bootstrap_Synthesis", "my_method_2", "chi-square independence"),
    ("21_Simulation_Bootstrap_Synthesis", "my_method_3", "chi-square goodness of fit"),
    ("21_Simulation_Bootstrap_Synthesis", "my_method_4", "one-way ANOVA"),
    ("21_Simulation_Bootstrap_Synthesis", "my_method_5", "t test"))


def _answer_line(notebook: str, name: str) -> str:
    """The template's line `name = None   # comment`, as the notebook stores it."""
    cells = json.loads((NOTEBOOK_DIR / f"{notebook}.ipynb").read_text(encoding="ascii"))["cells"]
    for cell in cells:
        for line in "".join(cell["source"]).splitlines():
            if line.startswith(f"{name} = None"):
                return line
    raise AssertionError(f"{name} = None not found in {notebook}")


@pytest.mark.parametrize(("notebook", "name", "words"), ANSWER_LINES)
def test_the_quote_hint_reads_the_answer_line_with_its_comment(notebook, name, words):
    line = _answer_line(notebook, name)
    assert "#" in line                                    # the comment is kept, as the student keeps it
    with pytest.raises(SyntaxError) as error:
        compile(line.replace("None", words, 1) + "\n", "<cell>", "exec")
    assert "typed in quotes" in sl.hint_for(error.value)


@pytest.mark.parametrize("line", ["my_x = sqrt 2", "my_x = ln 2", "my_x = exp 2   # e^2",
                                  "my_slope = b1 x 2", "my_x = 3 x"])
def test_a_function_without_brackets_keeps_the_old_hint(line):
    with pytest.raises(SyntaxError) as error:
        compile(line + "\n", "<cell>", "exec")
    hint = sl.hint_for(error.value)
    assert "a missing bracket" in hint and "quotes" not in hint


def test_correlation_unquoted_names_the_word_and_the_function():
    hint = sl.hint_for(NameError("name 'correlation' is not defined"))
    assert '"correlation"' in hint and "sl.correlation(...)" in hint
    hint = sl.hint_for(NameError("name 'regression' is not defined"))     # no function of that name
    assert '"regression"' in hint and "sl.regression" not in hint
