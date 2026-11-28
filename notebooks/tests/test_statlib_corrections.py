"""Tests of the statlib corrections after the three reviews of Block 2 (2026-11-28).

The answer checker (the reviewers' own failing cases: "you rounded" for wrong values, a false
"percentage", np.float64 in the replies, a whole column, the sign of an SD, whole numbers), the gate
``solved``, the hints, the edge cases of the Block 2 helpers (a small input to ``propagate``, a class
missing from ``expected_counts``, an impossible correlation matrix, tiny probabilities, far tails, a
singular density) and the gaps of the unit tests found by the code review's mutants (C4). The numbers of
the reviewers' cases are those of notebooks 09-11; every other number is MADE UP. Run from the notebooks
folder:

    python -m pytest tests/test_statlib_corrections.py
"""

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statlib as sl

EXACT = 1e-12                   # floating-point agreement of two exact computations
DERIVATIVE_TOL = 1e-8           # relative error of a central difference
CLARKE_ATOL = 576 * 5e-5 + 5e-3     # 10 E4: 576 times a four-decimal P(0), plus two decimals
TABLE_ATOL = 1e-4               # 11 E4: P(out) from a four-decimal table


def reply(capsys, value, expected, **options) -> str:
    sl.check("E", value, expected, **options)
    return capsys.readouterr().out


# --- 1. the checker: the reviewers' failing cases (B2, M2, M1, B3, M13) ------------------------------
def test_09_e1_a_swapped_mean_is_not_called_rounded(capsys):
    out = reply(capsys, 0.60, 0.55, atol=5e-5)               # E[X] typed for E[Y]
    assert "try again" in out and "rounded" not in out


def test_11_e4_the_variance_for_the_sd_gives_0_and_is_not_rounded(capsys):
    wrong = 1 - (stats.norm.cdf(12.020, 12.000, 0.006 ** 2) - stats.norm.cdf(11.980, 12.000, 0.006 ** 2))
    p_out = 2 * stats.norm.cdf(-0.020 / 0.006)
    out = reply(capsys, wrong, p_out, atol=TABLE_ATOL)
    assert wrong == 0 and "try again" in out and "rounded" not in out and "percentage" not in out


@pytest.mark.parametrize("value, expected, atol", [
    (0.000429, 0.000858, 2e-5),          # 11 E4, one tail only (the commonest mistake)
    (0.0239, 0.04779, 5e-4),             # 11 E4, half of P(out)
    (0.003, 0.02500, 5e-5),              # 10 E2
    (0.03, 0.2304, 5e-4),                # 11 E2
    (0.005, 0.39365, 1e-4),              # 10 E4
])
def test_no_false_percentage_for_small_wrong_values(capsys, value, expected, atol):
    out = reply(capsys, value, expected, atol=atol)
    assert "percentage" not in out and "try again" in out


def test_10_e4_576_times_the_four_decimal_p0_is_accepted(capsys):
    want = 576 * stats.poisson(537 / 576).pmf(0)
    assert sl.check("E", 576 * 0.3937, want, atol=CLARKE_ATOL)
    assert sl.check("E", 226.74, want, atol=CLARKE_ATOL)
    assert not sl.check("E", 576 * 0.39, want, atol=CLARKE_ATOL)          # P(0) to two decimals
    out = reply(capsys, 226.7712, want, atol=5e-3)                       # the old tolerance: no "rounded"
    assert "your value 226.7712, try again" in out


def test_11_e4_the_four_decimal_table_answer_is_accepted():
    p_out = 2 * stats.norm.cdf(-0.020 / 0.006)
    assert sl.check("E", 2 * (1 - 0.9996), p_out, atol=TABLE_ATOL)      # Table A.3, z = 3.33
    assert sl.check("E", 2 * stats.norm.cdf(-3.33), p_out, atol=TABLE_ATOL)
    assert not sl.check("E", stats.norm.cdf(-3.33), p_out, atol=TABLE_ATOL)    # one tail


def test_a_genuine_rounding_still_gets_keep_more_digits(capsys):
    for got, want in ((2.39, 997 / 417), (16.5063, 16.50625), (0.0478, 0.047791), (299900, 299852.4)):
        assert "the right one rounded" in reply(capsys, got, want), (got, want)
    for got, want in ((0.6, 0.55), (0.0, 0.0478), (4, 3.5), (0.05, 0.0478)):     # 0, or one digit
        assert "rounded" not in reply(capsys, got, want), (got, want)


def test_a_percentage_needs_its_hundredth_to_be_a_rounding(capsys):
    assert "percentage" in reply(capsys, 39.37, 0.393651, atol=1e-4)
    assert "percentage" in reply(capsys, 1.6, 0.01608, atol=5e-4)
    assert "percentage" in reply(capsys, 23.0, 0.2304, atol=5e-4)
    assert "percentage" not in reply(capsys, 0.0008, 0.000858)


# --- 2. the checker: the replies of the beginner review (B4, B5, B12, B23, B30) -------------------------
def test_a_numpy_number_is_shown_plainly(capsys):
    out = reply(capsys, np.float64(0.3420377271517863), 0.5)
    assert "np.float64" not in out and "0.34203773" in out


def test_a_whole_column_for_one_number(capsys):
    out = reply(capsys, pd.Series(np.arange(500.0)), 1.3)
    assert "whole column (500 numbers)" in out and ".std()" in out
    out = reply(capsys, [1.0, 2.0], 1.3)                                  # a typed list: the old words
    assert "1 value(s) expected, got 2" in out


def test_a_negative_sd_is_told_the_sign(capsys):
    out = reply(capsys, -157.8, 157.797, atol=5e-3)
    assert "the wrong sign" in out and "|a| SD(X)" in out


def test_the_sign_reply_does_not_call_every_value_an_sd(capsys):
    # re-check of 2026-11-28, R4: a z typed with the wrong sign is not told only that "an SD is never
    # negative"; the reply names the cases and what to do in each
    out = reply(capsys, 5.0, -5.0, atol=5e-5)
    assert "the wrong sign" in out and "if it is a standard deviation" in out
    assert "if it is a z" in out and "which value comes first" in out


def test_round_up_for_a_whole_number(capsys):
    out = reply(capsys, math.log(0.001) / math.log(0.3), 6, round_up=True)
    assert "whole number" in out and "UP" in out
    out = reply(capsys, 5, 6, round_up=True)
    assert "try again" in out


def test_nan_is_explained(capsys):
    out = reply(capsys, float("nan"), 0.2)
    assert "nan" in out and "rate" in out


# --- 3. the gate: the printout waits for RIGHT answers (B1) ------------------------------------------
def test_solved_waits_for_every_answer_to_be_right(capsys):
    assert sl.solved([True, True], True)
    assert capsys.readouterr().out == ""
    assert not sl.solved([True, False])
    assert sl.SOLVED_LATER in capsys.readouterr().out
    assert not sl.solved(sl.check("E", None, 1.0), sl.check("E", 2.0, 2.0))


@pytest.mark.parametrize("bad", [(), (None,), (1.0,), ("yes",)])
def test_solved_takes_the_results_of_the_checks(bad):
    with pytest.raises(sl.StatlibError, match="True/False"):
        sl.solved(*bad)


# --- 4. the hints (B6, B8, C3) --------------------------------------------------------------------------
def test_the_hint_for_e_says_np_exp():
    hint = sl.hint_for(NameError("name 'e' is not defined"))
    assert "np.exp(-2)" in hint and "np.e" in hint


def test_the_syntax_hint_names_a_unit_after_a_number():
    assert "6.6 m/s" in sl.hint_for(SyntaxError("invalid syntax"))


def test_math_sqrt_on_an_array_gets_the_np_hint():
    hint = sl.hint_for(TypeError("only length-1 arrays can be converted to Python scalars"))
    assert "np.sqrt" in hint


# --- 5. propagate: a relative step for small inputs (C1, M6) -------------------------------------------
@pytest.mark.parametrize("x, sigma", [(2e-6, 1e-8), (1e-5, 1e-7), (3.0, 0.01)])
def test_propagate_of_one_over_x_at_small_inputs(x, sigma):
    found = sl.propagate(lambda v: 1 / v, [x], [sigma], show=False)
    assert abs(found.sd - sigma / x ** 2) <= DERIVATIVE_TOL * sigma / x ** 2


@pytest.mark.parametrize("x, sigma", [(5e-7, 1e-8), (1e-7, 1e-9)])
def test_propagate_of_a_square_root_near_zero_stays_in_its_domain(x, sigma):
    found = sl.propagate(np.sqrt, [x], [sigma], show=False)
    assert abs(found.sd - sigma / (2 * math.sqrt(x))) <= DERIVATIVE_TOL * found.sd


def test_propagate_at_zero_and_a_domain_in_words():
    assert abs(sl.propagate(lambda v: 3 * v + 1, [0.0], [0.5], show=False).sd - 1.5) <= DERIVATIVE_TOL
    with pytest.raises(sl.StatlibError, match="not defined near x = 0: f gives nan"):
        sl.propagate(math.sqrt, [0.0], [0.1], show=False)
    small = sl.propagate(lambda v: np.sqrt(v + 1e-8), [0.0], [1e-9], show=False)    # the step from sigma
    assert abs(small.sd - 1e-9 / (2 * math.sqrt(1e-8))) <= DERIVATIVE_TOL * small.sd
    with pytest.raises(sl.StatlibError, match="not defined near"):     # finite values, infinite slope
        sl.propagate(lambda v: 1.7e308 * np.sign(v), [0.0], [1.0], show=False)
    with pytest.raises(sl.StatlibError, match="must take 1 number"):
        sl.propagate(lambda a, b: a * b, [1.0], [0.1], show=False)


# --- 6. expected_counts: no class dropped (C2, M5) ----------------------------------------------------
def test_expected_counts_puts_a_missing_value_in_with_zero(capsys):
    table = sl.expected_counts([0, 2, 3], [5, 3, 2], sl.poisson(1.0))
    assert list(table.index) == ["0", "1", "2", f"3 {sl.MORE}"]
    assert list(table["observed"]) == [5, 0, 3, 2]
    assert abs(table["expected"].sum() - 10) <= EXACT * 10
    assert abs(table.loc["1", "expected"] - 10 * stats.poisson(1.0).pmf(1)) <= EXACT
    assert "put in with 0: 1" in capsys.readouterr().out


def test_expected_counts_sorts_and_pools():
    table = sl.expected_counts([2, 0, 1], [5, 3, 2], sl.poisson(1.0), show=False)
    assert list(table["observed"]) == [3, 2, 5]


@pytest.mark.parametrize("pool_from, words", [(50, "at most 2"), (0, "at least 1")])
def test_expected_counts_refuses_a_pool_outside_the_values(pool_from, words):
    with pytest.raises(sl.StatlibError, match=words):
        sl.expected_counts([0, 1, 2], [10, 20, 5], sl.poisson(1.2), pool_from=pool_from)


# --- 7. combination and joint_moments (C8, B18, C4) ---------------------------------------------------
def test_an_impossible_correlation_matrix_is_refused():
    corr = [[1, 0.9, -0.9], [0.9, 1, 0.9], [-0.9, 0.9, 1]]
    assert np.linalg.eigvalsh(np.array(corr)).min() < 0
    with pytest.raises(sl.StatlibError, match="cannot all hold together"):
        sl.combination([1, 1, 1], [0, 0, 0], [1, 1, 1], corr=corr)


def test_combination_brackets_a_negative_weight(capsys):
    sl.combination([1, -1], [5, 2], [0.3, 0.4])
    out = capsys.readouterr().out
    assert "(-1)^2" in out and " -1^2" not in out


def test_joint_moments_one_matching_cell_is_not_independence():
    found = sl.joint_moments([[0.1, 0.2, 0.2], [0.1, 0.1, 0.3]], [0, 1], [0, 1, 2], show=False)
    assert not found.independent                         # the first column matches, the others do not


def test_joint_moments_with_a_constant_y_has_no_correlation(capsys):
    found = sl.joint_moments([[0.3], [0.7]], [0, 1], [5])
    assert math.isnan(found.corr) and "undefined" in capsys.readouterr().out


def test_joint_moments_prints_e_xy_with_the_weights(capsys):
    sl.joint_moments([[0.1, 0.2], [0.3, 0.4]], [1, 2], [1, 3])
    assert "E[XY] = 3.7;" in capsys.readouterr().out     # 0.1 + 0.6 + 0.6 + 2.4


def test_joint_moments_rows_keep_six_digits(capsys):
    sl.joint_moments([[0.5], [0.5]], [1.00001, 1.00002], [0])
    out = capsys.readouterr().out
    assert "1.00001" in out and "1.00002" in out


# --- 8. expectation and density_moments (C4, C9, B9) ---------------------------------------------------
def test_expectation_prints_the_cdf_column_and_the_unit(capsys):
    sl.expectation([0, 1, 2], [0.2, 0.3, 0.5], unit="kW", name="C")
    rows = [line.split() for line in capsys.readouterr().out.splitlines()]
    assert ["1", "0.3", "0.5", "0.3", "0.3"] in rows and ["2", "0.5", "1", "1", "2"] in rows
    assert ["E[C]", "=", "sum", "of", "x", "p(x)", "=", "1.3", "kW"] in rows


def test_expectation_prints_probabilities_with_table_digits(capsys):
    sl.expectation([0, 1], [0.999998, 0.000002])
    assert "0.999998" in capsys.readouterr().out          # 4 digits would print 1


def test_expectation_with_a_constant_g_and_a_g_of_infinity(capsys):
    assert sl.expectation([0, 1], [0.5, 0.5], g=lambda x: 5.0).mean == 5.0      # g takes one number
    rows = [line.split() for line in capsys.readouterr().out.splitlines()]
    assert ["1", "0.5", "1", "5", "2.5", "12.5"] in rows
    with pytest.raises(sl.StatlibError, match="missing or infinite"):
        sl.expectation([0, 1], [0.5, 0.5], g=lambda x: np.inf * np.ones_like(x))


def test_density_moments_prints_the_name_of_the_variable(capsys):
    sl.density_moments(lambda r: 2 * r, 0, 1, name="R")
    out = capsys.readouterr().out
    assert "E[R] = integral" in out and "Var(R) =" in out


def test_density_moments_with_an_integrable_end_and_far_from_zero():
    found = sl.density_moments(lambda x: 0.5 / np.sqrt(x), 0, 1, show=False)
    assert abs(found.mean - 1 / 3) <= 1e-8 and abs(found.var - 4 / 45) <= 1e-8
    far = sl.density_moments(lambda x: np.ones_like(x), 1e6, 1e6 + 1, show=False)
    assert abs(far.var - 1 / 12) <= 1e-9


# --- 9. prob (C6, M16, C4) ------------------------------------------------------------------------------
def test_prob_table_look_up_rounds_z_to_two_decimals_half_up(capsys):
    sl.prob(sl.normal(0, 3), b=5)                          # z = 1.6667
    assert "Phi(1.67) = 0.9525" in capsys.readouterr().out
    sl.prob(sl.normal(0, 8), b=1)                          # z = 0.125: a table is read at 0.13
    assert "Phi(0.13)" in capsys.readouterr().out
    sl.prob(sl.normal(0, 8), b=-1)
    assert "Phi(-0.13)" in capsys.readouterr().out


def test_prob_far_in_the_upper_tail():
    value = sl.prob(sl.normal(0, 1), 10, 11, show=False)
    exact = stats.norm.sf(10) - stats.norm.sf(11)
    assert value > 0 and abs(value - exact) <= 1e-9 * exact


def test_prob_names_the_values_a_discrete_endpoint_includes(capsys):
    sl.prob(sl.binomial(6, 0.35), b=6.5, name="T")
    out = capsys.readouterr().out
    assert "P(T <= 6.5)" in out and "includes the values up to 6" in out


# --- 10. tiny probabilities (C5) --------------------------------------------------------------------
def test_p_at_least_one_keeps_its_digits_for_a_tiny_p():
    assert abs(sl.p_at_least_one(1e-20, 10 ** 6, show=False) - 1e-14) <= 1e-6 * 1e-14


def test_attempts_needed_for_a_tiny_p():
    n = sl.attempts_needed(1e-17, 0.5, show=False)
    assert abs(n - math.log(2) / 1e-17) <= 1e-6 * n


# --- 11. refusals in words (C3, C7 and the untested ones of C4) ---------------------------------------
@pytest.mark.parametrize("call, words", [
    (lambda: sl.propagate_mc(lambda x: math.sqrt(x), [1.0], [0.1], seed=1), "work on arrays"),
    (lambda: sl.propagate_mc(lambda x: 1.0, [1.0], [0.1], seed=1), "work on arrays"),
    (lambda: sl.propagate_mc(lambda x: x, [1.0], [0.1], n=1), "at least 2"),
    (lambda: sl.poisson("3"), "positive number"),
    (lambda: sl.poisson(True), "positive number"),
    (lambda: sl.poisson(None), "positive number"),
    (lambda: sl.uniform("a", 1), "must be a number"),
    (lambda: sl.uniform(0, np.inf), "finite"),
    (lambda: sl.uniform(1, 1), "a < b"),
    (lambda: sl.normal("0", 1), "must be a number"),
    (lambda: sl.normal(np.inf, 1), "finite"),
    (lambda: sl.within_radius("1", 1), "a distance"),
    (lambda: sl.within_radius(True, 1), "a distance"),
    (lambda: sl.prob(sl.normal(0, 1), "1"), "must be a number"),
    (lambda: sl.combination([1, 1], [0, 0], [1, 1], corr="x"), "a correlation"),
    (lambda: sl.combination([1, 1], [0, 0], [1, 1], constant="c"), "constant must be a number"),
    (lambda: sl.combination([1, 1], [0, 0], [1, 1], corr=[[1, 0.5], [0.2, 1]]), "symmetric"),
    (lambda: sl.combination([1, 1], [0, 0], [1, 1], corr=[[0.5, 0], [0, 1]]), "1 on the diagonal"),
    (lambda: sl.expectation([0, 1], ["0.5", "0.5"]), "without quotes"),
    (lambda: sl.expectation([0, np.nan], [0.5, 0.5]), "missing or infinite"),
    (lambda: sl.expectation([[0, 1]], [0.5, 0.5]), "one list"),
    (lambda: sl.joint_moments([[-0.1, 0.6], [0.3, 0.2]], [0, 1], [0, 1]), "between 0 and 1"),
    (lambda: sl.density_moments(lambda x: 1.05 * np.ones_like(x), 0, 1), "integrates to 1.05"),
    (lambda: sl.density_moments(lambda x: 1 / (x - 0.5), 0, 1), "inside"),
    (lambda: sl.bernoulli(1.5), "between 0 and 1"),
    (lambda: sl.exponential(True), "positive number"),
    (lambda: sl.exponential(np.inf), "positive"),
    (lambda: sl.expected_counts([0, 0.5], [3, 4], sl.poisson(1)), "whole numbers"),
])
def test_more_refusals_in_words(call, words):
    with pytest.raises(sl.StatlibError, match=words):
        call()


def test_a_hypergeometric_lot_without_defectives_is_accepted():
    assert sl.hypergeometric(20, 0, 5).pmf(0) == 1.0


def test_pdf_plot_labels_its_limits_with_six_digits():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    sl.pdf_plot(ax, sl.normal(25.0, 0.010), shade=(24.975, 25.025))
    label = ax.get_legend().get_texts()[0].get_text()
    plt.close(fig)
    assert "P(24.975 < X <= 25.025)" in label


def test_expectation_variance_is_centred_far_from_zero():
    found = sl.expectation([1e8, 1e8 + 1], [0.5, 0.5], show=False)
    assert abs(found.var - 0.25) <= 1e-9                  # E[X^2] - (E[X])^2 would lose it
