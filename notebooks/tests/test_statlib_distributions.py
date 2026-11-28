"""Tests of the random-variable and distribution helpers of statlib (Block 2 of the notebooks: 08-11;
Sessions 9-14).

Exact oracles (fractions, brute-force sums, closed forms), the course parameterisations against scipy's
own (trials, not failures; the hypergeometric's letters; rate, not scale; the SD, not the variance),
seeded simulations within SD_BAND standard errors, and the refusals in words. Every number is MADE UP for
the tests (the tests are published: no example of Ross or Devore). Run from the notebooks folder:

    python -m pytest tests/test_statlib_distributions.py
"""

import math
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statlib as sl

SEED = 2058
SD_BAND = 4                     # a simulated value lies within 4 standard errors of the exact one
N_SIM = 40_000
DIE = tuple(range(1, 7))
DIE_P = (1 / 6,) * 6
PMF_END = 1 - 1e-12             # pmfs are summed up to this point of the cdf
EXACT = 1e-12                   # floating-point agreement of two exact computations
DERIVATIVE_TOL = 1e-8           # relative error of a central difference (a one-sided one is about 1e-6)
NEW_FUNCTIONS = ("expectation", "density_moments", "joint_moments", "combination", "propagate",
                 "propagate_mc",
                 "bernoulli", "binomial", "geometric", "negative_binomial", "poisson", "hypergeometric",
                 "prob", "p_at_least_one", "attempts_needed", "expected_counts",
                 "uniform", "exponential", "gamma", "weibull", "normal", "rayleigh", "cep", "within_radius")


def support(dist) -> np.ndarray:
    """The values of a discrete distribution up to the PMF_END point of its cdf."""
    low, high = int(dist.support()[0]), int(dist.ppf(PMF_END))
    return np.arange(low, high + 1)


# --- 1. exact oracles ----------------------------------------------------------------------------
def test_expectation_of_a_fair_die_is_exact(capsys):
    result = sl.expectation(DIE, DIE_P)
    assert result.mean == pytest.approx(float(Fraction(7, 2)), abs=EXACT)
    assert result.var == pytest.approx(float(Fraction(35, 12)), abs=EXACT)
    assert result.mean_square == pytest.approx(float(Fraction(91, 6)), abs=EXACT)
    assert result.sd == pytest.approx(math.sqrt(35 / 12), abs=EXACT)
    out = capsys.readouterr().out
    assert "E[X] = sum of x p(x) = 3.5" in out and "Var(X) = E[X^2] - (E[X])^2 = 2.917" in out
    assert "F(x)" in out and "x^2 p(x)" in out


def test_expectation_with_g_gives_the_moments_of_g():
    square = sl.expectation(DIE, DIE_P, g=lambda x: x ** 2, show=False)
    assert square.mean == pytest.approx(91 / 6, abs=EXACT)
    a, b = 3.0, -2.0
    linear = sl.expectation(DIE, DIE_P, g=lambda x: a * x + b, show=False)
    plain = sl.expectation(DIE, DIE_P, show=False)
    assert linear.mean == pytest.approx(a * plain.mean + b, abs=EXACT)
    assert linear.var == pytest.approx(a ** 2 * plain.var, abs=EXACT)


def test_expectation_with_a_g_that_takes_one_number_only():
    result = sl.expectation([0, 1], [0.25, 0.75], g=lambda x: math.exp(x), show=False)
    assert result.mean == pytest.approx(0.25 + 0.75 * math.e, abs=EXACT)


def test_expectation_sorts_the_values_and_prints_at_most_the_table_rows(capsys):
    values = list(range(sl.MAX_TABLE_ROWS + 5, 0, -1))
    sl.expectation(values, [1 / len(values)] * len(values))
    out = capsys.readouterr().out
    assert "... and 5 more rows" in out
    first_row = out.splitlines()[1].split()
    assert first_row[0] == "1"                       # sorted: the cdf column is meaningful


def test_density_moments_of_two_densities():
    uniform = sl.density_moments(lambda x: 1.0, 0.0, 1.0, show=False)
    assert uniform.mean == pytest.approx(0.5) and uniform.var == pytest.approx(1 / 12)
    ramp = sl.density_moments(lambda x: 2 * x, 0, 1, show=False)
    assert ramp.mean == pytest.approx(2 / 3) and ramp.var == pytest.approx(1 / 18)


def test_joint_moments_of_a_product_table_are_independent():
    px, py = np.array([0.3, 0.7]), np.array([0.2, 0.5, 0.3])
    result = sl.joint_moments(np.outer(px, py), [0, 1], [1, 2, 3], show=False)
    assert result.independent
    assert result.cov == pytest.approx(0, abs=EXACT)
    assert result.mean_x == pytest.approx(0.7) and result.mean_y == pytest.approx(2.1)


def test_joint_moments_cov_zero_without_independence(capsys):
    # X uniform on -1, 0, 1 and Y = X^2: Cov = 0, but Y is a function of X
    table = [[0, 1 / 3], [1 / 3, 0], [0, 1 / 3]]
    result = sl.joint_moments(table, [-1, 0, 1], [0, 1])
    assert result.cov == pytest.approx(0, abs=EXACT)
    assert not result.independent
    assert "NOT independent: p(-1, 0) = 0, but p_X p_Y = 0.3333 x 0.3333 = 0.1111" in capsys.readouterr().out


def test_joint_moments_by_hand():
    # X, Y in {0, 1}: p(1, 1) = 0.4, p(1, 0) = 0.1, p(0, 1) = 0.2, p(0, 0) = 0.3
    result = sl.joint_moments([[0.3, 0.2], [0.1, 0.4]], [0, 1], [0, 1], show=False)
    assert result.cov == pytest.approx(0.4 - 0.5 * 0.6)
    assert result.corr == pytest.approx(0.1 / math.sqrt(0.25 * 0.24))
    assert result.var_x == pytest.approx(0.25) and result.var_y == pytest.approx(0.24)


def test_joint_moments_tolerance_on_both_sides_of_the_boundary():
    nearly = np.outer([0.5, 0.5], [0.5, 0.5]) + np.array([[1, -1], [-1, 1]]) * sl.PROBABILITY_TOLERANCE / 2
    assert sl.joint_moments(nearly, [0, 1], [0, 1], show=False).independent
    apart = np.outer([0.5, 0.5], [0.5, 0.5]) + np.array([[1, -1], [-1, 1]]) * sl.PROBABILITY_TOLERANCE * 2
    assert not sl.joint_moments(apart, [0, 1], [0, 1], show=False).independent


def test_combination_agrees_with_joint_moments():
    table = [[0.3, 0.2], [0.1, 0.4]]
    jm = sl.joint_moments(table, [0, 1], [0, 1], show=False)
    sds = [math.sqrt(jm.var_x), math.sqrt(jm.var_y)]
    total = sl.combination([1, 1], [jm.mean_x, jm.mean_y], sds, corr=jm.corr, show=False)
    # the sum X + Y directly: values 0, 1, 2 with probabilities 0.3, 0.3, 0.4
    direct = sl.expectation([0, 1, 2], [0.3, 0.3, 0.4], show=False)
    assert total.mean == pytest.approx(direct.mean) and total.var == pytest.approx(direct.var)


def test_combination_difference_with_negative_correlation(capsys):
    result = sl.combination([1, -1], [5, 3], [2, 1], corr=-0.5)
    # Var(X - Y) = 2^2 + 1^2 + 2 (1)(-1) Cov, Cov = -0.5 x 2 x 1 = -1: 4 + 1 + 2 = 7
    assert result.var == pytest.approx(4 + 1 + 2) and result.mean == pytest.approx(2)
    assert "2 a_1 a_2 Cov(X_1, X_2) = 2 x 1 x (-1) x (-1) = 2" in capsys.readouterr().out


def test_combination_independent_by_default_and_with_a_matrix_and_constant():
    assert sl.combination([1, 2, 3], [0, 0, 0], [1, 1, 1], show=False).var == pytest.approx(14)
    matrix = [[1, 0.5, 0], [0.5, 1, 0], [0, 0, 1]]
    result = sl.combination([1, 1, 1], [1, 2, 3], [1, 2, 3], corr=matrix, constant=10, show=False)
    assert result.var == pytest.approx(1 + 4 + 9 + 2 * 0.5 * 1 * 2) and result.mean == pytest.approx(16)


# --- 2. the distributions with the course's parameters -------------------------------------------
@pytest.mark.parametrize("n, p", [(1, 0.5), (6, 0.35), (20, 0.9)])
def test_binomial_moments_and_total(n, p):
    dist = sl.binomial(n, p)
    assert dist.mean() == pytest.approx(n * p) and dist.var() == pytest.approx(n * p * (1 - p))
    assert dist.pmf(np.arange(n + 1)).sum() == pytest.approx(1)


@pytest.mark.parametrize("p", [0.2, 0.5, 0.95])
def test_bernoulli(p):
    dist = sl.bernoulli(p)
    assert dist.mean() == pytest.approx(p) and dist.var() == pytest.approx(p * (1 - p))


@pytest.mark.parametrize("p", [0.1, 0.35, 0.8])
def test_geometric_counts_trials_from_one(p):
    dist = sl.geometric(p)
    assert dist.pmf(0) == 0 and dist.pmf(1) == pytest.approx(p)
    assert dist.pmf(3) == pytest.approx((1 - p) ** 2 * p)
    assert dist.mean() == pytest.approx(1 / p) and dist.var() == pytest.approx((1 - p) / p ** 2)
    assert dist.pmf(support(dist)).sum() == pytest.approx(1)


@pytest.mark.parametrize("r, p", [(1, 0.4), (3, 0.35), (5, 0.8)])
def test_negative_binomial_counts_trials(r, p):
    dist = sl.negative_binomial(r, p)
    assert dist.mean() == pytest.approx(r / p) and dist.var() == pytest.approx(r * (1 - p) / p ** 2)
    assert dist.pmf(r - 1) == 0
    for k in range(r, r + 8):
        brute = math.comb(k - 1, r - 1) * p ** r * (1 - p) ** (k - r)
        assert dist.pmf(k) == pytest.approx(brute, rel=1e-10)
    assert dist.pmf(support(dist)).sum() == pytest.approx(1)


@pytest.mark.parametrize("r, p, n", [(3, 0.35, 6), (4, 0.6, 6), (2, 0.2, 9)])
def test_negative_binomial_duality_with_the_binomial(r, p, n):
    assert sl.negative_binomial(r, p).cdf(n) == pytest.approx(sl.binomial(n, p).sf(r - 1), abs=EXACT)


def test_geometric_is_the_negative_binomial_with_r_one():
    assert np.allclose(sl.geometric(0.3).pmf(range(1, 10)), sl.negative_binomial(1, 0.3).pmf(range(1, 10)))


@pytest.mark.parametrize("lam", [0.5, 3.87, 12.0])
def test_poisson(lam):
    dist = sl.poisson(lam)
    assert dist.mean() == pytest.approx(lam) and dist.var() == pytest.approx(lam)
    assert dist.pmf(2) == pytest.approx(math.exp(-lam) * lam ** 2 / 2)
    assert dist.pmf(support(dist)).sum() == pytest.approx(1)


@pytest.mark.parametrize("N, m, n", [(20, 3, 4), (80, 6, 12), (50, 10, 40)])
def test_hypergeometric_against_math_comb(N, m, n):  # noqa: N803
    dist = sl.hypergeometric(N, m, n)
    for k in range(0, min(m, n) + 1):
        assert dist.pmf(k) == pytest.approx(math.comb(m, k) * math.comb(N - m, n - k) / math.comb(N, n))
    assert dist.mean() == pytest.approx(n * m / N)


def test_hypergeometric_letters():
    # population 30, 2 special, sample 10: P(X = 2) = C(2, 2) C(28, 8) / C(30, 10)
    assert sl.hypergeometric(30, 2, 10).pmf(2) == pytest.approx(math.comb(28, 8) / math.comb(30, 10))
    assert sl.hypergeometric(30, 10, 2).pmf(2) == pytest.approx(math.comb(10, 2) / math.comb(30, 2))
    with pytest.raises(sl.StatlibError, match="cannot exceed N"):     # the population first, not the special
        sl.hypergeometric(6, 80, 12)


def test_hypergeometric_is_symmetric_in_m_and_n():
    # C(m, k) C(N - m, n - k) / C(N, n) = C(n, k) C(N - n, m - k) / C(N, m): swapping m and n changes nothing
    assert np.allclose(sl.hypergeometric(80, 6, 12).pmf(range(7)), sl.hypergeometric(80, 12, 6).pmf(range(7)))


@pytest.mark.parametrize("a, b", [(0, 1), (-0.005, 0.005), (2, 10)])
def test_uniform(a, b):
    dist = sl.uniform(a, b)
    assert dist.mean() == pytest.approx((a + b) / 2) and dist.var() == pytest.approx((b - a) ** 2 / 12)
    assert dist.cdf(a + 0.25 * (b - a)) == pytest.approx(0.25)


@pytest.mark.parametrize("rate", [0.25, 1 / 4000, 3.0])
def test_exponential_takes_the_rate(rate):
    dist = sl.exponential(rate)
    assert dist.mean() == pytest.approx(1 / rate) and dist.std() == pytest.approx(1 / rate)
    assert dist.median() == pytest.approx(math.log(2) / rate)
    t, s = 0.7 / rate, 1.3 / rate
    assert dist.sf(s + t) / dist.sf(s) == pytest.approx(dist.sf(t))       # memoryless


@pytest.mark.parametrize("alpha, rate", [(1, 0.5), (3, 1 / 4000), (2.5, 4.0)])
def test_gamma_takes_shape_and_rate(alpha, rate):
    dist = sl.gamma(alpha, rate)
    assert dist.mean() == pytest.approx(alpha / rate) and dist.var() == pytest.approx(alpha / rate ** 2)


def test_gamma_three_is_a_sum_of_three_exponentials():
    # P(sum of 3 exponentials of rate 1 <= 2) = 1 - e^-2 (1 + 2 + 2) = 1 - 5 e^-2
    assert sl.gamma(3, 1.0).cdf(2.0) == pytest.approx(1 - 5 * math.exp(-2))


@pytest.mark.parametrize("shape, scale", [(1.0, 10.0), (1.5, 3000.0), (0.7, 2.0)])
def test_weibull_survival(shape, scale):
    dist = sl.weibull(shape, scale)
    for t in (0.3 * scale, scale, 2.0 * scale):
        assert dist.sf(t) == pytest.approx(math.exp(-((t / scale) ** shape)))


def test_weibull_shape_one_is_the_exponential():
    assert np.allclose(sl.weibull(1, 5.0).cdf([1, 2, 7]), sl.exponential(1 / 5.0).cdf([1, 2, 7]))


@pytest.mark.parametrize("mu, sigma", [(0, 1), (25.0, 0.010), (-3, 4)])
def test_normal_takes_the_standard_deviation(mu, sigma):
    dist = sl.normal(mu, sigma)
    assert dist.mean() == pytest.approx(mu) and dist.std() == pytest.approx(sigma)


def test_normal_with_the_variance_by_mistake_fails_the_sd_check():
    sigma = 2.0
    assert sl.normal(0, sigma ** 2).std() != pytest.approx(sigma)


@pytest.mark.parametrize("sigma", [0.5, 1.5, 4.0])
def test_rayleigh_median_is_the_cep(sigma):
    assert sl.rayleigh(sigma).median() == pytest.approx(sl.cep(sigma, show=False))
    assert sl.rayleigh(sigma).cdf(1.0) == pytest.approx(sl.within_radius(1.0, sigma, show=False))


# --- 3. prob --------------------------------------------------------------------------------------
def test_prob_discrete_endpoints(capsys):
    dist = sl.binomial(6, 0.4)
    assert sl.prob(dist, 2, 4) == pytest.approx(dist.pmf(3) + dist.pmf(4))
    out = capsys.readouterr().out
    assert "P(2 < X <= 4) = F(4) - F(2)" in out
    assert "(X <= 4 includes 4)" in out and "(X > 2 excludes 2" in out


def test_prob_one_sided():
    dist = sl.poisson(2.0)
    assert sl.prob(dist, b=1, show=False) == pytest.approx(dist.pmf(0) + dist.pmf(1))
    assert sl.prob(dist, a=1, show=False) == pytest.approx(1 - dist.pmf(0) - dist.pmf(1))


def test_prob_is_positive_for_a_below_b():
    dist = sl.normal(0, 1)
    assert sl.prob(dist, -1, 2, show=False) == pytest.approx(stats.norm.cdf(2) - stats.norm.cdf(-1))
    assert sl.prob(dist, -1, 2, show=False) > 0


def test_prob_normal_prints_the_table_look_up(capsys):
    sl.prob(sl.normal(10.0, 2.0), 7.0, 13.38)
    out = capsys.readouterr().out
    assert "z = (13.38 - 10) / 2 = 1.69;  table: Phi(1.69) = 0.9545" in out
    assert "z = (7 - 10) / 2 = -1.5;  table: Phi(-1.50) = 0.0668" in out


def test_prob_upper_tail_is_accurate_far_out():
    assert sl.prob(sl.normal(0, 1), a=8, show=False) == pytest.approx(stats.norm.sf(8), rel=1e-9)


# --- 4. at least one; attempts needed (the floating-point boundary) -------------------------------
def test_p_at_least_one(capsys):
    assert sl.p_at_least_one(0.2, 3) == pytest.approx(1 - 0.8 ** 3)
    assert "1 - (1 - 0.2)^3 = 1 - 0.8^3 = 1 - 0.512 = 0.488" in capsys.readouterr().out


def test_attempts_needed_at_the_floating_point_trap():
    p, n = 0.1, 4
    target = 1 - (1 - p) ** n
    assert math.ceil(math.log(1 - target) / math.log(1 - p)) == n + 1      # the closed form is one too many
    assert sl.attempts_needed(p, target, show=False) == n


@pytest.mark.parametrize("n", [3, 5, 6, 7, 8])
def test_attempts_needed_where_the_closed_form_is_trapped(n):
    p = 0.35
    target = 1 - (1 - p) ** n
    assert math.ceil(math.log(1 - target) / math.log(1 - p)) == n + 1
    assert sl.attempts_needed(p, target, show=False) == n


@pytest.mark.parametrize("p, target", [(0.35, 0.99), (0.7, 0.999), (0.02, 0.5), (0.5, 0.75)])
def test_attempts_needed_is_the_smallest(p, target):
    n = sl.attempts_needed(p, target, show=False)
    assert 1 - (1 - p) ** n >= target
    assert n == 1 or 1 - (1 - p) ** (n - 1) < target


def test_attempts_needed_prints_both_sides(capsys):
    sl.attempts_needed(0.35, 0.99)
    assert "n = 11 (10 give 0.9865, 11 give 0.9912)" in capsys.readouterr().out


def test_attempts_needed_with_a_sure_success():
    assert sl.attempts_needed(1.0, 0.9, show=False) == 1


# --- 5. propagation -------------------------------------------------------------------------------
def test_propagate_product_and_quotient_against_the_closed_form():
    x, y, sx, sy = 3.0, 5.0, 0.02, 0.04
    product = sl.propagate(lambda a, b: a * b, [x, y], [sx, sy], show=False)
    assert product.value == pytest.approx(15) and product.sd == pytest.approx(
        x * y * math.hypot(sx / x, sy / y), rel=DERIVATIVE_TOL)
    ratio = sl.propagate(lambda a, b: a / b, [x, y], [sx, sy], show=False)
    assert ratio.sd == pytest.approx(x / y * math.hypot(sx / x, sy / y), rel=DERIVATIVE_TOL)


def test_propagate_linear_is_the_combination_exactly():
    f = lambda a, b, c: 2 * a - 3 * b + c  # noqa: E731
    result = sl.propagate(f, [1.0, 2.0, 3.0], [0.1, 0.2, 0.3], show=False)
    exact = sl.combination([2, -3, 1], [1, 2, 3], [0.1, 0.2, 0.3], show=False)
    assert result.sd == pytest.approx(exact.sd, rel=DERIVATIVE_TOL)
    assert result.terms == pytest.approx([0.04, 0.36, 0.09], rel=DERIVATIVE_TOL)


def test_propagate_uses_central_differences_on_a_curved_f():
    # f = x^3 at x = 2: f' = 12 exactly; a one-sided difference is off by about 3 x 2 x step = 1e-5 relative
    result = sl.propagate(lambda x: x ** 3, [2.0], [1.0], show=False)
    assert result.sd == pytest.approx(12.0, rel=DERIVATIVE_TOL)


def test_propagate_prints_names_and_shares(capsys):
    sl.propagate(lambda length, time: length / time, [2.0, 4.0], [0.0, 0.1])
    out = capsys.readouterr().out
    assert "df/dlength = 0.25" in out and "share 0" in out and "df/dtime = -0.125" in out
    assert "share 1" in out


def test_propagate_mc_agrees_with_propagate_for_small_errors():
    f = lambda a, b: a * b  # noqa: E731
    first = sl.propagate(f, [3.0, 5.0], [0.02, 0.04], show=False)
    mc = sl.propagate_mc(f, [3.0, 5.0], [0.02, 0.04], n=N_SIM, seed=SEED, show=False)
    se_sd = first.sd / math.sqrt(2 * (N_SIM - 1))
    assert abs(mc.sd - first.sd) <= SD_BAND * se_sd
    assert abs(mc.mean - first.value) <= SD_BAND * first.sd / math.sqrt(N_SIM)
    assert mc.value == pytest.approx(15)


def test_propagate_mc_uses_the_sample_sd_with_n_minus_one():
    f = lambda a, b: a + b  # noqa: E731
    n = 50
    mc = sl.propagate_mc(f, [1.0, 2.0], [0.5, 0.5], n=n, seed=SEED, show=False)
    rng = np.random.default_rng(SEED)
    draws = rng.normal(1.0, 0.5, n) + rng.normal(2.0, 0.5, n)
    assert mc.sd == pytest.approx(draws.std(ddof=1), abs=EXACT)
    assert mc.mean == pytest.approx(draws.mean(), abs=EXACT)


def test_propagate_mc_shows_the_first_order_limit():
    # 1/x with a 30 % relative error: the first-order SD is visibly below the simulated one
    first = sl.propagate(lambda x: 1 / x, [1.0], [0.3], show=False)
    mc = sl.propagate_mc(lambda x: 1 / np.abs(x), [1.0], [0.3], n=N_SIM, seed=SEED, show=False)
    assert mc.sd > 1.5 * first.sd


# --- 6. expected_counts ---------------------------------------------------------------------------
def test_expected_counts_totals_and_pooled_tail():
    dist = sl.poisson(1.5)
    counts = [20, 35, 25, 12, 5, 2, 1]
    table = sl.expected_counts(range(7), counts, dist, pool_from=4, show=False)
    n = sum(counts)
    assert list(table.index) == ["0", "1", "2", "3", "4 or more"]
    assert table["observed"].tolist() == [20, 35, 25, 12, 8]
    assert table["expected"].sum() == pytest.approx(n)
    assert table["expected"].iloc[-1] == pytest.approx(n * dist.sf(3))
    assert table["expected"].iloc[2] == pytest.approx(n * math.exp(-1.5) * 1.5 ** 2 / 2)


def test_expected_counts_by_hand_and_default_pool(capsys):
    # Poisson(1) and 10 observations: n P(0) = 10/e = 3.6788, n P(1) = 3.6788, n P(X >= 2) = 2.6424
    table = sl.expected_counts([0, 1, 2], [4, 3, 3], sl.poisson(1.0))
    assert table["expected"].tolist() == pytest.approx([10 / math.e, 10 / math.e, 10 * (1 - 2 / math.e)])
    out = capsys.readouterr().out
    assert "2 or more" in out and "total" in out and "10 x P(X >= 2)" in out


def test_expected_counts_prints_at_most_the_table_rows(capsys):
    k = range(sl.MAX_TABLE_ROWS + 10)
    sl.expected_counts(k, [1] * len(k), sl.poisson(30.0))
    assert "more rows" in capsys.readouterr().out


# --- 7. CEP ---------------------------------------------------------------------------------------
def test_cep_values(capsys):
    assert sl.cep(1.0) == pytest.approx(math.sqrt(2 * math.log(2)))
    out = capsys.readouterr().out
    assert "CEP = sigma sqrt(2 ln 2) = 1.177" in out and "R95 = sigma sqrt(2 ln 20) = 2.448" in out
    assert sl.cep(2.0, share=sl.R95_SHARE, show=False) == pytest.approx(2 * math.sqrt(2 * math.log(20)))


@pytest.mark.parametrize("sigma", [0.3, 1.5, 10.0])
def test_within_the_cep_is_one_half(sigma):
    assert sl.within_radius(sl.cep(sigma, show=False), sigma, show=False) == pytest.approx(0.5)


def test_cep_holds_half_of_simulated_points():
    rng = np.random.default_rng(SEED)
    sigma = 1.5
    points = rng.normal(0, sigma, size=(N_SIM, 2))
    share = np.mean(np.hypot(points[:, 0], points[:, 1]) <= sl.cep(sigma, show=False))
    assert abs(share - 0.5) <= SD_BAND * math.sqrt(0.25 / N_SIM)


# --- 8. refusals in words -------------------------------------------------------------------------
@pytest.mark.parametrize("call, words", [
    (lambda: sl.expectation([1, 2], [0.5, 0.6]), "add to 1"),
    (lambda: sl.expectation([1, 2], [-0.1, 1.1]), "between 0 and 1"),
    (lambda: sl.expectation([1, 2, 3], [0.5, 0.5]), "one probability per value"),
    (lambda: sl.expectation([1, 1], [0.5, 0.5]), "repeated"),
    (lambda: sl.expectation("abc", [1.0]), "list of numbers"),
    (lambda: sl.density_moments(lambda x: x - 0.5, 0, 1), "negative"),
    (lambda: sl.density_moments(lambda x: 2.0, 0, 1), "integrates to 2"),
    (lambda: sl.density_moments(lambda x: 1.0, 1, 0), "low < high"),
    (lambda: sl.joint_moments([[0.5, 0.5], [0.5, 0.5]], [0, 1], [0, 1]), "add to 1"),
    (lambda: sl.joint_moments([[0.5, 0.5]], [0, 1], [0, 1]), "one row per x value"),
    (lambda: sl.joint_moments([[1.0]], [0, 0], [0]), "repeated"),
    (lambda: sl.combination([1, 1], [0, 0], [1]), "one weight"),
    (lambda: sl.combination([1, 1], [0, 0], [1, -1]), "never negative"),
    (lambda: sl.combination([1, 1, 1], [0, 0, 0], [1, 1, 1], corr=0.5), "matrix"),
    (lambda: sl.combination([1, 1], [0, 0], [1, 1], corr=[[1, 2], [2, 1]]), "between -1 and 1"),
    (lambda: sl.propagate(lambda x: x, [1.0], [0.1, 0.2]), "one sigma per value"),
    (lambda: sl.propagate(lambda x: x, [1.0], [-0.1]), "never negative"),
    (lambda: sl.propagate_mc(lambda x: x, [1.0], [0.1], n=sl.MAX_SIMULATIONS + 1), "at most"),
    (lambda: sl.propagate_mc(lambda x: x, [1.0], [0.1], n=10.5), "whole number"),
    (lambda: sl.propagate_mc(lambda x: x, [1.0], [0.1], seed=1, rng=np.random.default_rng(1)), "not both"),
    (lambda: sl.binomial(5.5, 0.3), "whole number"),
    (lambda: sl.binomial(0, 0.3), "at least 1"),
    (lambda: sl.binomial(5, 1.3), "between 0 and 1"),
    (lambda: sl.geometric(0), "never comes"),
    (lambda: sl.negative_binomial(0, 0.5), "at least 1"),
    (lambda: sl.poisson(0), "positive"),
    (lambda: sl.hypergeometric(10, 11, 3), "cannot exceed N"),
    (lambda: sl.hypergeometric(10, 3, 11), "cannot exceed the population"),
    (lambda: sl.uniform(2, 1), "a < b"),
    (lambda: sl.exponential(-1), "positive"),
    (lambda: sl.gamma(2, 0), "positive"),
    (lambda: sl.weibull(0, 1), "positive"),
    (lambda: sl.normal(0, 0), "not the variance"),
    (lambda: sl.normal(0, -1), "not the variance"),
    (lambda: sl.normal(0, "1"), "positive number"),
    (lambda: sl.rayleigh(0), "positive"),
    (lambda: sl.prob(sl.normal(0, 1)), "give a, b or both"),
    (lambda: sl.prob(sl.normal(0, 1), 2, 1), "must not exceed"),
    (lambda: sl.prob([0.5, 0.5], 1), "must be a distribution"),
    (lambda: sl.p_at_least_one(0.5, 0), "at least 1"),
    (lambda: sl.attempts_needed(0.5, 0), "strictly between"),
    (lambda: sl.attempts_needed(0.5, 1), "strictly between"),
    (lambda: sl.attempts_needed(0, 0.5), "never comes"),
    (lambda: sl.expected_counts([0, 1], [3, 4, 5], sl.poisson(1)), "one count per value"),
    (lambda: sl.expected_counts([0, 1], [3, -4], sl.poisson(1)), "whole numbers"),
    (lambda: sl.expected_counts([1, 2], [3, 4], sl.poisson(1)), "lowest"),
    (lambda: sl.expected_counts([0, 1], [3, 4], sl.normal(0, 1)), "discrete"),
    (lambda: sl.expected_counts([0, 0], [3, 4], sl.poisson(1)), "repeated"),
    (lambda: sl.cep(1, share=1.0), "strictly between"),
    (lambda: sl.cep(1, share=0), "strictly between"),
    (lambda: sl.within_radius(-1, 1), "0 or positive"),
])
def test_refusals_in_words(call, words):
    with pytest.raises(sl.StatlibError, match=words):
        call()


# --- 9. reproducibility and house rules ----------------------------------------------------------
def test_same_seed_same_draws_and_rng_used():
    f = lambda a: a ** 2  # noqa: E731
    one = sl.propagate_mc(f, [2.0], [0.1], n=1000, seed=SEED, show=False)
    two = sl.propagate_mc(f, [2.0], [0.1], n=1000, seed=SEED, show=False)
    assert one == two
    rng = np.random.default_rng(SEED)
    three = sl.propagate_mc(f, [2.0], [0.1], n=1000, rng=rng, show=False)
    four = sl.propagate_mc(f, [2.0], [0.1], n=1000, rng=rng, show=False)
    assert three == one and four != three                      # the rng was used and moved on


def test_nothing_touches_the_global_random_state():
    before = np.random.get_state()[1].copy()
    sl.propagate_mc(lambda a: a, [1.0], [1.0], n=100, show=False)
    assert np.array_equal(before, np.random.get_state()[1])


@pytest.mark.parametrize("name", NEW_FUNCTIONS)
def test_every_new_function_is_listed_and_cites_the_course(name):
    assert name in sl.__doc__.split("Exercises")[0], f"{name} is not in the Contents of statlib"
    doc = getattr(sl, name).__doc__
    assert "Ross" in doc and "Devore" in doc and "Session" in doc, name


def test_the_new_code_is_ascii_and_returns_named_tuples():
    assert pathlib_text().isascii()
    for kind in (sl.Expectation, sl.JointMoments, sl.Combination, sl.Propagation, sl.PropagationMC):
        assert issubclass(kind, tuple) and kind._fields


def pathlib_text() -> str:
    import pathlib
    return pathlib.Path(sl.__file__).read_text(encoding="utf-8")


def test_expected_counts_returns_a_dataframe_without_total():
    table = sl.expected_counts([0, 1, 2], [1, 2, 3], sl.poisson(1.0), show=False)
    assert isinstance(table, pd.DataFrame) and sl.TOTAL not in table.index
