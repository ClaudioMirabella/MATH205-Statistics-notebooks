"""Tests of the probability helpers of statlib (Block 1 of the notebooks: 05-07; Sessions 3, 6-8).

Exact oracles (fractions, the listing of every state), hand values in the comments, seeded simulations
within SD_BAND binomial standard deviations, and the refusals in words. Every number is MADE UP for the
tests (the tests are published: no example of Ross or Devore). Run from the notebooks folder:

    python -m pytest tests/test_statlib_probability.py
"""

import itertools
import math
from fractions import Fraction

import matplotlib
import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statlib as sl

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SEED = 205
SD_BAND = 4  # a simulated share lies within 4 binomial standard deviations of its probability
N_SIM = 60_000
DIE = 6


def within_band(share: float, p: float, n: int) -> bool:
    return abs(share - p) <= SD_BAND * math.sqrt(p * (1 - p) / n)


def dice() -> list[tuple[int, int]]:
    return list(itertools.product(range(1, DIE + 1), repeat=2))


def prob(event) -> Fraction:
    space = dice()
    return Fraction(sum(1 for outcome in space if event(outcome)), len(space))


# --- relative_frequency and frequency_plot --------------------------------------------------------
def test_relative_frequency_by_hand(capsys):
    result = sl.relative_frequency([True, False, True, True, False], exact=0.5, label="H")
    assert result == (5, 3, 0.6, 0.5)  # 3 of 5
    out = capsys.readouterr().out
    assert "H: 3 of 5 trials, share 0.6, exact 0.5" in out
    assert "typical distance sqrt(p (1 - p) / n) = 0.2236" in out  # sqrt(0.25 / 5)
    assert sl.relative_frequency(np.array([False, False]), show=False).share == 0


def test_relative_frequency_of_a_six_is_within_the_band():
    rolls = np.random.default_rng(SEED).integers(1, DIE + 1, N_SIM)
    result = sl.relative_frequency(rolls == DIE, exact=1 / DIE, show=False)
    assert result.n == N_SIM and within_band(result.share, 1 / DIE, N_SIM)


@pytest.mark.parametrize(
    "hits, words",
    [
        ([1, 0, 1], "True/False"),  # numbers, not True/False
        (np.zeros((2, 2), dtype=bool), "one list"),
        ([], "one list"),
        (np.zeros(sl.MAX_SIMULATIONS + 1, dtype=bool), "at most"),
    ],
)
def test_relative_frequency_refusals(hits, words):
    with pytest.raises(sl.StatlibError, match=words):
        sl.relative_frequency(hits)


def test_relative_frequency_refuses_a_percentage():
    with pytest.raises(sl.StatlibError, match="0.5"):
        sl.relative_frequency([True], exact=50)


def test_frequency_plot_draws_the_running_share():
    fig, ax = plt.subplots()
    sl.frequency_plot(ax, [True, False, False, True], exact=0.25, label="A")
    line = ax.get_lines()[0]
    assert list(line.get_ydata()) == pytest.approx([1, 1 / 2, 1 / 3, 2 / 4])
    assert ax.get_xscale() == "log"
    assert ax.get_lines()[1].get_ydata()[0] == 0.25  # the exact value, dashed
    plt.close(fig)


# --- two events: venn2 and two_way ----------------------------------------------------------------
def test_venn_regions_add_to_one_and_are_written_in():
    fig, ax = plt.subplots()
    sl.venn2(ax, 0.3, 0.2, 0.1, labels=("A", "B"))  # A only 0.2, both 0.1, B only 0.1, neither 0.6
    numbers = []
    for text in ax.texts:
        try:
            numbers.append(float(text.get_text()))
        except ValueError:
            pass
    assert sorted(numbers) == pytest.approx([0.1, 0.1, 0.2, 0.6])
    assert sum(numbers) == pytest.approx(1.0)
    assert {"A", "B"} <= {text.get_text() for text in ax.texts}
    plt.close(fig)


def test_two_way_table_and_margins(capsys):
    table = sl.two_way(0.3, 0.2, 0.1, labels=("A", "B"))
    assert table.loc["A", "B"] == pytest.approx(0.1) and table.loc["A", "B^c"] == pytest.approx(0.2)
    assert table.loc["A^c", "B"] == pytest.approx(0.1) and table.loc["A^c", "B^c"] == pytest.approx(0.6)
    inner = table.iloc[:2, :2].to_numpy()
    assert table.iloc[:2, 2].to_numpy() == pytest.approx(inner.sum(axis=1))  # row margins
    assert table.iloc[2, :2].to_numpy() == pytest.approx(inner.sum(axis=0))  # column margins
    assert table.loc["total", "total"] == pytest.approx(1.0)
    assert "A^c" in capsys.readouterr().out


@pytest.mark.parametrize(
    "p_e, p_f, p_ef, words",
    [
        (0.3, 0.2, 0.25, "min"),  # P(EF) above P(F)
        (0.8, 0.7, 0.4, "above 1"),  # P(E u F) = 1.1
        (1.2, 0.2, 0.1, "between 0 and 1"),
        (-0.1, 0.2, 0.0, "between 0 and 1"),
    ],
)
def test_two_events_refusals(p_e, p_f, p_ef, words):
    with pytest.raises(sl.StatlibError, match=words):
        sl.two_way(p_e, p_f, p_ef)
    fig, ax = plt.subplots()
    with pytest.raises(sl.StatlibError, match=words):
        sl.venn2(ax, p_e, p_f, p_ef)
    plt.close(fig)


# --- draw_without_replacement ---------------------------------------------------------------------
def test_draws_have_distinct_items_and_the_hypergeometric_frequencies():
    lot, bad, k, reps = 12, 4, 5, N_SIM  # items 0-3 are the bad ones
    draws = sl.draw_without_replacement(lot, k, reps, seed=SEED)
    assert draws.shape == (reps, k)
    assert all(len(set(row)) == k for row in draws[:1000])
    found = (draws < bad).sum(axis=1)
    law = stats.hypergeom(lot, bad, k)
    for count in range(bad + 1):
        assert within_band(float(np.mean(found == count)), law.pmf(count), reps), count


def test_draws_of_items_seed_and_rng():
    items = ["a", "b", "c", "d"]
    draws = sl.draw_without_replacement(items, 2, 50, seed=SEED)
    assert set(np.unique(draws)) <= set(items)
    assert np.array_equal(draws, sl.draw_without_replacement(items, 2, 50, seed=SEED))  # same seed
    rng = np.random.default_rng(SEED)
    first = sl.draw_without_replacement(10, 3, 5, rng=rng)
    second = sl.draw_without_replacement(10, 3, 5, rng=rng)  # the same rng, used again: moved on
    assert not np.array_equal(first, second)
    assert np.array_equal(first, sl.draw_without_replacement(10, 3, 5, rng=np.random.default_rng(SEED)))


@pytest.mark.parametrize(
    "population, k, reps, words",
    [
        (5, 6, 10, "cannot draw"),
        (5, 0, 10, "at least 1"),
        (5, 2.0, 10, "whole number"),
        (True, 1, 10, "whole number N"),
        (1000, 2, 20_000, "above"),  # 2 x 10^7 cells
        (5, 2, sl.MAX_SIMULATIONS + 1, "at most"),
        ([], 1, 1, "empty"),
    ],
)
def test_draw_refusals(population, k, reps, words):
    with pytest.raises(sl.StatlibError, match=words):
        sl.draw_without_replacement(population, k, reps, seed=SEED)


def test_seed_and_rng_together_are_refused():
    with pytest.raises(sl.StatlibError, match="not both"):
        sl.draw_without_replacement(5, 2, 3, seed=1, rng=np.random.default_rng(1))
    with pytest.raises(sl.StatlibError, match="Generator"):
        sl.simulate_components({"A": 0.5}, 3, rng=1)


# --- conditional_table and independence -----------------------------------------------------------
def test_conditional_table_from_counts(capsys):
    counts = pd.DataFrame([[30, 10], [20, 40]], index=["x", "y"], columns=["u", "v"])  # total 100
    by_rows = sl.conditional_table(counts)
    assert by_rows.loc["x"].tolist() == pytest.approx([0.75, 0.25])  # 30/40, 10/40
    assert by_rows.loc["y"].tolist() == pytest.approx([1 / 3, 2 / 3])  # 20/60, 40/60
    joint = by_rows.attrs["joint"]
    assert joint.loc["x", "u"] == pytest.approx(0.3) and joint.loc["total", "total"] == pytest.approx(1.0)
    assert joint.loc["total", "u"] == pytest.approx(0.5) and joint.loc["y", "total"] == pytest.approx(0.6)
    by_columns = sl.conditional_table(counts, given="columns", show=False)
    assert by_columns["u"].tolist() == pytest.approx([0.6, 0.4])  # 30/50, 20/50
    assert "P(column | row)" in capsys.readouterr().out


def test_conditional_table_from_probabilities_and_crosstab():
    same = sl.conditional_table([[0.3, 0.1], [0.2, 0.4]], show=False)
    assert same.iloc[0].tolist() == pytest.approx([0.75, 0.25])
    table = pd.crosstab(pd.Series([1, 1, 0, 0, 1], name="present"),
                        pd.Series([True, False, False, False, True], name="alarm"))
    result = sl.conditional_table(table, show=False)
    assert result.loc[1, True] == pytest.approx(2 / 3) and result.loc[0, True] == 0


@pytest.mark.parametrize(
    "table, given, words",
    [
        ([[1, -1], [2, 3]], "rows", "negative"),
        ([[0, 0], [2, 3]], "rows", "no cases"),
        ([[0, 0], [0, 0]], "rows", "all zeros"),
        ([[1, 2], [3, 4]], "row", "given"),
        ([["a", "b"], [3, 4]], "rows", "numbers"),
    ],
)
def test_conditional_table_refusals(table, given, words):
    with pytest.raises(sl.StatlibError, match=words):
        sl.conditional_table(table, given=given, show=False)


def test_independence_of_dice_events(capsys):
    first_even = lambda o: o[0] % 2 == 0  # noqa: E731
    sum_even = lambda o: (o[0] + o[1]) % 2 == 0  # noqa: E731
    sum_high = lambda o: o[0] + o[1] >= 10  # noqa: E731
    yes = sl.independence(prob(first_even), prob(sum_even), prob(lambda o: first_even(o) and sum_even(o)))
    assert yes.independent and yes.product == pytest.approx(0.25) and yes.conditional == pytest.approx(0.5)
    no = sl.independence(prob(first_even), prob(sum_high), prob(lambda o: first_even(o) and sum_high(o)))
    assert not no.independent
    assert no.joint == pytest.approx(1 / 9) and no.product == pytest.approx(1 / 12)  # 4/36 against 1/12
    assert no.conditional == pytest.approx(2 / 3)  # P(first even | sum >= 10) = 4/6
    out = capsys.readouterr().out
    assert "independent: P(EF) = P(E) P(F)" in out and "NOT independent" in out
    sl.independence(0.5, 0.5, 0.25, labels=("A", "B"))
    assert "P(A | B) = P(AB) / P(B)" in capsys.readouterr().out


def test_independence_refuses_p_f_zero():
    with pytest.raises(sl.StatlibError, match="not defined"):
        sl.independence(0.5, 0.0, 0.0)


# --- total probability and Bayes ------------------------------------------------------------------
def test_total_probability_and_bayes_against_fractions(capsys):
    priors, likelihoods = [0.5, 0.3, 0.2], [0.1, 0.2, 0.4]  # P(E) = 0.05 + 0.06 + 0.08 = 0.19
    assert sl.total_probability(priors, likelihoods, labels=["a", "b", "c"]) == pytest.approx(0.19)
    result = sl.bayes(priors, likelihoods, labels=["a", "b", "c"])
    assert result.evidence == pytest.approx(0.19)
    posterior = result.table.loc[["a", "b", "c"], "posterior"].to_numpy()
    assert posterior == pytest.approx([5 / 19, 6 / 19, 8 / 19])
    assert posterior.sum() == pytest.approx(1.0)
    assert result.table.loc["total", "product"] == pytest.approx(0.19)
    out = capsys.readouterr().out
    assert "P(E) = sum of the products" in out and "posterior" in out


@pytest.mark.parametrize(
    "priors, likelihoods, labels, words",
    [
        ([0.5, 0.4], [0.1, 0.2], None, "add to 1"),
        ([0.5, 0.5], [0.1], None, "one likelihood per prior"),
        ([0.5, 0.5], [0.1, 1.2], None, "between 0 and 1"),
        ([0.5, 0.5], [0.1, 0.2], ["x"], "one label per prior"),
        ([], [], None, "list of probabilities"),
    ],
)
def test_partition_refusals(priors, likelihoods, labels, words):
    with pytest.raises(sl.StatlibError, match=words):
        sl.total_probability(priors, likelihoods, labels=labels, show=False)
    with pytest.raises(sl.StatlibError, match=words):
        sl.bayes(priors, likelihoods, labels=labels, show=False)


def test_bayes_refuses_impossible_evidence():
    with pytest.raises(sl.StatlibError, match="P\\(E\\) = 0"):
        sl.bayes([0.5, 0.5], [0.0, 0.0], show=False)


def test_diagnostic_test_against_bayes(capsys):
    # 1000 of 10000 have it; 900 of them test positive; 1800 of the 9000 without it test positive
    result = sl.diagnostic_test(0.1, 0.9, 0.8, labels=("flaw", "beep"))
    assert result.p_positive == pytest.approx(0.27)  # 2700 / 10000
    assert result.ppv == pytest.approx(1 / 3)  # 900 / 2700
    assert result.npv == pytest.approx(7200 / 7300)
    assert result.ppv == pytest.approx(sl.bayes([0.1, 0.9], [0.9, 0.2], show=False).table.iloc[0, 3])
    assert result.table.loc["flaw", "beep"] == pytest.approx(900)
    assert result.table.loc["no flaw", "beep"] == pytest.approx(1800)
    assert result.table.loc["total", "total"] == pytest.approx(10000)
    out = capsys.readouterr().out
    assert "P(flaw | beep) = 900 / 2700 = 0.3333" in out
    with pytest.raises(sl.StatlibError, match="0.9"):
        sl.diagnostic_test(0.1, 90, 0.8)
    with pytest.raises(sl.StatlibError, match="P\\(positive\\) is 0 or 1"):
        sl.diagnostic_test(0.0, 0.9, 1.0, show=False)


def test_bayes_update_one_step_is_bayes_and_two_steps_multiply_odds(capsys):
    one = sl.bayes_update(0.1, [(0.9, 0.2)])
    assert one[0] == pytest.approx(sl.bayes([0.1, 0.9], [0.9, 0.2], show=False).table.iloc[0, 3])
    assert one[0] == pytest.approx(1 / 3)  # odds 1/9 x 4.5 = 1/2
    two = sl.bayes_update(0.1, [(0.9, 0.2), (0.9, 0.2)], show=False)
    odds = 0.1 / 0.9 * 4.5 ** 2
    assert two[-1] == pytest.approx(odds / (1 + odds))
    assert "likelihood ratio 0.9 / 0.2 = 4.5" in capsys.readouterr().out
    assert sl.bayes_update(0.1, [(0.9, 0.0)], show=False)[0] == 1.0  # impossible without H


@pytest.mark.parametrize(
    "prior, likelihoods, words",
    [
        (0.1, [0.9, 0.2], "pairs"),  # one pair written flat
        (0.1, [(0.9, 0.2, 0.1)], "pairs"),
        (0.1, [], "pairs"),
        (0.1, [(0.0, 0.0)], "\\(0, 0\\)"),
        (0.1, [(1.5, 0.2)], "between 0 and 1"),
        (0.0, [(0.9, 0.2)], "0 or 1"),
        (1.0, [(0.9, 0.2)], "0 or 1"),
    ],
)
def test_bayes_update_refusals(prior, likelihoods, words):
    with pytest.raises(sl.StatlibError, match=words):
        sl.bayes_update(prior, likelihoods, show=False)


# --- reliability ----------------------------------------------------------------------------------
def test_series_and_parallel_by_hand(capsys):
    assert sl.series_reliability(0.95, n=3) == pytest.approx(0.857375)  # 0.95^3
    assert sl.parallel_reliability([0.9, 0.9]) == pytest.approx(0.99)  # 1 - 0.1^2
    assert sl.series_reliability([0.5, 0.8], show=False) == pytest.approx(0.4)
    assert sl.parallel_reliability(0.5, n=3, show=False) == pytest.approx(0.875)
    out = capsys.readouterr().out
    assert "series: 0.95 x 0.95 x 0.95 = 0.8574" in out and "1 - (1 - 0.9) x (1 - 0.9) = 0.99" in out


@pytest.mark.parametrize(
    "p, n, words",
    [(0.9, None, "n=3"), ([0.9, 0.8], 2, "not both"), (0.9, 2.5, "whole number"), (0.9, 0, "at least 1"),
     ([0.9, 1.1], None, "between 0 and 1")],
)
def test_series_parallel_refusals(p, n, words):
    for function in (sl.series_reliability, sl.parallel_reliability):
        with pytest.raises(sl.StatlibError, match=words):
            function(p, n=n, show=False)


STATION = ("series", "V", ("parallel", "P1", "P2"))
STRUCTURES = [
    ("series", "A", "B", "C"),
    ("parallel", "A", "B", "C"),
    ("series", "A", ("parallel", "B", "C"), "D"),
    ("parallel", ("series", "A", "B"), ("series", "C", "D")),
    ("series", ("parallel", "A", ("series", "B", "C")), ("parallel", "D", "E", ("series", "F", "G"))),
    "A",
]


@pytest.mark.parametrize("structure", STRUCTURES, ids=range(len(STRUCTURES)))
def test_system_reliability_equals_enumeration(structure):
    rng = np.random.default_rng(SEED)
    p = {name: float(rng.uniform(0.5, 0.99)) for name in "ABCDEFG"}
    exact = sl.reliability_by_enumeration(structure, p)
    assert sl.system_reliability(structure, p, show=False) == pytest.approx(exact, abs=1e-12)


def test_the_pump_station_by_hand(capsys):
    p = {"V": 0.8, "P1": 0.7, "P2": 0.7}  # 0.8 x (1 - 0.3^2) = 0.8 x 0.91 = 0.728
    assert sl.system_reliability(STATION, p) == pytest.approx(0.728)
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "  [1] (P1 or P2) (parallel): 1 - (1 - 0.7) x (1 - 0.7) = 0.91"  # inside first
    assert out[1] == "  [2] (V and (P1 or P2)) (series): 0.8 x 0.91 = 0.728"


def test_enumeration_handles_a_repeated_component(capsys):
    shared = ("parallel", ("series", "A", "B"), ("series", "A", "C"))  # = A and (B or C)
    p = {"A": 0.9, "B": 0.5, "C": 0.5}
    assert sl.reliability_by_enumeration(shared, p, show=True) == pytest.approx(0.9 * 0.75)
    out = capsys.readouterr().out
    assert "8 states of 3 components" in out and out.count("system works" + chr(10)) == 3
    with pytest.raises(sl.StatlibError, match="appear twice"):
        sl.system_reliability(shared, p)


@pytest.mark.parametrize(
    "structure, words",
    [
        (("series", "V", "X"), "no reliability for component"),
        (("serial", "V", "P1"), "unknown connector"),
        (("parallel",), "has no parts"),
        (["series", "V", "P1"], "a structure is"),
        ((), "a structure is"),
    ],
)
def test_structure_refusals(structure, words):
    p = {"V": 0.9, "P1": 0.8}
    for function in (sl.system_reliability, sl.reliability_by_enumeration):
        with pytest.raises(sl.StatlibError, match=words):
            function(structure, p)


def test_enumeration_refuses_too_many_components():
    names = [f"C{i}" for i in range(sl.MAX_ENUMERATED_COMPONENTS + 1)]
    with pytest.raises(sl.StatlibError, match="at most"):
        sl.reliability_by_enumeration(("series", *names), dict.fromkeys(names, 0.9))


def test_reliability_needs_a_dictionary():
    with pytest.raises(sl.StatlibError, match="dictionary"):
        sl.system_reliability(STATION, [0.8, 0.7, 0.7])


def test_simulated_components_and_system_works():
    p = {"V": 0.8, "P1": 0.7, "P2": 0.7}
    states = sl.simulate_components(p, N_SIM, seed=SEED)
    assert list(states.columns) == ["V", "P1", "P2"] and states.dtypes.map(pd.api.types.is_bool_dtype).all()
    for name, value in p.items():
        assert within_band(float(states[name].mean()), value, N_SIM), name
    works = sl.system_works(STATION, states)
    assert works.dtype == bool and within_band(float(works.mean()), 0.728, N_SIM)
    again = sl.simulate_components(p, N_SIM, seed=SEED)
    assert states.equals(again)


def test_system_works_by_hand():
    states = {"V": [True, True, False, True], "P1": [True, False, True, False],
              "P2": [False, False, True, True]}
    assert sl.system_works(STATION, states).tolist() == [True, False, False, True]
    with pytest.raises(sl.StatlibError, match="no states for component"):
        sl.system_works(("series", "V", "X"), states)
    with pytest.raises(sl.StatlibError, match="True \\(works\\)"):
        sl.system_works(STATION, {"V": [1, 0], "P1": [True, True], "P2": [True, True]})


@pytest.mark.parametrize(
    "p, n, words",
    [({"A": 0.5}, sl.MAX_SIMULATIONS + 1, "at most"), ({"A": 1.5}, 10, "between 0 and 1"),
     ({}, 10, "no component"), ([0.5], 10, "dictionary"), ({"A": 0.5}, 0, "at least 1")],
)
def test_simulate_components_refusals(p, n, words):
    with pytest.raises(sl.StatlibError, match=words):
        sl.simulate_components(p, n, seed=SEED)


# --- house rules ----------------------------------------------------------------------------------
NEW_FUNCTIONS = ("relative_frequency", "frequency_plot", "venn2", "two_way", "draw_without_replacement",
                 "conditional_table", "independence", "total_probability", "series_reliability",
                 "parallel_reliability", "system_reliability", "simulate_components", "system_works",
                 "reliability_by_enumeration", "bayes", "diagnostic_test", "bayes_update")


def test_nothing_touches_the_global_random_state():
    before = np.random.get_state()[1].copy()
    sl.draw_without_replacement(10, 3, 100)
    sl.simulate_components({"A": 0.5}, 100)
    assert np.array_equal(before, np.random.get_state()[1])


@pytest.mark.parametrize("name", NEW_FUNCTIONS)
def test_every_new_function_is_listed_and_cites_the_course(name):
    assert name in sl.__doc__.split("Exercises")[0], f"{name} is not in the Contents of statlib"
    doc = getattr(sl, name).__doc__
    assert "Ross" in doc and "Devore" in doc and ("Session" in doc), name


# --- corrections after the code review of 2026-11-28 (SF-1 to SF-4, N-1 to N-5) ---------------------
VENN_E_ONLY, VENN_BOTH, VENN_F_ONLY = 0.2, 0.1, 0.1     # venn2(0.3, 0.2, 0.1): made-up regions


def test_venn_writes_each_region_on_its_own_side():
    fig, ax = plt.subplots()
    sl.venn2(ax, VENN_E_ONLY + VENN_BOTH, VENN_F_ONLY + VENN_BOTH, VENN_BOTH)
    found = {}
    for text in ax.texts:
        try:
            found[text.get_position()[0]] = float(text.get_text())
        except ValueError:
            pass
    middle = sl.VENN_OFFSET + sl.VENN_RADIUS / 2
    assert found[-middle] == pytest.approx(VENN_E_ONLY)        # left: E only, P(E) - P(EF)
    assert found[0.0] == pytest.approx(VENN_BOTH)
    assert found[middle] == pytest.approx(VENN_F_ONLY)         # right: F only, P(F) - P(EF)
    plt.close(fig)


def test_a_zero_region_is_printed_as_zero(capsys):
    table = sl.two_way(0.7, 0.6, 0.3)                          # E u F is everything: neither is 0
    assert table.loc["E^c", "F^c"] == 0
    assert "e-" not in capsys.readouterr().out
    fig, ax = plt.subplots()
    sl.venn2(ax, 0.7, 0.6, 0.3)
    assert all("e-" not in text.get_text() for text in ax.texts)
    plt.close(fig)
    nearly = sl.two_way(0.5, 0.5, 1e-10, show=False)          # within the tolerance below 0: 0, not negative
    assert (nearly.to_numpy() >= 0).all()


@pytest.mark.parametrize("margins", ["crosstab", "total", "sums"])
def test_conditional_table_refuses_a_table_with_its_margins(margins):
    a = pd.Series(["x", "x", "y", "y"], name="a")
    b = pd.Series(["u", "v", "u", "v"], name="b")
    if margins == "crosstab":
        table = pd.crosstab(a, b, margins=True)                # [[1, 1], [1, 1]] and "All"
    elif margins == "total":
        table = pd.DataFrame([[1, 2], [3, 4]], index=["x", "total"], columns=["u", "v"])
    else:
        table = [[1, 2, 3], [4, 5, 9], [5, 7, 12]]             # the last row and column are the sums
    with pytest.raises(sl.StatlibError, match="margins"):
        sl.conditional_table(table, show=False)


def test_conditional_table_keeps_a_table_whose_last_column_only_looks_like_a_sum():
    result = sl.conditional_table([[1, 1], [2, 2]], show=False)
    assert result.to_numpy().ravel() == pytest.approx([0.5, 0.5, 0.5, 0.5])


@pytest.mark.parametrize("table, given", [([3, 4], "rows"), ([[3, 4]], "columns")])
def test_conditional_table_needs_two_categories(table, given):
    with pytest.raises(sl.StatlibError, match="at least 2"):
        sl.conditional_table(table, given=given, show=False)


@pytest.mark.parametrize("likelihoods", [[(0.9, 0.0), (0.0, 0.5)], [(0.0, 0.4), (0.3, 0.0)]])
def test_bayes_update_refuses_contradictory_looks(likelihoods):
    with pytest.raises(sl.StatlibError, match="look 2: this data cannot happen"):
        sl.bayes_update(0.3, likelihoods, show=False)


def test_bayes_total_row():
    result = sl.bayes([0.5, 0.3, 0.2], [0.1, 0.2, 0.4], show=False)
    assert result.table.loc[sl.TOTAL, "posterior"] == 1
    assert result.table.loc[sl.TOTAL, "prior"] == pytest.approx(1)


@pytest.mark.parametrize("labels", [["a", "a"], ["total", "b"]])
def test_bayes_refuses_repeated_labels_and_the_word_total(labels):
    with pytest.raises(sl.StatlibError, match="labels must be different"):
        sl.bayes([0.5, 0.5], [0.1, 0.2], labels=labels, show=False)


def test_expected_counts_keep_their_decimals(capsys):
    sl.diagnostic_test(0.0123, 0.9, 0.8)                       # 123 of 10000 have it: 110.7 test positive
    assert "P(condition | positive) = 110.7 / 2086.1" in capsys.readouterr().out


def test_enumeration_prints_the_states_in_order(capsys):
    sl.reliability_by_enumeration(("series", "A", ("parallel", "B", "C")), {"A": 0.9, "B": 0.8, "C": 0.7},
                                  show=True)
    rows = [line.strip() for line in capsys.readouterr().out.splitlines() if "P = " in line]
    assert rows[0].startswith("0 0 0   P = 0.006") and rows[-1].startswith("1 1 1   P = 0.504")
    assert rows[1].startswith("0 0 1   P = 0.014")              # the last component (C) varies fastest


# The stream of the random numbers is pinned: a change of the seed handling (or of numpy's Generator)
# would change every stored simulated output of notebooks 05-07. A numpy upgrade may need these
# regenerated (as the SHA-256 of the data).
GOLDEN_DRAWS = [[7, 5, 3], [7, 6, 2]]
GOLDEN_STATES = {"A": [False, False, True, True], "B": [True, True, True, True]}


def test_the_random_stream_is_pinned():
    assert sl.draw_without_replacement(10, 3, 2, seed=SEED).tolist() == GOLDEN_DRAWS
    states = sl.simulate_components({"A": 0.5, "B": 0.5}, 4, seed=SEED)
    assert {name: states[name].tolist() for name in states} == GOLDEN_STATES


@pytest.mark.parametrize("bad", ["abc", "0.9", True, None])
def test_a_probability_of_the_wrong_kind_is_refused_in_words(bad):
    with pytest.raises(sl.StatlibError, match="must be a number between 0 and 1"):
        sl.series_reliability(bad, n=3, show=False)


@pytest.mark.parametrize("call, words", [
    (lambda: sl.system_reliability(("series", "A", "B"), {"A": 0.5, "B": None}, show=False), "number"),
    (lambda: sl.relative_frequency([True], exact="x", show=False), "number"),
    (lambda: sl.bayes_update("x", [(0.5, 0.5)], show=False), "number"),
    (lambda: sl.diagnostic_test(0.1, 0.9, 0.8, labels=("a", "b", "c"), show=False), "two words"),
    (lambda: sl.draw_without_replacement(10, 3, 2, seed=1.5), "seed must be a whole number"),
    (lambda: sl.draw_without_replacement(10, 3, 2, seed=-1), "seed must be at least 0"),
    (lambda: sl.system_works("A", pd.DataFrame({"A": pd.array([True, None], dtype="boolean")})), "missing"),
])
def test_other_bad_inputs_are_refused_in_words(call, words):
    with pytest.raises(sl.StatlibError, match=words):
        call()


def test_draws_of_a_mixed_list_keep_the_items():
    draws = sl.draw_without_replacement(["a", 1], 2, 3, seed=SEED)
    assert all(sorted(map(str, row)) == ["1", "a"] for row in draws)
    assert any(isinstance(item, int) for item in draws.ravel())


def test_the_draw_limit_holds():
    with pytest.raises(sl.StatlibError, match="use fewer repetitions"):
        sl.draw_without_replacement(sl.MAX_DRAW_CELLS // 100 + 1, 1, 100)
