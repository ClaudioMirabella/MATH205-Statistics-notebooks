"""Tests of statlib (Block 0: data loading, summaries, plots, curation, checks, guide).

Every sample here is MADE UP for the tests and computed by hand in the comments (the tests are published:
no data of Ross or Devore). Run from the notebooks folder:  python -m pytest tests/test_statlib.py
"""

import inspect
import json
import math
import pathlib

import matplotlib
import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statlib as sl

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

NOTEBOOKS = pathlib.Path(__file__).resolve().parent.parent
SEED = 205
RANDOM_SAMPLES = 200


# --- percentiles and quartiles: Ross's rule (Decision 4) ----------------------------------------
@pytest.mark.parametrize(
    "data, expected",
    [
        ([1, 2, 3, 4], (1.5, 2.5, 3.5)),  # n p = 1, 2, 3: whole -> averages
        ([1, 2, 3, 4, 5], (2, 3, 4)),  # n p = 1.25, 2.5, 3.75 -> positions 2, 3, 4
        ([1, 2, 3, 4, 5, 6], (2, 3.5, 5)),  # 1.5 -> 2nd; 3 -> (3 + 4)/2; 4.5 -> 5th
        ([1, 2, 3, 4, 5, 6, 7], (2, 4, 6)),  # 1.75, 3.5, 5.25 -> 2nd, 4th, 6th
        ([1, 2, 3, 4, 5, 6, 7, 8], (2.5, 4.5, 6.5)),
        ([12, 7, 3, 9], (5, 8, 10.5)),  # sorted 3 7 9 12; unsorted input
        ([2, 2, 2, 5, 5, 9], (2, 3.5, 5)),  # ties
    ],
)
def test_quartiles_follow_ross(data, expected):
    assert sl.quartiles(data) == pytest.approx(expected)


def test_percentile_ends_and_agreement_with_numpy_averaged_inverted_cdf():
    assert sl.percentile([3, 1, 2], 0) == 1 and sl.percentile([3, 1, 2], 1) == 3
    rng = np.random.default_rng(SEED)
    for _ in range(RANDOM_SAMPLES):  # numpy's "averaged_inverted_cdf" is the same definition
        x = rng.integers(0, 50, size=rng.integers(2, 40))
        p = float(rng.choice([0.1, 0.25, 0.5, 0.75, 0.9, rng.uniform(0.01, 0.99)]))
        assert sl.percentile(x, p) == pytest.approx(np.percentile(x, 100 * p, method="averaged_inverted_cdf"))


def test_percentile_refuses_a_percentage_in_words():
    with pytest.raises(sl.StatlibError, match="0.95"):
        sl.percentile([1, 2, 3], 95)


# --- summary ---------------------------------------------------------------------------------------
def test_summary_by_hand(capsys):
    # x = 2 4 4 5 7 9 11: sum 42, mean 6; deviations -4 -2 -2 -1 1 3 5, squares sum 60, s^2 = 60/6 = 10;
    # median 5; mode 4; Q1 at 7 * 0.25 = 1.75 -> 2nd = 4; Q3 at 5.25 -> 6th = 9; IQR 5;
    # trimmed (Devore): n alpha = 0.7 -> 0.3 x_tr(0) + 0.7 x_tr(1) = 0.3 * 6 + 0.7 * (29 / 5) = 5.86
    s = sl.summary(pd.Series([9, 4, 2, 11, 4, 7, 5], name="length [m]"))
    assert (s.n, s.mean, s.median, s.modes, s.variance, s.q1, s.q3, s.iqr, s.range) == (
        7,
        6,
        5,
        (4.0,),
        10,
        4,
        9,
        5,
        9,
    )
    assert s.sd == pytest.approx(math.sqrt(10)) and s.trimmed_mean == pytest.approx(5.86)
    assert s.trimmed_each_end == pytest.approx(0.7)
    out = capsys.readouterr().out
    assert "(m)^2" in out and "mean x-bar" in out and "6 m" in out and "0.7 each end, interpolated" in out


def test_summary_agrees_with_numpy_and_scipy():
    rng = np.random.default_rng(SEED)
    x = rng.normal(10, 2, size=50)
    s = sl.summary(x, show=False)
    assert s.mean == pytest.approx(np.mean(x)) and s.variance == pytest.approx(np.var(x, ddof=1))
    assert s.trimmed_mean == pytest.approx(stats.trim_mean(x, 0.1))  # floor(5.0) = 5 each end, both rules
    assert s.modes == ()


def test_trimmed_mean_by_hand():
    # 1..9 and 100, 10%: n alpha = 1 at each end -> mean of 2..9 = 5.5
    assert sl.trimmed_mean([1, 2, 3, 4, 5, 6, 7, 8, 9, 100], 10) == 5.5
    assert sl.trimmed_mean([1, 2, 3], 0) == 2
    # Devore's interpolation: 1 2 4 8 16 32, 25%: n alpha = 1.5 -> x_tr(1) = 30 / 4 = 7.5,
    # x_tr(2) = 12 / 2 = 6; 0.5 * 7.5 + 0.5 * 6 = 6.75 (scipy removes floor(1.5) = 1: 7.5)
    assert sl.trimmed_mean([32, 1, 16, 2, 8, 4], 25) == pytest.approx(6.75)
    assert stats.trim_mean([1, 2, 4, 8, 16, 32], 0.25) == 7.5
    # at most the middle value(s) are kept: n = 3, 45%: n alpha = 1.35, x_tr(1) = x_tr(2) = the median
    assert sl.trimmed_mean([1, 2, 30], 45) == 2
    with pytest.raises(sl.StatlibError):
        sl.trimmed_mean([1, 2, 3], 50)


@pytest.mark.parametrize(
    "bad, words",
    [([], "at least"), ([3.0], "at least 2"), ([1, np.nan, 2], "missing"), (["a", "b"], "numbers")],
)
def test_summary_refuses_bad_samples(bad, words):
    with pytest.raises(sl.StatlibError, match=words):
        sl.summary(bad, show=False)


def test_a_whole_table_is_refused():
    with pytest.raises(sl.StatlibError, match="one column"):
        sl.summary(pd.DataFrame({"a [m]": [1, 2]}), show=False)


# --- outliers, Chebyshev, z, frequency table ----------------------------------------------------------
def test_outliers_by_hand(capsys):
    # 1..9, 100: Q1 = 3rd = 3, Q3 = 8th = 8, IQR 5; fences -4.5, 15.5; outer -12, 23: 100 extreme
    o = sl.outliers([1, 2, 3, 4, 5, 6, 7, 8, 9, 100])
    assert (o.lower_fence, o.upper_fence, o.lower_extreme_fence, o.upper_extreme_fence) == (
        -4.5,
        15.5,
        -12,
        23,
    )
    assert list(o.extreme) == [100] and o.mild.size == 0
    o = sl.outliers([1, 2, 3, 4, 5, 6, 7, 8, 9, 20], show=False)  # 20 between 15.5 and 23: mild
    assert list(o.mild) == [20] and o.extreme.size == 0
    out = capsys.readouterr().out
    assert "extreme outliers: 100" in out and "mild outliers: none" in out


def test_chebyshev_bound_never_violated():
    rng = np.random.default_rng(SEED)
    for _ in range(RANDOM_SAMPLES):
        x = rng.standard_exponential(rng.integers(5, 60)) ** 2
        k = float(rng.uniform(1.0, 4.0))
        result = sl.chebyshev(x, k, show=False)
        assert result.share >= result.bound - 1e-12
    assert sl.chebyshev([1, 2, 3], 2, show=False).normal == pytest.approx(0.9545, abs=1e-4)


def test_z_scores_have_mean_zero_and_sd_one():
    z = sl.z_scores([2, 4, 4, 5, 7, 9, 11])
    assert z.mean() == pytest.approx(0) and z.std(ddof=1) == pytest.approx(1)
    assert z[0] == pytest.approx(-4 / math.sqrt(10))


def test_frequency_table():
    table = sl.frequency_table([1, 2, 2, 3, 3, 3, 4, 4, 9], show=False)  # n = 9 -> 3 classes of width 8/3
    assert sl.course_bins(9) == 3 and list(table["count"]) == [6, 2, 1]
    assert table["cumulative"].iloc[-1] == pytest.approx(1.0)


# --- plots -------------------------------------------------------------------------------------------
def test_histogram_bars_are_the_counts():
    rng = np.random.default_rng(SEED)
    x = pd.Series(rng.normal(size=40), name="speed [km/s]")
    fig, ax = plt.subplots()
    sl.histogram(ax, x)
    heights = [patch.get_height() for patch in ax.patches]
    assert heights == list(np.histogram(x, bins=sl.course_bins(40))[0])
    assert ax.get_xlabel() == "speed [km/s]"
    plt.close(fig)


def test_boxplot_uses_the_course_quartiles():
    x = [1, 2, 3, 4, 5, 6, 7, 8, 9, 20, 100]
    fig, ax = plt.subplots()
    sl.boxplot(ax, x)
    ys = {round(float(v), 9) for line in ax.lines for v in np.atleast_1d(line.get_ydata())}
    q1, q2, q3 = sl.quartiles(x)  # n = 11: 2.75 -> 3rd = 3, 5.5 -> 6th = 6, 8.25 -> 9th = 9
    assert (q1, q2, q3) == (3, 6, 9)
    assert {
        q1,
        q2,
        q3,
        1.0,
        9.0,
        20.0,
        100.0,
    } <= ys  # whiskers to 1 and 9 (fences -6, 18); 20 mild, 100 extreme
    plt.close(fig)


def test_normal_plot_positions():
    x = [4.0, 1.0, 3.0, 2.0]
    fig, ax = plt.subplots()
    sl.normal_plot(ax, x)
    z = stats.norm.ppf((np.arange(1, 5) - 0.5) / 4)
    assert np.allclose(ax.lines[0].get_xdata(), z) and list(ax.lines[0].get_ydata()) == [1, 2, 3, 4]
    plt.close(fig)


def test_scatter_ecdf_pmf_pdf_draw():
    fig, axes = plt.subplots(1, 4)
    sl.scatter(axes[0], [1, 2, 3], [2, 4, 7], fit=(0.0, 2.0))
    sl.ecdf(axes[1], [3, 1, 2])
    sl.pmf_plot(axes[2], stats.binom(4, 0.5), range(5), highlight=[0])
    sl.pdf_plot(axes[3], stats.norm(), shade=(-1, 1))
    assert list(axes[1].lines[0].get_ydata()) == pytest.approx([0, 1 / 3, 2 / 3, 1])
    with pytest.raises(sl.StatlibError, match="same length"):
        sl.scatter(axes[0], [1, 2], [1])
    plt.close(fig)


STEM_SAMPLE = [12, 15, 21, 23, 23, 28, 31, 34, 36, 40, 47, 52]
STEM_HEADER = "(values rounded to the leaf unit, halves away from zero)"
STEM_EXPECTED = f"""stem unit: 10, leaf unit: 1 {STEM_HEADER}
     1 | 2 5
     2 | 1 3 3 8
     3 | 1 4 6
     4 | 0 7
     5 | 2"""


def test_stem_and_leaf_by_hand():
    assert sl.stem_and_leaf(STEM_SAMPLE, 10, show=False) == STEM_EXPECTED
    assert sl.stem_and_leaf([11, 35], 10, show=False).splitlines()[1:] == [
        "     1 | 1",
        "     2 | ",
        "     3 | 5",
    ]
    assert sl.stem_and_leaf([-12, -3, 4, 15], 10, show=False).splitlines()[1:] == [
        "    -1 | 2",
        "    -0 | 3",
        "     0 | 4",
        "     1 | 5",
    ]
    assert sl.stem_and_leaf([10, 12, 16, 17, 21], 10, split=True, show=False).splitlines()[1:] == [
        "    1L | 0 2",
        "    1H | 6 7",
        "    2L | 1",
    ]
    assert (
        sl.stem_and_leaf([2.31, 2.47, 2.5], 1, leaf_digits=2, show=False).splitlines()[1]
        == "     2 | 31 47 50"
    )


# --- data loading ----------------------------------------------------------------------------------
def test_every_catalog_file_loads_with_its_units(capsys):
    catalog = json.loads((NOTEBOOKS / "data" / "catalog.json").read_text(encoding="utf-8"))["datasets"]
    for entry in catalog:
        if entry["name"].startswith("raw_"):
            continue
        df = sl.load(entry["name"])
        assert len(df) == entry["rows"]
        for variable in entry["variables"]:
            assert df.attrs["units"][variable["name"]] == variable["unit"]
    assert "source:" in capsys.readouterr().out


def test_unit_of():
    df = pd.DataFrame({"speed [km/s]": [1.0], "run": [1]})
    assert sl.unit_of(df, "speed [km/s]") == "km/s" == sl.unit_of(df, "speed")
    assert sl.unit_of(df, "run") == ""
    with pytest.raises(sl.StatlibError, match="no column"):
        sl.unit_of(df, "sped")


def test_missing_counts_and_close_names(tmp_path, monkeypatch, capsys):
    data = tmp_path / "data"
    data.mkdir()
    (data / "tiny_lab.csv").write_text("time [s],mass [kg]\n1.5,2\n,3\n2.5,\n", encoding="ascii")
    monkeypatch.chdir(tmp_path)
    df = sl.load("tiny_lab")
    out = capsys.readouterr().out
    assert "missing: 1" in out and df.attrs["units"] == {"time [s]": "s", "mass [kg]": "kg"}
    with pytest.raises(sl.DataFileError, match="tiny_lab"):
        sl.load("tiny_lap")
    assert sl.DataFileError("x")._render_traceback_() == ["DataFileError: x"]


def test_datasets_and_source_print(capsys):
    sl.datasets()
    sl.source("michelson_1879")
    out = capsys.readouterr().out
    assert "michelson_1879" in out and "Licence" in out and "changed:" in out


# --- curation ---------------------------------------------------------------------------------------
RAW = """trial,length [m],time [s]
1,0.50,"1,42"
2,0.75 m,1.74
3,85,1.85
4,1.00,n/a
5,1.20,-2.20
"""


def test_curation_steps_and_log(tmp_path, capsys):
    path = tmp_path / "raw_lab.csv"
    path.write_text(RAW, encoding="ascii")
    raw = sl.read_raw(path)
    report = capsys.readouterr().out
    assert "decimal comma" in report and "unit in the cell" in report and "n/a" in report
    log = sl.CurationLog("lab")
    df = log.mark_missing(raw, "time [s]", ["n/a"], reason="no time was recorded")
    df = log.to_numbers(df, "time [s]", reason="the times are numbers")
    df = log.to_numbers(df, "length", reason="the lengths are numbers")
    in_cm = log.flag_impossible(df, "length [m]", 0.1, 2.0, reason="the pendulum is at most 2 m long")
    df = log.convert_units(df, "length [m]", 0.01, "m", reason="85 was written in cm", rows=in_cm)
    df = log.drop_rows(df, df["time [s]"] < 0, reason="a time cannot be negative: sign typed by mistake?")
    expected = pd.DataFrame(
        {
            "trial": ["1", "2", "3", "4"],
            "length [m]": [0.5, 0.75, 0.85, 1.0],
            "time [s]": [1.42, 1.74, 1.85, np.nan],
        }
    )
    pd.testing.assert_frame_equal(df.reset_index(drop=True), expected)
    lines = log.report(show=False)
    assert len(lines) == 6 and [e.rows for e in log.entries] == [1, 1, 1, 1, 1, 1]
    assert lines[0].startswith("1. marked missing") and "Reason: a time cannot be negative" in lines[-1]
    with pytest.raises(sl.StatlibError, match="why"):
        log.drop_rows(df, df["time [s]"] > 0, reason=" ")


def test_the_course_raw_file_is_read(capsys):
    raw = sl.read_raw("raw_pendulum_lab")
    out = capsys.readouterr().out
    assert len(raw) == 48 and "decimal comma" in out and "n/a" in out and "unit in the cell" in out


# --- checks -----------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "value, words, ok",
    [
        (None, "no answer yet", False),
        ("3.5", "without quotes", False),
        ((3, 5), "with a point", False),
        (3.5, "correct", True),
        (3.51, "try again", False),  # not 3.5 rounded: no "keep more digits"
        (4, "try again", False),  # one digit, as close to 3.5 as 3 is (review B2): not "rounded"
        ([3.5], "correct", True),  # one number in brackets
        (350.0, "try again", False),  # 3.5 is not a share: no percentage hint
        (9.0, "try again", False),
    ],
)
def test_check(capsys, value, words, ok):
    assert sl.check("Exercise", value, 3.5) is ok
    assert words in capsys.readouterr().out


def test_check_with_a_table_tolerance(capsys):
    assert sl.check("z", 1.96, stats.norm.ppf(0.975), tol=5e-3)
    assert not sl.check("z", 1.90, stats.norm.ppf(0.975), tol=5e-3)


@pytest.mark.parametrize(
    "value, words",
    [
        (None, "no answer"),
        ((0.3, 0.2), "lower end comes first"),
        ((0.2, 0.4), "one end is right"),
        ((0.2, 0.3), "correct"),
        ((1, 2, 3), "two numbers"),
        ("a", "two numbers"),
    ],
)
def test_check_interval(capsys, value, words):
    sl.check_interval("CI", value, (0.2, 0.3))
    assert words in capsys.readouterr().out


def test_check_choice_with_the_course_synonyms(capsys):
    words = sl.DECISION_WORDS
    assert sl.check_choice("D", "Fail to reject", sl.DECISION_KEEP, words, sl.DECISION_SYNONYMS)
    assert sl.check_choice("D", " reject-H0 ", sl.DECISION_REJECT, words, sl.DECISION_SYNONYMS)
    assert not sl.check_choice("D", "reject", sl.DECISION_KEEP, words, sl.DECISION_SYNONYMS)
    assert not sl.check_choice("D", "maybe", sl.DECISION_KEEP, words, sl.DECISION_SYNONYMS)
    assert "not one of the words" in capsys.readouterr().out
    with pytest.raises(sl.StatlibError):
        sl.check_choice("D", "x", "maybe", words)


# --- guide and hints ------------------------------------------------------------------------------
def test_guide_prints_every_part(capsys):
    sl.guide()
    out = capsys.readouterr().out
    assert all(title.upper() in out for title in sl.GUIDE_TOPICS.values())
    sl.guide("nonsense")
    assert "the parts are" in capsys.readouterr().out


def test_hints():
    assert "header" in sl.hint_for(KeyError("speed"))
    assert "sl.load" in sl.hint_for(FileNotFoundError("x.csv"))
    assert sl.hint_for(sl.StatlibError("x")) is None
    assert "np.sqrt" in sl.hint_for(NameError("name 'sqrt' is not defined"))
    assert "Run" in sl.hint_for(NameError("name 'df' is not defined"))
    assert "0.95" in sl.hint_for(SyntaxError("invalid syntax"))
    assert sl.StatlibError("x")._render_traceback_() == ["StatlibError: x"]


# --- the library itself -----------------------------------------------------------------------------
def test_library_is_plain_ascii():
    assert (NOTEBOOKS / "statlib.py").read_text(encoding="utf-8").isascii()


def test_every_public_function_is_documented():
    for name, item in vars(sl).items():
        if name.startswith("_") or not inspect.isfunction(item) or item.__module__ != "statlib":
            continue
        assert item.__doc__ and len(item.__doc__.strip()) > 20, name
        if name not in ("course_bins", "normal_positions"):
            assert name in sl.__doc__, f"{name} is not in the contents of statlib"


def test_licences_are_distinct_and_ascii():
    assert len(set(sl.ALLOWED_LICENCES)) == len(sl.ALLOWED_LICENCES)
    assert all(text.isascii() for text in sl.ALLOWED_LICENCES)


# --- corrections after the reviews of Block 0 (2026-11-27) ------------------------------------------
def test_percentile_at_the_extremes_of_p():
    # n p just above 0 or just below n: the smallest or the largest value, never an average or an error
    assert sl.percentile([1, 2, 3, 4], 1e-12) == 1
    assert sl.percentile([1, 2, 3, 4], 1 - 1e-12) == 4
    assert sl.percentile([5], 0.5) == 5


def test_samples_that_are_not_measurements_are_refused():
    for bad, words in (
        ([True, False, True], "True/False"),
        (pd.Series(pd.to_datetime(["2024-01-01", "2024-01-02"])), "dates"),
        ([[1, 2], [3, 4]], "table of shape"),
    ):
        with pytest.raises(sl.StatlibError, match=words):
            sl.summary(bad, show=False)
    with pytest.raises(sl.StatlibError, match="s = 0"):
        sl.z_scores([3, 3, 3])


def test_outliers_on_a_fence_are_not_outliers():
    # 1..9 and 15.5: Q1 = 3, Q3 = 8, IQR 5, inner fence 15.5 exactly: not an outlier
    assert sl.outliers([1, 2, 3, 4, 5, 6, 7, 8, 9, 15.5], show=False).mild.size == 0
    # 23 exactly on the outer fence: mild, not extreme
    o = sl.outliers([1, 2, 3, 4, 5, 6, 7, 8, 9, 23], show=False)
    assert list(o.mild) == [23] and o.extreme.size == 0


def test_chebyshev_by_hand():
    # -1 1 -1 1 0: mean 0, squares 4, s^2 = 4 / 4 = 1: within 1 s (<= 1): all five values
    assert sl.chebyshev([-1, 1, -1, 1, 0], 1, show=False).share == 1.0
    # 1..5: mean 3, s = sqrt(2.5) = 1.581; 1.3 s = 2.055: all five (with s of n: 1.838, only 2, 3, 4)
    assert sl.chebyshev([1, 2, 3, 4, 5], 1.3, show=False).share == 1.0


def test_several_modes_and_course_bins():
    assert sl.summary([1, 1, 2, 2, 3], show=False).modes == (1.0, 2.0)
    assert sl.course_bins(10) == 4 and sl.course_bins(9) == 3 and sl.course_bins(1) == 1


def test_histogram_normal_overlay_uses_s_with_n_minus_1():
    x = [1.0, 2.0, 2.0, 3.0, 7.0]
    fig, ax = plt.subplots()
    sl.histogram(ax, x, normal_overlay=True)
    curve = ax.lines[0]
    expected = stats.norm.pdf(curve.get_xdata(), np.mean(x), np.std(x, ddof=1))
    assert np.allclose(curve.get_ydata(), expected)
    plt.close(fig)


def test_stem_and_leaf_rounds_halves_away_from_zero_and_limits_stems():
    # leaf unit 0.1: 2.25 -> 2.3, 2.45 -> 2.5, -2.25 -> -2.3 (np.rint would give 2.2, 2.4, -2.2)
    lines = sl.stem_and_leaf([2.25, 2.45, -2.25], 1, show=False).splitlines()
    assert STEM_HEADER in lines[0] and lines[1] == "    -2 | 3" and lines[-1] == "     2 | 3 5"
    with pytest.raises(sl.StatlibError, match="stems"):
        sl.stem_and_leaf([1, 1e7], 10, show=False)


def test_to_numbers_logs_every_cell_made_missing(capsys):
    df = pd.DataFrame({"v [m]": ["1.5", "n/a", "-", "?", "2.0", ""]})
    log = sl.CurationLog("words")
    out = log.to_numbers(df, "v", reason="the values are numbers")
    assert out["v [m]"].isna().sum() == 4 and log.entries[-1].rows == 4
    said = capsys.readouterr().out
    assert "3 cell(s) with '-', '?', 'n/a' made missing: rows [1, 2, 3]" in said
    assert "1 empty cell(s) made missing: rows [5]" in said


def test_thousands_separators_must_be_decided(capsys):
    df = pd.DataFrame({"mass [g]": ["1,250", "2,5", "980"]})
    log = sl.CurationLog("commas")
    with pytest.raises(sl.StatlibError, match="thousands=True"):
        log.to_numbers(df, "mass", reason="numbers")
    as_thousands = log.to_numbers(df, "mass", reason="the scale prints a thousands separator", thousands=True)
    assert list(as_thousands["mass [g]"]) == [1250.0, 2.5, 980.0]
    as_decimals = log.to_numbers(df, "mass", reason="decimal commas", thousands=False)
    assert list(as_decimals["mass [g]"]) == [1.25, 2.5, 980.0]
    assert "1 thousands separator(s) removed" in capsys.readouterr().out


def test_read_raw_flags_ambiguous_commas(tmp_path, capsys):
    path = tmp_path / "raw_mass.csv"
    path.write_text('mass [g]\n"1,250"\n"2,5"\n', encoding="ascii")
    sl.read_raw(path)
    out = capsys.readouterr().out
    assert "1 AMBIGUOUS comma(s)" in out and "1 decimal comma(s)" in out


def test_masks_of_another_table_are_refused():
    df = pd.DataFrame({"length [m]": [0.5, 85.0, 1.0, 1.2, 0.9]})
    log = sl.CurationLog("masks")
    part = df[df["length [m]"] > 0.95]  # rows 1, 2, 3: another table
    with pytest.raises(sl.StatlibError, match="another table"):
        log.drop_rows(df, part["length [m]"] > 2, reason="too long")
    with pytest.raises(sl.StatlibError, match="another table"):
        log.convert_units(df, "length", 0.01, "m", reason="cm", rows=part["length [m]"] > 2)
    with pytest.raises(sl.StatlibError, match="one True/False per row"):
        log.drop_rows(df, [True, False], reason="short list")
    with pytest.raises(sl.StatlibError, match="missing"):
        log.drop_rows(df, pd.Series([True, None, False, False, False], dtype="boolean"), reason="gaps")
    kept = log.drop_rows(df, [False, True, False, False, False], reason="85 is impossible")
    assert list(kept.index) == [0, 2, 3, 4] and len(log.entries) == 1


def test_convert_units_on_some_rows_keeps_one_unit():
    df = pd.DataFrame({"length [m]": [0.5, 85.0, 1.0]})
    log = sl.CurationLog("units")
    in_cm = df["length [m]"] > 2
    with pytest.raises(sl.StatlibError, match="two units"):
        log.convert_units(df, "length", 0.01, "cm", reason="wrong unit", rows=in_cm)
    fixed = log.convert_units(df, "length", 0.01, "m", reason="85 was typed in cm", rows=in_cm)
    assert list(fixed.columns) == ["length [m]"] and list(fixed["length [m]"]) == [0.5, 0.85, 1.0]
    whole = log.convert_units(fixed, "length", 100, "cm", reason="the report uses cm")
    assert list(whole.columns) == ["length [cm]"]


def test_the_rounding_hint_only_for_rounded_answers(capsys):
    assert not sl.check("Exercise 2", 299740, 299850)  # the wrong position, not a rounding
    out = capsys.readouterr().out
    assert "try again" in out and "rounded" not in out
    for got, want in ((0.33, 1 / 3), (0.667, 2 / 3), (1.41, math.sqrt(2)), (299900, 299852.4), (3.6, 3.62)):
        assert not sl.check("E", got, want)
        assert "the right one rounded" in capsys.readouterr().out, (got, want)
    for got, want in ((0, 0.0004), (0.6, 0.55)):     # 0 is a wrong value; 0.6 one digit (review B2, M2)
        assert not sl.check("E", got, want)
        assert "try again" in capsys.readouterr().out, (got, want)


def test_the_percentage_hint_hides_the_answer(capsys):
    assert not sl.check("E", 35, 0.35)
    out = capsys.readouterr().out
    assert "percentage" in out and "0.35" not in out


def test_check_shapes(capsys):
    assert sl.check("E", [1, 2], [[1, 2]])
    assert not sl.check("E", [1, 2, 3], [1, 2])
    assert "2 value(s) expected, got 3" in capsys.readouterr().out


def test_check_tolerance_is_relative_for_small_and_large_values():
    assert not sl.check("p", 0, 0.004, tol=5e-3)  # a p-value 0.004 is not answered by 0
    assert sl.check("p", 0.0040, 0.00403, atol=5e-5)  # read from a table with four decimals
    assert sl.check("mean", 299850.2, 299850)  # relative: 1e-6 of 299850 is 0.3
    assert not sl.check("mean", 299851, 299850)
    assert sl.check("zero", 1e-17, 0.0)  # rounding noise of a computed 0
    with pytest.raises(sl.StatlibError, match="atol"):
        sl.check("E", 1, 1, atol=-1)


def test_check_interval_margin_and_malformed_expected(capsys):
    assert not sl.check_interval("CI", (0.25, 0.05), (0.2, 0.3))
    assert "center and the margin" in capsys.readouterr().out
    for wrong in ((1,), (0.3, 0.2), (0.1, np.inf), ("a", "b")):
        with pytest.raises(sl.StatlibError, match="two finite numbers"):
            sl.check_interval("CI", (0.2, 0.3), wrong)


@pytest.mark.parametrize("typed", ["Reject H_0", "reject H0.", "REJECT h0!", "Reject Ho", "reject (H0)"])
def test_check_choice_reads_the_usual_ways_of_writing_h0(typed):
    assert sl.check_choice("D", typed, sl.DECISION_REJECT, sl.DECISION_WORDS, sl.DECISION_SYNONYMS)


def test_check_choice_explains_accept(capsys):
    assert not sl.check_choice("D", "accept H0", sl.DECISION_KEEP, sl.DECISION_WORDS, sl.DECISION_SYNONYMS)
    assert "never accepted" in capsys.readouterr().out
    assert sl.check_choice("D", "Don't reject H0", sl.DECISION_KEEP, sl.DECISION_WORDS, sl.DECISION_SYNONYMS)


def test_a_data_folder_of_the_student_does_not_hide_the_course_data(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    (data / "michelson_1879.csv").write_text("speed [km/s]\n1\n", encoding="ascii")
    monkeypatch.chdir(tmp_path)
    assert len(sl.load("michelson_1879", show=False)) == 100  # the course file, next to statlib
