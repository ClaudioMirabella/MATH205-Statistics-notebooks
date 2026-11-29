"""
statlib - small, tested helpers for the MATH 205 (Statistics) notebooks.

The notebooks keep the statistics visible: every function that a student compares with hand work
prints its steps (the formula in words, the numbers put in, the result with units) and returns a
small named tuple, so the notebook can use the numbers. The course references are

    S.M. Ross, *Introduction to Probability and Statistics for Engineers and Scientists*, 5th ed.
    (Academic Press, 2014): the main reference ("Ross 2.3.3" = Chapter 2, Section 3, Subsection 3);
    J.L. Devore, *Probability and Statistics for Engineering and the Sciences*, 9th ed. (the syllabus
    text; "Devore 1.3" = Chapter 1, Section 3).

Both books are cited, never reproduced: the examples of the tests are made up for them.

Contents (Block 0 of the infrastructure plan of the course; the library grows with the notebooks)
--------
Data with units and provenance (Sessions 4 on)
    load                the course data set data/<name>.csv as a DataFrame; prints columns, units, source
    datasets            the list of the course data sets
    source              the full provenance of one data set (citation, URL, licence, changes)
    unit_of             the unit of a column, from the header convention "name [unit]"
Descriptive summaries (Sessions 4-5, notebooks 03-04)
    summary, Summary    n, mean, median, mode(s), trimmed mean, variance (n - 1), s, range, quartiles, IQR
    trimmed_mean        the mean after removing a percentage at each end (Devore 1.3, interpolated)
    percentile          Ross's sample 100p percentile (Ross 2.3.3)
    quartiles           Q1, Q2, Q3 by the same rule (Decision 4)
    outliers, Outliers  fences at 1.5 and 3 IQRs; mild and extreme outliers
    chebyshev           the share within k standard deviations against 1 - 1/k^2 and the normal
    z_scores            (x - x-bar) / s
    frequency_table     classes, counts, relative and cumulative frequencies
Plots (every function takes an ax and returns it; units on the axes)
    histogram, boxplot, stem_and_leaf, normal_plot, scatter, ecdf, pmf_plot, pdf_plot
Data curation (notebook 01; the data projects of Homework 6 and 12)
    read_raw            a raw file read as text, with a report of what is wrong in it
    CurationLog         to_numbers, convert_units, mark_missing, drop_rows, flag_impossible, report
Probability (Sessions 3, 6-8, notebooks 05-07; counting: math.comb, math.perm, itertools)
    relative_frequency  the share of trials in which an event happened, against its probability
    frequency_plot      the running share against the number of trials (log axis)
    venn2, two_way      two events: a Venn diagram with the four regions, the 2 x 2 table with margins
    draw_without_replacement  samples of k items without replacement (vectorised)
    conditional_table   P(column | row) from a two-way table of counts (pd.crosstab) or probabilities
    independence        P(EF) against P(E) P(F)
    total_probability   P(E) = sum of P(F_i) P(E | F_i)
    series_reliability, parallel_reliability, system_reliability   independent components, steps printed
    simulate_components, system_works   simulated missions; does the system work in each
    reliability_by_enumeration          exact, by listing all 2^m states (the test oracle: it prints only
                                        with show=True, unlike the other functions)
    bayes, diagnostic_test, bayes_update   Bayes' theorem: the table, natural frequencies, odds look by look
Random variables and distributions (Sessions 9-14, notebooks 08-11; Block 2)
    expectation, Expectation   E[X], E[X^2], Var, SD of a pmf (or of g(X)); the table x, p(x), F(x), ...
    density_moments     the same for a density, by numerical integration (Session 9, 08)
    joint_moments, JointMoments   marginals, Cov, Corr, independence cell by cell (Session 10, 09)
    combination, Combination      mean and Var of a_1 X_1 + ... + a_n X_n + c, term by term (Session 10)
    propagate, Propagation        first-order propagation of measurement errors (Session 10, 09)
    propagate_mc, PropagationMC   the same by simulation (Session 10, 09)
    bernoulli, binomial, geometric, negative_binomial, poisson, hypergeometric   (Sessions 11-12, 10)
                        frozen scipy distributions with the course parameters: the geometric and negative
                        binomial count TRIALS; hypergeometric(N, m, n): population N, m special, sample n
    prob                P(a < X <= b) = F(b) - F(a), the endpoints said; z values for a normal (10, 11)
    p_at_least_one      1 - (1 - p)^n (Session 11)
    attempts_needed     the smallest n with 1 - (1 - p)^n >= target, exact (Session 11)
    expected_counts     observed against n P(X = k), the upper tail pooled (Session 12; later 26)
    uniform, exponential, gamma, weibull, normal, rayleigh   (Sessions 13-14, 11): exponential and
                        gamma by RATE; weibull(shape, scale); normal(mu, sigma) takes the SD
    cep, within_radius  circular normal errors: the CEP and R95; P(R <= r) (Session 14, seen)
Sampling distributions, estimation, intervals, tests (Sessions 17-22, notebooks 12-15; Block 3)
    sample_means        reps means of samples of n: the sampling distribution of X-bar (Session 17, 12)
    clt_plot            simulated means with the normal curve N(mu, sigma^2/n) of the CLT (17, 12)
    normal_approximation   P(a < X <= b) for a binomial by the normal, with the continuity correction (17)
    likelihood_grid, GridMax   the log-likelihood on a grid: the MLE seen, no derivative (Session 18, 13)
    mse_study           bias, variance and MSE of estimators by simulation (18, 13)
    critical            the upper-tail critical value of z, t or chi-square, as the printed tables
    t_dist, chi2_dist   the t and chi-square distributions (frozen scipy distributions)
    z_interval, t_interval, Interval   intervals for mu, sigma known or not (Session 19, 14)
    proportion_interval interval for a proportion, the rule n p-hat >= 10 (Session 20, 14)
    variance_interval, VarianceInterval   chi-square intervals for sigma^2 and sigma (20, 14)
    coverage, Coverage  the share of simulated intervals that cover the true value (19-20, 14)
    interval_plot       simulated intervals drawn, the misses marked (19, 14)
    sample_size_mean, sample_size_proportion   n for a margin, rounded UP (20, 14)
    z_test, t_test, proportion_test, variance_test, TestResult   the tests in five steps (21-22, 15)
    power_z, power_curve, simulate_power, sample_size_power   power of the z test (Session 22, 15)
    two_sample_t, paired_t   two samples (Welch by default) and paired data (Session 22, seen, 15)
Regression, correlation, chi-square, ANOVA, control charts, the bootstrap (Sessions 23-30, notebooks
16-21; Block 4)
    fit_line, LineFit   the least-squares line b0 + b1 x: Sxx, Sxy, residuals, SSE, s, R^2 (Session 23, 16)
    regression_table, RegressionTable   SE, t, p and intervals of b0 and b1; F = t^2 seen (24, 16)
    predict             the interval for the mean response or for one new reading at x0 (24, 16)
    residual_plots      residuals against x and the fitted values, their normal plot (24, 16)
    correlation         r = Sxy / sqrt(Sxx Syy) and r^2 (Session 25, 17)
    correlation_test    the t test of rho = 0, n - 2 degrees of freedom (25, 17)
    chisq_gof, GofResult   chi-square goodness of fit, df = k - 1 - estimated (Session 26, 18)
    pool_cells          the course's pooling of end classes until every E >= 5 (26, 18)
    chisq_independence  the contingency-table test, no continuity correction (26, 18)
    f_dist              the F distribution (Session 27, 19); critical("F", 0.05, df=(2, 9)) its table value
    anova_oneway, AnovaResult   one-way ANOVA from the groups or from n, means, SDs (27, 19)
    control_constants, ControlConstants   d2, d3, c4 for n = 2-10, computed at import (Session 28, 20)
    xbar_r_chart, xbar_s_chart, ChartResult   X-bar with R (or s) charts, Phase I and II (28, 20)
    run_rules           eight successive points on one side of the center line (28, seen, 20)
    average_run_length  P(signal) with both tails and ARL = 1/P after a shift (28, 20)
    p_chart, np_chart, c_chart   attribute charts, a negative LCL replaced by 0 (Session 29, 20)
    capability, Capability   Cp, Cpk and the share out of specification (29, 20)
    bootstrap, Bootstrap, bootstrap_plot   resampling with replacement: SE, percentile interval (30, 21)
Exercises
    check               a number (or array) found by hand against the expected one; mistakes=[(value,
                        MISTAKE_...)] names the typical mistakes of an exercise (Block 3 review)
    check_choice        a word, such as "reject H0", with the course's synonyms (DECISION_SYNONYMS;
                        ERROR_WORDS and ERROR_SYNONYMS for "no error", "Type I", "Type II"; METHOD_WORDS
                        and METHOD_SYNONYMS for the method names of notebook 21)
    check_interval      an interval (lower, upper); mistakes= as in check
    answered            have all the answers of a cell been typed? (Block 1's gate, kept)
    solved              are all the answers of a cell right? (what reveals them waits until then)
Help for beginners
    guide               the student guide (also on the home page of the site and in notebook 00)
    hint_for            one sentence of advice under a beginner's error message

Rules: plain ASCII; named constants (below); invalid arguments raise ``StatlibError`` (a ValueError)
with a message in words, shown in a notebook as one line, not a long traceback; nothing random uses
numpy's global state.
"""

from __future__ import annotations

import difflib
import json
import math
import pathlib
import re
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import pandas as pd
from scipy import stats as _stats

if TYPE_CHECKING:                       # for the type hints only: matplotlib is imported inside the plots
    from matplotlib.axes import Axes

# ---------------------------------------------------------------------------
# Named constants (the infrastructure plan of the course, Section 3.1)
# ---------------------------------------------------------------------------
DEFAULT_CONFIDENCE = 0.95
DEFAULT_ALPHA = 0.05
OUTLIER_FENCE = 1.5             # IQRs beyond the quartiles: mild outliers (Devore 1.4)
EXTREME_FENCE = 3.0             # IQRs beyond the quartiles: extreme outliers
MIN_EXPECTED_COUNT = 5          # chi-square tests (Block 4)
PLOT_POSITION_OFFSET = 0.5      # normal plot: z of (i - 0.5) / n (Decision 5)
MAX_SIMULATIONS = 1_000_000     # a larger request is a typing mistake: refused, not a frozen browser
DEFAULT_BOOTSTRAP = 10_000
SPC_SIGMA_LIMITS = 3
TRIM_PERCENT = 10               # the trimmed mean of summary(): 10 per cent at each end
PRINT_DIGITS = 4                # significant digits of the printed numbers (returned values are exact)
PERCENT = 100.0
TWO_SIDED, GREATER, LESS = "two-sided", "greater", "less"
WHOLE_TOLERANCE = 1e-9          # n p closer than this (times n) to a whole number counts as whole

DATA_FOLDER = "data"
CATALOG_FILE = "catalog.json"
DATA_SUFFIX = ".csv"
UNIT_PATTERN = re.compile(r"^(?P<base>.*?)\s*\[(?P<unit>[^\]]*)\]\s*$")     # "speed [km/s]"
CLOSE_NAMES = 3                 # how many similar names a "not found" message suggests
CLOSE_CUTOFF = 0.5              # similarity (difflib) above which a name is suggested
EXAMPLES_SHOWN = 3              # examples of a problem printed by read_raw
MAX_ROWS_LISTED = 10            # the curation log lists at most this many row numbers or removed rows
COLUMN_WIDTH = 28               # width of the first column of the printed tables

# The licences a public data file may carry (plan, Section 2.3): checked by tests/test_data.py and by
# the export of the public repository.
LICENCE_PRE_1930 = "public domain (published before 1930; US government publication)"
LICENCE_US_GOVERNMENT = "US government work (public domain)"
LICENCE_FRED = "Public Domain: Citation Requested (FRED)"
LICENCE_NIST = "NIST non-SRD data (nist.gov/open/license): redistribution with acknowledgement"
LICENCE_CC0 = "CC0 1.0"
LICENCE_CC_BY = "CC BY 4.0"
LICENCE_GENERATED = "generated for this course (CC0 1.0)"
LICENCE_PUBLIC_DOMAIN_AGE = "public domain (published before 1930); the numbers are facts"
LICENCE_FACTS = "facts: a few published counts, cited; the article itself is not reproduced"
ALLOWED_LICENCES = (LICENCE_PRE_1930, LICENCE_US_GOVERNMENT, LICENCE_FRED, LICENCE_NIST, LICENCE_CC0,
                    LICENCE_CC_BY, LICENCE_GENERATED, LICENCE_PUBLIC_DOMAIN_AGE, LICENCE_FACTS)

ArrayLike = Sequence[float] | np.ndarray | pd.Series


# ---------------------------------------------------------------------------
# Errors: one line in a notebook
# ---------------------------------------------------------------------------
class StatlibError(ValueError):
    """A wrong argument, said in words. In a notebook it is shown as one line, not a traceback."""

    def _render_traceback_(self):       # IPython shows these lines instead of the traceback
        return [f"StatlibError: {self}"]


class DataFileError(FileNotFoundError):
    """A course data file that does not exist (with the names that come close)."""

    def _render_traceback_(self):
        return [f"DataFileError: {self}"]


LARGE_DECIMALS = 1              # a number with PRINT_DIGITS integer digits or more: all of them, one decimal
INTEGER_LIMIT = 1e15            # below it a whole number is printed without decimals or exponent


def _fmt(value) -> str:
    """A number as printed: PRINT_DIGITS significant digits, but never fewer than its integer digits
    (299852.4 is printed 299852.4, not 2.999e+05); whole numbers without decimals."""
    value = float(value)
    if value.is_integer() and abs(value) < INTEGER_LIMIT:
        return str(int(value))
    if abs(value) >= 10 ** (PRINT_DIGITS - 1):
        return f"{value:.{LARGE_DECIMALS}f}"
    return f"{value:.{PRINT_DIGITS}g}"


def _kind_problem(x) -> str | None:
    """Words for data that are not measurements (True/False, dates), or None."""
    dtype = getattr(x, "dtype", None)
    if dtype is None:
        try:
            dtype = np.asarray(x).dtype
        except (TypeError, ValueError):
            return None                 # ragged or mixed: the conversion below says so
    if pd.api.types.is_bool_dtype(dtype):
        return ("True/False values, not measurements; for the share of True values write "
                "np.mean(x), and say so")
    if pd.api.types.is_datetime64_any_dtype(dtype) or pd.api.types.is_timedelta64_dtype(dtype):
        return "dates or times, not measurements; compute a duration in a unit first (for example days)"
    return None


def _sample(x: ArrayLike, name: str = "x", minimum: int = 1) -> np.ndarray:
    """The data as a 1-D float array, refused in words when empty, not numeric (True/False, dates),
    a table of several columns, or with missing values."""
    if isinstance(x, pd.DataFrame):
        raise StatlibError(f"{name} is a whole table: choose one column, for example df[\"{x.columns[-1]}\"]")
    kind = _kind_problem(x)
    if kind:
        raise StatlibError(f"{name} contains {kind}")
    try:
        values = np.asarray(x, dtype=float)
    except (TypeError, ValueError) as problem:
        raise StatlibError(f"{name} must be numbers; some entries are not ({problem})") from None
    if values.ndim > 1:
        raise StatlibError(f"{name} is a table of shape {values.shape}, not one list of values: "
                           "choose one row or column")
    values = values.ravel()             # a single number counts as a sample of one
    if values.size < minimum:
        raise StatlibError(f"{name} needs at least {minimum} value(s), got {values.size}")
    missing = int(np.isnan(values).sum())
    if missing:
        raise StatlibError(f"{name} contains {missing} missing value(s): remove them first, for example "
                           "with x.dropna(), and say so in your report")
    if not np.all(np.isfinite(values)):
        raise StatlibError(f"{name} contains an infinite value")
    return values


def _unit_from(x, unit: str) -> str:
    """The unit given, or the one in the name of a pandas Series ("speed [km/s]")."""
    if unit:
        return unit
    name = getattr(x, "name", None)
    found = UNIT_PATTERN.match(str(name)) if name is not None else None
    return found.group("unit") if found else ""


def _with_unit(text: str, unit: str) -> str:
    return f"{text} {unit}" if unit else text


def _require_probability(name: str, p: float) -> float:
    if isinstance(p, (str, bytes, bool, np.bool_)):           # "0.9" or True: a typing mistake, not 0.9 or 1
        raise StatlibError(f"{name} must be a number between 0 and 1, got {p!r}")
    try:
        p = float(p)
    except (TypeError, ValueError):
        raise StatlibError(f"{name} must be a number between 0 and 1, got {p!r}") from None
    if not 0.0 <= p <= 1.0:
        advice = f" (a percentage? write {p / PERCENT:g})" if 1.0 < p <= PERCENT else ""
        raise StatlibError(f"{name} must be between 0 and 1, got {p:g}{advice}")
    return p


# ---------------------------------------------------------------------------
# Data with units and provenance (plan, Section 3.2)
# ---------------------------------------------------------------------------
def _data_folders() -> list[pathlib.Path]:
    """The folders searched for data, in order: the course data next to this file (it holds the
    catalog), then data/ in the working folder (a student's own folder cannot hide the course data)."""
    found = []
    for root in (pathlib.Path(__file__).resolve().parent, pathlib.Path.cwd()):
        folder = (root / DATA_FOLDER).resolve()
        if folder.is_dir() and folder not in found:
            found.append(folder)
    if not found:
        raise DataFileError(f"no folder '{DATA_FOLDER}' next to the notebook: the course data files are "
                            "in it. Open the notebook from the course site, or keep the notebooks folder "
                            "as it is")
    return found


def _data_folder() -> pathlib.Path:
    """The first data folder: the course data (see _data_folders)."""
    return _data_folders()[0]


def _catalog() -> dict:
    """The provenance of every data set, by name (from the catalog.json of the data folders)."""
    catalog = {}
    for folder in reversed(_data_folders()):        # the course catalog wins
        path = folder / CATALOG_FILE
        if path.exists():
            entries = json.loads(path.read_text(encoding="utf-8"))["datasets"]
            catalog.update({entry["name"]: entry for entry in entries})
    return catalog


def _data_path(name: str) -> pathlib.Path:
    if not isinstance(name, str):
        raise StatlibError("the name of a data set is text in quotes, for example \"michelson_1879\"; "
                           f"got {name!r}")
    stem = name[:-len(DATA_SUFFIX)] if name.endswith(DATA_SUFFIX) else name
    folders = _data_folders()
    for folder in folders:
        path = folder / (stem + DATA_SUFFIX)
        if path.exists():
            return path
    known = sorted({p.stem for folder in folders for p in folder.glob("*" + DATA_SUFFIX)})
    close = difflib.get_close_matches(stem, known, n=CLOSE_NAMES, cutoff=CLOSE_CUTOFF)
    listed = ", ".join(repr(c) for c in close)
    advice = f"; did you mean {listed}?" if close else "; sl.datasets() lists them"
    raise DataFileError(f"there is no data set called {stem!r}{advice}")


def unit_of(df: pd.DataFrame | None, column: str) -> str:
    """The unit of a column, from its header "name [unit]" ("" when it has none). Sessions 4 on.

    ``column`` may be the whole header ("speed [km/s]") or its name only ("speed").
    """
    columns = list(df.columns) if df is not None else [column]
    for header in columns:
        found = UNIT_PATTERN.match(str(header))
        base = found.group("base") if found else str(header)
        if column in (header, base):
            return found.group("unit") if found else ""
    raise StatlibError(f"no column {column!r}; the columns are: {', '.join(map(str, columns))}")


def load(name: str, show: bool = True) -> pd.DataFrame:
    """Read the course data set ``data/<name>.csv``; print its columns, units and source (Sessions 4 on).

    One line per column: the header, the unit, how many values, how many are missing; then the source
    in one line (who, when, licence). The units are also stored in ``df.attrs["units"]`` and the
    provenance in ``df.attrs["source"]``. A wrong name gives one line with the names that come close.
    Ross 1, Devore 1.1; notebooks 01, 03 on.
    """
    path = _data_path(name)
    df = pd.read_csv(path)
    entry = _catalog().get(path.stem, {})
    df.attrs["units"] = {str(column): unit_of(df, column) for column in df.columns}
    df.attrs["source"] = entry.get("citation", "")
    if show:
        print(f"{path.stem}: {len(df)} rows, {len(df.columns)} columns" +
              (f" - {entry['title']}" if entry.get("title") else ""))
        for column in df.columns:
            unit = df.attrs["units"][str(column)] or "-"
            missing = int(df[column].isna().sum())
            print(f"  {str(column):{COLUMN_WIDTH}s} unit: {unit:12s} values: {df[column].notna().sum():5d}"
                  f"  missing: {missing}")
        if entry:
            cited = entry.get("short_citation", entry.get("citation", ""))
            print(f"  source: {cited}; licence: {entry.get('licence', '')}")
            print("  (sl.source(\"" + path.stem + "\") prints the full provenance)")
        else:
            print(f"  source: unknown (no entry in {CATALOG_FILE}): not a course data set")
    return df


def datasets() -> None:
    """Print the course data sets: name, discipline, sessions, one line each (Sessions 1, 4)."""
    catalog = _catalog()
    folder = _data_folder()
    print(f"{'name':{COLUMN_WIDTH}s} {'discipline':18s} {'sessions':12s} what")
    for name in sorted(catalog):
        entry = catalog[name]
        if not (folder / (name + DATA_SUFFIX)).exists():
            continue
        sessions = ", ".join(str(s) for s in entry.get("sessions", []))
        discipline = entry.get("discipline", "")
        print(f"{name:{COLUMN_WIDTH}s} {discipline:18s} {sessions:12s} {entry.get('title', '')}")


def source(name: str) -> None:
    """Print the full provenance of a data set: citation, URL, date, licence, what was changed (Session 4)."""
    path = _data_path(name)
    entry = _catalog().get(path.stem)
    if entry is None:
        print(f"{path.stem}: no provenance entry in {CATALOG_FILE}")
        return
    print(f"{entry['name']}: {entry.get('title', '')}")
    for key, label in (("citation", "Source"), ("url", "URL"), ("retrieved", "Retrieved or transcribed"),
                       ("licence", "Licence"), ("licence_checked", "Licence checked")):
        if entry.get(key):
            print(f"  {label}: {entry[key]}")
    for variable in entry.get("variables", []):
        print(f"  column {variable['name']!r}: {variable.get('description', '')}")
    for change in entry.get("changes", []):
        print(f"  changed: {change}")
    if entry.get("generator"):
        print(f"  generated by {entry['generator']} (seed {entry.get('seed')})")


# ---------------------------------------------------------------------------
# Descriptive summaries (plan, Section 3.3)
# ---------------------------------------------------------------------------
def percentile(x: ArrayLike, p: float) -> float:
    """Ross's sample 100p percentile (Ross 2.3.3; Decision 4). Session 4, notebook 03.

    Sort the n values. If n p is not a whole number, the percentile is the value in position
    ceil(n p) (counting from 1); if n p is a whole number k, it is the average of the values in
    positions k and k + 1. (At p = 0 and p = 1, and when n p is below 1 or above n - 1 by a rounding
    error: the smallest or the largest value.) Software defaults (numpy, Excel) and Devore's
    "fourths" (Devore 1.4) can differ slightly: notebook 03 shows how much.
    """
    p = _require_probability("p", p)
    values = np.sort(_sample(x))
    n = values.size
    if p == 0.0:
        return float(values[0])
    if p == 1.0:
        return float(values[-1])
    position = n * p
    whole = round(position)
    if math.isclose(position, whole, rel_tol=0.0, abs_tol=WHOLE_TOLERANCE * n) and 1 <= whole <= n - 1:
        return float((values[whole - 1] + values[whole]) / 2.0)
    return float(values[min(max(math.ceil(position), 1), n) - 1])


QUARTILE_PROBABILITIES = (0.25, 0.5, 0.75)


def quartiles(x: ArrayLike) -> tuple[float, float, float]:
    """(Q1, Q2, Q3): Ross's 25th, 50th and 75th sample percentiles (Ross 2.3.3; Decision 4). Session 4."""
    return tuple(percentile(x, p) for p in QUARTILE_PROBABILITIES)


def _trimmed_whole(values: np.ndarray, k: int) -> float:
    """The mean of the sorted values without k at each end (at least the middle one or two kept)."""
    k = min(k, (values.size - 1) // 2)
    return float(values[k:values.size - k].mean())


def trimmed_mean(x: ArrayLike, percent: float = TRIM_PERCENT) -> float:
    """The 100 alpha % trimmed mean: ``percent`` per cent of the values removed at EACH end (Devore 1.3;
    Ross 5th ed. defines no trimmed mean). Session 4.

    Devore's rule: with n alpha = n percent / 100 a whole number k, remove the k smallest and the k
    largest values and average the rest. When n alpha is not whole, with k = floor(n alpha) and
    f = n alpha - k, interpolate between the trimmed means that remove k and k + 1 at each end:
    (1 - f) * x_tr(k) + f * x_tr(k + 1). (scipy.stats.trim_mean removes floor(n alpha) and does not
    interpolate: the two agree when n alpha is whole.)
    """
    percent = float(percent)
    if not 0.0 <= percent < PERCENT / 2:
        raise StatlibError(f"percent must be at least 0 and below 50 (per cent at each end), got {percent:g}")
    values = np.sort(_sample(x))
    amount = values.size * percent / PERCENT
    k = math.floor(amount + WHOLE_TOLERANCE)
    fraction = amount - k
    if abs(fraction) <= WHOLE_TOLERANCE:
        return _trimmed_whole(values, k)
    return (1.0 - fraction) * _trimmed_whole(values, k) + fraction * _trimmed_whole(values, k + 1)


class Summary(NamedTuple):
    n: int
    mean: float
    median: float
    modes: tuple
    trimmed_mean: float
    trimmed_each_end: float     # n alpha: values removed at each end (not whole: interpolated)
    variance: float
    sd: float
    range: float
    q1: float
    q3: float
    iqr: float
    min: float
    max: float


def summary(x: ArrayLike, unit: str = "", show: bool = True) -> Summary:
    """The descriptive statistics of a sample, printed as a table with units (Ross 2.3; Devore 1.3-1.4).

    n; mean x-bar; median; the mode(s) (none when every value occurs once); the trimmed mean
    (TRIM_PERCENT at each end, Devore's rule: see ``trimmed_mean``); the sample variance s^2 with n - 1
    (unit^2); the standard deviation s; range; quartiles by Ross's rule (Ross 2.3.3); IQR = Q3 - Q1; min
    and max. Session 4, notebook 03. ``unit`` defaults to the unit in the column name of a pandas Series.
    """
    unit = _unit_from(x, unit)
    values = _sample(x, minimum=2)
    n = values.size
    found, counts = np.unique(values, return_counts=True)
    modes = tuple(float(v) for v in found[counts == counts.max()]) if counts.max() > 1 else ()
    q1, q2, q3 = quartiles(values)
    variance = float(values.var(ddof=1))
    k = n * TRIM_PERCENT / PERCENT
    whole = abs(k - round(k)) <= WHOLE_TOLERANCE
    removed = f"{round(k)} each end" if whole else f"{_fmt(k)} each end, interpolated"
    result = Summary(n=n, mean=float(values.mean()), median=q2, modes=modes,
                     trimmed_mean=trimmed_mean(values, TRIM_PERCENT), trimmed_each_end=k, variance=variance,
                     sd=math.sqrt(variance), range=float(values.max() - values.min()), q1=q1, q3=q3,
                     iqr=q3 - q1, min=float(values.min()), max=float(values.max()))
    if show:
        square = f"({unit})^2" if unit else ""
        rows = (("n", str(n), ""), ("mean x-bar", _fmt(result.mean), unit),
                ("median", _fmt(result.median), unit),
                ("mode(s)", ", ".join(_fmt(m) for m in modes) if modes else "none (no value repeats)",
                 unit if modes else ""),
                (f"trimmed mean ({TRIM_PERCENT}%: {removed})", _fmt(result.trimmed_mean), unit),
                ("variance s^2 (n - 1)", _fmt(variance), square),
                ("standard deviation s", _fmt(result.sd), unit),
                ("range", _fmt(result.range), unit), ("Q1", _fmt(q1), unit), ("Q3", _fmt(q3), unit),
                ("IQR = Q3 - Q1", _fmt(result.iqr), unit), ("min", _fmt(result.min), unit),
                ("max", _fmt(result.max), unit))
        for label, value, shown_unit in rows:
            print(f"  {label:{COLUMN_WIDTH + 6}s} {_with_unit(value, shown_unit)}")
    return result


class Outliers(NamedTuple):
    lower_fence: float
    upper_fence: float
    lower_extreme_fence: float
    upper_extreme_fence: float
    mild: np.ndarray
    extreme: np.ndarray


def outliers(x: ArrayLike, unit: str = "", show: bool = True) -> Outliers:
    """Outliers by the fences Q1 - 1.5 IQR, Q3 + 1.5 IQR (mild) and 3 IQR (extreme) (Devore 1.4). Session 5.

    The quartiles are Ross's (Ross 2.3.3; Decision 4), not Devore's fourths (Devore 1.4): for some n
    the two differ, and so can the fences. A value exactly on a fence is not an outlier. A mild outlier
    lies beyond the inner fence but not beyond the outer one; an extreme outlier beyond the outer fence.
    """
    unit = _unit_from(x, unit)
    values = _sample(x, minimum=2)
    q1, _, q3 = quartiles(values)
    iqr = q3 - q1
    lower, upper = q1 - OUTLIER_FENCE * iqr, q3 + OUTLIER_FENCE * iqr
    lower_x, upper_x = q1 - EXTREME_FENCE * iqr, q3 + EXTREME_FENCE * iqr
    beyond = (values < lower) | (values > upper)
    very = (values < lower_x) | (values > upper_x)
    result = Outliers(lower, upper, lower_x, upper_x, np.sort(values[beyond & ~very]), np.sort(values[very]))
    if show:
        print(f"  Q1 = {_fmt(q1)}, Q3 = {_fmt(q3)}, IQR = {_fmt(iqr)} {unit}".rstrip())
        print(f"  inner fences: Q1 - {OUTLIER_FENCE:g} IQR = {_fmt(lower)}, "
              f"Q3 + {OUTLIER_FENCE:g} IQR = {_fmt(upper)}")
        print(f"  outer fences: Q1 - {EXTREME_FENCE:g} IQR = {_fmt(lower_x)}, "
              f"Q3 + {EXTREME_FENCE:g} IQR = {_fmt(upper_x)}")
        for label, found in (("mild outliers", result.mild), ("extreme outliers", result.extreme)):
            listed = ", ".join(_fmt(v) for v in found) if found.size else "none"
            print(f"  {label}: {listed}")
    return result


class Chebyshev(NamedTuple):
    k: float
    share: float
    bound: float
    normal: float


def chebyshev(x: ArrayLike, k: float, show: bool = True) -> Chebyshev:
    """The share of the data within k standard deviations of the mean, against Chebyshev's bound
    1 - 1/k^2 (true for any data; Ross 2.4) and the normal value 2 Phi(k) - 1 (the empirical rule;
    Ross 2.5). Session 5, notebook 04.
    """
    k = float(k)
    if not k > 0:
        raise StatlibError(f"k must be positive, got {k:g}")
    values = _sample(x, minimum=2)
    mean, s = values.mean(), values.std(ddof=1)
    share = float(np.mean(np.abs(values - mean) <= k * s))
    bound = max(0.0, 1.0 - 1.0 / k ** 2)
    normal = float(2.0 * _stats.norm.cdf(k) - 1.0)
    if show:
        print(f"  within x-bar +- {k:g} s = [{_fmt(mean - k * s)}, {_fmt(mean + k * s)}]: "
              f"{share * PERCENT:.1f}% of the {values.size} values")
        print(f"  Chebyshev: at least 1 - 1/k^2 = {bound * PERCENT:.1f}% (any data)")
        print(f"  normal data: about 2 Phi(k) - 1 = {normal * PERCENT:.1f}% (the empirical rule)")
    return Chebyshev(k, share, bound, normal)


def z_scores(x: ArrayLike) -> np.ndarray:
    """(x - x-bar) / s for every value (s with n - 1; Ross 2.3.2). Session 5. Refused when s = 0."""
    values = _sample(x, minimum=2)
    s = values.std(ddof=1)
    if s == 0:
        raise StatlibError("all the values are equal (s = 0): z-scores are not defined")
    return (values - values.mean()) / s


def course_bins(n: int) -> int:
    """The number of classes of the course: about sqrt(n), rounded up (Devore 1.2). Session 5."""
    return max(1, math.ceil(math.sqrt(n)))


def frequency_table(x: ArrayLike, bins: int | Sequence[float] | None = None, unit: str = "",
                    show: bool = True) -> pd.DataFrame:
    """Classes, counts, relative and cumulative frequencies (Ross 2.2, Devore 1.2). Session 5.

    ``bins``: a number of equal classes from min to max (default: ``course_bins``), or the class
    limits. Each class contains its lower limit and not its upper one, except the last, which
    contains both (the rule of numpy.histogram and of ``histogram``).
    """
    unit = _unit_from(x, unit)
    values = _sample(x)
    counts, edges = np.histogram(values, bins=course_bins(values.size) if bins is None else bins)
    table = pd.DataFrame({"lower": edges[:-1], "upper": edges[1:], "count": counts,
                          "relative": counts / values.size, "cumulative": np.cumsum(counts) / values.size})
    if show:
        equal = bins is None or np.ndim(bins) == 0
        width = f"  classes of width {_fmt(edges[1] - edges[0])} {unit}".rstrip()
        print(width if equal else "  classes as given")
        print(table.to_string(index=False, float_format=_fmt))
    return table


# ---------------------------------------------------------------------------
# Plots (plan, Section 3.4). Each takes an ax, labels it with units, returns it.
# ---------------------------------------------------------------------------
NORMAL_CURVE_POINTS = 200
BAR_EDGE = "black"
BOX_WIDTH = 0.5
MILD_MARKER, EXTREME_MARKER = "o", "*"
LINE_STYLES = ("-", "--", ":", "-.")
HIGHLIGHT_WIDTH = 4             # line width of the highlighted values of pmf_plot
SHADE_ALPHA = 0.4               # opacity of the shaded area of pdf_plot


def _axis_label(x, unit: str) -> str:
    """The name of a pandas Series with its unit ("speed [km/s]"), or "value [unit]"."""
    name = getattr(x, "name", None)
    found = UNIT_PATTERN.match(str(name)) if name is not None else None
    base = found.group("base") if found else (str(name) if name is not None else "value")
    return f"{base} [{unit}]" if unit else base


def histogram(ax: Axes, x: ArrayLike, bins: int | Sequence[float] | None = None, density: bool = False,
              unit: str = "", label: str = "", normal_overlay: bool = False) -> Axes:
    """A histogram with the course's classes (``frequency_table``: about sqrt(n) equal classes) or the
    ones given; ``density=True`` makes the total area 1; ``normal_overlay=True`` adds the normal curve
    with mean x-bar and standard deviation s (dashed). Ross 2.2, Devore 1.2; Session 5.
    """
    unit = _unit_from(x, unit)
    values = _sample(x)
    use = course_bins(values.size) if bins is None else bins
    ax.hist(values, bins=use, density=density or normal_overlay, edgecolor=BAR_EDGE, label=label or None)
    if normal_overlay:
        grid = np.linspace(values.min(), values.max(), NORMAL_CURVE_POINTS)
        ax.plot(grid, _stats.norm.pdf(grid, values.mean(), values.std(ddof=1)), "--", label="normal curve")
        ax.legend()
    ax.set_xlabel(_axis_label(x, unit))
    ax.set_ylabel("density [1/" + unit + "]" if (density or normal_overlay) and unit else
                  "density" if (density or normal_overlay) else "count")
    return ax


def boxplot(ax: Axes, *groups: ArrayLike, labels: Sequence[str] | None = None, unit: str = "") -> Axes:
    """Boxplots with the course quartiles (Ross's rule, Ross 2.3.3; not matplotlib's own), whiskers to
    the last value inside the inner fences, mild outliers as o and extreme ones as * (fences: Devore 1.4).
    Sessions 5, 27.
    """
    if not groups:
        raise StatlibError("give at least one sample: sl.boxplot(ax, x)")
    unit = unit or _unit_from(groups[0], "")
    stats_list = []
    for number, group in enumerate(groups):
        values = _sample(group, name=f"group {number + 1}", minimum=2)
        q1, q2, q3 = quartiles(values)
        fences = outliers(values, show=False)
        inside = values[(values >= fences.lower_fence) & (values <= fences.upper_fence)]
        stats_list.append({"med": q2, "q1": q1, "q3": q3, "whislo": float(inside.min()),
                           "whishi": float(inside.max()),
                           "fliers": np.concatenate([fences.mild, fences.extreme]),
                           "label": labels[number] if labels else str(getattr(group, "name", number + 1))})
    ax.bxp(stats_list, widths=BOX_WIDTH, showfliers=False)
    for number, group in enumerate(groups):
        fences = outliers(_sample(group), show=False)
        position = number + 1
        ax.plot(np.full(fences.mild.size, position), fences.mild, MILD_MARKER, fillstyle="none",
                color=BAR_EDGE)
        ax.plot(np.full(fences.extreme.size, position), fences.extreme, EXTREME_MARKER, color=BAR_EDGE)
    if unit:
        ax.set_ylabel(f"[{unit}]")
    return ax


SPLIT_LABELS = ("L", "H")
MAX_STEMS = 100                 # more lines than this is not a display: refused (a wrong stem unit)
ROUND_GUARD_DECIMALS = 9        # x / leaf unit rounded to this many decimals first: 2.45 / 0.1 is 24.5
HALF = 0.5


def stem_and_leaf(x: ArrayLike, stem_unit: float, leaf_digits: int = 1, split: bool = False,
                  show: bool = True) -> str:
    """A stem-and-leaf display as text (Ross 2.2, Devore 1.2). Session 5.

    ``stem_unit`` is the value of one step of the stem (10 for stems in tens); each value is rounded to
    the leaf unit stem_unit / 10^leaf_digits (a half away from zero, as done by hand: 2.25 -> 2.3,
    -2.25 -> -2.3; Devore's software displays truncate instead), its stem is the whole number of stem
    units and its leaf the remaining digits. ``split=True`` gives two lines per stem (leaves 0-4 and 5-9;
    one-digit leaves only). More than MAX_STEMS lines are refused: choose a larger stem unit.
    """
    stem_unit = float(stem_unit)
    if not stem_unit > 0:
        raise StatlibError(f"stem_unit must be positive, got {stem_unit:g}")
    if int(leaf_digits) != leaf_digits or leaf_digits < 1:
        raise StatlibError(f"leaf_digits must be a whole number, 1 or more; got {leaf_digits!r}")
    if split and leaf_digits != 1:
        raise StatlibError("split stems need one-digit leaves (leaf_digits=1)")
    base = 10 ** int(leaf_digits)
    leaf_unit = stem_unit / base
    ratio = np.round(_sample(x) / leaf_unit, ROUND_GUARD_DECIMALS)
    scaled = (np.sign(ratio) * np.floor(np.abs(ratio) + HALF)).astype(int)
    half = base // 2

    def key(value):                     # (signed stem, part); "-0" is its own stem, below "0"
        stem, leaf = divmod(abs(int(value)), base)
        part = int(split and leaf >= half)
        return (stem, part) if value >= 0 else (-stem - 1, 1 - part if split else 0)

    rows: dict = {}
    for value in sorted(scaled):
        rows.setdefault(key(value), []).append(abs(int(value)) % base)
    first, last = min(rows), max(rows)
    parts = (0, 1) if split else (0,)
    count = (last[0] - first[0] + 1) * len(parts)
    if count > MAX_STEMS:
        raise StatlibError(f"stem unit {stem_unit:g} gives {count} stems (at most {MAX_STEMS}): "
                           "choose a larger stem_unit")
    lines = [f"stem unit: {stem_unit:g}, leaf unit: {leaf_unit:g} (values rounded to the leaf unit, "
             "halves away from zero)"]
    for signed in range(first[0], last[0] + 1):
        for part in parts:
            if (signed, part) < first or (signed, part) > last:
                continue
            label = f"-{-signed - 1}" if signed < 0 else str(signed)
            if split:                   # L: leaves 0-4, H: 5-9 (for a negative stem the key is reversed)
                label += SPLIT_LABELS[1 - part if signed < 0 else part]
            leaves = rows.get((signed, part), [])
            if signed < 0:
                leaves = sorted(leaves, reverse=True)
            lines.append(f"{label:>6s} | " + " ".join(f"{leaf:0{leaf_digits}d}" for leaf in leaves))
    text = "\n".join(lines)
    if show:
        print(text)
    return text


def normal_positions(n: int) -> np.ndarray:
    """z of (i - 0.5)/n for i = 1..n: the positions of a normal probability plot (Decision 5)."""
    return _stats.norm.ppf((np.arange(1, n + 1) - PLOT_POSITION_OFFSET) / n)


def normal_plot(ax: Axes, x: ArrayLike, unit: str = "") -> Axes:
    """Normal probability plot: the ordered data against z of (i - 0.5)/n, with the straight line
    through the quartiles (Devore 4.6, Ross 5.5). Points near the line: the data are consistent with a normal
    model (not proof that it fits). Sessions 14, 19, 24.
    """
    unit = _unit_from(x, unit)
    values = np.sort(_sample(x, minimum=2))
    z = normal_positions(values.size)
    ax.plot(z, values, "o", fillstyle="none")
    q1, _, q3 = quartiles(values)
    z1, z3 = _stats.norm.ppf(QUARTILE_PROBABILITIES[0]), _stats.norm.ppf(QUARTILE_PROBABILITIES[2])
    slope = (q3 - q1) / (z3 - z1)
    ax.plot(z, q1 + slope * (z - z1), "--", label="line through the quartiles")
    ax.set_xlabel("z of (i - 0.5)/n")
    ax.set_ylabel(_with_unit("ordered data", f"[{unit}]" if unit else ""))
    ax.legend()
    return ax


def scatter(ax: Axes, x: ArrayLike, y: ArrayLike, fit=None, x_unit: str = "", y_unit: str = "") -> Axes:
    """A scatter plot of paired data; ``fit`` adds the line b0 + b1 x (an object with b0 and b1, or a
    pair (b0, b1)) (Ross 2.6, Devore 1.2, 12.1). Sessions 5, 23-25.
    """
    xs, ys = _sample(x, "x"), _sample(y, "y")
    if xs.size != ys.size:
        raise StatlibError(f"x and y must have the same length (pairs), got {xs.size} and {ys.size}")
    ax.plot(xs, ys, "o", fillstyle="none")
    if fit is not None:
        b0, b1 = (fit.b0, fit.b1) if hasattr(fit, "b0") else fit
        grid = np.array([xs.min(), xs.max()])
        ax.plot(grid, b0 + b1 * grid, "--", label=f"y = {_fmt(b0)} + {_fmt(b1)} x")
        ax.legend()
    for setter, data, unit in ((ax.set_xlabel, x, x_unit), (ax.set_ylabel, y, y_unit)):
        name = getattr(data, "name", None)
        if name is not None:
            setter(str(name))
        elif unit:
            setter(f"[{unit}]")
    return ax


def ecdf(ax: Axes, x: ArrayLike, unit: str = "") -> Axes:
    """The empirical distribution function: the share of the data <= t, a step function (Sessions 9, 26)."""
    unit = _unit_from(x, unit)
    values = np.sort(_sample(x))
    shares = np.arange(1, values.size + 1) / values.size
    ax.step(np.concatenate([[values[0]], values]), np.concatenate([[0.0], shares]), where="post")
    ax.set_ylim(0.0, 1.0 + 1.0 / values.size)
    ax.set_xlabel(f"t [{unit}]" if unit else "t")
    ax.set_ylabel("share of the data <= t")
    return ax


def pmf_plot(ax: Axes, dist, values: Sequence[int], highlight: Sequence[int] = ()) -> Axes:
    """The pmf of a discrete distribution (a frozen scipy.stats distribution) as vertical lines; the
    values in ``highlight`` drawn thicker (a probability being computed). Sessions 9-12.
    """
    points = np.asarray(values)
    probabilities = dist.pmf(points)
    ax.vlines(points, 0.0, probabilities, linestyles=LINE_STYLES[0])
    ax.plot(points, probabilities, "o")
    chosen = np.isin(points, np.asarray(highlight))
    if chosen.any():
        ax.vlines(points[chosen], 0.0, probabilities[chosen], linewidth=HIGHLIGHT_WIDTH,
                  linestyles=LINE_STYLES[1])
    ax.set_xlabel("x")
    ax.set_ylabel("P(X = x)")
    return ax


PDF_TAIL = 1e-3                 # pdf_plot draws from the 0.1% to the 99.9% point by default


def pdf_plot(ax: Axes, dist, x_range: tuple[float, float] | None = None,
             shade: tuple[float, float] | None = None) -> Axes:
    """The density of a continuous distribution (frozen scipy.stats), with the area over ``shade`` =
    (a, b) filled: that area is P(a < X <= b). Sessions 13-14.
    """
    low, high = x_range if x_range is not None else (dist.ppf(PDF_TAIL), dist.ppf(1.0 - PDF_TAIL))
    grid = np.linspace(low, high, NORMAL_CURVE_POINTS)
    ax.plot(grid, dist.pdf(grid), LINE_STYLES[0])
    if shade is not None:
        a, b = max(shade[0], low), min(shade[1], high)
        part = np.linspace(a, b, NORMAL_CURVE_POINTS)
        ax.fill_between(part, dist.pdf(part), alpha=SHADE_ALPHA, hatch="//",
                        label=f"P({_t(shade[0])} < X <= {_t(shade[1])}) = "     # 24.975, not 24.98
                              f"{_fmt(dist.cdf(shade[1]) - dist.cdf(shade[0]))}")
        ax.legend()
    ax.set_xlabel("x")
    ax.set_ylabel("density f(x)")
    return ax


# ---------------------------------------------------------------------------
# Data curation (plan, Section 3.12): every change visible and logged
# ---------------------------------------------------------------------------
NUMBER = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")
DECIMAL_COMMA = re.compile(r"^[+-]?\d+,\d+$")
THOUSANDS = re.compile(r"^[+-]?\d{1,3}(,\d{3})+$")    # "1,250": thousands or decimals?
WITH_UNIT = re.compile(r"^(?P<number>[+-]?(\d+[.,]?\d*|[.,]\d+))\s*(?P<unit>[A-Za-z%][A-Za-z/%^0-9]*)$")
MISSING_WORDS = ("", "n/a", "na", "nan", "-", "--", "?", "none", "null", "missing")


def _resolve_raw(path) -> pathlib.Path:
    candidate = pathlib.Path(path)
    if candidate.exists():
        return candidate
    try:
        return _data_path(str(path))
    except DataFileError as missing:
        if candidate.suffix or len(candidate.parts) > 1:   # a file name ("my_file.csv"), not a course name
            close = str(missing).partition("did you mean")[2]
            course = (f"a course data set? did you mean{close}" if close
                      else "sl.datasets() lists the course data")
            raise DataFileError(f"there is no file {str(path)!r} next to the notebook: upload it first (the "
                                "folder icon on the left, then the Upload button, an arrow pointing up), or "
                                f"check its name ({course})") from None
        raise


def read_raw(path, show: bool = True) -> pd.DataFrame:
    """Read a raw data file with every column as TEXT, and report what is wrong in it (notebook 01).

    Prints the rows and columns and, for each column: empty cells, entries that are not numbers (with
    examples), decimal commas, unit words written in the cells. Nothing is changed: the changes are
    made, one by one and logged, with a ``CurationLog``. ``path``: a file, or the name of a course data
    set (``"raw_pendulum_lab"``).
    """
    file = _resolve_raw(path)
    df = pd.read_csv(file, dtype=str, keep_default_na=False)
    if show:
        print(f"{file.name}: {len(df)} rows, {len(df.columns)} columns (read as text: nothing changed yet)")
        for column in df.columns:
            cells = df[column].str.strip()
            empty = cells.isin(MISSING_WORDS)
            numbers = cells.str.match(NUMBER)
            grouped = cells.str.match(THOUSANDS)
            commas = cells.str.match(DECIMAL_COMMA) & ~grouped
            units = cells.str.match(WITH_UNIT) & ~numbers
            other = ~(empty | numbers | commas | grouped | units)
            notes = []
            if empty.any():
                shown = sorted(set(cells[empty]) - {""}) + (["(blank)"] if (cells[empty] == "").any() else [])
                notes.append(f"{int(empty.sum())} empty or 'missing' ({', '.join(shown)})")
            if grouped.any():
                shown = ", ".join(cells[grouped][:EXAMPLES_SHOWN])
                notes.append(f"{int(grouped.sum())} AMBIGUOUS comma(s) (thousands or decimals?), "
                             f"e.g. {shown}")
            if commas.any():
                shown = ", ".join(cells[commas][:EXAMPLES_SHOWN])
                notes.append(f"{int(commas.sum())} decimal comma(s), e.g. {shown}")
            if units.any():
                shown = ", ".join(cells[units][:EXAMPLES_SHOWN])
                notes.append(f"{int(units.sum())} with a unit in the cell, e.g. {shown}")
            if other.any() and numbers.any():
                shown = ", ".join(cells[other][:EXAMPLES_SHOWN])
                notes.append(f"{int(other.sum())} not numbers, e.g. {shown}")
            kind = "numbers" if numbers.sum() > len(df) / 2 else "text"
            said = "; ".join(notes) if notes else "no problem seen"
            print(f"  {column:{COLUMN_WIDTH}s} {kind:8s} {said}")
    return df


def _rows_listed(index) -> str:
    """Row numbers for the log: all of them up to MAX_ROWS_LISTED, then "and k more"."""
    rows = list(index)
    shown = str(rows[:MAX_ROWS_LISTED])
    more = len(rows) - MAX_ROWS_LISTED
    return shown if more <= 0 else shown[:-1] + f", ...] and {more} more"


class LogEntry(NamedTuple):
    action: str
    column: str
    rows: int
    reason: str


class CurationLog:
    """The log of the changes made to a raw data set: each method makes ONE change, prints it, and
    records what, in which column, how many rows, and why (notebook 01; Homework 6 and 12).
    ``log.report()`` gives the numbered list for the one-page report. Every method returns the
    changed DataFrame (a copy: the original is kept)."""

    def __init__(self, name: str):
        self.name = str(name)
        self.entries: list[LogEntry] = []

    def _record(self, action: str, column: str, rows: int, reason: str) -> None:
        if not str(reason).strip():
            raise StatlibError("say why (reason=\"...\"): a change without a reason cannot go in the report")
        entry = LogEntry(action, column, int(rows), str(reason).strip())
        self.entries.append(entry)
        print(f"[{len(self.entries)}] {action} in {column!r}: {rows} row(s). Why: {entry.reason}")

    @staticmethod
    def _column(df: pd.DataFrame, column: str) -> str:
        if column in df.columns:
            return column
        bases = [c for c in df.columns
                 if UNIT_PATTERN.match(str(c)) and UNIT_PATTERN.match(str(c)).group("base") == column]
        if len(bases) == 1:
            return bases[0]
        names = [str(c) for c in df.columns]
        close = difflib.get_close_matches(column, names, n=CLOSE_NAMES, cutoff=CLOSE_CUTOFF)
        advice = (f"did you mean {', '.join(map(repr, close))}?" if close
                  else f"the columns are {', '.join(map(repr, names))}")
        raise StatlibError(f"no column {column!r}; {advice}")

    def to_numbers(self, df: pd.DataFrame, column: str, reason: str,
                   thousands: bool | None = None) -> pd.DataFrame:
        """Text to numbers: decimal commas read as points, the header's own unit written in a cell
        removed ("0.85 m" in "length [m]"); empty cells and the words of MISSING_WORDS ("n/a", "-",
        "?", ...) become missing; what cannot be converted is listed and becomes missing too. Every cell
        made missing is counted and listed in the log.

        A comma followed by exactly three digits ("1,250") is ambiguous: a thousands separator (1250)
        or a decimal comma (1.25). Such cells are refused unless you decide: ``thousands=True`` reads
        them as thousands separators, ``thousands=False`` as decimal commas; the log says which."""
        column = self._column(df, column)
        out = df.copy()
        header_unit = unit_of(df, column)
        was_missing = out[column].isna()
        text = out[column].astype(str).str.strip()
        found = text.str.extract(WITH_UNIT)
        same_unit = found["unit"].notna() & (found["unit"] == header_unit) & ~was_missing
        text = text.where(~same_unit, found["number"])
        grouped = text.str.match(THOUSANDS) & ~was_missing
        if grouped.any() and thousands is None:
            listed = ", ".join(f"row {row}: {cell!r}" for row, cell in df.loc[grouped, column].items())
            raise StatlibError(f"{listed}: a comma followed by three digits is a thousands separator (1250) "
                               "or a decimal comma (1.25). Decide, and say so in the reason: "
                               "to_numbers(..., thousands=True) or thousands=False")
        separators = grouped if thousands else grouped & False
        text = text.where(~separators, text.str.replace(",", "", regex=False))
        commas = text.str.match(DECIMAL_COMMA) & ~was_missing
        text = text.where(~commas, text.str.replace(",", ".", regex=False))
        lowered = text.str.lower()
        empty = ~was_missing & (lowered == "")
        worded = ~was_missing & ~empty & lowered.isin(MISSING_WORDS)
        blank = was_missing | empty | worded
        numbers = pd.to_numeric(text.where(~blank), errors="coerce")
        failed = numbers.isna() & ~blank
        out[column] = numbers.astype(float)
        notes = []
        if commas.any():
            notes.append(f"{int(commas.sum())} decimal comma(s)")
        if separators.any():
            notes.append(f"{int(separators.sum())} thousands separator(s) removed")
        if same_unit.any():
            notes.append(f"{int(same_unit.sum())} cell(s) with the unit '{header_unit}' written in")
        if empty.any():
            notes.append(f"{int(empty.sum())} empty cell(s) made missing: rows "
                         f"{_rows_listed(out.index[empty])}")
        if worded.any():
            words = ", ".join(sorted({repr(w) for w in df.loc[worded, column].astype(str).str.strip()}))
            notes.append(f"{int(worded.sum())} cell(s) with {words} made missing: rows "
                         f"{_rows_listed(out.index[worded])}")
        if failed.any():
            notes.append(f"NOT converted (now missing): rows {_rows_listed(out.index[failed])}: "
                         f"{', '.join(map(repr, df.loc[failed, column]))}")
        changed = int((commas | separators | same_unit | empty | worded | failed).sum())
        said = " (" + "; ".join(notes) + ")" if notes else ""
        self._record("text to numbers" + said, column, changed, reason)
        return out

    @staticmethod
    def _rows(df: pd.DataFrame, mask, name: str) -> pd.Series:
        """A True/False mask with exactly the rows of df: a Series with the same index, or a list or array
        of the same length. Refused in words otherwise (a mask of another table would pick other rows)."""
        if isinstance(mask, pd.DataFrame):
            raise StatlibError(f"{name} must be one column of True/False, not a table")
        if isinstance(mask, pd.Series):
            if not mask.index.equals(df.index):
                raise StatlibError(f"{name} was computed on another table (its rows are not the rows of this "
                                   "one, for example before rows were removed): compute it again from this "
                                   "DataFrame")
            values = mask
        else:
            array = np.asarray(mask)
            if array.ndim != 1 or len(array) != len(df):
                raise StatlibError(f"{name} must have one True/False per row: {len(df)} rows, got "
                                   f"{array.size} value(s)")
            values = pd.Series(array, index=df.index)
        if values.isna().any():
            raise StatlibError(f"{name} has missing entries: it must be True or False on every row")
        if not pd.api.types.is_bool_dtype(values.dtype):
            raise StatlibError(f"{name} must be True/False on every row, for example df[\"time [s]\"] < 0")
        return values.astype(bool)

    def convert_units(self, df: pd.DataFrame, column: str, factor: float, new_unit: str, reason: str,
                      rows=None) -> pd.DataFrame:
        """Multiply by ``factor`` and write ``new_unit`` in the header: "length [cm]" * 0.01 -> "length [m]".

        With ``rows`` (a True/False mask of this DataFrame, for example from ``flag_impossible``) only
        those rows are multiplied; they are brought INTO the unit of the column, so ``new_unit`` must be
        the unit already in its header (cm typed among metres: factor 0.01, new_unit "m"). A column never
        ends with two units under one header."""
        column = self._column(df, column)
        out = df.copy()
        mask = pd.Series(True, index=out.index) if rows is None else self._rows(out, rows, "rows")
        if rows is not None and new_unit != unit_of(df, column):
            raise StatlibError(f"only some rows are converted, so they must end in the unit of the column "
                               f"[{unit_of(df, column)}], not [{new_unit}]: the column would hold two units. "
                               "To change the unit of the whole column, leave out rows=")
        out[column] = out[column].astype(float)
        out.loc[mask, column] = out.loc[mask, column] * float(factor)
        found = UNIT_PATTERN.match(str(column))
        new_name = f"{found.group('base') if found else column} [{new_unit}]"
        if new_name != column:
            out = out.rename(columns={column: new_name})
        self._record(f"units: multiplied by {factor:g}, now [{new_unit}]" +
                     (f" (column renamed {new_name!r})" if new_name != column else ""), column,
                     int(mask.sum()), reason)
        return out

    def mark_missing(self, df: pd.DataFrame, column: str, values: Sequence, reason: str) -> pd.DataFrame:
        """The entries equal to one of ``values`` ("n/a", "-", 999, ...) become missing (NaN)."""
        column = self._column(df, column)
        out = df.copy()
        if isinstance(values, (str, int, float)):
            values = [values]
        as_text = out[column].astype(str).str.strip()
        hit = as_text.isin([str(v) for v in values]) | out[column].isin(list(values))
        out[column] = out[column].where(~hit, np.nan)
        self._record(f"marked missing: {', '.join(map(repr, values))}", column, int(hit.sum()), reason)
        return out

    def drop_rows(self, df: pd.DataFrame, mask, reason: str) -> pd.DataFrame:
        """Remove the rows where ``mask`` is True, printing them first. ``mask``: True/False for every row
        of THIS DataFrame (a Series with its index, or a list of the same length)."""
        mask = self._rows(df, mask, "mask")
        if mask.any():
            removed = df[mask]
            print("removed rows:")
            print(removed.head(MAX_ROWS_LISTED).to_string())
            if len(removed) > MAX_ROWS_LISTED:
                print(f"... and {len(removed) - MAX_ROWS_LISTED} more")
        self._record("rows removed", "(whole rows)", int(mask.sum()), reason)
        return df[~mask].copy()

    def flag_impossible(self, df: pd.DataFrame, column: str, low: float, high: float,
                        reason: str) -> pd.Series:
        """List the values outside the physical range [low, high]. Nothing is removed: returns the mask,
        for ``convert_units(..., rows=mask)`` or ``drop_rows(df, mask, ...)`` once you have decided."""
        column = self._column(df, column)
        values = pd.to_numeric(df[column], errors="coerce")
        mask = (values < low) | (values > high)
        if mask.any():
            print(f"outside [{low:g}, {high:g}]:")
            print(df.loc[mask, [column]].to_string())
        self._record(f"flagged outside [{low:g}, {high:g}] (not removed)", column, int(mask.sum()), reason)
        return mask

    def report(self, show: bool = True) -> list[str]:
        """The numbered list of the changes, ready to paste in the report."""
        lines = [f"{number}. {e.action}; column {e.column!r}; {e.rows} row(s). Reason: {e.reason}"
                 for number, e in enumerate(self.entries, start=1)]
        if show:
            print(f"Changes made to {self.name}:")
            print("\n".join(lines) if lines else "(none)")
        return lines


# ---------------------------------------------------------------------------
# Probability (Block 1 of the notebooks: 05-07; Sessions 3, 6-8). Infrastructure plan, Section 3.5.
# Counting uses math.comb, math.perm, math.factorial and itertools directly: no wrapper.
# ---------------------------------------------------------------------------
MAX_DRAW_CELLS = 5_000_000              # draws x population size: a larger request is a typing mistake (and
                                        # about 80 MB in the browser); the notebooks use at most 4 x 10^6
MAX_ENUMERATED_COMPONENTS = 16          # reliability_by_enumeration lists 2^m states, m at most this
MAX_STATES_PRINTED = 32                 # reliability_by_enumeration(show=True) prints the states up to this
NATURAL_POPULATION = 10_000             # diagnostic_test: the table of 10000 cases (natural frequencies)
COUNT_DECIMALS = 6                      # diagnostic_test: expected counts printed after rounding to this
PROBABILITY_TOLERANCE = 1e-9            # probabilities that must add to 1 (or be equal) may differ by this
SERIES, PARALLEL = "series", "parallel"  # the connector words of a reliability structure
CONNECTORS = (SERIES, PARALLEL)
VENN_RADIUS = 1.0                       # venn2: the two circles (drawing units)
VENN_OFFSET = 0.6                       # venn2: the centres at -+ this
VENN_MARGIN = 0.4                       # venn2: room around the circles
VENN_ALPHA = 0.25                       # venn2: opacity of the circles
VENN_NAME_HEIGHT = 1.15                 # venn2: the event names above the circles (times the radius)
COMPLEMENT = "^c"                       # E^c: the course's plain-ASCII complement (Ross 3.3)
TOTAL = "total"                         # the margin row and column of two_way, conditional_table, bayes, ...
MARGIN_NAMES = ("all", TOTAL)           # pd.crosstab(..., margins=True) calls its margins "All"
MIN_CATEGORIES = 2                      # conditional_table: at least two columns (rows) to condition on


def _probabilities(values, name: str) -> np.ndarray:
    """A 1-D array of probabilities, each between 0 and 1 (refused in words otherwise)."""
    try:
        array = np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        raise StatlibError(f"{name} must be numbers between 0 and 1, got {values!r}") from None
    if array.ndim != 1 or array.size == 0:
        raise StatlibError(f"{name} must be a list of probabilities, got {values!r}")
    for value in array:
        _require_probability(name, value)
    return array


def _rng(seed: int | None, rng) -> np.random.Generator:
    """The random generator of a simulation: from ``seed``, or ``rng`` itself; never numpy's global state."""
    if seed is not None and rng is not None:
        raise StatlibError("give seed= or rng=, not both")
    if rng is not None:
        if not isinstance(rng, np.random.Generator):
            raise StatlibError("rng must be a numpy Generator, for example np.random.default_rng(SEED)")
        return rng
    if seed is not None:
        seed = _whole("seed", seed, 0)
    return np.random.default_rng(seed)


def _whole(name: str, value, minimum: int, maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise StatlibError(f"{name} must be a whole number, got {value!r}")
    if value < minimum or (maximum is not None and value > maximum):
        top = f" and at most {maximum:,}" if maximum is not None else ""
        raise StatlibError(f"{name} must be at least {minimum}{top}, got {value:,}")
    return int(value)


class Frequency(NamedTuple):
    n: int
    count: int
    share: float
    exact: float | None


def _hits(hits) -> np.ndarray:
    array = np.asarray(hits)
    if array.ndim != 1 or array.size == 0:
        raise StatlibError("hits must be one list of True/False, one per trial")
    if not pd.api.types.is_bool_dtype(array.dtype):
        raise StatlibError("hits must be True/False (did the event happen in each trial?), for example "
                           "dice == 6; got numbers or text")
    if array.size > MAX_SIMULATIONS:
        raise StatlibError(f"at most {MAX_SIMULATIONS:,} trials, got {array.size:,}")
    return array.astype(bool)


def relative_frequency(hits, exact: float | None = None, label: str = "E", show: bool = True) -> Frequency:
    """The relative frequency of an event in simulated trials: count / n (Ross 3.1, 3.4; Devore 2.2).

    ``hits``: True/False, one per trial (at most MAX_SIMULATIONS). With ``exact`` (the probability, when
    it is known) the share is compared with it, and with the typical distance sqrt(p (1 - p) / n) of a
    share of n trials (seen: Sessions 11 and 17). Session 3, notebook 05.
    """
    array = _hits(hits)
    n, count = array.size, int(array.sum())
    share = count / n
    if exact is not None:
        exact = _require_probability("exact", exact)
    if show:
        print(f"  {label}: {count} of {n} trials, share {_fmt(share)}"
              + (f", exact {_fmt(exact)}" if exact is not None else ""))
        if exact is not None:
            typical = math.sqrt(exact * (1.0 - exact) / n)
            print(f"  share - exact = {_fmt(share - exact)}; typical distance sqrt(p (1 - p) / n) = "
                  f"{_fmt(typical)}")
    return Frequency(n, count, share, exact)


def frequency_plot(ax: Axes, hits, exact: float | None = None, label: str = "E") -> Axes:
    """The running share count/k of the first k trials against k (log axis), with the exact probability
    dashed: the law of large numbers, first look (Ross 3.1; Devore 2.2). Session 3, notebook 05."""
    array = _hits(hits)
    k = np.arange(1, array.size + 1)
    ax.plot(k, np.cumsum(array) / k, LINE_STYLES[0], label=f"share of {label} in the first k trials")
    if exact is not None:
        ax.axhline(_require_probability("exact", exact), linestyle=LINE_STYLES[1], color=BAR_EDGE,
                   label=f"P({label}) = {_fmt(exact)}")
    ax.set_xscale("log")
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("number of trials k")
    ax.set_ylabel(f"share of {label}")
    ax.legend()
    return ax


def _two_events(p_e: float, p_f: float, p_ef: float) -> tuple[float, float, float]:
    """P(E), P(F), P(EF), checked: each in [0, 1], P(EF) <= P(E) and P(F), P(E u F) <= 1."""
    p_e, p_f, p_ef = (_require_probability(name, p) for name, p in (("P(E)", p_e), ("P(F)", p_f),
                                                                     ("P(EF)", p_ef)))
    if p_ef > min(p_e, p_f) + PROBABILITY_TOLERANCE:
        raise StatlibError(f"P(EF) = {p_ef:g} is larger than P(E) = {p_e:g} or P(F) = {p_f:g}: EF is part "
                           "of both, so P(EF) <= min(P(E), P(F))")
    if p_e + p_f - p_ef > 1.0 + PROBABILITY_TOLERANCE:
        raise StatlibError(f"P(E u F) = P(E) + P(F) - P(EF) = {p_e + p_f - p_ef:g} is above 1: P(EF) must be "
                           f"at least P(E) + P(F) - 1 = {p_e + p_f - 1:g}")
    return p_e, p_f, p_ef


def _region(value: float) -> float:
    """A probability computed by subtraction: 0 when it is 0 up to rounding (no 5.551e-17), and in [0, 1]."""
    return 0.0 if abs(value) <= PROBABILITY_TOLERANCE else min(max(value, 0.0), 1.0)


def _regions(p_e: float, p_f: float, p_ef: float) -> dict[str, float]:
    """The four regions of two events (checked): E only, both, F only, neither."""
    p_e, p_f, p_ef = _two_events(p_e, p_f, p_ef)
    return {"e_only": _region(p_e - p_ef), "both": p_ef, "f_only": _region(p_f - p_ef),
            "neither": _region(1.0 - p_e - p_f + p_ef)}


def venn2(ax: Axes, p_e: float, p_f: float, p_ef: float, labels: tuple[str, str] = ("E", "F")) -> Axes:
    """A Venn diagram of two events with the probabilities of the four regions written in: E only,
    EF, F only, and neither (outside both). Ross 3.3-3.4; Devore 2.1-2.2. Session 3, notebook 05."""
    from matplotlib.patches import Circle

    regions = _regions(p_e, p_f, p_ef)
    for sign, colour in ((-1, "C0"), (1, "C1")):
        ax.add_patch(Circle((sign * VENN_OFFSET, 0.0), VENN_RADIUS, alpha=VENN_ALPHA, color=colour))
        ax.add_patch(Circle((sign * VENN_OFFSET, 0.0), VENN_RADIUS, fill=False, color=BAR_EDGE))
    width = VENN_OFFSET + VENN_RADIUS + VENN_MARGIN
    height = VENN_RADIUS + VENN_MARGIN
    middle = VENN_OFFSET + VENN_RADIUS / 2
    for x, key in ((-middle, "e_only"), (0.0, "both"), (middle, "f_only")):
        ax.text(x, 0.0, _fmt(regions[key]), ha="center", va="center")
    ax.text(width - VENN_MARGIN / 2, -height + VENN_MARGIN / 2, _fmt(regions["neither"]), ha="right",
            va="bottom")
    ax.text(-width + VENN_MARGIN / 2, -height + VENN_MARGIN / 2, "outside both:", ha="left", va="bottom")
    for sign, name, side in ((-1, labels[0], "right"), (1, labels[1], "left")):   # outwards: no overlap
        ax.text(sign * VENN_OFFSET, VENN_NAME_HEIGHT * VENN_RADIUS, name, ha=side, va="bottom")
    ax.set_xlim(-width, width)
    ax.set_ylim(-height, height + VENN_MARGIN)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    return ax


def two_way(p_e: float, p_f: float, p_ef: float, labels: tuple[str, str] = ("E", "F"),
            show: bool = True) -> pd.DataFrame:
    """The 2 x 2 table of two events with its margins: rows E, E^c, total; columns F, F^c, total
    (Ross 3.3-3.4; Devore 2.2, 2.4). Sessions 3 and 7, notebooks 05-06."""
    regions = _regions(p_e, p_f, p_ef)
    p_e, p_f = regions["e_only"] + regions["both"], regions["f_only"] + regions["both"]
    e, f = labels
    table = pd.DataFrame(
        [[regions["both"], regions["e_only"], p_e],
         [regions["f_only"], regions["neither"], _region(1.0 - p_e)],
         [p_f, _region(1.0 - p_f), 1.0]],
        index=[e, e + COMPLEMENT, TOTAL], columns=[f, f + COMPLEMENT, TOTAL])
    if show:
        print(table.to_string(float_format=_fmt))
    return table


def draw_without_replacement(population, k: int, reps: int, seed: int | None = None,
                             rng: np.random.Generator | None = None) -> np.ndarray:
    """``reps`` samples of k items drawn without replacement, one sample per row (Ross 3.5; Devore 2.3).

    ``population``: a whole number N (the items are 0, 1, ..., N - 1) or a list of items. Each row is
    the first k of a random ordering of the population (found by sorting N uniform numbers), so all
    C(N, k) samples are equally likely. reps x N is at most MAX_DRAW_CELLS. Sessions 6-7, notebooks 05-06.
    """
    if isinstance(population, (int, np.integer)) and not isinstance(population, bool):
        items = None
        size = _whole("population", population, 1)
    else:
        if isinstance(population, (str, bool)) or np.ndim(population) != 1:
            raise StatlibError("population must be a whole number N or one list of items")
        items = np.asarray(population)
        if items.dtype.kind in "US" and not all(isinstance(item, str) for item in population):
            items = np.asarray(population, dtype=object)  # ["a", 1]: keep 1 a number, not the text "1"
        size = items.size
        if size == 0:
            raise StatlibError("population is empty")
    k = _whole("k", k, 1)
    if k > size:
        raise StatlibError(f"cannot draw k = {k} items without replacement from {size}")
    reps = _whole("reps", reps, 1, MAX_SIMULATIONS)
    if reps * size > MAX_DRAW_CELLS:
        raise StatlibError(f"reps x population size = {reps * size:,} is above {MAX_DRAW_CELLS:,}: "
                           "use fewer repetitions")
    order = _rng(seed, rng).random((reps, size)).argsort(axis=1)[:, :k]
    return order if items is None else items[order]


def _has_margins(frame: pd.DataFrame, values: np.ndarray) -> bool:
    """Does a two-way table hold its own margins? A row or column named "All" (pd.crosstab's margins) or
    "total"; or, with at least 2 x 2 data cells, a last row AND a last column that are the sums of the
    others."""
    names = [str(label).strip().lower() for label in (*frame.index, *frame.columns)]
    if any(name in MARGIN_NAMES for name in names):
        return True
    rows, columns = values.shape
    if rows <= MIN_CATEGORIES or columns <= MIN_CATEGORIES:
        return False
    return bool(np.allclose(values[:-1, -1], values[:-1, :-1].sum(axis=1))
                and np.allclose(values[-1, :], values[:-1, :].sum(axis=0)))


def conditional_table(table, given: str = "rows", show: bool = True) -> pd.DataFrame:
    """Conditional probabilities from a two-way table of counts or of probabilities (Ross 3.6; Devore 2.4).

    The joint table (each cell / the total) is printed with its margins, then P(column | row) for
    ``given="rows"`` (each row divided by its total: the rows add to 1), or P(row | column) for
    ``given="columns"``; the conditional table is returned (the joint one is in its attrs["joint"]).
    ``table``: a DataFrame such as pd.crosstab(a, b), or a 2-D list. Sessions 7-8, notebooks 06-07.
    """
    if given not in ("rows", "columns"):
        raise StatlibError(f"given must be \"rows\" or \"columns\", got {given!r}")
    frame = table.copy() if isinstance(table, pd.DataFrame) else pd.DataFrame(table)
    try:
        values = frame.to_numpy(dtype=float)
    except (TypeError, ValueError):
        raise StatlibError("the table must hold counts or probabilities (numbers)") from None
    if values.ndim != 2 or values.size == 0:
        raise StatlibError("the table must have rows and columns (a two-way table)")
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise StatlibError("the table holds a negative or missing entry: counts and probabilities are >= 0")
    if _has_margins(frame, values):
        raise StatlibError("the table already holds its margins (a row or column 'All' or 'total'): they "
                           "would "
                           "be counted as data. Remove them: pd.crosstab(a, b) without margins=True")
    across = values.shape[1] if given == "rows" else values.shape[0]
    if across < MIN_CATEGORIES:
        other = "columns" if given == "rows" else "rows"
        raise StatlibError(f"the table has {across} {other[:-1]}: conditioning on the {given} needs at least "
                           f"{MIN_CATEGORIES} {other} (with one, every conditional probability is 1)")
    total = values.sum()
    if total <= 0:
        raise StatlibError("the table is all zeros")
    joint = pd.DataFrame(values / total, index=frame.index, columns=frame.columns)
    sums = joint.sum(axis=1) if given == "rows" else joint.sum(axis=0)
    if np.any(sums.to_numpy() == 0):
        empty = [str(label) for label, value in sums.items() if value == 0]
        raise StatlibError(f"the {given[:-1]}(s) {', '.join(empty)} hold no cases: nothing to condition on")
    conditional = joint.div(sums, axis=0) if given == "rows" else joint.div(sums, axis=1)
    with_margins = joint.copy()
    with_margins[TOTAL] = joint.sum(axis=1)
    with_margins.loc[TOTAL] = with_margins.sum(axis=0)
    conditional.attrs["joint"] = with_margins
    if show:
        print("joint probabilities (each cell / the total) with the margins:")
        print(with_margins.to_string(float_format=_fmt))
        title = ("P(column | row): each row divided by its total" if given == "rows" else
                 "P(row | column): each column divided by its total")
        print(title + ":")
        print(conditional.to_string(float_format=_fmt))
    return conditional


class Independence(NamedTuple):
    product: float
    joint: float
    conditional: float
    independent: bool


def independence(p_e: float, p_f: float, p_ef: float, tol: float = PROBABILITY_TOLERANCE,
                 show: bool = True, labels: tuple[str, str] = ("E", "F")) -> Independence:
    """Are E and F independent? P(EF) against P(E) P(F), and P(E | F) against P(E) (Ross 3.8; Devore 2.5).

    Exact probabilities (from counting) are compared within ``tol``; for shares of data, "equal" is
    never exact: how close is close enough is a test (seen: Session 26). ``labels``: the names of the
    two events in the printed lines. Session 7, notebook 06.
    """
    p_e, p_f, p_ef = _two_events(p_e, p_f, p_ef)
    if p_f == 0:
        raise StatlibError("P(F) = 0: P(E | F) is not defined")
    product = p_e * p_f
    conditional = p_ef / p_f
    independent = abs(p_ef - product) <= _require_positive("tol", tol)
    if show:
        e, f = labels
        print(f"  P({e}) P({f}) = {_fmt(p_e)} x {_fmt(p_f)} = {_fmt(product)};  P({e}{f}) = {_fmt(p_ef)}")
        print(f"  P({e} | {f}) = P({e}{f}) / P({f}) = {_fmt(p_ef)} / {_fmt(p_f)} = {_fmt(conditional)};  "
              f"P({e}) = {_fmt(p_e)}")
        print(f"  independent: P({e}{f}) = P({e}) P({f})" if independent else
              f"  NOT independent: P({e}{f}) differs from P({e}) P({f})")
    return Independence(product, p_ef, conditional, independent)


def _partition(priors, likelihoods, labels) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Priors of the cases F_1 ... F_n (adding to 1) and the likelihoods P(E | F_i), checked."""
    priors = _probabilities(priors, "priors")
    if abs(priors.sum() - 1.0) > PROBABILITY_TOLERANCE:
        raise StatlibError(f"the priors must add to 1 (one of the cases happens), they add to "
                           f"{priors.sum():g}")
    likelihoods = _probabilities(likelihoods, "likelihoods")
    if likelihoods.size != priors.size:
        raise StatlibError(f"one likelihood per prior: {priors.size} priors, {likelihoods.size} likelihoods")
    names = [f"F{i}" for i in range(1, priors.size + 1)] if labels is None else [str(x) for x in labels]
    if len(names) != priors.size:
        raise StatlibError(f"one label per prior: {priors.size} priors, {len(names)} labels")
    if len(set(names)) != len(names) or TOTAL in names:
        raise StatlibError(f"the labels must be different from each other and from {TOTAL!r} (the name of "
                           f"the last row); got {names!r}")
    return priors, likelihoods, names


def total_probability(priors, likelihoods, labels=None, show: bool = True) -> float:
    """P(E) = sum of P(F_i) P(E | F_i) over cases F_1 ... F_n that are mutually exclusive (no two can
    happen together) and of which one must happen (Ross 3.7; Devore 2.4). Prints the table prior,
    likelihood, product. Sessions 7-8."""
    priors, likelihoods, names = _partition(priors, likelihoods, labels)
    products = priors * likelihoods
    evidence = float(products.sum())
    if show:
        print(f"  {'case':{COLUMN_WIDTH}s} {'P(F)':>10s} {'P(E | F)':>10s} {'product':>10s}")
        for name, prior, likelihood, product in zip(names, priors, likelihoods, products, strict=True):
            print(f"  {name:{COLUMN_WIDTH}s} {_fmt(prior):>10s} {_fmt(likelihood):>10s} {_fmt(product):>10s}")
        print(f"  {'P(E) = sum of the products':{COLUMN_WIDTH + 22}s} {_fmt(evidence):>10s}")
    return evidence


def _reliabilities(p, n) -> np.ndarray:
    if np.ndim(p) == 0:
        if n is None:
            raise StatlibError("one reliability: say how many equal components, for example n=3")
        return np.full(_whole("n", n, 1), _require_probability("p", p))
    if n is not None:
        raise StatlibError("give a list of reliabilities, or one reliability with n=, not both")
    return _probabilities(p, "p")


def series_reliability(p, n: int | None = None, show: bool = True) -> float:
    """A series system works only if every component works: R = p_1 p_2 ... p_n (independent components;
    Ross 3.8; Devore 2.5). ``p``: the list, or one p with ``n`` equal components. Session 7, notebook 06."""
    values = _reliabilities(p, n)
    result = float(np.prod(values))
    if show:
        print(f"  series: {' x '.join(_fmt(v) for v in values)} = {_fmt(result)}")
    return result


def parallel_reliability(p, n: int | None = None, show: bool = True) -> float:
    """A parallel system works if at least one component works: R = 1 - (1 - p_1) ... (1 - p_n)
    (independent components; Ross 3.8; Devore 2.5). Session 7, notebook 06."""
    values = _reliabilities(p, n)
    result = float(1.0 - np.prod(1.0 - values))
    if show:
        print(f"  parallel: 1 - {' x '.join(f'(1 - {_fmt(v)})' for v in values)} = {_fmt(result)}")
    return result


def _components(structure) -> list[str]:
    """The component names of a structure in order (repeats kept); the structure is checked."""
    if isinstance(structure, str):
        return [structure]
    if not isinstance(structure, tuple) or not structure:
        raise StatlibError(f"a structure is a component name or a tuple (\"series\" or \"parallel\", part, "
                           f"part, ...), got {structure!r}")
    connector, *parts = structure
    if connector not in CONNECTORS:
        raise StatlibError(f"unknown connector {connector!r}: the first word of a block is \"series\" or "
                           "\"parallel\"")
    if not parts:
        raise StatlibError(f"the block ({connector!r},) has no parts")
    return [name for part in parts for name in _components(part)]


def _describe(structure) -> str:
    if isinstance(structure, str):
        return structure
    connector, *parts = structure
    word = " and " if connector == SERIES else " or "
    return "(" + word.join(_describe(part) for part in parts) + ")"


def _known(names: list[str], p: Mapping) -> None:
    if not isinstance(p, Mapping):
        raise StatlibError("p must be a dictionary of reliabilities, for example {\"V\": 0.78, \"P1\": 0.82}")
    unknown = [name for name in dict.fromkeys(names) if name not in p]
    if unknown:
        raise StatlibError(f"no reliability for component(s) {', '.join(map(repr, unknown))}; p has "
                           f"{', '.join(map(repr, p))}")


def system_reliability(structure, p: Mapping[str, float], show: bool = True) -> float:
    """The reliability of a series-parallel system of independent components, block by block, the steps
    printed from the inside out (Ross 3.8; Devore 2.5). Session 7, notebook 06.

    ``structure``: nested tuples, for example ("series", "V", ("parallel", "P1", "P2")): a valve V in
    series with two pumps in parallel. ``p``: the reliability of each component, by name. A component
    used twice is refused: its blocks would not be independent (``reliability_by_enumeration`` handles it).
    """
    names = _components(structure)
    _known(names, p)
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise StatlibError(f"component(s) {', '.join(map(repr, repeated))} appear twice: the blocks are then "
                           "not independent and the block formulas do not apply; use "
                           "reliability_by_enumeration")
    steps = []

    def value(block) -> float:
        if isinstance(block, str):
            return _require_probability(f"p[{block!r}]", p[block])
        connector, *parts = block
        values = [value(part) for part in parts]
        if connector == SERIES:
            result = float(np.prod(values))
            formula = " x ".join(_fmt(v) for v in values)
        else:
            result = float(1.0 - np.prod([1.0 - v for v in values]))
            formula = "1 - " + " x ".join(f"(1 - {_fmt(v)})" for v in values)
        steps.append(f"  [{len(steps) + 1}] {_describe(block)} ({connector}): {formula} = {_fmt(result)}")
        return result

    result = value(structure)
    if show:
        print("\n".join(steps) if steps else f"  one component: {_fmt(result)}")
    return result


def system_works(structure, states) -> np.ndarray:
    """Does the system work? The structure evaluated on given True/False states of its components: a
    series block works if all its parts work, a parallel block if at least one does (Ross 3.8; Devore
    2.5). ``states``: a DataFrame (such as ``simulate_components``) or a dict, one column per component.
    Session 7, notebook 06."""
    names = _components(structure)
    frame = states if isinstance(states, pd.DataFrame) else pd.DataFrame(states)
    missing = [name for name in dict.fromkeys(names) if name not in frame.columns]
    if missing:
        raise StatlibError(f"no states for component(s) {', '.join(map(repr, missing))}; the columns are "
                           f"{', '.join(map(repr, map(str, frame.columns)))}")
    for name in dict.fromkeys(names):
        if not pd.api.types.is_bool_dtype(frame[name].dtype) or frame[name].isna().any():
            raise StatlibError(f"the states of {name!r} must be True (works) or False (failed), with no "
                               "missing entry")

    def works(block) -> np.ndarray:
        if isinstance(block, str):
            return frame[block].to_numpy(dtype=bool)
        connector, *parts = block
        found = np.array([works(part) for part in parts])
        return found.all(axis=0) if connector == SERIES else found.any(axis=0)

    return works(structure)


def simulate_components(p: Mapping[str, float], n: int, seed: int | None = None,
                        rng: np.random.Generator | None = None) -> pd.DataFrame:
    """n simulated missions: a True/False column per component, True (works) with its probability, all
    independent (Ross 3.8; Devore 2.5). The notebook may then change columns, for example to add a common
    cause that stops two components together. Session 7, notebook 06."""
    _known(list(p) if isinstance(p, Mapping) else [], p)
    if not p:
        raise StatlibError("p has no component")
    n = _whole("n", n, 1, MAX_SIMULATIONS)
    names = list(p)
    if n * len(names) > MAX_DRAW_CELLS:
        raise StatlibError(f"n x components = {n * len(names):,} is above {MAX_DRAW_CELLS:,}")
    probabilities = np.array([_require_probability(f"p[{name!r}]", p[name]) for name in names])
    draws = _rng(seed, rng).random((n, len(names))) < probabilities
    return pd.DataFrame(draws, columns=names)


def reliability_by_enumeration(structure, p: Mapping[str, float], show: bool = False) -> float:
    """The exact reliability by listing all 2^m states of the m components (independent): the sum of
    P(state) over the states in which ``system_works`` (Ross 3.8; Devore 2.5). It needs no block formula,
    so it also handles a component used twice; m is at most MAX_ENUMERATED_COMPONENTS. The test oracle of
    ``system_reliability``. Session 7, notebook 06."""
    names = list(dict.fromkeys(_components(structure)))
    _known(names, p)
    if len(names) > MAX_ENUMERATED_COMPONENTS:
        raise StatlibError(f"{len(names)} components give 2^{len(names)} states: at most "
                           f"{MAX_ENUMERATED_COMPONENTS} components")
    probabilities = np.array([_require_probability(f"p[{name!r}]", p[name]) for name in names])
    count = 2 ** len(names)
    bits = (np.arange(count)[:, None] >> np.arange(len(names))[::-1]) & 1
    states = pd.DataFrame(bits.astype(bool), columns=names)
    weights = np.where(bits == 1, probabilities, 1.0 - probabilities).prod(axis=1)
    works = system_works(structure, states)
    result = float(weights[works].sum())
    if show:
        print(f"  {count} states of {len(names)} components (1 works, 0 failed); P(state) = product")
        if count <= MAX_STATES_PRINTED:
            for row, weight, ok in zip(bits, weights, works, strict=True):
                print(f"  {' '.join(map(str, row))}   P = {_fmt(weight):10s} system "
                      f"{'works' if ok else 'fails'}")
        print(f"  {int(works.sum())} states in which the system works: reliability {_fmt(result)}")
    return result


class BayesTable(NamedTuple):
    table: pd.DataFrame
    evidence: float


def bayes(priors, likelihoods, labels=None, show: bool = True) -> BayesTable:
    """Bayes' theorem as a table: prior P(F_i), likelihood P(E | F_i), product, posterior P(F_i | E) =
    product / P(E); P(E) (total probability) in the last row (Ross 3.7; Devore 2.4). Session 8, notebook 07.
    """
    priors, likelihoods, names = _partition(priors, likelihoods, labels)
    products = priors * likelihoods
    evidence = float(products.sum())
    if evidence == 0:
        raise StatlibError("P(E) = 0: the evidence cannot happen under any case, so no posterior")
    table = pd.DataFrame({"prior": priors, "likelihood": likelihoods, "product": products,
                          "posterior": products / evidence}, index=names)
    table.loc[TOTAL] = [priors.sum(), np.nan, evidence, 1.0]
    if show:
        print(table.to_string(float_format=_fmt, na_rep=""))
        print(f"  P(evidence) = {_fmt(evidence)} (the total of the products); posterior = product / "
              f"{_fmt(evidence)}")
    return BayesTable(table, evidence)


class Diagnostic(NamedTuple):
    p_positive: float
    ppv: float
    npv: float
    table: pd.DataFrame


def diagnostic_test(prevalence: float, sensitivity: float, specificity: float,
                    population: int = NATURAL_POPULATION, labels: tuple[str, str] = ("condition", "positive"),
                    show: bool = True) -> Diagnostic:
    """A test (or a sensor) for a condition, in natural frequencies: of ``population`` cases, how many
    have the condition, and how many test positive in each group (Ross 3.7; Devore 2.4). Session 8.

    Returns P(positive), the positive predictive value P(condition | positive), the negative predictive
    value P(no condition | negative) and the table of expected counts (exact; printed rounded).
    ``labels``: the words of the story, for example ("raft", "alarm").
    """
    prevalence = _require_probability("prevalence", prevalence)
    sensitivity = _require_probability("sensitivity", sensitivity)
    specificity = _require_probability("specificity", specificity)
    population = _whole("population", population, 1)
    if isinstance(labels, str) or len(labels) != len(("condition", "positive")):
        raise StatlibError(f"labels are two words, the condition and the positive result, for example "
                           f"(\"raft\", \"alarm\"); got {labels!r}")
    condition, positive = labels
    sick = prevalence * population
    healthy = population - sick
    true_pos, false_neg = sick * sensitivity, sick * (1.0 - sensitivity)
    false_pos, true_neg = healthy * (1.0 - specificity), healthy * specificity
    table = pd.DataFrame([[true_pos, false_neg, sick], [false_pos, true_neg, healthy],
                          [true_pos + false_pos, false_neg + true_neg, float(population)]],
                         index=[condition, "no " + condition, TOTAL],
                         columns=[positive, "no " + positive, TOTAL])
    p_positive = (true_pos + false_pos) / population
    if p_positive == 0 or p_positive == 1:
        raise StatlibError("every case tests the same way: P(positive) is 0 or 1, no predictive values")
    ppv = true_pos / (true_pos + false_pos)
    npv = true_neg / (false_neg + true_neg)
    if show:
        print(f"  of {population} cases (expected counts, rounded):")
        print(table.round().astype(int).to_string())
        print(f"  P({positive}) = {_fmt(p_positive)}")
        def count(value: float) -> str:     # an expected count, without the noise of floating point
            return _fmt(round(value, COUNT_DECIMALS))

        print(f"  P({condition} | {positive}) = {count(true_pos)} / {count(true_pos + false_pos)} = "
              f"{_fmt(ppv)}")
        print(f"  P(no {condition} | no {positive}) = {count(true_neg)} / {count(false_neg + true_neg)} = "
              f"{_fmt(npv)}")
    return Diagnostic(p_positive, ppv, npv, table)


def bayes_update(prior: float, likelihoods, show: bool = True) -> np.ndarray:
    """Bayes' theorem applied again after each new piece of data, in odds: posterior odds = prior odds x
    likelihood ratio P(data | H) / P(data | not H) (Ross 3.7; Devore 2.4). Session 8, notebook 07.

    ``likelihoods``: a list of pairs (P(data | H), P(data | not H)), one per look. Multiplying the odds
    look after look assumes the looks are independent given the truth (H, or not H). Returns the
    posterior P(H | data so far) after each look.
    """
    prior = _require_probability("prior", prior)
    if prior in (0.0, 1.0):
        raise StatlibError("a prior of 0 or 1 cannot be changed by data: choose a prior between 0 and 1")
    try:
        pairs = np.asarray(likelihoods, dtype=float)
    except (TypeError, ValueError):
        pairs = np.asarray([np.nan])
    if pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.shape[0] == 0:
        raise StatlibError("likelihoods must be a list of pairs (P(data | H), P(data | not H)), for example "
                           f"[(0.84, 0.07)]; got {likelihoods!r}")
    for pair in pairs:
        for value in pair:
            _require_probability("a likelihood", value)
        if pair.sum() == 0:
            raise StatlibError("a pair (0, 0): that data cannot happen under H or under not H")
    posteriors = []
    current = prior
    if show:
        print(f"  prior P(H) = {_fmt(prior)}, prior odds {_fmt(prior / (1 - prior))}")
    for look, (yes, no) in enumerate(pairs, start=1):
        evidence = current * yes + (1.0 - current) * no
        if evidence == 0:
            raise StatlibError(f"look {look}: this data cannot happen after the earlier looks (they made "
                               f"P(H) = {_fmt(current)}, and this look's likelihood under that case is 0)")
        current = current * yes / evidence
        posteriors.append(current)
        if show:
            ratio = "infinite" if no == 0 else _fmt(yes / no)
            odds = "infinite" if current == 1 else _fmt(current / (1 - current))
            print(f"  look {look}: likelihood ratio {_fmt(yes)} / {_fmt(no)} = {ratio}; odds {odds}; "
                  f"P(H | data) = {_fmt(current)}")
    return np.array(posteriors)


# ---------------------------------------------------------------------------
# Random variables and distributions (Block 2 of the notebooks: 08-11; Sessions 9-14). Plan of notebooks
# 08-11, Section 5. Course parameters (Section 2.1 of that plan): the geometric and the negative binomial
# count TRIALS (Ross); the hypergeometric is written with Devore's letters (a population of N items, m of
# them special, a sample of n); normal(mu, sigma) takes the STANDARD DEVIATION; gamma by rate (Ross);
# Weibull by shape and scale (Devore).
# ---------------------------------------------------------------------------
DENSITY_TOLERANCE = 1e-6                # a density must integrate to 1 within this
DENSITY_GRID = 201                      # points where a density is checked for negative values
PROPAGATION_STEP = 1e-6                 # relative step of the central differences of propagate
DEFAULT_MC = 100_000                    # draws of propagate_mc
MEDIAN_SHARE = 0.5                      # cep: the radius that holds half the points (the CEP)
R95_SHARE = 0.95                        # cep: the radius that holds 95 per cent (R95)
MAX_TABLE_ROWS = 30                     # rows printed by expectation and expected_counts
TABLE_DIGITS = 6                        # significant digits of the probabilities in those tables
Z_DECIMALS = 2                          # prob: z rounded as for a table of the normal
PHI_DECIMALS = 4                        # prob: Phi(z) as a printed table gives it
MIN_MC_DRAWS = 2                        # propagate_mc: an SD needs at least two results
MORE = "or more"                        # expected_counts: the pooled upper class, "10 or more"
UNIT_SCALE = 1.0                        # propagate: an input and its sigma both 0: the step is
                                        # PROPAGATION_STEP in the input's own units


class Expectation(NamedTuple):
    mean: float
    mean_square: float
    var: float
    sd: float


def _numbers(values, name: str) -> np.ndarray:
    """A 1-D array of finite numbers (refused in words otherwise)."""
    if isinstance(values, (str, bytes)):
        raise StatlibError(f"{name} must be a list of numbers, got {values!r}")
    try:
        array = np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        raise StatlibError(f"{name} must be a list of numbers, got {values!r}") from None
    if array.ndim != 1 or array.size == 0:
        raise StatlibError(f"{name} must be one list of numbers, got {values!r}")
    if not np.all(np.isfinite(array)):
        raise StatlibError(f"{name} contains a missing or infinite value")
    return array


def _finite(name: str, value, what: str = "a number") -> float:
    """One finite number; text, True/False, None, nan and infinity refused in words (code review C7)."""
    if isinstance(value, (str, bytes, bool, np.bool_)) or value is None:
        raise StatlibError(f"{name} must be {what}, got {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise StatlibError(f"{name} must be {what}, got {value!r}") from None
    if not math.isfinite(number):
        raise StatlibError(f"{name} must be {what} (finite), got {number:g}")
    return number


def _no_text(values, name: str) -> None:
    """Refuse a list that holds text: "0.5" in quotes is a typing mistake, not 0.5 (code review C7)."""
    if isinstance(values, (str, bytes)) or any(isinstance(v, (str, bytes)) for v in np.ravel(
            np.asarray(values, dtype=object))):
        raise StatlibError(f"{name} must be numbers, without quotes; got {values!r}")


def _pmf_table(values, probs) -> tuple[np.ndarray, np.ndarray]:
    """The values (all different) and their probabilities (one each, adding to 1), checked."""
    x = _numbers(values, "values")
    _no_text(probs, "probs")
    p = _probabilities(probs, "probs")
    if p.size != x.size:
        raise StatlibError(f"one probability per value: {x.size} values, {p.size} probabilities")
    if np.unique(x).size != x.size:
        raise StatlibError("a value is repeated: list each value once, with its total probability")
    if abs(p.sum() - 1.0) > PROBABILITY_TOLERANCE:
        raise StatlibError(f"the probabilities must add to 1, they add to {p.sum():g}")
    return x, p


def _applied(g, x: np.ndarray) -> np.ndarray:
    """g(x) for every value: g applied to the array, or value by value if it cannot take an array."""
    try:
        out = np.asarray(g(x), dtype=float)
        if out.shape != x.shape:
            raise ValueError
    except (TypeError, ValueError):
        out = np.array([float(g(value)) for value in x])
    if not np.all(np.isfinite(out)):
        raise StatlibError("g(x) is missing or infinite for some value")
    return out


def _t(value: float) -> str:
    """A probability or a value of a table: TABLE_DIGITS significant digits."""
    return f"{float(value):.{TABLE_DIGITS}g}"


def expectation(values, probs, g=None, unit: str = "", show: bool = True, name: str = "X") -> Expectation:
    """E[X], E[X^2], Var(X) = E[X^2] - (E[X])^2 and SD of a discrete X with pmf p(x) = probs (Ross 4.4-4.6;
    Devore 3.3: E(X), V(X)). With ``g``: the moments of g(X), E[g(X)] = sum of g(x) p(x) (not g(E[X]) unless
    g is linear). Prints the table x, p(x), F(x), x p(x), x^2 p(x) (with g: g(x), g(x) p(x), g(x)^2 p(x)),
    at most MAX_TABLE_ROWS rows. ``name``: the letter printed for the variable (C for a cost). Session 9,
    notebook 08.
    """
    x, p = _pmf_table(values, probs)
    order = np.argsort(x)
    x, p = x[order], p[order]
    y = x if g is None else _applied(g, x)
    mean = float((y * p).sum())
    mean_square = float((y * y * p).sum())
    var = float(((y - mean) ** 2 * p).sum())        # = E[Y^2] - (E[Y])^2, without a difference's rounding
    sd = math.sqrt(var)
    if show:
        name = name if g is None else f"g({name})"
        head = ["x", "p(x)", "F(x)"] + (["x p(x)", "x^2 p(x)"] if g is None
                                        else ["g(x)", "g(x) p(x)", "g(x)^2 p(x)"])
        print("  " + " ".join(f"{h:>12s}" for h in head))
        cumulative = np.cumsum(p)
        for i in range(min(x.size, MAX_TABLE_ROWS)):
            cells = [_t(x[i]), _t(p[i]), _t(cumulative[i])]
            cells += ([] if g is None else [_t(y[i])]) + [_t(y[i] * p[i]), _t(y[i] ** 2 * p[i])]
            print("  " + " ".join(f"{c:>12s}" for c in cells))
        if x.size > MAX_TABLE_ROWS:
            print(f"  ... and {x.size - MAX_TABLE_ROWS} more rows")
        print(f"  E[{name}] = sum of {'x' if g is None else 'g(x)'} p(x) = {_with_unit(_fmt(mean), unit)}")
        print(f"  E[{name}^2] = {_fmt(mean_square)}")
        print(f"  Var({name}) = E[{name}^2] - (E[{name}])^2 = {_fmt(var)};  "
              f"SD = {_with_unit(_fmt(sd), unit)}")
    return Expectation(mean, mean_square, var, sd)


def density_moments(pdf, low: float, high: float, show: bool = True, name: str = "X") -> Expectation:
    """E[X], E[X^2], Var(X) and SD of a continuous X with density ``pdf`` on [low, high], by numerical
    integration (scipy's quad): the integrals of f, x f and x^2 f (Ross 4.2, 4.4-4.6; Devore 4.1-4.2).
    The density must not be negative (checked on a grid) and must integrate to 1 within DENSITY_TOLERANCE;
    it may be infinite at an end (0.5 / sqrt(x) on [0, 1]), not inside. The variance is the integral of
    (x - E[X])^2 f (no cancellation far from 0). ``name``: the letter printed (R for a distance).
    Session 9, notebook 08.
    """
    from scipy import integrate

    low = _finite("low", low)
    high = _finite("high", high)
    if not low < high:
        raise StatlibError(f"low and high must be finite numbers with low < high, got {low:g} and {high:g}")
    grid = np.linspace(low, high, DENSITY_GRID)
    with np.errstate(divide="ignore", invalid="ignore"):
        try:
            heights = np.asarray(pdf(grid), dtype=float)
            if heights.shape != grid.shape:
                raise ValueError
        except (TypeError, ValueError, ZeroDivisionError):
            heights = np.array([_density_at(pdf, t) for t in grid])
    inside = heights[1:-1]
    if not np.all(np.isfinite(inside)):
        where = grid[1:-1][~np.isfinite(inside)][0]
        raise StatlibError(f"the density is missing or infinite at x = {where:g}, inside [low, high]")
    for end, height in ((low, heights[0]), (high, heights[-1])):
        if np.isnan(height):
            raise StatlibError(f"the density is missing at x = {end:g}")
    if np.any(heights < 0):
        raise StatlibError(f"the density is negative at x = {grid[np.argmax(heights < 0)]:g}: a density is "
                           "never negative")

    def area(power: int) -> float:
        return integrate.quad(lambda t: t ** power * float(pdf(t)), low, high)[0]

    total = area(0)
    if abs(total - 1.0) > DENSITY_TOLERANCE:
        raise StatlibError(f"the density integrates to {total:.6g} on [{low:g}, {high:g}], not 1")
    mean, mean_square = area(1), area(2)
    var = integrate.quad(lambda t: (t - mean) ** 2 * float(pdf(t)), low, high)[0]
    sd = math.sqrt(var)
    if show:
        print(f"  integral of f from {_fmt(low)} to {_fmt(high)} = {_fmt(total)}")
        print(f"  E[{name}] = integral of x f(x) = {_fmt(mean)}")
        print(f"  E[{name}^2] = integral of x^2 f(x) = {_fmt(mean_square)}")
        print(f"  Var({name}) = E[{name}^2] - (E[{name}])^2 = {_fmt(var)};  SD = {_fmt(sd)}")
    return Expectation(mean, mean_square, var, sd)


def _density_at(pdf, t: float) -> float:
    """f(t) for one point, nan when it cannot be computed there."""
    try:
        return float(pdf(t))
    except (TypeError, ValueError, ZeroDivisionError, OverflowError):
        return float("nan")


class JointMoments(NamedTuple):
    mean_x: float
    mean_y: float
    var_x: float
    var_y: float
    cov: float
    corr: float
    independent: bool


def joint_moments(table, x_values, y_values, show: bool = True) -> JointMoments:
    """The moments of a joint pmf p(x_i, y_j) = table[i][j] (rows x, columns y): the marginals, E[X], E[Y],
    Var, E[XY], Cov(X, Y) = E[XY] - E[X] E[Y], Corr(X, Y) = Cov / (SD_X SD_Y), and independence cell by cell:
    p(x, y) = p_X(x) p_Y(y) for EVERY cell (within PROBABILITY_TOLERANCE). Cov = 0 does not give independence
    (Ross 4.3, 4.7; Devore 5.1-5.2). Session 10, notebook 09.
    """
    x = _numbers(x_values, "x_values")
    y = _numbers(y_values, "y_values")
    for name, v in (("x_values", x), ("y_values", y)):
        if np.unique(v).size != v.size:
            raise StatlibError(f"a value of {name} is repeated")
    try:
        p = np.asarray(table, dtype=float)
    except (TypeError, ValueError):
        raise StatlibError("table must be rows of probabilities (one row per x, one column per y)") from None
    if p.shape != (x.size, y.size):
        raise StatlibError(f"table must have one row per x value and one column per y value: "
                           f"{x.size} x {y.size} expected, got the shape {p.shape}")
    for value in p.ravel():
        _require_probability("a probability of the table", value)
    if abs(p.sum() - 1.0) > PROBABILITY_TOLERANCE:
        raise StatlibError(f"the joint probabilities must add to 1, they add to {p.sum():g}")
    px, py = p.sum(axis=1), p.sum(axis=0)
    mean_x, mean_y = float((x * px).sum()), float((y * py).sum())
    var_x = float(((x - mean_x) ** 2 * px).sum())
    var_y = float(((y - mean_y) ** 2 * py).sum())
    e_xy = float((np.outer(x, y) * p).sum())
    cov = float((np.outer(x - mean_x, y - mean_y) * p).sum())
    corr = cov / math.sqrt(var_x * var_y) if var_x > 0 and var_y > 0 else float("nan")
    gaps = np.abs(p - np.outer(px, py))
    independent = bool(np.all(gaps <= PROBABILITY_TOLERANCE))
    if show:
        frame = pd.DataFrame(p, index=[_t(v) for v in x], columns=[_t(v) for v in y])
        frame[TOTAL] = px
        frame.loc[TOTAL] = list(py) + [p.sum()]
        frame.index.name, frame.columns.name = "x", "y"
        print(frame.to_string(float_format=_fmt))
        print(f"  marginal of X: {', '.join(_fmt(v) for v in px)};  of Y: {', '.join(_fmt(v) for v in py)}")
        print(f"  E[X] = {_fmt(mean_x)}, Var(X) = {_fmt(var_x)}, SD(X) = {_fmt(math.sqrt(var_x))}")
        print(f"  E[Y] = {_fmt(mean_y)}, Var(Y) = {_fmt(var_y)}, SD(Y) = {_fmt(math.sqrt(var_y))}")
        print(f"  E[XY] = {_fmt(e_xy)};  Cov(X, Y) = E[XY] - E[X] E[Y] = {_fmt(cov)};  Corr = "
              + ("undefined (a variance is 0)" if math.isnan(corr) else _fmt(corr)))
        if independent:
            print("  independent: p(x, y) = p_X(x) p_Y(y) in every cell")
        else:
            i, j = np.argwhere(gaps > PROBABILITY_TOLERANCE)[0]      # the first cell that fails
            print(f"  NOT independent: p({_fmt(x[i])}, {_fmt(y[j])}) = {_fmt(p[i, j])}, but p_X p_Y = "
                  f"{_fmt(px[i])} x {_fmt(py[j])} = {_fmt(px[i] * py[j])}")
    return JointMoments(mean_x, mean_y, var_x, var_y, cov, corr, independent)


class Combination(NamedTuple):
    mean: float
    var: float
    sd: float


def _correlations(corr, size: int) -> np.ndarray:
    """The correlation matrix: identity (independent), one number for two variables, or a matrix."""
    if corr is None:
        return np.eye(size)
    if np.ndim(corr) == 0:
        if size != 2:
            raise StatlibError(f"one correlation is for two variables; for {size} give a matrix")
        rho = _finite("corr", corr, "a correlation between -1 and 1")
        matrix = np.array([[1.0, rho], [rho, 1.0]])
    else:
        try:
            matrix = np.asarray(corr, dtype=float)
        except (TypeError, ValueError):
            raise StatlibError("corr must be a number or a matrix of numbers") from None
    if matrix.shape != (size, size):
        raise StatlibError(f"corr must be a {size} x {size} matrix, got the shape {matrix.shape}")
    if (not np.allclose(matrix, matrix.T) or not np.allclose(np.diag(matrix), 1.0)
            or np.any(np.abs(matrix) > 1.0 + PROBABILITY_TOLERANCE)):
        raise StatlibError("corr must be symmetric, with 1 on the diagonal and entries between -1 and 1")
    if np.linalg.eigvalsh(matrix).min() < -PROBABILITY_TOLERANCE:
        raise StatlibError("these correlations cannot all hold together (no variables have them: the "
                           "matrix has a negative eigenvalue)")
    return matrix


def combination(weights, means, sds, corr=None, constant: float = 0.0, show: bool = True) -> Combination:
    """Mean and variance of the linear combination a_1 X_1 + ... + a_n X_n + c: E = sum a_i mu_i + c;
    Var = sum a_i^2 sigma_i^2 + 2 sum over i < j of a_i a_j Cov(X_i, X_j), with Cov = rho sigma_i sigma_j
    (Ross 4.5.1, 4.7; Devore 5.5). ``corr``: None (independent), one number (two variables) or a matrix.
    Prints the terms one by one. Session 10, notebook 09.
    """
    a = _numbers(weights, "weights")
    mu = _numbers(means, "means")
    s = _numbers(sds, "sds")
    if not a.size == mu.size == s.size:
        raise StatlibError(f"one weight, one mean and one SD per variable: got {a.size}, {mu.size}, {s.size}")
    if np.any(s < 0):
        raise StatlibError("a standard deviation is never negative")
    rho = _correlations(corr, a.size)
    mean = float((a * mu).sum() + _finite("constant", constant))
    squares = a ** 2 * s ** 2
    pairs = [(i, j, 2.0 * a[i] * a[j] * rho[i, j] * s[i] * s[j])
             for i in range(a.size) for j in range(i + 1, a.size)]
    var = float(squares.sum() + sum(term for _, _, term in pairs))
    if var < 0:
        raise StatlibError("the variance comes out negative: the correlations cannot all hold together")
    sd = math.sqrt(var)
    if show:
        print(f"  E = sum of a_i mu_i + c = {_fmt(mean)}")
        def bracketed(value: float) -> str:          # (-1)^2, not -1^2 (beginner review B18)
            return f"({_fmt(value)})" if value < 0 else _fmt(value)

        for i in range(a.size):
            print(f"  a_{i + 1}^2 sigma_{i + 1}^2 = {bracketed(a[i])}^2 x {_fmt(s[i])}^2 = "
                  f"{_fmt(squares[i])}")
        for i, j, term in pairs:
            print(f"  2 a_{i + 1} a_{j + 1} Cov(X_{i + 1}, X_{j + 1}) = 2 x {bracketed(a[i])} x "
                  f"{bracketed(a[j])} x "
                  f"{bracketed(rho[i, j] * s[i] * s[j])} = {_fmt(term)}")
        print(f"  Var = {_fmt(var)};  SD = {_fmt(sd)}")
    return Combination(mean, var, sd)


class Propagation(NamedTuple):
    value: float
    sd: float
    terms: np.ndarray


def _inputs(values, sigmas, names, f) -> tuple[np.ndarray, np.ndarray, list[str]]:
    x = _numbers(values, "values")
    s = _numbers(sigmas, "sigmas")
    if s.size != x.size:
        raise StatlibError(f"one sigma per value: {x.size} values, {s.size} sigmas")
    if np.any(s < 0):
        raise StatlibError("a standard deviation (sigma) is never negative")
    if names is None:
        import inspect
        try:
            names = [p for p in inspect.signature(f).parameters]
        except (TypeError, ValueError):
            names = []
        if len(names) != x.size:
            names = [f"x{i}" for i in range(1, x.size + 1)]
    names = [str(n) for n in names]
    if len(names) != x.size:
        raise StatlibError(f"one name per value: {x.size} values, {len(names)} names")
    return x, s, names


def _value_of(f, x: np.ndarray, where: str) -> float:
    """f(x_1, ..., x_n) as one finite number, or a refusal in words."""
    try:
        value = float(f(*x))
    except TypeError as problem:
        raise StatlibError(f"f could not be computed ({problem}): f must take {x.size} number(s), one per "
                           "value, in the same order") from None
    except (ValueError, ZeroDivisionError, OverflowError):
        value = float("nan")
    if not math.isfinite(value):
        raise StatlibError(f"f is not defined near {where}: f gives {value:g} there")
    return value


def propagate(f, values, sigmas, names=None, show: bool = True) -> Propagation:
    """First-order propagation of independent measurement errors: Var(f(X_1, ..., X_n)) is approximately
    the sum of (df/dx_i)^2 sigma_i^2, the partial derivatives at the measured values (central differences,
    step PROPAGATION_STEP times the size of the input, or of its sigma when that is larger: the step is
    relative, also for an input of 2e-6 m; code review C1, mathematics review M6). Valid for small,
    independent, random errors; a systematic error is not in it (Boas 15.10; Devore, supplementary
    exercises after 4.6 and 5.5; Ross has no such section, its 4.7 gives the exact variance of a linear
    combination). ``f`` is called as f(x_1, ..., x_n); a value where f is not defined is refused in words.
    Prints f, each partial derivative, its term and its share of the variance. Session 10, notebook 09.
    """
    x, s, names = _inputs(values, sigmas, names, f)
    value = _value_of(f, x, "the values")
    derivatives = np.empty(x.size)
    for i in range(x.size):
        scale = max(abs(x[i]), s[i])
        step = PROPAGATION_STEP * (scale if scale > 0 else UNIT_SCALE)
        up, down = x.copy(), x.copy()
        up[i] += step
        down[i] -= step
        where = f"{names[i]} = {_fmt(x[i])}"
        derivatives[i] = (_value_of(f, up, where) - _value_of(f, down, where)) / (2.0 * step)
        if not math.isfinite(derivatives[i]):
            raise StatlibError(f"f is not defined near {where}: its derivative there is not a number")
    terms = (derivatives * s) ** 2
    sd = float(math.sqrt(terms.sum()))
    if show:
        print(f"  f({', '.join(_fmt(v) for v in x)}) = {_fmt(value)}")
        for name, d, sigma, term in zip(names, derivatives, s, terms, strict=True):
            share = term / terms.sum() if terms.sum() > 0 else 0.0
            print(f"  df/d{name} = {_fmt(d)};  (df/d{name} x {_fmt(sigma)})^2 = {_fmt(term)};  "
                  f"share {_fmt(share)}")
        print(f"  SD of f = sqrt(sum of the terms) = {_fmt(sd)}  (first order, independent errors)")
    return Propagation(value, sd, terms)


class PropagationMC(NamedTuple):
    mean: float
    sd: float
    value: float


def propagate_mc(f, values, sigmas, n: int = DEFAULT_MC, seed: int | None = None, rng=None,
                 show: bool = True) -> PropagationMC:
    """The check of ``propagate`` by simulation: each input drawn n times from a normal distribution with its
    value as mean and its sigma (independent, in the order of the inputs), f applied to the arrays, and the
    mean and SD (n - 1) of the n results beside f(values). No first-order approximation: a large relative
    error (of 1/x, say) shows where propagate's straight line fails (Boas 15.10; Devore 5.5 and its
    supplementary exercises; Ross 4.7 for the exact variance of a linear combination). Session 10,
    notebook 09.
    """
    x, s, _ = _inputs(values, sigmas, None, f)
    n = _whole("n", n, MIN_MC_DRAWS, MAX_SIMULATIONS)
    generator = _rng(seed, rng)
    draws = [generator.normal(value, sigma, n) for value, sigma in zip(x, s, strict=True)]
    words = "f must work on arrays (use np.sqrt, np.exp, np.pi, ... rather than math.sqrt, math.exp, ...)"
    try:
        results = np.asarray(f(*draws), dtype=float)
    except (TypeError, ValueError):
        raise StatlibError(words) from None
    if results.shape != (n,):
        raise StatlibError(words)
    mean, sd = float(results.mean()), float(results.std(ddof=1))
    value = float(f(*x))
    if show:
        print(f"  {n} simulated measurements: mean of f = {_fmt(mean)}, SD = {_fmt(sd)};  "
              f"f at the values = {_fmt(value)}")
    return PropagationMC(mean, sd, value)


# --- the discrete distributions (Sessions 11-12, notebook 10) -----------------------------------------
def _positive_probability(name: str, p) -> float:
    p = _require_probability(name, p)
    if p == 0:
        raise StatlibError(f"{name} = 0: a success never comes, so the number of trials has no distribution")
    return p


def bernoulli(p: float):
    """One trial: X = 1 (success) with probability p, else 0; E = p, Var = p (1 - p) (Ross 5.1; Devore 3.4).
    A frozen scipy distribution. Session 11, notebook 10."""
    return _stats.bernoulli(_require_probability("p", p))


def binomial(n: int, p: float):
    """X = the successes in n independent trials of success probability p: P(X = k) = C(n, k) p^k (1 - p)^(n -
    k), E = n p, Var = n p (1 - p) (Ross 5.1; Devore 3.4, Bin(n, p)). A frozen scipy distribution. Session 11,
    notebook 10."""
    return _stats.binom(_whole("n", n, 1), _require_probability("p", p))


def geometric(p: float):
    """N = the TRIAL of the first success (1, 2, 3, ...): P(N = k) = (1 - p)^(k - 1) p, E = 1/p, Var = (1 -
    p)/p^2 (the course, as Ross's Chapter 5 problems; Devore 3.5 also gives the form that counts the
    failures, N - 1). A frozen scipy distribution (scipy's geom counts trials). Session 11, notebook 10."""
    return _stats.geom(_positive_probability("p", p))


def negative_binomial(r: int, p: float):
    """T = the TRIAL of the r-th success (r, r + 1, ...): P(T = k) = C(k - 1, r - 1) p^r (1 - p)^(k - r), E =
    r/p, Var = r (1 - p)/p^2. P(T <= n) = P(Bin(n, p) >= r). The course counts trials (Ross's problems);
    Devore 3.5's X counts the FAILURES before the r-th success, X = T - r. A frozen scipy distribution
    (scipy's nbinom counts failures: here shifted by r). Session 11, notebook 10."""
    r = _whole("r", r, 1)
    return _stats.nbinom(r, _positive_probability("p", p), loc=r)


def poisson(lam: float):
    """X = a count with P(X = k) = e^(-lambda) lambda^k / k!, E = Var = lambda (Ross 5.2; Devore 3.6 writes
    mu). The limit of Bin(n, lambda/n); the counts of a process at a constant rate. A frozen scipy
    distribution. Session 12, notebook 10."""
    return _stats.poisson(_positive("lambda (the mean count)", lam))


def hypergeometric(N: int, m: int, n: int):
    """X = the special items in a sample of n drawn WITHOUT replacement from a population of N items, m of
    them special: P(X = k) = C(m, k) C(N - m, n - k) / C(N, n), E = n m / N (Devore 3.5, h(x; n, M, N), with
    the course's m for Devore's M; Ross 5.3 counts N acceptable and M defective items instead). A frozen
    scipy distribution (scipy's hypergeom(M, n, N) means population, special, sample). Session 12,
    notebook 10.
    """
    N = _whole("N (the population)", N, 1)
    m = _whole("m (the special items)", m, 0)
    n = _whole("n (the sample)", n, 1)
    if m > N:
        raise StatlibError(f"m (the special items) cannot exceed N (the population): m = {m}, N = {N}")
    if n > N:
        raise StatlibError(f"the sample n cannot exceed the population N: n = {n}, N = {N}")
    return _stats.hypergeom(N, m, n)


# --- the continuous distributions (Sessions 13-14, notebook 11) ---------------------------------------
def _positive(name: str, value, words: str = "") -> float:
    if isinstance(value, (str, bytes, bool, np.bool_)):
        raise StatlibError(f"{name} must be a positive number, got {value!r}")
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise StatlibError(f"{name} must be a positive number, got {value!r}") from None
    if not (value > 0 and math.isfinite(value)):
        raise StatlibError(f"{name} must be positive, got {value:g}{words}")
    return value


def uniform(a: float, b: float):
    """X uniform on [a, b]: f = 1/(b - a), E = (a + b)/2, Var = (b - a)^2/12 (Ross 5.4; Devore 4.1). A frozen
    scipy distribution. Session 13, notebook 11."""
    a, b = _finite("a", a), _finite("b", b)
    if not a < b:
        raise StatlibError(f"a uniform distribution on [a, b] needs a < b, got a = {a:g}, b = {b:g}")
    return _stats.uniform(loc=a, scale=b - a)


def exponential(rate: float):
    """T exponential with RATE lambda: P(T > t) = e^(-lambda t), E = SD = 1/lambda, median ln 2 / lambda;
    memoryless (Ross 5.6; Devore 4.4). A frozen scipy distribution (scipy's scale is 1/rate). Session 13,
    notebook 11."""
    rate = _positive("rate", rate, " (a rate: 1/4000 per hour for a mean of 4000 h)")
    return _stats.expon(scale=1.0 / rate)


def gamma(alpha: float, rate: float):
    """Gamma with shape alpha and RATE lambda (Ross 5.7): the sum of alpha independent exponentials of rate
    lambda when alpha is whole; E = alpha/lambda, Var = alpha/lambda^2. Devore 4.4 uses the SCALE beta =
    1/lambda. A frozen scipy distribution. Session 13 (seen), notebook 11."""
    return _stats.gamma(_positive("alpha", alpha), scale=1.0 / _positive("rate", rate))


def weibull(shape: float, scale: float):
    """Weibull with shape and scale (Devore 4.5: alpha, beta): P(T > t) = exp(-(t/scale)^shape); shape 1 is
    the exponential, shape > 1 wears out (Ross 14.5 writes it with its hazard). A frozen scipy distribution.
    Session 13 (seen), notebook 11."""
    return _stats.weibull_min(_positive("shape", shape), scale=_positive("scale", scale))


def normal(mu: float, sigma: float):
    """N(mu, sigma^2): sl.normal(mu, sigma) takes the STANDARD DEVIATION sigma, not the variance, although
    paper writes N(mu, sigma^2) (Ross 5.5; Devore 4.3). A frozen scipy distribution. Session 14,
    notebook 11."""
    sigma = _positive("sigma", sigma, " (sigma is the standard deviation, not the variance)")
    return _stats.norm(_finite("mu", mu), sigma)


def rayleigh(sigma: float):
    """R = sqrt(X^2 + Y^2) for independent X, Y ~ N(0, sigma^2): P(R <= r) = 1 - exp(-r^2/(2 sigma^2)) (R^2 /
    sigma^2 is chi-square with 2 degrees of freedom, an exponential: Ross 5.8.1; Devore 4.4 exercises). A
    frozen scipy distribution. Session 14 (seen), notebook 11."""
    return _stats.rayleigh(scale=_positive("sigma", sigma, " (the standard deviation per axis)"))


def _is_discrete(dist) -> bool:
    return isinstance(getattr(dist, "dist", None), _stats.rv_discrete)


def _is_normal(dist) -> bool:
    return getattr(getattr(dist, "dist", None), "name", "") == "norm"


def prob(dist, a: float | None = None, b: float | None = None, show: bool = True, name: str = "X") -> float:
    """P(a < X <= b) = F(b) - F(a) for a frozen distribution (Ross 4.2; Devore 3.2, 4.1). ``a=None``: P(X <=
    b); ``b=None``: P(X > a). For a discrete X the steps say which endpoints are included ("P(X <= 6)
    includes 6"); for a normal X they give z = (x - mu)/sigma rounded to two decimals and Phi(z) as a printed
    table does (z rounded half up, as a student reads a table), then the exact value. A two-sided
    probability far in the upper tail is computed from the upper tails, sf(a) - sf(b) (F(11) - F(10) of a
    standard normal would give 0). ``name``: the letter printed (T for a lifetime). Sessions 9-14,
    notebooks 10-11.
    """
    if not hasattr(dist, "cdf"):
        raise StatlibError("dist must be a distribution, for example sl.binomial(6, 0.35) or sl.normal(0, 1)")
    if a is None and b is None:
        raise StatlibError("give a, b or both: prob(dist, a, b) is P(a < X <= b)")
    a = None if a is None else _finite("a", a)
    b = None if b is None else _finite("b", b)
    if a is not None and b is not None and a > b:
        raise StatlibError(f"a must not exceed b in P(a < X <= b): a = {a:g}, b = {b:g}")
    if b is None:
        value = float(dist.sf(a))
    elif a is None:
        value = float(dist.cdf(b))
    elif a >= float(dist.median()):
        value = float(dist.sf(a)) - float(dist.sf(b))      # both in the upper tail: no cancellation
    else:
        value = float(dist.cdf(b)) - float(dist.cdf(a))
    if show:
        if a is None:
            what = f"P({name} <= {_t(b)}) = F({_t(b)})"
        elif b is None:
            what = f"P({name} > {_t(a)}) = 1 - F({_t(a)})"
        else:
            what = f"P({_t(a)} < {name} <= {_t(b)}) = F({_t(b)}) - F({_t(a)})"
        print(f"  {what} = {_fmt(value)}")
        if _is_discrete(dist):
            if b is not None:
                last = math.floor(b)
                print(f"  ({name} <= {_t(b)} includes {_t(b)})" if last == b
                      else f"  ({name} <= {_t(b)} includes the values up to {last})")
            if a is not None:
                first = math.floor(a) + 1
                print(f"  ({name} > {_t(a)} excludes {_t(a)}: it starts at the next value)" if first - 1 == a
                      else f"  ({name} > {_t(a)} starts at {first})")
        if _is_normal(dist):
            mu, sigma = float(dist.mean()), float(dist.std())
            for x in (v for v in (a, b) if v is not None):
                z = (x - mu) / sigma
                table = _half_away(z, Z_DECIMALS)
                print(f"  z = ({_t(x)} - {_t(mu)}) / {_t(sigma)} = {_fmt(z)};  table: "
                      f"Phi({table:.{Z_DECIMALS}f}) = {_stats.norm.cdf(table):.{PHI_DECIMALS}f}")
    return value


def p_at_least_one(p: float, n: int, show: bool = True) -> float:
    """P(at least one success in n independent trials) = 1 - (1 - p)^n (Ross 5.1; Devore 3.4). Session 11,
    notebook 10."""
    p = _require_probability("p", p)
    n = _whole("n", n, 1)
    none = (1.0 - p) ** n
    value = 1.0 if p == 1.0 else -math.expm1(n * math.log1p(-p))     # exact also for a tiny p
    if show:
        print(f"  1 - (1 - {_fmt(p)})^{n} = 1 - {_fmt(1.0 - p)}^{n} = 1 - {_fmt(none)} = {_fmt(value)}")
    return value


def attempts_needed(p: float, target: float, show: bool = True) -> int:
    """The smallest n with 1 - (1 - p)^n >= target: the attempts needed for a target probability of at least
    one success. The closed form ceil(ln(1 - target) / ln(1 - p)) can be one too large in floating point
    (p = 0.1, target 1 - 0.9^4), so it is corrected by checking n - 1 and n exactly (the geometric
    distribution: Ross's Chapter 5 problems; Devore 3.5). Session 11, notebook 10.
    """
    p = _positive_probability("p", p)
    target = _require_probability("target", target)
    if p < 1.0 and math.log1p(-p) == 0.0:
        raise StatlibError(f"p = {p:g} is too small: no number of attempts can be computed")
    if target in (0.0, 1.0):
        raise StatlibError("the target must be strictly between 0 and 1 (no number of attempts makes it 1)")
    if p == 1.0:
        n = 1
    else:
        n = max(1, math.ceil(math.log1p(-target) / math.log1p(-p)))
        if 1.0 - p < 1.0:              # p not below the rounding of 1: the exact check of n - 1 and n
            while n > 1 and 1.0 - (1.0 - p) ** (n - 1) >= target:
                n -= 1
            while 1.0 - (1.0 - p) ** n < target:
                n += 1
    if show:
        before = f"{n - 1} give {_fmt(1.0 - (1.0 - p) ** (n - 1))}, " if n > 1 else ""
        print(f"  smallest n with 1 - (1 - {_fmt(p)})^n >= {_fmt(target)}: n = {n} "
              f"({before}{n} give {_fmt(1.0 - (1.0 - p) ** n)})")
    return n


def expected_counts(values, counts, dist, pool_from: int | None = None, show: bool = True) -> pd.DataFrame:
    """Observed counts against the expected counts n P(X = k) of a model (n = the total count), the last
    class "pool_from or more" taking the whole upper tail n P(X >= pool_from), so the expected counts add to
    n (Ross 5.2; Devore 3.6; the chi-square test of Session 26 uses the same table). ``values`` must start
    at the lowest value of the distribution; a value missing between them (a class nobody observed) is put
    in with the count 0 and said, so no class is dropped (mathematics review M5, code review C2).
    Default pool_from: the largest value; a pool_from beyond it is refused. Returns a DataFrame with the
    columns observed and expected (no total row); the expected counts add to n (asserted). Session 12,
    notebook 10 (later 18).
    """
    if not _is_discrete(dist):
        raise StatlibError("dist must be a discrete distribution, for example sl.poisson(3.87)")
    k = _numbers(values, "values")
    if not np.all(k == np.round(k)):
        raise StatlibError("values must be whole numbers (the counts 0, 1, 2, ...)")
    observed = _numbers(counts, "counts")
    if observed.size != k.size:
        raise StatlibError(f"one count per value: {k.size} values, {observed.size} counts")
    if np.any(observed < 0) or not np.all(observed == np.round(observed)):
        raise StatlibError("counts must be whole numbers, 0 or more")
    if np.unique(k).size != k.size:
        raise StatlibError("a value is repeated: list each value once, with its count")
    order = np.argsort(k)
    k, observed = k[order].astype(int), observed[order]
    if float(dist.cdf(k[0] - 1)) > PROBABILITY_TOLERANCE:
        raise StatlibError(f"the model can give values below {k[0]}: start the values at the lowest one")
    top = int(k[-1]) if pool_from is None else _whole("pool_from", pool_from, int(k[0]) + 1, int(k[-1]))
    missing = sorted(set(range(int(k[0]), top)) - set(k.tolist()))
    total = float(observed.sum())
    labels, obs, exp = [], [], []
    for value in range(int(k[0]), top):
        labels.append(str(value))
        obs.append(float(observed[k == value].sum()))
        exp.append(total * float(dist.pmf(value)))
    labels.append(f"{top} {MORE}")
    obs.append(float(observed[k >= top].sum()))
    exp.append(total * float(dist.sf(top - 1)))
    if abs(sum(exp) - total) > PROBABILITY_TOLERANCE * max(total, 1.0):
        raise StatlibError(f"the expected counts add to {sum(exp):g}, not to n = {total:g}: the model does "
                           f"not cover the values from {k[0]} on")
    table = pd.DataFrame({"observed": obs, "expected": exp}, index=labels)
    table.index.name = "value"
    if show:
        shown = table.copy()
        shown.loc[TOTAL] = [shown["observed"].sum(), shown["expected"].sum()]
        if len(shown) > MAX_TABLE_ROWS:
            print(shown.head(MAX_TABLE_ROWS).to_string(float_format=_t))
            print(f"  ... and {len(shown) - MAX_TABLE_ROWS} more rows")
        else:
            print(shown.to_string(float_format=_t))
        print(f"  expected = {_fmt(total)} x P(X = k); the class '{top} {MORE}' takes "
              f"{_fmt(total)} x P(X >= {top})")
        if missing:
            print(f"  values with no count in the data, put in with 0: {', '.join(str(v) for v in missing)}")
    return table


def cep(sigma: float, share: float = MEDIAN_SHARE, show: bool = True) -> float:
    """The radius that holds ``share`` of the points of a circular normal error (independent east and north
    errors N(0, sigma^2)): sigma sqrt(-2 ln(1 - share)). share 0.5: the CEP (circular error probable),
    sigma sqrt(2 ln 2) = 1.1774 sigma; 0.95: R95 = sigma sqrt(2 ln 20). Prints both (Ross 5.8.1: chi-square
    with 2 degrees of freedom is the exponential; Devore 5.2, the bivariate normal). Session 14 (seen),
    notebook 11."""
    sigma = _positive("sigma", sigma, " (the standard deviation per axis)")
    share = _require_probability("share", share)
    if share in (0.0, 1.0):
        raise StatlibError("share must be strictly between 0 and 1")

    def radius(q: float) -> float:
        return sigma * math.sqrt(-2.0 * math.log(1.0 - q))

    value = radius(share)
    if show:
        print(f"  CEP = sigma sqrt(2 ln 2) = {_fmt(radius(MEDIAN_SHARE))}  (half of the points within)")
        print(f"  R95 = sigma sqrt(2 ln 20) = {_fmt(radius(R95_SHARE))}  (95 per cent within)")
        if share not in (MEDIAN_SHARE, R95_SHARE):
            print(f"  radius holding {_fmt(share)}: {_fmt(value)}")
    return value


def within_radius(radius: float, sigma: float, show: bool = True) -> float:
    """P(R <= radius) = 1 - exp(-radius^2 / (2 sigma^2)) for the miss distance R of a circular normal error
    of SD sigma per axis (the Rayleigh distribution; Ross 5.8.1; Devore 5.2). Session 14 (seen),
    notebook 11."""
    sigma = _positive("sigma", sigma, " (the standard deviation per axis)")
    radius = _finite("radius", radius, "a distance, 0 or more")
    if radius < 0:
        raise StatlibError(f"radius must be 0 or positive, got {radius:g}")
    value = 1.0 - math.exp(-radius ** 2 / (2.0 * sigma ** 2))
    if show:
        print(f"  P(R <= {_fmt(radius)}) = 1 - exp(-{_fmt(radius)}^2 / (2 x {_fmt(sigma)}^2)) = "
              f"{_fmt(value)}")
    return value


# ---------------------------------------------------------------------------
# Sampling distributions, estimation, intervals and tests (Sessions 17-22, notebooks 12-15; Block 3)
# ---------------------------------------------------------------------------
ALTERNATIVES = (TWO_SIDED, GREATER, LESS)  # scipy's words for H1: mu is not mu0, mu > mu0, mu < mu0
NORMAL_RULE_COUNT = 10                  # the normal approximation: n p >= 10 and n (1 - p) >= 10 (Devore 4.3)
CONTINUITY = 0.5                        # the continuity correction: half a unit
DEFAULT_REPS = 10_000                   # coverage, mse_study, simulate_power
CLT_REPS = 2_000                        # clt_plot (a slider redraws it: fast in the browser)
GRID_POINTS = 1001                      # likelihood_grid
INTERVALS_SHOWN = 50                    # interval_plot
ESTIMATOR_NAMES = ("mean", "median", "trimmed", "s2", "var_n", "sd")
COVERAGE_METHODS = ("z", "t", "z with s", "proportion")
CRITICAL_NAMES = ("z", "t", "chi2", "F")  # F: Block 4 (Session 27), its df a pair (numerator, denominator)
TABLE_DECIMALS = 3                      # a critical value as the printed tables give it (1.960, 2.093)
STAT_DECIMALS = 4                       # z, t, chi-square and probabilities printed with four decimals
P_FLOOR = 1e-4                          # a p-value below it is printed "below 0.0001"
TABLE_Z = MappingProxyType({0.90: 1.645, 0.95: 1.96, 0.99: 2.576})   # z_(alpha/2) as the tables print it
POWER_CURVE_POINTS = 201                # power_curve: points of the curve
POWER_CURVE_SPAN = 4.0                  # power_curve: the true means mu0 +- 4 sigma / sqrt(n) by default
DIFFERENCES_SHOWN = 20                  # paired_t prints at most this many differences
MIN_SD_SAMPLE = 2                       # an SD needs at least two values


class GridMax(NamedTuple):
    best: float
    step: float
    value: float


class Interval(NamedTuple):
    estimate: float
    lower: float
    upper: float
    margin: float
    critical: float
    df: float | None
    conf: float


class VarianceInterval(NamedTuple):
    var_lower: float
    var_upper: float
    sd_lower: float
    sd_upper: float
    chi2_upper_tail: float
    chi2_lower_tail: float
    df: int
    conf: float


class Coverage(NamedTuple):
    share: float
    hits: int
    reps: int
    se: float


class TestResult(NamedTuple):
    """The result of a test of notebook 15. ``critical`` is the boundary of the rejection region on the side
    of H1, as a signed number (code review of Block 3, C8): "greater": the upper point (reject above it);
    "less": the lower point (reject below it: -1.645 for z at 0.05, the lower chi-square point for a
    variance); "two-sided": the upper point (z and t: reject when |statistic| is above it; a variance: above
    it, or below the lower point that the printout gives)."""
    statistic: float
    p_value: float
    critical: float
    reject: bool
    alternative: str
    df: float | None

    __test__ = False                    # a result, not a test: pytest must not collect it


# The result types of notebooks 16-21 (Block 4), here so that RESULT_FIELDS can name their fields
class LineFit(NamedTuple):
    """The least-squares line of notebook 16: y-hat = b0 + b1 x."""
    b0: float
    b1: float
    n: int
    xbar: float
    ybar: float
    sxx: float
    sxy: float
    syy: float
    sse: float
    s: float
    r2: float
    fitted: np.ndarray
    residuals: np.ndarray
    x: np.ndarray                       # the x values (corrections of 2026-11-28, code review C5)


class RegressionTable(NamedTuple):
    rows: pd.DataFrame
    f: float
    f_p: float
    df: int


class GofResult(NamedTuple):
    """A chi-square test of notebook 18. ``table``: for a goodness of fit the columns O, E and (O - E)^2/E;
    for independence the expected counts E (the same rows and columns as the data)."""
    statistic: float
    df: int
    p_value: float
    critical: float
    reject: bool
    table: pd.DataFrame


class AnovaResult(NamedTuple):
    sstr: float
    sse: float
    sst: float
    df_treatment: int
    df_error: int
    mstr: float
    mse: float
    f: float
    p_value: float
    critical: float
    reject: bool
    means: pd.Series


class ControlConstants(NamedTuple):
    n: int
    d2: float
    d3: float
    c4: float


class ChartResult(NamedTuple):
    """A control chart of notebook 20; the r_ fields belong to the second chart (R or s) of xbar_r_chart and
    xbar_s_chart (None for the p, np and c charts). ``signals``: the subgroup numbers (from 1) beyond the
    limits."""
    center: float
    lcl: float
    ucl: float
    r_center: float | None
    r_lcl: float | None
    r_ucl: float | None
    signals: list
    r_signals: list


class Capability(NamedTuple):
    cp: float
    cpk: float
    share_out: float


class Bootstrap(NamedTuple):
    estimate: float
    se: float
    lower: float
    upper: float
    replicates: np.ndarray


# The fields a student can type after a result of notebooks 12-15 (check names them: review B3), and
# of notebooks 16-21 (Block 4)
RESULT_FIELDS = MappingProxyType({
    GridMax: ("best", "step", "value"),
    Interval: ("lower", "upper", "margin", "estimate", "critical"),
    VarianceInterval: ("sd_lower", "sd_upper", "var_lower", "var_upper"),
    Coverage: ("share", "hits", "se"),
    TestResult: ("statistic", "p_value", "critical"),
    LineFit: ("b1", "b0", "r2", "s", "sxx", "sxy", "syy", "sse"),
    RegressionTable: ("rows", "f", "f_p"),
    GofResult: ("statistic", "p_value", "critical", "df"),
    AnovaResult: ("f", "p_value", "critical", "mstr", "mse", "sstr", "sse"),
    ControlConstants: ("d2", "d3", "c4"),
    ChartResult: ("ucl", "lcl", "center", "signals"),
    Capability: ("cp", "cpk", "share_out"),
    Bootstrap: ("se", "lower", "upper", "estimate"),
})
RESULT_FIELDS_TYPES = tuple(RESULT_FIELDS)


def _share(name: str, value, words: str) -> float:
    """A level (a confidence, alpha, a power): a number strictly between 0 and 1, refused in words; 95 for
    0.95 gets the advice "write 0.95"."""
    if isinstance(value, (str, bytes, bool, np.bool_)):
        raise StatlibError(f"{name} must be a number between 0 and 1 ({words}), got {value!r}")
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise StatlibError(f"{name} must be a number between 0 and 1 ({words}), got {value!r}") from None
    if not 0.0 < value < 1.0:
        advice = f": write {value / PERCENT:g}, not {value:g}" if 1.0 < value < PERCENT else ""
        raise StatlibError(f"{name} must be strictly between 0 and 1 ({words}){advice}; got {value:g}")
    return value


def _confidence(conf) -> float:
    return _share("conf", conf, "a confidence level is a share, such as 0.95")


def _level(alpha) -> float:
    return _share("alpha", alpha, "the significance level, such as 0.05")


def _alternative(alternative) -> str:
    if alternative not in ALTERNATIVES:
        raise StatlibError(f"alternative must be one of the words {', '.join(repr(a) for a in ALTERNATIVES)} "
                           f"(H1: mu is not mu_0, mu > mu_0, mu < mu_0), got {alternative!r}")
    return alternative


def _df(df) -> float:
    df = _finite("df (the degrees of freedom)", df)
    if df < 1:
        raise StatlibError(f"df (the degrees of freedom) must be at least 1, got {df:g}")
    return df


def _area(area) -> float:
    if isinstance(area, (str, bytes, bool, np.bool_)):
        raise StatlibError(f"area must be a number between 0 and 1, got {area!r}")
    area = _finite("area", area)
    if not 0.0 < area < 1.0:
        advice = (f" (a percentage? write {area / PERCENT:g})" if 1.0 < area < PERCENT else "")
        raise StatlibError(f"area is the upper-tail area, strictly between 0 and 1, such as 0.025 for a 95 % "
                           f"interval{advice}; got {area:g}")
    return area


def _sd_value(name: str, value) -> float:
    return _positive(name, value, f" ({name} is a standard deviation, not a variance: it must be positive)")


def _p_text(p: float) -> str:
    return f"below {P_FLOOR:g}" if p < P_FLOOR else f"{p:.{STAT_DECIMALS}f}"


def _decimals_of(margin: float) -> int:
    """Decimals that show a margin with PRINT_DIGITS significant digits (the ends of an interval too)."""
    if margin <= 0 or not math.isfinite(margin):
        return PRINT_DIGITS
    return max(0, PRINT_DIGITS - 1 - math.floor(math.log10(margin)))


def _round_up(raw: float) -> int:
    """The smallest whole number at least raw (a sample size): never rounded down; a raw value within
    WHOLE_TOLERANCE of a whole number IS that number (2400.9999999999995 is 2401, 25.000000000000004 is
    25)."""
    nearest = round(raw)
    if abs(raw - nearest) <= WHOLE_TOLERANCE * max(1.0, abs(raw)):
        return max(1, int(nearest))
    return math.ceil(raw)


def _level_words(conf: float) -> str:
    return f"{_fmt(conf * PERCENT)} %"


def _mean_and_sd(data, n, xbar, s, name: str = "s", need_sd: bool = True) -> tuple[int, float, float | None]:
    """n, x-bar and s from the data, or from the summary numbers typed (not both)."""
    if data is not None:
        if n is not None or xbar is not None or s is not None:
            names = f"n, xbar, {name}" if need_sd else "n, xbar"
            raise StatlibError(f"give the data, or the summary numbers {names}, not both")
        values = _sample(data, "data", MIN_SD_SAMPLE if need_sd else 1)
        return values.size, float(values.mean()), (float(values.std(ddof=1)) if need_sd else None)
    if n is None or xbar is None or (need_sd and s is None):
        raise StatlibError("give the data, or all the summary numbers: n, xbar" + (f" and {name}" if need_sd
                                                                                  else ""))
    n = _whole("n", n, MIN_SD_SAMPLE if need_sd else 1)
    xbar = _finite("xbar", xbar)
    sd = _sd_value(name, s) if need_sd else None
    return n, xbar, sd


def _upper(dist_name: str, area: float, df: float | None = None) -> float:
    if dist_name == "z":
        return float(_stats.norm.isf(area))
    if dist_name == "t":
        return float(_stats.t.isf(area, df))
    return float(_stats.chi2.isf(area, df))


def _critical_symbol(dist_name: str, area: float, df: float | None = None) -> str:
    if dist_name == "z":
        return f"z_{_fmt(area)}"
    symbol = "t" if dist_name == "t" else "chi-square"
    return f"{symbol}_({_fmt(area)}, {_fmt(df)})"


def _distribution_of(dist):
    """A frozen distribution with rvs, mean and std, or a StatlibError in words."""
    if not all(hasattr(dist, attribute) for attribute in ("rvs", "mean", "std")):
        raise StatlibError("dist must be a distribution, for example sl.poisson(10) or sl.normal(0, 1)")
    return dist


def _draws(dist, n: int, reps: int, seed, rng) -> np.ndarray:
    """reps samples of n from dist, as a (reps, n) array; refused above MAX_SIMULATIONS draws."""
    n = _whole("n", n, 1)
    reps = _whole("reps", reps, 1)
    if n * reps > MAX_SIMULATIONS:
        raise StatlibError(f"reps x n = {reps * n:,} draws is more than {MAX_SIMULATIONS:,}: a typing "
                           "mistake? Use fewer repetitions")
    generator = _rng(seed, rng)
    return np.asarray(dist.rvs(size=(reps, n), random_state=generator), dtype=float)


# --- Session 17, notebook 12: sampling distributions and the CLT -------------------------------------
def sample_means(dist, n: int, reps: int, seed: int | None = None, rng=None) -> np.ndarray:
    """``reps`` means of independent samples of n from a frozen distribution: a picture of the sampling
    distribution of X-bar, whose mean is mu and SD sigma/sqrt(n) (Ross 6.2-6.3; Devore 5.3-5.4: the
    central limit theorem). Seeded by ``seed`` or ``rng`` (never numpy's global state); at most
    MAX_SIMULATIONS draws in all. Session 17, notebook 12."""
    dist = _distribution_of(dist)
    return _draws(dist, n, reps, seed, rng).mean(axis=1)


def clt_plot(ax: Axes, dist, n: int, reps: int = CLT_REPS, seed: int | None = None, rng=None,
             unit: str = "") -> Axes:
    """A histogram (density) of ``reps`` simulated means of n, with the normal curve N(mu, sigma^2/n) of the
    central limit theorem drawn over it (Ross 6.3; Devore 5.4). Session 17, notebook 12."""
    dist = _distribution_of(dist)
    means = sample_means(dist, n, reps, seed=seed, rng=rng)
    mu, se = float(dist.mean()), float(dist.std()) / math.sqrt(n)
    ax.hist(means, bins=course_bins(means.size), density=True, edgecolor=BAR_EDGE,
            label=f"{means.size} simulated means of {n}")
    span = max(float(means.max()) - mu, mu - float(means.min()), se)
    grid = np.linspace(mu - span, mu + span, NORMAL_CURVE_POINTS)
    ax.plot(grid, _stats.norm.pdf(grid, mu, se), "--",
            label=f"CLT: N({_t(mu)}, {_fmt(se)}^2)")
    ax.set_xlabel(_with_unit("mean of the sample", f"[{unit}]" if unit else ""))
    ax.set_ylabel("density")
    ax.legend()
    return ax


def normal_approximation(n: int, p: float, a: float | None = None, b: float | None = None,
                         correction: bool = True, show: bool = True) -> float:
    """P(a < X <= b) for X ~ Bin(n, p) by the normal curve with mean n p and SD sqrt(n p (1 - p)) (the
    central limit theorem: X is a sum of n trials). With the continuity correction (the default) the
    endpoints are a + 0.5 and b + 0.5 (P(X <= b) by b + 0.5); without it, a and b. ``a=None``: P(X <= b);
    ``b=None``: P(X > a). The course's rule: good when n p >= 10 and n (1 - p) >= 10 (Devore 4.3; Ross 6.3
    asks n p (1 - p) >= 10); a warning is printed when it fails. The exact binomial is printed beside the
    result. Session 17, notebook 12."""
    n = _whole("n", n, 1)
    p = _require_probability("p", p)
    if p in (0.0, 1.0):
        raise StatlibError("p must be strictly between 0 and 1: with p = 0 or 1 nothing is random")
    if a is None and b is None:
        raise StatlibError("give a, b or both: normal_approximation(n, p, a, b) is P(a < X <= b)")
    a = None if a is None else _finite("a", a)
    b = None if b is None else _finite("b", b)
    if a is not None and b is not None and a > b:
        raise StatlibError(f"a must not exceed b in P(a < X <= b): a = {a:g}, b = {b:g}")
    for name, end in (("a", a), ("b", b)):
        if correction and end is not None and not float(end).is_integer():
            raise StatlibError(f"the continuity correction needs whole endpoints: {name} = {end:g}; X takes "
                               f"whole values, so write {name} = {math.floor(end)} or {name} = "
                               f"{math.ceil(end)} (P(X <= {math.floor(end)}) or P(X <= {math.ceil(end)})?)")
    mean, sd = n * p, math.sqrt(n * p * (1.0 - p))
    shift = CONTINUITY if correction else 0.0
    low = None if a is None else a + shift
    high = None if b is None else b + shift
    z_low = None if low is None else (low - mean) / sd
    z_high = None if high is None else (high - mean) / sd
    upper = 1.0 if z_high is None else float(_stats.norm.cdf(z_high))
    lower = 0.0 if z_low is None else float(_stats.norm.cdf(z_low))
    value = upper - lower
    binomial_x = _stats.binom(n, p)
    exact = ((1.0 if b is None else float(binomial_x.cdf(math.floor(b))))
             - (0.0 if a is None else float(binomial_x.cdf(math.floor(a)))))
    if show:
        print(f"  X ~ Bin({n}, {_fmt(p)}): mean n p = {_t(mean)}, SD sqrt(n p (1 - p)) = {_t(sd)}")
        rule = min(n * p, n * (1.0 - p))
        if rule >= NORMAL_RULE_COUNT:
            print(f"  the rule: n p = {_fmt(n * p)} and n (1 - p) = {_fmt(n * (1.0 - p))} are both at least "
                  f"{NORMAL_RULE_COUNT}")
        else:
            print(f"  WARNING: n p = {_fmt(n * p)} or n (1 - p) = {_fmt(n * (1.0 - p))} is below "
                  f"{NORMAL_RULE_COUNT}: the normal curve is a poor approximation here")
        words = "with the continuity correction (half a unit)" if correction else "without the correction"
        print(f"  {words}:")
        for end, z in ((low, z_low), (high, z_high)):
            if end is not None:
                print(f"    z = ({_t(end)} - {_t(mean)}) / {_t(sd)} = {z:.{STAT_DECIMALS}f}")
        what = (f"P(X <= {_t(b)})" if a is None else f"P(X > {_t(a)})" if b is None
                else f"P({_t(a)} < X <= {_t(b)})")
        print(f"  {what} is about {value:.{STAT_DECIMALS}f} (normal); exact binomial "
              f"{exact:.{STAT_DECIMALS}f}")
    return value


# --- Session 18, notebook 13: estimation -----------------------------------------------------------
def likelihood_grid(loglik, low: float, high: float, points: int = GRID_POINTS, ax: Axes | None = None,
                    show: bool = True) -> GridMax:
    """The log-likelihood l(theta) computed on a grid of ``points`` equally spaced values from low to high;
    the best grid value (the maximum likelihood estimate, to within one grid step) and the step are printed,
    and the curve is drawn on ``ax`` if one is given. No derivative is needed: the maximum is seen (Ross
    7.2; Devore 6.2). A maximum at an end of the grid is said: widen the grid. Session 18, notebook 13."""
    if not callable(loglik):
        raise StatlibError("loglik must be a function of the parameter, for example "
                           "lambda lam: n * np.log(lam) - lam * t.sum()")
    low, high = _finite("low", low), _finite("high", high)
    if not low < high:
        raise StatlibError(f"the grid needs low < high, got low = {low:g}, high = {high:g}")
    points = _whole("points", points, 3, MAX_SIMULATIONS)
    grid = np.linspace(low, high, points)
    try:
        values = np.asarray(loglik(grid), dtype=float)
    except (TypeError, ValueError):
        values = np.array([])
    if values.shape != grid.shape:                       # a function of one number only: one at a time
        values = np.array([_loglik_at(loglik, float(x)) for x in grid])
    usable = np.where(np.isfinite(values), values, -np.inf)
    if not np.any(np.isfinite(usable)):
        raise StatlibError("loglik gives no finite value on the grid: is the grid inside the parameter's "
                           "range (a rate must be positive)?")
    index = int(np.argmax(usable))
    step = (high - low) / (points - 1)
    best, value = float(grid[index]), float(values[index])
    if show:
        print(f"  log-likelihood on {points} grid values from {_t(low)} to {_t(high)} (step {_fmt(step)}):")
        print(f"  largest at {_t(best)}: l = {_fmt(value)}")
        if index in (0, points - 1):
            print("  the largest value is at an END of the grid: the maximum may lie outside it; widen the "
                  "grid")
    if ax is not None:
        ax.plot(grid, usable, label="log-likelihood l")
        ax.axvline(best, color="C3", linestyle="--", label=f"largest on the grid: {_t(best)}")
        ax.set_xlabel("parameter")
        ax.set_ylabel("log-likelihood")
        ax.legend()
    return GridMax(best, step, value)


def _loglik_at(loglik, x: float) -> float:
    """l at one value of the parameter: a value outside the function's range (log of 0, a division by 0, an
    overflow) counts as -infinity, as a value that is not finite does; anything but one number is refused."""
    try:
        result = loglik(x)
    except (ValueError, ZeroDivisionError, OverflowError, FloatingPointError):
        return -math.inf
    try:
        result = np.asarray(result, dtype=float)
    except (TypeError, ValueError):
        raise StatlibError(f"loglik must give one number for one value of the parameter, got {result!r}") \
            from None
    if result.size != 1:
        raise StatlibError(f"loglik must give one number for one value of the parameter, got {result.size} "
                           "numbers")
    return float(result.reshape(()))


def _estimates(name_or_function, samples: np.ndarray) -> np.ndarray:
    """One estimate per row of samples, from an estimator's name (ESTIMATOR_NAMES) or a function."""
    if callable(name_or_function):
        values = [np.asarray(name_or_function(row), dtype=float) for row in samples]
        if any(value.size != 1 for value in values):
            raise StatlibError("an estimator must return one number per sample (for example x.mean() or "
                               "np.median(x)), not a list or an array")
        return np.array([float(value.reshape(())) for value in values])
    if name_or_function == "mean":
        return samples.mean(axis=1)
    if name_or_function == "median":
        return np.median(samples, axis=1)
    if name_or_function == "trimmed":
        return np.array([trimmed_mean(row) for row in samples])
    if name_or_function == "s2":
        return samples.var(axis=1, ddof=1)
    if name_or_function == "var_n":
        return samples.var(axis=1, ddof=0)
    if name_or_function == "sd":
        return samples.std(axis=1, ddof=1)
    raise StatlibError(f"unknown estimator {name_or_function!r}: use one of {', '.join(ESTIMATOR_NAMES)} "
                       "or a function of one sample")


def mse_study(estimators, dist, n: int, true_value: float, reps: int = DEFAULT_REPS, seed: int | None = None,
              rng=None, show: bool = True) -> pd.DataFrame:
    """Bias, variance and MSE of estimators, by simulation: ``reps`` samples of n from ``dist``; each
    estimator (a name of ESTIMATOR_NAMES - "mean", "median", "trimmed", "s2" (divisor n - 1), "var_n"
    (divisor n), "sd" - or a function of one sample) gives one estimate per sample. bias = mean of the
    estimates - true_value; variance = their variance over the samples (divisor reps); MSE = variance +
    bias^2, which equals the mean of (estimate - true_value)^2 (Ross 7.7, starred; Devore 6.1). A dict
    {label: estimator} or a list of names. Session 18, notebook 13."""
    dist = _distribution_of(dist)
    if isinstance(estimators, Mapping):
        items = list(estimators.items())
    elif isinstance(estimators, (list, tuple)):
        items = [(str(e) if not callable(e) else getattr(e, "__name__", "f"), e) for e in estimators]
    else:
        raise StatlibError("estimators must be a dict {label: name or function} or a list of names, for "
                           "example {\"s^2\": \"s2\", \"divisor n\": \"var_n\"}")
    if not items:
        raise StatlibError("give at least one estimator")
    labels = [str(label) for label, _ in items]
    twice = sorted({label for label in labels if labels.count(label) > 1})
    if twice:
        raise StatlibError(f"two estimators have the same label {twice[0]!r}: give a dict {{label: name or "
                           "function} with a different label for each")
    for label, estimator in items:
        if not callable(estimator) and estimator not in ESTIMATOR_NAMES:
            raise StatlibError(f"unknown estimator {estimator!r} ({label}): use one of "
                               f"{', '.join(ESTIMATOR_NAMES)} or a function of one sample")
    n = _whole("n", n, MIN_SD_SAMPLE)
    true_value = _finite("true_value", true_value)
    samples = _draws(dist, n, reps, seed, rng)
    rows = {}
    for label, estimator in items:
        values = _estimates(estimator, samples)
        bias = float(values.mean()) - true_value
        variance = float(values.var())
        rows[str(label)] = {"mean": float(values.mean()), "bias": bias, "variance": variance,
                            "MSE": variance + bias ** 2}
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "estimator"
    if show:
        print(f"  {samples.shape[0]} simulated samples of {n}; true value {_fmt(true_value)}")
        print(table.to_string(float_format=_fmt))
        print("  MSE = variance + bias^2")
    return table


# --- Sessions 19-20, notebook 14: confidence intervals ----------------------------------------------
def critical(dist_name: str, area: float, df: float | None = None) -> float:
    """The UPPER-tail critical value: the point with ``area`` above it, as the printed tables give it (Devore
    A.3 for z, A.5 for t, A.7 for chi-square, A.9 for F; Ross 5.5, 5.8: z_alpha, t_(alpha, n),
    chi-square_(alpha, n), F_(alpha, n, m)). ``dist_name``: "z", "t" (needs df), "chi2" (needs df) or "F"
    (Block 4, Session 27: df a pair (numerator, denominator)). critical("t", 0.025, df=13) is t_(0.025,
    13) = 2.160; critical("F", 0.05, df=(2, 9)) is F_(0.05, 2, 9) = 4.256. Sessions 19-22 and 27, notebooks
    14-15 and 19."""
    if dist_name not in CRITICAL_NAMES:
        raise StatlibError(f"dist_name must be one of {', '.join(repr(d) for d in CRITICAL_NAMES)}, got "
                           f"{dist_name!r}")
    area = _area(area)
    if dist_name == "z":
        if df is not None:
            raise StatlibError("z has no degrees of freedom: critical(\"z\", area)")
        return _upper("z", area)
    if df is None:
        raise StatlibError(f"{dist_name} needs its degrees of freedom: critical(\"{dist_name}\", {area:g}, "
                           "df=...)")
    if dist_name == "F":
        try:                                    # a ragged df such as ((1, 2), 3): numpy cannot shape it
            pair = not isinstance(df, (str, bytes)) and np.ndim(df) == 1 and len(df) == 2
        except (TypeError, ValueError):
            pair = False
        if not pair:
            raise StatlibError(f"F has two degrees of freedom, (numerator, denominator): critical(\"F\", "
                               f"{area:g}, df=(2, 9)); got df={df!r}")
        return float(_stats.f.isf(area, _df(df[0]), _df(df[1])))
    return _upper(dist_name, area, _df(df))


def t_dist(df: float):
    """The t distribution with df degrees of freedom: the distribution of (X-bar - mu)/(S/sqrt(n)) for a
    normal sample, with df = n - 1 (Ross 5.8.3, 6.5; Devore 7.3). A frozen scipy distribution. Sessions
    19-22, notebooks 14-15."""
    return _stats.t(_df(df))


def chi2_dist(df: float):
    """The chi-square distribution with df degrees of freedom: (n - 1) S^2 / sigma^2 for a normal sample has
    df = n - 1 (Ross 5.8.1, 6.5.2; Devore 7.4). A frozen scipy distribution. Sessions 20-22, notebooks
    14-15."""
    return _stats.chi2(_df(df))


def _print_interval(title: str, lines: list[str], estimate: float, margin: float, lower: float, upper: float,
                    conf: float, unit: str) -> None:
    decimals = _decimals_of(margin)
    print(f"  {title}")
    for line in lines:
        print(f"  {line}")
    ends = _with_unit(f"[{lower:.{decimals}f}, {upper:.{decimals}f}]", unit)
    print(f"  {_level_words(conf)} interval: {ends}  (estimate {estimate:.{decimals}f} +- "
          f"{margin:.{decimals}f})")


def z_interval(data: ArrayLike | None = None, *, n: int | None = None, xbar: float | None = None,
               sigma: float, conf: float = DEFAULT_CONFIDENCE, unit: str = "", show: bool = True) -> Interval:
    """The interval x-bar +- z_(alpha/2) sigma/sqrt(n) for mu when sigma is KNOWN (alpha = 1 - conf;
    Ross 7.3; Devore 7.1). From the data or from the summary numbers n and xbar. Returns
    Interval(estimate, lower, upper, margin, critical, df=None, conf). Session 19, notebook 14."""
    conf = _confidence(conf)
    sigma = _sd_value("sigma", sigma)
    unit = _unit_from(data, unit)
    n, xbar, _ = _mean_and_sd(data, n, xbar, None, need_sd=False)
    area = (1.0 - conf) / 2.0
    z = _upper("z", area)
    margin = z * sigma / math.sqrt(n)
    if show:
        _print_interval("z interval (sigma known): x-bar +- z_(alpha/2) sigma / sqrt(n)",
                        [f"n = {n}, x-bar = {_t(xbar)}, sigma = {_fmt(sigma)}; "
                         f"{_critical_symbol('z', area)} = {z:.{TABLE_DECIMALS}f}",
                         f"margin = {z:.{TABLE_DECIMALS}f} x {_fmt(sigma)} / sqrt({n}) = {_fmt(margin)}"],
                        xbar, margin, xbar - margin, xbar + margin, conf, unit)
    return Interval(xbar, xbar - margin, xbar + margin, margin, z, None, conf)


def t_interval(data: ArrayLike | None = None, *, n: int | None = None, xbar: float | None = None,
               s: float | None = None, conf: float = DEFAULT_CONFIDENCE, unit: str = "",
               show: bool = True) -> Interval:
    """The interval x-bar +- t_(alpha/2, n-1) s/sqrt(n) for mu when sigma is UNKNOWN (a normal population;
    Ross 7.3.1; Devore 7.3). s with divisor n - 1. From the data or from n, xbar and s. Returns
    Interval(estimate, lower, upper, margin, critical, df = n - 1, conf). Session 19, notebook 14."""
    conf = _confidence(conf)
    unit = _unit_from(data, unit)
    n, xbar, s = _mean_and_sd(data, n, xbar, s)
    df = n - 1
    area = (1.0 - conf) / 2.0
    t = _upper("t", area, df)
    margin = t * s / math.sqrt(n)
    if show:
        _print_interval("t interval (sigma unknown): x-bar +- t_(alpha/2, n-1) s / sqrt(n)",
                        [f"n = {n}, x-bar = {_t(xbar)}, s = {_fmt(s)}; {_critical_symbol('t', area, df)} = "
                         f"{t:.{TABLE_DECIMALS}f}",
                         f"margin = {t:.{TABLE_DECIMALS}f} x {_fmt(s)} / sqrt({n}) = {_fmt(margin)}"],
                        xbar, margin, xbar - margin, xbar + margin, conf, unit)
    return Interval(xbar, xbar - margin, xbar + margin, margin, t, df, conf)


def _successes(successes, n) -> tuple[int, int]:
    n = _whole("n", n, 1)
    successes = _whole("successes", successes, 0)
    if successes > n:
        raise StatlibError(f"successes cannot exceed n: successes = {successes}, n = {n}")
    return successes, n


def _rule_lines(count_a: float, count_b: float, what: str) -> str:
    if min(count_a, count_b) >= NORMAL_RULE_COUNT:
        return (f"the rule: {what} = {_fmt(count_a)} and {_fmt(count_b)} are both at least "
                f"{NORMAL_RULE_COUNT}: the normal approximation is good")
    return (f"WARNING: {what} = {_fmt(count_a)} and {_fmt(count_b)}: one is below {NORMAL_RULE_COUNT}, the "
            "normal approximation is poor here (the true level differs from the one stated)")


def proportion_interval(successes: int, n: int, conf: float = DEFAULT_CONFIDENCE,
                        show: bool = True) -> Interval:
    """The interval p-hat +- z_(alpha/2) sqrt(p-hat (1 - p-hat)/n) for a proportion p (Ross 7.5; Devore 7.2
    gives it as the large-sample form of its score interval). Good when n p-hat >= 10 and n (1 - p-hat) >=
    10 (a warning otherwise). Returns Interval(estimate = p-hat, lower, upper, margin, critical, None,
    conf). Session 20, notebook 14."""
    conf = _confidence(conf)
    successes, n = _successes(successes, n)
    p_hat = successes / n
    area = (1.0 - conf) / 2.0
    z = _upper("z", area)
    se = math.sqrt(p_hat * (1.0 - p_hat) / n)
    margin = z * se
    if show:
        _print_interval("interval for a proportion: p-hat +- z_(alpha/2) sqrt(p-hat (1 - p-hat) / n)",
                        [f"p-hat = {successes}/{n} = {_fmt(p_hat)}; SE = sqrt({_fmt(p_hat)} x "
                         f"{_fmt(1.0 - p_hat)} / {n}) = {_fmt(se)}; {_critical_symbol('z', area)} = "
                         f"{z:.{TABLE_DECIMALS}f}",
                         f"margin = {z:.{TABLE_DECIMALS}f} x {_fmt(se)} = {_fmt(margin)}",
                         _rule_lines(n * p_hat, n * (1.0 - p_hat), "n p-hat and n (1 - p-hat)")],
                        p_hat, margin, p_hat - margin, p_hat + margin, conf, "")
        if p_hat - margin < 0.0 or p_hat + margin > 1.0:
            print("  an end lies outside [0, 1], where no share can be: the normal approximation fails here "
                  "(read that end as 0 or 1, and see the warning above)")
    return Interval(p_hat, p_hat - margin, p_hat + margin, margin, z, None, conf)


def variance_interval(data: ArrayLike | None = None, *, n: int | None = None, s: float | None = None,
                      conf: float = DEFAULT_CONFIDENCE, unit: str = "",
                      show: bool = True) -> VarianceInterval:
    """The interval for sigma^2 of a NORMAL population, (n - 1) s^2 / chi-square_(alpha/2, n-1) to (n - 1)
    s^2 / chi-square_(1-alpha/2, n-1), and for sigma its square roots (Ross 7.3.3; Devore 7.4). Not symmetric
    around s; it needs a normal population (heavy tails break it). From the data or from n and s. Returns
    VarianceInterval(var_lower, var_upper, sd_lower, sd_upper, chi2_upper_tail, chi2_lower_tail, df, conf).
    Session 20, notebook 14."""
    conf = _confidence(conf)
    unit = _unit_from(data, unit)
    if data is not None:
        if n is not None or s is not None:
            raise StatlibError("give the data, or the summary numbers n and s, not both")
        values = _sample(data, "data", MIN_SD_SAMPLE)
        n, s = values.size, float(values.std(ddof=1))
    else:
        if n is None or s is None:
            raise StatlibError("give the data, or both summary numbers: n and s")
        n = _whole("n", n, MIN_SD_SAMPLE)
        s = _sd_value("s", s)
    df = n - 1
    area = (1.0 - conf) / 2.0
    chi_upper = _upper("chi2", area, df)                 # the larger point: chi-square_(alpha/2, n-1)
    chi_lower = _upper("chi2", 1.0 - area, df)           # the smaller one: chi-square_(1-alpha/2, n-1)
    var_lower, var_upper = df * s ** 2 / chi_upper, df * s ** 2 / chi_lower
    sd_lower, sd_upper = math.sqrt(var_lower), math.sqrt(var_upper)
    if show:
        square = f"{unit}^2" if unit else ""
        print("  interval for sigma^2 (normal population): (n - 1) s^2 / chi-square_(alpha/2, n-1) to "
              "(n - 1) s^2 / chi-square_(1-alpha/2, n-1)")
        print(f"  n = {n}, s = {_fmt(s)}, s^2 = {_fmt(s ** 2)}; {_critical_symbol('chi2', area, df)} = "
              f"{chi_upper:.{TABLE_DECIMALS}f}, {_critical_symbol('chi2', 1.0 - area, df)} = "
              f"{chi_lower:.{TABLE_DECIMALS}f}")
        print(f"  {_level_words(conf)} interval for sigma^2: "
              f"{_with_unit(f'[{_fmt(var_lower)}, {_fmt(var_upper)}]', square)}")
        print(f"  {_level_words(conf)} interval for sigma: "
              f"{_with_unit(f'[{_fmt(sd_lower)}, {_fmt(sd_upper)}]', unit)}  (not symmetric around s)")
        print("  it needs a normal population: for heavy-tailed data it can be far off")
    return VarianceInterval(var_lower, var_upper, sd_lower, sd_upper, chi_upper, chi_lower, df, conf)


def _is_bernoulli(dist) -> bool:
    """sl.bernoulli(p), or a binomial with one trial."""
    name = getattr(getattr(dist, "dist", None), "name", "")
    if name == "bernoulli":
        return True
    args, kwds = getattr(dist, "args", ()), getattr(dist, "kwds", {})
    trials = kwds.get("n", args[0] if args else None)
    return name == "binom" and trials is not None and float(trials) == 1.0


def _simulated_intervals(method: str, dist, n: int, reps: int, conf: float, seed, rng):
    """Centres and margins of ``reps`` simulated intervals of one method, and the true value they aim at."""
    if method not in COVERAGE_METHODS:
        raise StatlibError(f"method must be one of {', '.join(repr(m) for m in COVERAGE_METHODS)}, got "
                           f"{method!r}")
    dist = _distribution_of(dist)
    conf = _confidence(conf)
    if method == "proportion" and not _is_bernoulli(dist):
        raise StatlibError("the method 'proportion' needs a Bernoulli distribution: sl.bernoulli(p) (or "
                           "sl.binomial(1, p))")
    minimum = 1 if method in ("z", "proportion") else MIN_SD_SAMPLE
    n = _whole("n", n, minimum)
    samples = _draws(dist, n, reps, seed, rng)
    area = (1.0 - conf) / 2.0
    centres = samples.mean(axis=1)
    mu = float(dist.mean())
    if method == "z":
        margins = np.full(centres.shape, _upper("z", area) * float(dist.std()) / math.sqrt(n))
    elif method == "t":
        margins = _upper("t", area, n - 1) * samples.std(axis=1, ddof=1) / math.sqrt(n)
    elif method == "z with s":
        margins = _upper("z", area) * samples.std(axis=1, ddof=1) / math.sqrt(n)
    else:
        margins = _upper("z", area) * np.sqrt(centres * (1.0 - centres) / n)
    return centres, margins, mu


def coverage(method: str, dist, n: int, reps: int = DEFAULT_REPS, conf: float = DEFAULT_CONFIDENCE,
             seed: int | None = None, rng=None, show: bool = True) -> Coverage:
    """The share of ``reps`` simulated intervals that contain the true mean: the meaning of "95 %
    confidence" (Ross 7.3; Devore 7.1). ``method``: "z" (sigma = dist.std(), known), "t", "z with s" (the
    mistake: z used with s), "proportion" (dist = sl.bernoulli(p)). Returns Coverage(share, hits, reps, se),
    se the binomial standard error of the share. Sessions 19-20, notebook 14."""
    centres, margins, mu = _simulated_intervals(method, dist, n, reps, conf, seed, rng)
    hits = int(np.sum(np.abs(centres - mu) <= margins))
    share = hits / centres.size
    se = math.sqrt(share * (1.0 - share) / centres.size)
    if show:
        print(f"  {centres.size} simulated '{method}' intervals from samples of {n}: {hits} contain the true "
              f"value {_t(mu)}")
        print(f"  coverage {share:.{STAT_DECIMALS}f} (simulation SE {se:.{STAT_DECIMALS}f}); stated level "
              f"{_fmt(conf)}")
    return Coverage(share, hits, centres.size, se)


def interval_plot(ax: Axes, method: str, dist, n: int, count: int = INTERVALS_SHOWN,
                  conf: float = DEFAULT_CONFIDENCE, seed: int | None = None, rng=None) -> Axes:
    """The first ``count`` simulated intervals of a method (as ``coverage``), one per line, the true value
    drawn; the intervals that miss it are drawn dashed and in another colour (Ross 7.3; Devore 7.1).
    Session 19, notebook 14."""
    centres, margins, mu = _simulated_intervals(method, dist, n, count, conf, seed, rng)
    misses = np.abs(centres - mu) > margins
    for row, (centre, margin, miss) in enumerate(zip(centres, margins, misses, strict=True), start=1):
        ax.plot([centre - margin, centre + margin], [row, row], LINE_STYLES[1] if miss else LINE_STYLES[0],
                color="C3" if miss else "C0", linewidth=HIGHLIGHT_WIDTH / 2 if miss else 1)
    ax.axvline(mu, color="black", linewidth=1)
    ax.set_xlabel(f"the intervals; the true value {_t(mu)} (vertical line)")
    ax.set_ylabel("sample")
    ax.set_title(f"{int(misses.sum())} of {centres.size} '{method}' intervals miss (dashed)")
    return ax


def _sample_size_lines(raw: float, n: int, table_raw: float | None) -> None:
    print(f"  n = {_fmt(raw)}, rounded UP: n = {n} (a sample size is never rounded down)")
    if table_raw is not None:
        print(f"  with the table's z: {_fmt(table_raw)}, rounded up: {_round_up(table_raw)}")


def sample_size_mean(sigma: float, margin: float, conf: float = DEFAULT_CONFIDENCE, show: bool = True) -> int:
    """The smallest n whose interval x-bar +- z_(alpha/2) sigma/sqrt(n) has a margin of at most ``margin``:
    n = (z_(alpha/2) sigma / margin)^2 rounded UP (Ross 7.3; Devore 7.1). The table form, with z = 1.96 for
    95 %, is printed too. Session 20, notebook 14."""
    conf = _confidence(conf)
    sigma = _sd_value("sigma", sigma)
    margin = _positive("margin", margin)
    z = _upper("z", (1.0 - conf) / 2.0)
    raw = (z * sigma / margin) ** 2
    n = _round_up(raw)
    if show:
        print(f"  n = (z_(alpha/2) sigma / margin)^2 = ({z:.{TABLE_DECIMALS}f} x {_fmt(sigma)} / "
              f"{_fmt(margin)})^2")
        table = TABLE_Z.get(conf)
        _sample_size_lines(raw, n, None if table is None else (table * sigma / margin) ** 2)
    return n


def sample_size_proportion(margin: float, conf: float = DEFAULT_CONFIDENCE, p: float = HALF,
                           show: bool = True) -> int:
    """The smallest n whose proportion interval has a margin of at most ``margin``: n = z_(alpha/2)^2 p (1 -
    p) / margin^2 rounded UP; p = 0.5 (the default) is the safe choice when nothing is known, since p (1 -
    p) is largest there (Ross 7.5; Devore 7.2). The table form, with z = 1.96 for 95 %, is printed too.
    Session 20, notebook 14."""
    conf = _confidence(conf)
    margin = _positive("margin", margin)
    p = _require_probability("p", p)
    if p in (0.0, 1.0):
        raise StatlibError(f"p must be strictly between 0 and 1 (p = {p:g}: nothing would vary); with no "
                           "idea of p use p = 0.5, the safe choice")
    z = _upper("z", (1.0 - conf) / 2.0)
    raw = z ** 2 * p * (1.0 - p) / margin ** 2
    n = _round_up(raw)
    if show:
        print(f"  n = z_(alpha/2)^2 p (1 - p) / margin^2 = {z:.{TABLE_DECIMALS}f}^2 x {_fmt(p)} x "
              f"{_fmt(1.0 - p)} / {_fmt(margin)}^2")
        table = TABLE_Z.get(conf)
        _sample_size_lines(raw, n, None if table is None else table ** 2 * p * (1.0 - p) / margin ** 2)
    return n


# --- Sessions 21-22, notebook 15: tests -------------------------------------------------------------
def _p_value(statistic: float, dist, alternative: str) -> float:
    if alternative == GREATER:
        return float(dist.sf(statistic))
    if alternative == LESS:
        return float(dist.cdf(statistic))
    return float(min(1.0, 2.0 * dist.sf(abs(statistic))))


def _tail_critical(dist_name: str, alpha: float, alternative: str, df: float | None = None) -> float:
    """The signed boundary of the rejection region on the side of H1 (TestResult.critical): the upper
    point for "greater" and "two-sided", minus the upper point for "less" (z and t are symmetric)."""
    area = alpha / 2.0 if alternative == TWO_SIDED else alpha
    point = _upper(dist_name, area, df)
    return -point if alternative == LESS else point


def _h1(parameter: str, null: float, alternative: str) -> str:
    sign = {TWO_SIDED: "is not", GREATER: ">", LESS: "<"}[alternative]
    return f"H0: {parameter} = {_t(null)}, H1: {parameter} {sign} {_t(null)} ({alternative})"


def _rejection_region(symbol: str, value: float, alternative: str) -> str:
    if alternative == TWO_SIDED:
        return f"|{symbol}| > {value:.{TABLE_DECIMALS}f}"
    return f"{symbol} {'>' if alternative == GREATER else '<'} {value:.{TABLE_DECIMALS}f}"


def _decide(p_value: float, alpha: float) -> bool:
    return bool(p_value <= alpha)


def _print_test(hypotheses: str, statistic_line: str, null_line: str, p_value: float, critical_line: str,
                reject: bool, alpha: float) -> None:
    print(f"  1. {hypotheses}")
    print(f"  2. {statistic_line}")
    print(f"  3. {null_line}")
    print(f"  4. p-value = {_p_text(p_value)}; {critical_line}")
    words = (f"{DECISION_REJECT} (the p-value is at most alpha)" if reject
             else f"{DECISION_KEEP} (the p-value is above alpha; this does not show that H0 is true)")
    print(f"  5. decision at alpha = {_fmt(alpha)}: {words}")


def z_test(data: ArrayLike | None = None, *, n: int | None = None, xbar: float | None = None, sigma: float,
           mu0: float, alternative: str = TWO_SIDED, alpha: float = DEFAULT_ALPHA, unit: str = "",
           show: bool = True) -> TestResult:
    """The z test of H0: mu = mu0 when sigma is KNOWN: z = (x-bar - mu0)/(sigma/sqrt(n)), N(0, 1) under H0
    (Ross 8.3.1; Devore 8.2). ``alternative``: "two-sided", "greater" (H1: mu > mu0) or "less". Prints the
    five steps; the decision in the course's words ("reject H0", "do not reject H0"). Returns
    TestResult(statistic, p_value, critical, reject, alternative, df=None). Session 21, notebook 15."""
    alternative = _alternative(alternative)
    alpha = _level(alpha)
    sigma = _sd_value("sigma", sigma)
    mu0 = _finite("mu0", mu0)
    unit = _unit_from(data, unit)
    n, xbar, _ = _mean_and_sd(data, n, xbar, None, need_sd=False)
    z = (xbar - mu0) / (sigma / math.sqrt(n))
    p_value = _p_value(z, _stats.norm, alternative)
    crit = _tail_critical("z", alpha, alternative)
    reject = _decide(p_value, alpha)
    if show:
        _print_test(_h1("mu", mu0, alternative),
                    f"z = (x-bar - mu_0) / (sigma / sqrt(n)) = ({_t(xbar)} - {_t(mu0)}) / "
                    f"({_fmt(sigma)} / sqrt({n})) = {z:.{STAT_DECIMALS}f}" + (f"  [{unit}]" if unit else ""),
                    "if H0 holds, z is N(0, 1)", p_value,
                    f"reject when {_rejection_region('z', crit, alternative)}", reject, alpha)
    return TestResult(z, p_value, crit, reject, alternative, None)


def t_test(data: ArrayLike | None = None, *, n: int | None = None, xbar: float | None = None,
           s: float | None = None, mu0: float, alternative: str = TWO_SIDED, alpha: float = DEFAULT_ALPHA,
           unit: str = "", show: bool = True) -> TestResult:
    """The t test of H0: mu = mu0 when sigma is unknown (a normal population): t = (x-bar - mu0)/(s/sqrt(n))
    on n - 1 degrees of freedom (Ross 8.3.2; Devore 8.2). The same steps and words as ``z_test``. Returns
    TestResult(statistic, p_value, critical, reject, alternative, df = n - 1). Session 22, notebook 15."""
    return _one_sample_t(data, n, xbar, s, mu0, alternative, alpha, unit, show, "mu")


def _one_sample_t(data, n, xbar, s, mu0, alternative, alpha, unit, show, parameter: str,
                  paired: bool = False) -> TestResult:
    alternative = _alternative(alternative)
    alpha = _level(alpha)
    mu0 = _finite("mu0", mu0)
    unit = _unit_from(data, unit)
    n, xbar, s = _mean_and_sd(data, n, xbar, s)
    if s == 0:
        words = (f"every difference is the same, d = {_fmt(xbar)}" if paired
                 else f"all the values are equal (x = {_fmt(xbar)})")
        raise StatlibError(f"{words}: s = 0, so the t statistic is not defined; check the data")
    df = n - 1
    mean_symbol, sd_symbol = ("d-bar", "s_d") if paired else ("x-bar", "s")
    t = (xbar - mu0) / (s / math.sqrt(n))
    p_value = _p_value(t, _stats.t(df), alternative)
    crit = _tail_critical("t", alpha, alternative, df)
    reject = _decide(p_value, alpha)
    if show:
        _print_test(_h1(parameter, mu0, alternative),
                    f"t = ({mean_symbol} - mu_0) / ({sd_symbol} / sqrt(n)) = ({_t(xbar)} - {_t(mu0)}) / "
                    f"({_fmt(s)} / sqrt({n})) = {t:.{STAT_DECIMALS}f}" + (f"  [{unit}]" if unit else ""),
                    f"if H0 holds, t has the t distribution with {df} degrees of freedom", p_value,
                    f"reject when {_rejection_region('t', crit, alternative)}", reject, alpha)
    return TestResult(t, p_value, crit, reject, alternative, df)


def proportion_test(successes: int, n: int, p0: float, alternative: str = TWO_SIDED,
                    alpha: float = DEFAULT_ALPHA, show: bool = True) -> TestResult:
    """The test of H0: p = p0 for a proportion: z = (p-hat - p0)/sqrt(p0 (1 - p0)/n), the standard error
    computed with p0 (the value H0 states; the interval uses p-hat), approximately N(0, 1) when n p0 >= 10
    and n (1 - p0) >= 10 (Ross 8.6; Devore 8.4). Returns TestResult(..., df=None). Session 22, notebook
    15."""
    alternative = _alternative(alternative)
    alpha = _level(alpha)
    successes, n = _successes(successes, n)
    p0 = _require_probability("p0", p0)
    if p0 in (0.0, 1.0):
        raise StatlibError(f"p0 must be strictly between 0 and 1, got {p0:g}")
    p_hat = successes / n
    se = math.sqrt(p0 * (1.0 - p0) / n)
    z = (p_hat - p0) / se
    p_value = _p_value(z, _stats.norm, alternative)
    crit = _tail_critical("z", alpha, alternative)
    reject = _decide(p_value, alpha)
    if show:
        _print_test(_h1("p", p0, alternative),
                    f"p-hat = {successes}/{n} = {_fmt(p_hat)}; z = (p-hat - p_0) / sqrt(p_0 (1 - p_0) / n) = "
                    f"({_fmt(p_hat)} - {_fmt(p0)}) / {_fmt(se)} = {z:.{STAT_DECIMALS}f}",
                    "if H0 holds, z is approximately N(0, 1); "
                    + _rule_lines(n * p0, n * (1.0 - p0), "n p_0 and n (1 - p_0)"), p_value,
                    f"reject when {_rejection_region('z', crit, alternative)}", reject, alpha)
    return TestResult(z, p_value, crit, reject, alternative, None)


def variance_test(data: ArrayLike | None = None, *, n: int | None = None, s: float | None = None,
                  sigma0: float, alternative: str = TWO_SIDED, alpha: float = DEFAULT_ALPHA,
                  show: bool = True) -> TestResult:
    """The chi-square test of H0: sigma = sigma0 for a NORMAL population: chi-square = (n - 1) s^2/sigma0^2
    on n - 1 degrees of freedom (Ross 8.5; Devore gives only the interval, 7.4). "greater" (H1: sigma >
    sigma0) is the acceptance test of a specification "at most sigma0". Returns TestResult(statistic,
    p_value, critical, reject, alternative, df); for a two-sided test ``critical`` is the upper point.
    Session 22, notebook 15."""
    alternative = _alternative(alternative)
    alpha = _level(alpha)
    sigma0 = _sd_value("sigma0", sigma0)
    if data is not None:
        if n is not None or s is not None:
            raise StatlibError("give the data, or the summary numbers n and s, not both")
        values = _sample(data, "data", MIN_SD_SAMPLE)
        n, s = values.size, float(values.std(ddof=1))
    else:
        if n is None or s is None:
            raise StatlibError("give the data, or both summary numbers: n and s")
        n = _whole("n", n, MIN_SD_SAMPLE)
        s = _sd_value("s", s)
    if s == 0:
        raise StatlibError("all the values are equal: s = 0, so the chi-square test of a spread says "
                           "nothing; check the data")
    df = n - 1
    chi = df * s ** 2 / sigma0 ** 2
    dist = _stats.chi2(df)
    if alternative == GREATER:
        p_value = float(dist.sf(chi))
    elif alternative == LESS:
        p_value = float(dist.cdf(chi))
    else:
        p_value = float(min(1.0, 2.0 * min(dist.sf(chi), dist.cdf(chi))))
    upper_area = alpha / 2.0 if alternative == TWO_SIDED else alpha
    crit_high, crit_low = _upper("chi2", upper_area, df), _upper("chi2", 1.0 - upper_area, df)
    reject = _decide(p_value, alpha)
    if show:
        if alternative == GREATER:
            region = f"reject when chi-square > {crit_high:.{TABLE_DECIMALS}f}"
        elif alternative == LESS:
            region = f"reject when chi-square < {crit_low:.{TABLE_DECIMALS}f}"
        else:
            region = (f"reject when chi-square < {crit_low:.{TABLE_DECIMALS}f} or > "
                      f"{crit_high:.{TABLE_DECIMALS}f}")
        _print_test(_h1("sigma", sigma0, alternative),
                    f"chi-square = (n - 1) s^2 / sigma_0^2 = {df} x {_fmt(s)}^2 / {_fmt(sigma0)}^2 = "
                    f"{chi:.{STAT_DECIMALS}f}",
                    f"if H0 holds (and the population is normal), chi-square has {df} degrees of freedom",
                    p_value, region, reject, alpha)
        print("  it needs a normal population: for heavy-tailed data the p-value can be far off")
    return TestResult(chi, p_value, crit_low if alternative == LESS else crit_high, reject, alternative, df)


def _power(k: float, alpha: float, alternative: str) -> float:
    """The power of the z test when the true mean is k standard errors from mu0 (k = (mu1 - mu0) sqrt(n) /
    sigma): two-sided, BOTH tails, Phi(k - z_(alpha/2)) + Phi(-k - z_(alpha/2))."""
    if alternative == GREATER:
        return float(_stats.norm.cdf(k - _upper("z", alpha)))
    if alternative == LESS:
        return float(_stats.norm.cdf(-k - _upper("z", alpha)))
    z = _upper("z", alpha / 2.0)
    return float(_stats.norm.cdf(k - z) + _stats.norm.cdf(-k - z))


def power_z(mu1: float, *, mu0: float, sigma: float, n: int, alpha: float = DEFAULT_ALPHA,
            alternative: str = TWO_SIDED, show: bool = True) -> float:
    """The power of the z test (the probability of rejecting H0: mu = mu0) when the true mean is mu1:
    1 - beta(mu1), with both tails for a two-sided test: Phi(k - z_(alpha/2)) + Phi(-k - z_(alpha/2)),
    k = (mu1 - mu0) sqrt(n)/sigma (Ross 8.3.1, the OC curve; Devore 8.2). At mu1 = mu0 it equals alpha.
    Session 22, notebook 15."""
    alternative = _alternative(alternative)
    alpha = _level(alpha)
    mu1, mu0 = _finite("mu1", mu1), _finite("mu0", mu0)
    sigma = _sd_value("sigma", sigma)
    n = _whole("n", n, 1)
    k = (mu1 - mu0) * math.sqrt(n) / sigma
    value = _power(k, alpha, alternative)
    if show:
        print(f"  k = (mu_1 - mu_0) sqrt(n) / sigma = ({_t(mu1)} - {_t(mu0)}) sqrt({n}) / {_fmt(sigma)} = "
              f"{k:.{STAT_DECIMALS}f}")
        if alternative == TWO_SIDED:
            z = _upper("z", alpha / 2.0)
            print(f"  power = Phi(k - {z:.{TABLE_DECIMALS}f}) + Phi(-k - {z:.{TABLE_DECIMALS}f}) = "
                  f"{value:.{STAT_DECIMALS}f}  (both tails)")
        else:
            sign = "" if alternative == GREATER else "-"
            print(f"  power = Phi({sign}k - {_upper('z', alpha):.{TABLE_DECIMALS}f}) = "
                  f"{value:.{STAT_DECIMALS}f}")
        print(f"  beta = 1 - power = {1.0 - value:.{STAT_DECIMALS}f} (the chance of a type II error)")
    return value


def power_curve(ax: Axes, *, mu0: float, sigma: float, n: int, alpha: float = DEFAULT_ALPHA,
                alternative: str = TWO_SIDED, mu_values: ArrayLike | None = None) -> Axes:
    """The power of the z test against the true mean (Ross 8.3.1 draws 1 - power, the OC curve; Devore 8.2);
    the level alpha is drawn as a horizontal line (the power at mu0). By default the true means mu0 +- 4
    sigma/sqrt(n). Session 22, notebook 15."""
    alternative = _alternative(alternative)
    alpha = _level(alpha)
    mu0 = _finite("mu0", mu0)
    sigma = _sd_value("sigma", sigma)
    n = _whole("n", n, 1)
    se = sigma / math.sqrt(n)
    grid = (np.linspace(mu0 - POWER_CURVE_SPAN * se, mu0 + POWER_CURVE_SPAN * se, POWER_CURVE_POINTS)
            if mu_values is None else _sample(mu_values, "mu_values", MIN_SD_SAMPLE))
    powers = np.array([_power((mu - mu0) / se, alpha, alternative) for mu in grid])
    ax.plot(grid, powers, label=f"power, n = {n}")
    ax.axhline(alpha, color="black", linewidth=1, linestyle=":", label=f"alpha = {_fmt(alpha)}")
    ax.set_xlabel("true mean mu")
    ax.set_ylabel("power = P(reject H0)")
    ax.set_ylim(0, 1)
    ax.legend()
    return ax


def simulate_power(mu1: float, *, mu0: float, sigma: float, n: int, alpha: float = DEFAULT_ALPHA,
                   alternative: str = TWO_SIDED, reps: int = DEFAULT_REPS, seed: int | None = None, rng=None,
                   show: bool = True) -> float:
    """The power of the z test by simulation: ``reps`` normal samples of n with mean mu1 and SD sigma, each
    tested; the share rejected (Ross 8.3.1; Devore 8.2). Near ``power_z``. Session 22, notebook 15."""
    alternative = _alternative(alternative)
    alpha = _level(alpha)
    mu1, mu0 = _finite("mu1", mu1), _finite("mu0", mu0)
    sigma = _sd_value("sigma", sigma)
    samples = _draws(_stats.norm(mu1, sigma), n, reps, seed, rng)
    n = samples.shape[1]
    z = (samples.mean(axis=1) - mu0) / (sigma / math.sqrt(n))
    p_values = _p_values(z, alternative)
    share = float(np.mean(p_values <= alpha))
    if show:
        se = math.sqrt(share * (1.0 - share) / z.size)
        print(f"  {z.size} simulated samples of {n} with true mean {_t(mu1)}: H0 rejected in "
              f"{int(np.sum(p_values <= alpha))} (share {share:.{STAT_DECIMALS}f}, simulation SE "
              f"{se:.{STAT_DECIMALS}f})")
    return share


def _p_values(z: np.ndarray, alternative: str) -> np.ndarray:
    if alternative == GREATER:
        return _stats.norm.sf(z)
    if alternative == LESS:
        return _stats.norm.cdf(z)
    return np.minimum(1.0, 2.0 * _stats.norm.sf(np.abs(z)))


def sample_size_power(delta: float, *, sigma: float, alpha: float = DEFAULT_ALPHA, power: float,
                      alternative: str = TWO_SIDED, show: bool = True) -> int:
    """The smallest n for which the z test detects a shift ``delta`` of the mean with the given power:
    n = ((z_(alpha/2) + z_beta) sigma / delta)^2 rounded UP, beta = 1 - power (z_alpha for a one-sided
    test). For a two-sided test the far tail is ignored (it adds almost nothing), as Ross 8.3.1 and Devore
    8.2 do. Session 22, notebook 15."""
    alternative = _alternative(alternative)
    alpha = _level(alpha)
    power = _share("power", power, "a probability, such as 0.90")
    if power <= alpha:
        raise StatlibError(f"power = {power:g} is not above alpha = {alpha:g}: a test rejects with "
                           "probability alpha even when nothing has changed, so ask for a power above it "
                           "(such as 0.90)")
    delta = _finite("delta", delta)
    if delta == 0:
        raise StatlibError("delta, the shift to detect, must not be 0")
    if (alternative == GREATER and delta < 0) or (alternative == LESS and delta > 0):
        raise StatlibError(f"delta = {delta:g} goes the other way from H1 ({alternative}): a one-sided test "
                           "cannot detect a shift on the other side; check the sign of delta or the "
                           "alternative")
    sigma = _sd_value("sigma", sigma)
    z_alpha = _upper("z", alpha / 2.0 if alternative == TWO_SIDED else alpha)
    z_beta = _upper("z", 1.0 - power)
    raw = ((z_alpha + z_beta) * sigma / abs(delta)) ** 2
    n = _round_up(raw)
    if show:
        name = "z_(alpha/2)" if alternative == TWO_SIDED else "z_alpha"
        print(f"  n = (({name} + z_beta) sigma / delta)^2 = (({z_alpha:.{STAT_DECIMALS}f} + "
              f"{z_beta:.{STAT_DECIMALS}f}) x {_fmt(sigma)} / {_fmt(abs(delta))})^2")
        _sample_size_lines(raw, n, None)
        if alternative == TWO_SIDED:
            print("  (the far tail of the two-sided test is ignored: it adds almost nothing to the power)")
    return n


def _two_samples(x, y) -> tuple[np.ndarray, np.ndarray]:
    return _sample(x, "x", MIN_SD_SAMPLE), _sample(y, "y", MIN_SD_SAMPLE)


def two_sample_t(x: ArrayLike, y: ArrayLike, *, pooled: bool = False, alternative: str = TWO_SIDED,
                 alpha: float = DEFAULT_ALPHA, conf: float = DEFAULT_CONFIDENCE,
                 show: bool = True) -> TestResult:
    """The t test of H0: mu_x = mu_y for two INDEPENDENT samples. By default Welch's statistic, t = (x-bar -
    y-bar)/sqrt(s_x^2/n + s_y^2/m), with Welch's degrees of freedom (Devore 9.2, who rounds them DOWN for
    the table: printed beside them); ``pooled=True``: the pooled t on n + m - 2 degrees of freedom (equal
    variances). Ross 8.4.3 uses a large-sample normal statistic when the variances differ. The interval
    for mu_x - mu_y is printed. Session 22 (seen), notebook 15."""
    alternative = _alternative(alternative)
    alpha = _level(alpha)
    conf = _confidence(conf)
    a, b = _two_samples(x, y)
    n, m = a.size, b.size
    va, vb = float(a.var(ddof=1)), float(b.var(ddof=1))
    if va == 0 and vb == 0:
        raise StatlibError("both samples have s = 0 (the values of each are all equal): the t statistic is "
                           "not defined; check the data")
    difference = float(a.mean() - b.mean())
    if pooled:
        df = float(n + m - 2)
        pooled_var = ((n - 1) * va + (m - 1) * vb) / df
        se = math.sqrt(pooled_var * (1.0 / n + 1.0 / m))
    else:
        se = math.sqrt(va / n + vb / m)
        df = (va / n + vb / m) ** 2 / ((va / n) ** 2 / (n - 1) + (vb / m) ** 2 / (m - 1))
    t = difference / se
    p_value = _p_value(t, _stats.t(df), alternative)
    crit = _tail_critical("t", alpha, alternative, df)
    reject = _decide(p_value, alpha)
    if show:
        kind = "pooled (equal variances)" if pooled else "Welch (unequal variances)"
        df_words = (f"{_fmt(df)} degrees of freedom" if pooled else
                    f"{df:.{STAT_DECIMALS}f} degrees of freedom (Welch; rounded down for a table: "
                    f"{math.floor(df)})")
        _print_test(_h1("mu_x - mu_y", 0.0, alternative),
                    f"two independent samples, {kind}: x-bar - y-bar = {_fmt(difference)}, SE = {_fmt(se)}, "
                    f"t = {t:.{STAT_DECIMALS}f}",
                    f"if H0 holds, t has (about) the t distribution with {df_words}", p_value,
                    f"reject when {_rejection_region('t', crit, alternative)}", reject, alpha)
        half = _upper("t", (1.0 - conf) / 2.0, df) * se
        decimals = _decimals_of(half)
        print(f"  {_level_words(conf)} interval for mu_x - mu_y: [{difference - half:.{decimals}f}, "
              f"{difference + half:.{decimals}f}]")
    return TestResult(t, p_value, crit, reject, alternative, df)


def paired_t(x: ArrayLike, y: ArrayLike, *, alternative: str = TWO_SIDED, alpha: float = DEFAULT_ALPHA,
             conf: float = DEFAULT_CONFIDENCE, show: bool = True) -> TestResult:
    """The paired t test: the differences d = x - y of PAIRED measurements (the same unit measured twice)
    are one sample, tested with H0: mu_d = 0 by the one-sample t on n - 1 degrees of freedom (Ross 8.4.4;
    Devore 9.3). The differences are printed first; then the steps and the interval for mu_d. Session 22
    (seen), notebook 15."""
    alternative = _alternative(alternative)
    alpha = _level(alpha)
    conf = _confidence(conf)
    a, b = _two_samples(x, y)
    if a.size != b.size:
        raise StatlibError(f"paired data: x and y must have the same length, got {a.size} and {b.size}")
    d = a - b
    if show:
        shown = ", ".join(_fmt(v) for v in d[:DIFFERENCES_SHOWN])
        more = f", ... ({d.size} in all)" if d.size > DIFFERENCES_SHOWN else ""
        print(f"  the {d.size} differences d = x - y: {shown}{more}")
        print(f"  mean of d = {_fmt(d.mean())}, SD of d = {_fmt(d.std(ddof=1))}")
    result = _one_sample_t(d, None, None, None, 0.0, alternative, alpha, "", show, "mu_d", paired=True)
    if show:
        interval = t_interval(d, conf=conf, show=False)
        decimals = _decimals_of(interval.margin)
        print(f"  {_level_words(conf)} interval for mu_d: [{interval.lower:.{decimals}f}, "
              f"{interval.upper:.{decimals}f}]")
    return result


# ---------------------------------------------------------------------------
# Regression, correlation, chi-square, ANOVA, control charts, the bootstrap (Sessions 23-30, notebooks
# 16-21; Block 4 of the notebooks)
# ---------------------------------------------------------------------------
MIN_LINE_POINTS = 3                     # a line through 2 points leaves no residual: s is not defined
RESIDUALS_SHOWN = 20                    # fit_line prints at most this many residuals
LINE_TERMS = 2                          # b0 and b1: the residual SD has n - 2 degrees of freedom
SE_DIGITS = 2                           # regression_table: an estimate shows 2 significant digits of its SE
PERFECT_FIT = 1e-12                     # SSE below this share of Syy: every point on the line (rounding only)
PREDICT_KINDS = ("mean", "new")         # predict: the mean response, or one new reading
MIN_GROUPS = 2                          # anova_oneway: at least two groups
SD_RATIO_RULE = 2.0                     # anova_oneway: largest / smallest SD at most about 2 (rule of thumb)
RUN_LENGTH = 8                          # run_rules: eight successive points on one side (Devore 16.2, rule 3)
CONSTANT_SIZES = range(2, 11)           # control_constants: subgroups of 2 to 10
CONSTANT_DECIMALS = 4                   # d2, d3, c4 printed to four decimals (the course's table: three)
RANGE_GRID = (-8.0, 8.0, 801)           # the integration grid of d2 and d3 (standard normal x)
RANGE_W_GRID = (0.0, 12.0, 601)         # the range w of n standard normals (its CDF integrated)
BOOTSTRAP_PERCENT = (PERCENT * (1 - DEFAULT_CONFIDENCE) / 2, PERCENT * (1 + DEFAULT_CONFIDENCE) / 2)
PER_MILLION = 1e6                       # capability: the share out of specification per million items
LAMBDA_NAME = "<lambda>"                # bootstrap prints "the statistic" for a function without a name
BOOTSTRAP_BINS = 60                     # bootstrap_plot: classes of the histogram (the gaps of a median)
CHART_SIGNAL_COLOR = "C3"
FEWER = "or fewer"                      # pool_cells: the pooled lower class, "1 or fewer"
ID_COLUMN_WORDS = ("subgroup", "sample")   # a DataFrame column named so holds numbers of subgroups, not data
PHASE_LINE_STYLE = ":"


# --- Sessions 23-24, notebook 16: simple linear regression ------------------------------------------
def _pairs(x, y, minimum: int = MIN_LINE_POINTS) -> tuple[np.ndarray, np.ndarray]:
    """Two samples of the same length (pairs), at least ``minimum`` of them, refused in words otherwise."""
    xs, ys = _sample(x, "x"), _sample(y, "y")
    if xs.size != ys.size:
        raise StatlibError(f"x and y must have the same length (pairs), got {xs.size} and {ys.size}")
    if xs.size < minimum:
        raise StatlibError(f"at least {minimum} pairs are needed (with {xs.size} the line passes through "
                           "every point and leaves no residual to estimate the scatter)")
    return xs, ys


def _list_values(values: np.ndarray, shown: int) -> str:
    text = ", ".join(_fmt(v) for v in values[:shown])
    return text + (f", ... ({values.size} in all)" if values.size > shown else "")


def fit_line(x: ArrayLike, y: ArrayLike, *, x_unit: str = "", y_unit: str = "", show: bool = True) -> LineFit:
    """The least-squares line y-hat = b0 + b1 x of y on x (Ross 9.2; Devore 12.2): Sxx = sum (x - x-bar)^2,
    Sxy = sum (x - x-bar)(y - y-bar), b1 = Sxy / Sxx, b0 = y-bar - b1 x-bar; the residuals e = y - y-hat (they
    add to 0); SSE = sum e^2; s = sqrt(SSE / (n - 2)) estimates sigma; R^2 = 1 - SSE / Syy, the share of the
    variation of y explained by the line. The course writes b0, b1 (Devore's beta_0-hat, beta_1-hat; Ross's A,
    B). Prints the steps with units (b1 in y-unit per x-unit); returns LineFit. Session 23, notebook 16."""
    xs, ys = _pairs(x, y)
    x_unit, y_unit = _unit_from(x, x_unit), _unit_from(y, y_unit)
    n = xs.size
    xbar, ybar = float(xs.mean()), float(ys.mean())
    sxx = float(((xs - xbar) ** 2).sum())
    if sxx == 0:
        raise StatlibError(f"all the x values are equal (x = {_fmt(xbar)}): Sxx = 0, so no line can be "
                           "fitted")
    if np.all(ys == ys[0]):
        raise StatlibError(f"all the y values are equal (y = {_fmt(ybar)}): Syy = 0, so R^2 is not defined "
                           "(the line is flat and explains nothing); check the data")
    sxy = float(((xs - xbar) * (ys - ybar)).sum())
    syy = float(((ys - ybar) ** 2).sum())
    b1 = sxy / sxx
    b0 = ybar - b1 * xbar
    fitted = b0 + b1 * xs
    residuals = ys - fitted
    sse = float((residuals ** 2).sum())
    s = math.sqrt(sse / (n - LINE_TERMS))
    r2 = 1.0 - sse / syy
    if show:
        slope_unit = f"{y_unit} per {x_unit}" if x_unit and y_unit else y_unit
        print(f"  least-squares line of y on x, n = {n}")
        print(f"  x-bar = {_fmt(xbar)}, y-bar = {_fmt(ybar)}")
        print(f"  Sxx = sum (x - x-bar)^2 = {_fmt(sxx)};  Sxy = sum (x - x-bar)(y - y-bar) = {_fmt(sxy)};  "
              f"Syy = {_fmt(syy)}")
        print(f"  b1 = Sxy / Sxx = {_fmt(sxy)} / {_fmt(sxx)} = {_with_unit(_fmt(b1), slope_unit)}")
        print(f"  b0 = y-bar - b1 x-bar = {_fmt(ybar)} - {_fmt(b1)} x {_fmt(xbar)} = "
              f"{_with_unit(_fmt(b0), y_unit)}")
        print(f"  fitted line: y-hat = {_fmt(b0)} + {_fmt(b1)} x")
        print(f"  residuals e = y - y-hat: {_list_values(residuals, RESIDUALS_SHOWN)} (they add to 0)")
        print(f"  SSE = sum e^2 = {_fmt(sse)};  s = sqrt(SSE / (n - 2)) = sqrt({_fmt(sse)} / "
              f"{n - LINE_TERMS}) = {_with_unit(_fmt(s), y_unit)}")
        print(f"  R^2 = 1 - SSE / Syy = 1 - {_fmt(sse)} / {_fmt(syy)} = {r2:.{STAT_DECIMALS}f}  (the share "
              "of the variation of y explained by the line)")
    return LineFit(b0, b1, n, xbar, ybar, sxx, sxy, syy, sse, s, r2, fitted, residuals, xs)


def _line(fit, inference: bool = False) -> LineFit:
    """The result of fit_line; with ``inference`` (a test or an interval), refused in words when every point
    lies on the line (s = 0: the standard errors are 0; corrections of 2026-11-28, code review C1)."""
    if not isinstance(fit, LineFit):
        raise StatlibError("give the result of sl.fit_line, for example line = sl.fit_line(x, y, show=False)")
    if inference and fit.sse <= PERFECT_FIT * fit.syy:
        raise StatlibError("every point lies on the line (s = 0): the standard errors are 0, so no test or "
                           "interval is defined; check the data")
    return fit


def _estimate_decimals(se: float) -> int:
    """Decimals of an estimate in the regression table: STAT_DECIMALS, or more when its SE needs them to show
    SE_DIGITS significant digits."""
    if se <= 0 or not math.isfinite(se):
        return STAT_DECIMALS
    return max(STAT_DECIMALS, SE_DIGITS - 1 - math.floor(math.log10(se)))


def regression_table(fit: LineFit, conf: float = DEFAULT_CONFIDENCE, show: bool = True) -> RegressionTable:
    """Inference on the line of ``fit_line`` under the model Y = beta_0 + beta_1 x + e, e independent and
    normal with mean 0 and SD sigma (Ross 9.3-9.4; Devore 12.3): SE(b1) = s / sqrt(Sxx), SE(b0) = s sqrt(1/n
    + x-bar^2 / Sxx); t = estimate / SE for H0: coefficient = 0, on n - 2 degrees of freedom; the conf
    intervals estimate +- t_(alpha/2, n - 2) SE. The analysis of variance (seen, Session 27): SSR = Syy -
    SSE on 1 df, F = SSR / (SSE / (n - 2)) = t^2 of the slope. Returns RegressionTable(rows, f, f_p, df), rows
    a DataFrame with the index b0, b1. Session 24, notebook 16."""
    fit = _line(fit, inference=True)
    conf = _confidence(conf)
    df = fit.n - LINE_TERMS
    se_b1 = fit.s / math.sqrt(fit.sxx)
    se_b0 = fit.s * math.sqrt(1.0 / fit.n + fit.xbar ** 2 / fit.sxx)
    crit = _upper("t", (1.0 - conf) / 2.0, df)
    names, records = ("b0", "b1"), []
    for estimate, se in ((fit.b0, se_b0), (fit.b1, se_b1)):
        t = estimate / se
        p = float(min(1.0, 2.0 * _stats.t.sf(abs(t), df)))
        records.append({"estimate": estimate, "SE": se, "t": t, "p-value": p, "lower": estimate - crit * se,
                        "upper": estimate + crit * se})
    rows = pd.DataFrame(records, index=list(names))
    ssr = fit.syy - fit.sse
    mse = fit.sse / df
    f = ssr / mse
    f_p = float(_stats.f.sf(f, 1, df))
    if show:
        level = _level_words(conf)
        print(f"  regression table: n = {fit.n}, n - 2 = {df} degrees of freedom; t_({_fmt((1 - conf) / 2)}, "
              f"{df}) = {crit:.{TABLE_DECIMALS}f}")
        for name, words in zip(names, ("b0 (intercept)", "b1 (slope)"), strict=True):
            row = rows.loc[name]
            d = _estimate_decimals(row["SE"])
            print(f"  {words:15s} estimate {row['estimate']:.{d}f}   SE {_fmt(row['SE'])}   t = "
                  f"{_fmt(row['t'])}   p-value {_p_text(row['p-value'])}   {level} interval "
                  f"[{row['lower']:.{d}f}, {row['upper']:.{d}f}]")
        print(f"  SE(b1) = s / sqrt(Sxx) = {_fmt(fit.s)} / sqrt({_fmt(fit.sxx)});  SE(b0) = s sqrt(1/n + "
              "x-bar^2 / Sxx);  t = estimate / SE tests H0: coefficient = 0")
        print(f"  s = {_fmt(fit.s)}, R^2 = {fit.r2:.{STAT_DECIMALS}f}; the interval: estimate +- "
              f"t_({_fmt((1 - conf) / 2)}, {df}) SE")
        print(f"  analysis of variance (seen; Session 27): SSR = Syy - SSE = {_fmt(ssr)} on 1 df, SSE = "
              f"{_fmt(fit.sse)} on {df} df; F = SSR / (SSE / {df}) = {_fmt(f)} = t^2 of the slope; p-value "
              f"{_p_text(f_p)}")
    return RegressionTable(rows, f, f_p, df)


def predict(fit: LineFit, x0: float, conf: float = DEFAULT_CONFIDENCE, kind: str = "mean",
            show: bool = True) -> Interval:
    """The fitted value y-hat = b0 + b1 x0 and its interval (Ross 9.4.3-9.4.4; Devore 12.4): for the MEAN
    response at x0 (kind="mean"), y-hat +- t s sqrt(1/n + (x0 - x-bar)^2 / Sxx); for ONE NEW reading at x0
    (kind="new", the prediction interval), y-hat +- t s sqrt(1 + 1/n + (x0 - x-bar)^2 / Sxx), wider because a
    new reading also varies by s. t = t_(alpha/2, n - 2). Both formulas are printed; a warning when x0 is
    outside the x range of the data (extrapolation). Returns Interval. Session 24, notebook 16."""
    fit = _line(fit, inference=True)
    conf = _confidence(conf)
    if kind not in PREDICT_KINDS:
        raise StatlibError(f"kind must be \"mean\" (the mean response at x0) or \"new\" (one new reading), "
                           f"got {kind!r}")
    x0 = _finite("x0", x0)
    df = fit.n - LINE_TERMS
    crit = _upper("t", (1.0 - conf) / 2.0, df)
    yhat = fit.b0 + fit.b1 * x0
    lead = 1.0 / fit.n + (x0 - fit.xbar) ** 2 / fit.sxx
    margins = {"mean": crit * fit.s * math.sqrt(lead), "new": crit * fit.s * math.sqrt(1.0 + lead)}
    margin = margins[kind]
    if show:
        print(f"  at x0 = {_fmt(x0)}: fitted value y-hat = b0 + b1 x0 = {_fmt(fit.b0)} + {_fmt(fit.b1)} x "
              f"{_fmt(x0)} = {_fmt(yhat)}")
        t_name = f"t_({_fmt((1 - conf) / 2)}, {df}) = {crit:.{TABLE_DECIMALS}f}"
        print(f"  mean response: margin = t s sqrt(1/n + (x0 - x-bar)^2 / Sxx) = {_fmt(margins['mean'])}")
        print(f"  one new reading: margin = t s sqrt(1 + 1/n + (x0 - x-bar)^2 / Sxx) = "
              f"{_fmt(margins['new'])}  ({t_name}, s = {_fmt(fit.s)}, x-bar = {_fmt(fit.xbar)}, Sxx = "
              f"{_fmt(fit.sxx)})")
        decimals = _decimals_of(margin)
        what = "the MEAN response" if kind == "mean" else "ONE NEW reading (prediction interval)"
        print(f"  {_level_words(conf)} interval for {what} at x0 = {_fmt(x0)}: "
              f"[{yhat - margin:.{decimals}f}, {yhat + margin:.{decimals}f}]")
        low_x, high_x = float(fit.x.min()), float(fit.x.max())
        if not low_x <= x0 <= high_x:
            print(f"  warning: x0 = {_fmt(x0)} is outside the x values of the data ({_fmt(low_x)} to "
                  f"{_fmt(high_x)}): extrapolation, a guess that the line still holds there")
    return Interval(yhat, yhat - margin, yhat + margin, margin, crit, float(df), conf)


def residual_plots(fit: LineFit, axes=None):
    """Three pictures of the residuals of ``fit_line`` (Ross 9.6; Devore 13.1): against x, against the fitted
    values, and their normal probability plot. A pattern (a curve, a growing spread) shows a model that is
    wrong although R^2 may be high. ``axes``: three axes, or None (a new figure). Session 24, notebook 16."""
    fit = _line(fit)
    if axes is None:
        import matplotlib.pyplot as plt
        _, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    axes = list(np.ravel(axes))
    if len(axes) != 3:
        raise StatlibError("residual_plots needs three axes, for example fig, axes = plt.subplots(1, 3)")
    for ax, values, label in ((axes[0], fit.x, "x"), (axes[1], fit.fitted, "fitted value y-hat")):
        ax.plot(values, fit.residuals, "o", fillstyle="none")
        ax.axhline(0.0, color="black", linewidth=1)
        ax.set_xlabel(label)
        ax.set_ylabel("residual e")
    normal_plot(axes[2], fit.residuals)
    axes[2].set_title("normal plot of the residuals")
    return axes


# --- Session 25, notebook 17: correlation ---------------------------------------------------------
def correlation(x: ArrayLike, y: ArrayLike, show: bool = True) -> float:
    """The sample correlation r = Sxy / sqrt(Sxx Syy) (Ross 2.6; Devore 12.5): LINEAR association, between -1
    and 1, without units; r^2 = R^2 of the least-squares line. Prints Sxx, Syy, Sxy, r and r^2. Session 25,
    notebook 17."""
    xs, ys = _pairs(x, y)
    sxx = float(((xs - xs.mean()) ** 2).sum())
    syy = float(((ys - ys.mean()) ** 2).sum())
    if sxx == 0 or syy == 0:
        raise StatlibError("one of the two variables is constant (Sxx or Syy is 0): r is not defined")
    sxy = float(((xs - xs.mean()) * (ys - ys.mean())).sum())
    r = sxy / math.sqrt(sxx * syy)
    if show:
        print(f"  n = {xs.size}: Sxx = {_fmt(sxx)}, Syy = {_fmt(syy)}, Sxy = {_fmt(sxy)}")
        print(f"  r = Sxy / sqrt(Sxx Syy) = {_fmt(sxy)} / sqrt({_fmt(sxx)} x {_fmt(syy)}) = "
              f"{r:.{STAT_DECIMALS}f};  r^2 = {r * r:.{STAT_DECIMALS}f}")
    return r


def correlation_test(x: ArrayLike | None = None, y: ArrayLike | None = None, *, n: int | None = None,
                     r: float | None = None, sxx: float | None = None, syy: float | None = None,
                     sxy: float | None = None, alternative: str = TWO_SIDED, alpha: float = DEFAULT_ALPHA,
                     show: bool = True) -> TestResult:
    """The test of H0: rho = 0 for independent pairs from a bivariate normal population (Devore 12.5): t =
    r sqrt(n - 2) / sqrt(1 - r^2) on n - 2 degrees of freedom, the same t as the slope's test of notebook 16
    (Ross 9.5 shows r^2 = R^2). Give the data x, y; or n with r; or n with sxx, syy, sxy. Prints the five
    steps (and the SDs of x and y with the data); returns TestResult. Session 25, notebook 17."""
    alternative = _alternative(alternative)
    alpha = _level(alpha)
    sds = None
    if x is not None or y is not None:
        if any(v is not None for v in (n, r, sxx, syy, sxy)):
            raise StatlibError("give the data x and y, or the summary numbers (n with r, or n with sxx, syy, "
                               "sxy), not both")
        if x is None or y is None:
            raise StatlibError("give both x and y")
        xs, ys = _pairs(x, y)
        n = xs.size
        r = correlation(xs, ys, show=False)
        sds = (float(xs.std(ddof=1)), float(ys.std(ddof=1)))
    else:
        if n is None:
            raise StatlibError("give the data x and y, or n with r, or n with sxx, syy and sxy")
        n = _whole("n", n, MIN_LINE_POINTS)
        if r is not None:
            if any(v is not None for v in (sxx, syy, sxy)):
                raise StatlibError("give r, or sxx, syy and sxy, not both")
            r = _finite("r", r)
        else:
            if any(v is None for v in (sxx, syy, sxy)):
                raise StatlibError("give n with r, or n with all three sums sxx, syy and sxy")
            sxx, syy = _positive("sxx", sxx), _positive("syy", syy)
            r = _finite("sxy", sxy) / math.sqrt(sxx * syy)
    if not -1.0 < r < 1.0:
        raise StatlibError(f"r must lie strictly between -1 and 1 for this test, got {_fmt(r)} (r = 1 or -1: "
                           "every point on a line, t is infinite)")
    df = n - LINE_TERMS
    t = r * math.sqrt(df) / math.sqrt(1.0 - r * r)
    p_value = _p_value(t, _stats.t(df), alternative)
    crit = _tail_critical("t", alpha, alternative, df)
    reject = _decide(p_value, alpha)
    if show:
        if sds is not None:
            print(f"  n = {n} pairs; s_x = {_fmt(sds[0])}, s_y = {_fmt(sds[1])}; r = {r:.{STAT_DECIMALS}f}")
        _print_test(_h1("rho", 0.0, alternative),
                    f"t = r sqrt(n - 2) / sqrt(1 - r^2) = {r:.{STAT_DECIMALS}f} x sqrt({df}) / sqrt(1 - "
                    f"{r:.{STAT_DECIMALS}f}^2) = {t:.{STAT_DECIMALS}f}",
                    f"if H0 holds (independent pairs, normal), t has the t distribution with {df} degrees of "
                    "freedom", p_value, f"reject when {_rejection_region('t', crit, alternative)}", reject,
                    alpha)
    return TestResult(t, p_value, crit, reject, alternative, df)


# --- Session 26, notebook 18: chi-square tests ----------------------------------------------------
def _counts(values, name: str) -> np.ndarray:
    """Counts: whole numbers, 0 or more (refused in words otherwise)."""
    _no_text(values, name)
    array = _numbers(values, name)
    if np.any(array < 0) or not np.all(array == np.round(array)):
        raise StatlibError(f"{name} must be counts: whole numbers, 0 or more")
    return array


def _class_labels(labels, size: int) -> list[str]:
    if labels is None:
        return [str(k) for k in range(size)]
    labels = [str(label) for label in labels]
    if len(labels) != size:
        raise StatlibError(f"one label per class: {size} classes, {len(labels)} labels")
    return labels


def _small_expected(labels: list[str], expected: np.ndarray, minimum: float) -> list[str]:
    return [f"{label} (E = {_t(e)})" for label, e in zip(labels, expected, strict=True) if e < minimum]


def chisq_gof(observed, probs=None, expected=None, estimated: int = 0, alpha: float = DEFAULT_ALPHA,
              labels=None, show: bool = True) -> GofResult:
    """The chi-square goodness-of-fit test (Ross 11.2-11.3; Devore 14.1-14.2): chi^2 = sum (O - E)^2 / E with
    E = n p (``probs``, adding to 1) or the expected counts given (``expected``, adding to n: the last class
    takes the whole upper tail); under H0 about chi-square with k - 1 - estimated degrees of freedom
    (``estimated``: the parameters estimated from the data). Every E should be at least MIN_EXPECTED_COUNT: a
    warning names each smaller one (pooling is never done silently: ``pool_cells``). Prints the table O, E,
    (O - E)^2/E and the five steps; returns GofResult. Session 26, notebook 18."""
    alpha = _level(alpha)
    o = _counts(observed, "observed")
    if labels is None and isinstance(observed, pd.Series):
        labels = list(observed.index)
    labels = _class_labels(labels, o.size)
    if (probs is None) == (expected is None):
        raise StatlibError("give probs (the model's probabilities) or expected (the expected counts), one "
                           "of the two")
    n = float(o.sum())
    if n == 0:
        raise StatlibError("the observed counts add to 0: there is nothing to test")
    if probs is not None:
        _no_text(probs, "probs")
        p = _probabilities(probs, "probs")
        if p.size != o.size:
            raise StatlibError(f"one probability per class: {o.size} classes, {p.size} probabilities")
        if abs(p.sum() - 1.0) > PROBABILITY_TOLERANCE:
            raise StatlibError(f"the probabilities must add to 1, they add to {p.sum():g}")
        e = n * p
    else:
        _no_text(expected, "expected")
        e = _numbers(expected, "expected")
        if e.size != o.size:
            raise StatlibError(f"one expected count per class: {o.size} observed, {e.size} expected")
        if abs(e.sum() - n) > PROBABILITY_TOLERANCE * max(n, 1.0) + WHOLE_TOLERANCE:
            raise StatlibError(f"the expected counts add to {_fmt(e.sum())} but the observed to {_fmt(n)}: "
                               "the last class must take the whole upper tail, n P(X >= k)")
    if np.any(e <= 0):
        raise StatlibError("an expected count is 0 (or negative): that class cannot be in the test; join it "
                           "to its neighbour")
    estimated = _whole("estimated", estimated, 0)
    df = o.size - 1 - estimated
    if df < 1:
        raise StatlibError(f"{o.size} classes and {estimated} estimated parameter(s) leave {df} degrees of "
                           "freedom: too few classes for a test")
    parts = (o - e) ** 2 / e
    statistic = float(parts.sum())
    p_value = float(_stats.chi2.sf(statistic, df))
    crit = _upper("chi2", alpha, df)
    reject = _decide(p_value, alpha)
    table = pd.DataFrame({"O": o, "E": e, "(O - E)^2/E": parts}, index=labels)
    if show:
        shown = table.copy()
        shown.loc[TOTAL] = [o.sum(), e.sum(), statistic]
        print(shown.to_string(float_format=_t))
        small = _small_expected(labels, e, MIN_EXPECTED_COUNT)
        if small:
            print(f"  warning: expected counts below {MIN_EXPECTED_COUNT}: {', '.join(small)}; pool the "
                  "classes first (sl.pool_cells), by a rule fixed before the test")
        estimated_words = f" - {estimated} estimated" if estimated else ""
        _print_test("H0: the model fits (the class probabilities are those of the model), H1: it does not",
                    f"chi^2 = sum (O - E)^2 / E = {statistic:.{STAT_DECIMALS}f}",
                    f"if H0 holds, chi^2 is about chi-square with k - 1{estimated_words} = {df} degrees of "
                    "freedom", p_value,
                    f"reject when chi^2 > chi-square_({_fmt(alpha)}, {df}) = {crit:.{TABLE_DECIMALS}f}",
                    reject, alpha)
    return GofResult(statistic, df, p_value, crit, reject, table)


def _class_start(label: str) -> str:
    return label.split(" or ")[0]


def _counted(label: str) -> bool:
    """Is the label a count class ("3", "11 or more")? Only those take "or more" / "or fewer" when pooled;
    word labels ("Mon") are joined with "+" (corrections of 2026-11-28, code review C6)."""
    return _class_start(label).strip().lstrip("-").isdigit()


def _pooled_label(kept: str, joined: str, words: str, upper: bool) -> str:
    if _counted(kept) and _counted(joined):
        return f"{_class_start(kept)} {words}"
    return f"{kept} + {joined}" if upper else f"{joined} + {kept}"


def pool_cells(observed, expected, labels=None, min_expected: float = MIN_EXPECTED_COUNT,
               show: bool = True) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """The course's pooling rule for a goodness-of-fit test (Devore 14.2: every E at least 5), fixed before
    the test is seen: from the UPPER end, join the last class to its neighbour while its expected count is
    below ``min_expected``; then the same from the LOWER end. The joined classes are labelled "11 or more" and
    "1 or fewer" (classes with word labels are joined as "Wed + Thu"). Prints the pooling; returns
    (observed, expected, labels). Session 26, notebook 18."""
    o = list(_counts(observed, "observed"))
    _no_text(expected, "expected")
    e = list(_numbers(expected, "expected"))
    if len(e) != len(o):
        raise StatlibError(f"one expected count per class: {len(o)} observed, {len(e)} expected")
    if labels is None and isinstance(observed, pd.Series):
        labels = list(observed.index)
    names = _class_labels(labels, len(o))
    minimum = _positive("min_expected", min_expected)
    joined = []
    while len(e) > 1 and e[-1] < minimum:
        last_o, last_e = o.pop(), e.pop()
        o[-1] += last_o
        e[-1] += last_e
        joined.append(names.pop())
        names[-1] = _pooled_label(names[-1], joined[-1], MORE, upper=True)
    while len(e) > 1 and e[0] < minimum:
        first_o, first_e = o.pop(0), e.pop(0)
        o[0] += first_o
        e[0] += first_e
        joined.append(names.pop(0))
        names[0] = _pooled_label(names[0], joined[-1], FEWER, upper=False)
    if len(e) < MIN_CATEGORIES:
        raise StatlibError("after pooling only one class is left: too few classes for a test")
    if show:
        if joined:
            print(f"  pooled (every E at least {_fmt(minimum)}): {len(names)} classes: {', '.join(names)}")
        else:
            print(f"  nothing to pool: every E is at least {_fmt(minimum)} ({len(names)} classes)")
        print("  E: " + ", ".join(f"{name} {_t(value)}" for name, value in zip(names, e, strict=True)))
    return np.array(o), np.array(e), names


def chisq_independence(table, alpha: float = DEFAULT_ALPHA, show: bool = True) -> GofResult:
    """The chi-square test of independence in an r x c contingency table of counts (Ross 11.4; Devore 14.3):
    E = row total x column total / n; chi^2 = sum (O - E)^2 / E on (r - 1)(c - 1) degrees of freedom; no
    continuity correction (the course's rule). Accepts a DataFrame (pd.crosstab, without margins) or a 2-D
    list. Prints the margins, E, the contributions and the five steps; returns GofResult, its ``table`` the
    expected counts. Session 26, notebook 18."""
    alpha = _level(alpha)
    if not isinstance(table, pd.DataFrame):
        try:
            cells = np.asarray(table, dtype=object)
        except (TypeError, ValueError):
            cells = np.asarray(None, dtype=object)
        if cells.ndim != 2:
            raise StatlibError("the table must be a two-way table of counts (rows and columns): a DataFrame "
                               "such as pd.crosstab(a, b), or a list of rows of the same length")
        table = pd.DataFrame(cells)
    frame = table
    try:
        counts = frame.to_numpy(dtype=float)
    except (TypeError, ValueError):
        raise StatlibError("the table must hold counts (numbers)") from None
    if counts.ndim != 2 or min(counts.shape) < MIN_CATEGORIES:
        raise StatlibError(f"a contingency table needs at least {MIN_CATEGORIES} rows and {MIN_CATEGORIES} "
                           f"columns, got the shape {counts.shape}")
    if not np.all(np.isfinite(counts)) or np.any(counts < 0) or not np.all(counts == np.round(counts)):
        raise StatlibError("the table must hold counts: whole numbers, 0 or more")
    if _has_margins(frame, counts):
        raise StatlibError("the table holds its margins (a row or column 'All' or 'total'): give the counts "
                           "only, for example pd.crosstab(a, b) without margins=True")
    rows, cols = counts.sum(axis=1), counts.sum(axis=0)
    if np.any(rows == 0) or np.any(cols == 0):
        raise StatlibError("a row or a column of the table is all 0 (a zero margin): leave it out")
    n = float(counts.sum())
    e = np.outer(rows, cols) / n
    parts = (counts - e) ** 2 / e
    statistic = float(parts.sum())
    df = (counts.shape[0] - 1) * (counts.shape[1] - 1)
    p_value = float(_stats.chi2.sf(statistic, df))
    crit = _upper("chi2", alpha, df)
    reject = _decide(p_value, alpha)
    expected = pd.DataFrame(e, index=frame.index, columns=frame.columns)
    if show:
        shown = frame.astype(float).copy()
        shown[TOTAL] = rows
        shown.loc[TOTAL] = [*cols, n]
        print("  observed O, with the margins:")
        print(shown.to_string(float_format=_t))
        print("  expected E = row total x column total / n:")
        print(expected.to_string(float_format=_t))
        print("  contributions (O - E)^2 / E:")
        print(pd.DataFrame(parts, index=frame.index, columns=frame.columns).to_string(float_format=_t))
        small = int((e < MIN_EXPECTED_COUNT).sum())
        if small:
            print(f"  warning: {small} expected count(s) below {MIN_EXPECTED_COUNT}: the chi-square "
                  "approximation is poor")
        _print_test("H0: the two variables are independent, H1: they are not",
                    f"chi^2 = sum (O - E)^2 / E = {statistic:.{STAT_DECIMALS}f} (no continuity correction)",
                    f"if H0 holds, chi^2 is about chi-square with (r - 1)(c - 1) = {df} degrees of freedom",
                    p_value,
                    f"reject when chi^2 > chi-square_({_fmt(alpha)}, {df}) = {crit:.{TABLE_DECIMALS}f}",
                    reject, alpha)
    return GofResult(statistic, df, p_value, crit, reject, expected)


# --- Session 27, notebook 19: one-way ANOVA -------------------------------------------------------
def f_dist(d1: float, d2: float):
    """The F distribution with d1 (numerator) and d2 (denominator) degrees of freedom: the distribution of a
    ratio of two independent chi-square variables, each divided by its df (Ross 5.8.3; Devore 10.1, Table
    A.9). A frozen scipy distribution. Session 27, notebook 19."""
    return _stats.f(_df(d1), _df(d2))


def _whole_float(value):
    """5.0 read as 5 (a size typed with a point); anything else unchanged, for _whole to accept or refuse in
    words (text such as "5" or "five", None: corrections of 2026-11-28, code review C3)."""
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return int(value)
    return value


def _groups_from(groups, labels, summary):
    """The groups (or the summary numbers) of anova_oneway, as (labels, n, means, sds)."""
    if summary is not None:
        if groups:
            raise StatlibError("give the groups, or summary=(n, means, sds), not both")
        if not (isinstance(summary, (list, tuple)) and len(summary) == 3):
            raise StatlibError("summary must be (n, means, sds): the size of each group (or one size for "
                               "all), the means and the SDs")
        sizes, means, sds = summary
        means, sds = _numbers(means, "means"), _numbers(sds, "sds")
        sizes = [sizes] * means.size if np.ndim(sizes) == 0 else list(sizes)
        sizes = np.array([_whole("n", _whole_float(size), MIN_SD_SAMPLE) for size in sizes])
        if not sizes.size == means.size == sds.size:
            raise StatlibError("summary: one n, one mean and one SD per group")
        if np.any(sds < 0):
            raise StatlibError("an SD cannot be negative")
        names = _class_labels(labels, means.size) if labels is not None else [
            f"group {k + 1}" for k in range(means.size)]
        return names, sizes, means, sds, None
    if len(groups) == 1 and hasattr(groups[0], "groups") and hasattr(groups[0], "obj"):
        grouped = groups[0]                                      # df.groupby(...)[column]
        names = [str(key) for key in grouped.groups]
        samples = [_sample(values, f"group {key}") for key, values in grouped]
    else:
        samples = [_sample(values, f"group {k + 1}") for k, values in enumerate(groups)]
        names = _class_labels(labels, len(samples)) if labels is not None else [
            str(values.name) if getattr(values, "name", None) is not None else f"group {k + 1}"
            for k, values in enumerate(groups)]
    if len(samples) < MIN_GROUPS:
        raise StatlibError(f"one-way ANOVA compares at least {MIN_GROUPS} groups, got {len(samples)}")
    small = [name for name, values in zip(names, samples, strict=True) if values.size < MIN_SD_SAMPLE]
    if small:
        raise StatlibError(f"every group needs at least {MIN_SD_SAMPLE} values (a group of 1 has no SD): "
                           f"{', '.join(small)}")
    sizes = np.array([values.size for values in samples])
    means = np.array([values.mean() for values in samples])
    sds = np.array([values.std(ddof=1) for values in samples])
    return names, sizes, means, sds, samples


def anova_oneway(*groups, labels=None, summary=None, alpha: float = DEFAULT_ALPHA,
                 show: bool = True) -> AnovaResult:
    """One-way analysis of variance of k groups (Ross 10.3 for equal sizes; Devore 10.1, whose names the
    course uses): SSTr = sum n_i (x-bar_i - x-double-bar)^2 on k - 1 df; SSE = sum (n_i - 1) s_i^2 on N - k
    df; SST = SSTr + SSE; MSTr = SSTr / (k - 1), MSE = SSE / (N - k); F = MSTr / MSE, F distribution with
    (k - 1, N - k) df under H0 (all means equal); reject for a large F (upper tail). The groups as separate
    lists, or one pandas grouping (df.groupby("g")["x"]), or ``summary=(n, means, sds)``. Prints the means,
    SDs, the ANOVA table and the condition of equal variances (largest SD / smallest SD). Session 27, notebook
    19."""
    alpha = _level(alpha)
    names, sizes, means, sds, _ = _groups_from(groups, labels, summary)
    if len(names) < MIN_GROUPS:
        raise StatlibError(f"one-way ANOVA compares at least {MIN_GROUPS} groups, got {len(names)}")
    total = int(sizes.sum())
    grand = float((sizes * means).sum() / total)
    sstr = float((sizes * (means - grand) ** 2).sum())
    sse = float(((sizes - 1) * sds ** 2).sum())
    sst = sstr + sse
    d1, d2 = len(names) - 1, total - len(names)
    mstr, mse = sstr / d1, sse / d2
    if mse == 0:
        raise StatlibError("every group is constant (MSE = 0): F is not defined; check the data")
    f = mstr / mse
    p_value = float(_stats.f.sf(f, d1, d2))
    crit = float(_stats.f.isf(alpha, d1, d2))
    reject = _decide(p_value, alpha)
    mean_series = pd.Series(means, index=names, name="mean")
    if show:
        print("  " + "; ".join(f"{name}: n = {size}, mean {_fmt(m)}, SD {_fmt(s)}"
                               for name, size, m, s in zip(names, sizes, means, sds, strict=True)))
        print(f"  grand mean x-double-bar = {_fmt(grand)} (N = {total})")
        print(f"  {'source':12s}{'SS':>12s}{'df':>6s}{'MS':>12s}{'F':>10s}")
        print(f"  {'treatments':12s}{_fmt(sstr):>12s}{d1:>6d}{_fmt(mstr):>12s}{_fmt(f):>10s}")
        print(f"  {'error':12s}{_fmt(sse):>12s}{d2:>6d}{_fmt(mse):>12s}")
        print(f"  {'total':12s}{_fmt(sst):>12s}{total - 1:>6d}")
        _print_test("H0: all the group means are equal, H1: at least one differs",
                    f"F = MSTr / MSE = {_fmt(mstr)} / {_fmt(mse)} = {f:.{STAT_DECIMALS}f}",
                    f"if H0 holds, F has the F distribution with ({d1}, {d2}) degrees of freedom", p_value,
                    f"reject when F > F_({_fmt(alpha)}, {d1}, {d2}) = {crit:.{TABLE_DECIMALS}f}", reject,
                    alpha)
        low, high = float(sds.min()), float(sds.max())
        ratio = high / low if low > 0 else math.inf
        print(f"  equal variances? largest SD / smallest SD = {_fmt(high)} / {_fmt(low)} = {_fmt(ratio)} "
              "(the F test assumes equal SDs; a common rule of thumb asks for a ratio of at most "
              f"{_fmt(SD_RATIO_RULE)})")
    return AnovaResult(sstr, sse, sst, d1, d2, mstr, mse, f, p_value, crit, reject, mean_series)


# --- Sessions 28-29, notebook 20: control charts and capability ------------------------------------
def _range_constants(n: int, x: np.ndarray, cdf_shift: np.ndarray, pdf: np.ndarray, w: np.ndarray) -> tuple:
    """d2 = E[R] and d3 = SD(R) of the range R of n standard normals, by numerical integration on fixed grids:
    P(R <= w) = n * integral of phi(x) (Phi(x + w) - Phi(x))^(n - 1) dx; E[R] = integral of P(R > w) dw,
    E[R^2] = integral of 2 w P(R > w) dw (the trapezoid rule in x, where the integrand vanishes at both ends;
    Simpson's rule in w, which starts at 0)."""
    from scipy import integrate

    inner = np.clip(cdf_shift - cdf_shift[0], 0.0, 1.0) ** (n - 1)
    below = n * np.trapezoid(pdf * inner, x, axis=1)
    above = 1.0 - below
    mean = float(integrate.simpson(above, x=w))
    second = float(integrate.simpson(2.0 * w * above, x=w))
    return mean, math.sqrt(second - mean ** 2)


def _control_table() -> dict:
    """{n: (d2, d3, c4)} for the subgroup sizes of CONSTANT_SIZES, computed at import (Ross 13.2-13.3, Table
    13.1 for c(n); Devore 16.2-16.3: a_n, b_n, c_n): no number typed from a table."""
    x = np.linspace(*RANGE_GRID)
    w = np.linspace(*RANGE_W_GRID)
    pdf = _stats.norm.pdf(x)
    cdf_shift = _stats.norm.cdf(x[None, :] + w[:, None])         # row k: Phi(x + w_k); row 0: Phi(x)
    table = {}
    for n in CONSTANT_SIZES:
        d2, d3 = _range_constants(n, x, cdf_shift, pdf, w)
        c4 = math.sqrt(2.0 / (n - 1)) * math.exp(math.lgamma(n / 2.0) - math.lgamma((n - 1) / 2.0))
        table[n] = (d2, d3, c4)
    return table


CONTROL_TABLE = MappingProxyType(_control_table())


def _subgroup_size(n) -> int:
    return _whole("n (the subgroup size)", n, CONSTANT_SIZES[0], CONSTANT_SIZES[-1])


def control_constants(n: int, show: bool = True) -> ControlConstants:
    """The control-chart constants for subgroups of n (2 to 10): d2 = E[R]/sigma and d3 = SD(R)/sigma of the
    range of n normal values, c4 = E[S]/sigma (Ross 13.2-13.3: c(n), Table 13.1; Devore 16.2-16.3: b_n, c_n
    and a_n). Computed at import by numerical integration and the gamma function, printed to four decimals
    (the course's table prints three). Session 28, notebook 20."""
    n = _subgroup_size(n)
    d2, d3, c4 = CONTROL_TABLE[n]
    if show:
        print(f"  n = {n}: d2 = {d2:.{CONSTANT_DECIMALS}f} (E[R] / sigma; Devore's b_n), d3 = "
              f"{d3:.{CONSTANT_DECIMALS}f} (SD(R) / sigma; Devore's c_n), c4 = {c4:.{CONSTANT_DECIMALS}f} "
              "(E[S] / sigma; Devore's a_n, Ross's c(n))")
    return ControlConstants(n, d2, d3, c4)


def _subgroups(subgroups) -> tuple[np.ndarray, list | None]:
    """Subgroups of equal size as a (k, n) array: a 2-D list or array, a DataFrame (one row per subgroup), or
    a pandas grouping (df.groupby("subgroup")[column]); with a grouping also its keys (None otherwise). A
    DataFrame with a column named like an identifier ("subgroup", "sample") is refused: it would be charted
    as a measurement (corrections of 2026-11-28, code review C4)."""
    keys = None
    if isinstance(subgroups, pd.DataFrame):
        named = [str(name) for name in subgroups.columns
                 if any(word in str(name).lower() for word in ID_COLUMN_WORDS)]
        if named:
            raise StatlibError(f"the column(s) {', '.join(named)} look like subgroup numbers, not "
                               "measurements: give the measurement columns only (one row per subgroup), or "
                               "df.groupby(\"subgroup\")[column]")
    if hasattr(subgroups, "groups") and hasattr(subgroups, "obj"):
        keys = list(subgroups.groups)
        rows = [_sample(values, f"subgroup {key}") for key, values in subgroups]
        sizes = {row.size for row in rows}
        if len(sizes) != 1:
            raise StatlibError(f"the subgroups must all have the same size, got the sizes {sorted(sizes)}")
        array = np.array(rows)
    else:
        try:
            array = np.asarray(subgroups, dtype=float)
        except (TypeError, ValueError):
            raise StatlibError("subgroups must be numbers: a table with one row per subgroup, all of the "
                               "same size, or df.groupby(\"subgroup\")[column]") from None
    if array.ndim != 2:
        raise StatlibError("subgroups must be a table with one row per subgroup (all of the same size), or "
                           "df.groupby(\"subgroup\")[column]")
    if not np.all(np.isfinite(array)):
        raise StatlibError("the subgroups contain a missing or infinite value")
    _subgroup_size(array.shape[1])
    if array.shape[0] < MIN_GROUPS:
        raise StatlibError(f"a chart needs at least {MIN_GROUPS} subgroups, got {array.shape[0]}")
    return array, keys


def _phase1(phase1, count: int) -> int:
    if phase1 is None:
        return count
    return _whole("phase1 (the number of first subgroups that set the limits)", phase1, MIN_GROUPS, count)


def _beyond(values: np.ndarray, lcl: float, ucl: float) -> list:
    return [int(k) + 1 for k in np.flatnonzero((values > ucl) | (values < lcl))]


def _cut_at_zero(raw: float) -> float:
    return max(0.0, raw)


def _draw_chart(ax, values: np.ndarray, center: float, lcl: float, ucl: float, phase1: int, label: str,
                signals: list) -> None:
    number = np.arange(1, values.size + 1)
    ax.plot(number, values, "o-", markersize=4)
    for level, style in ((center, "-"), (lcl, "--"), (ucl, "--")):
        ax.axhline(level, color="black", linestyle=style, linewidth=1)
    if signals:
        picked = np.array(signals) - 1
        ax.plot(number[picked], values[picked], "o", color=CHART_SIGNAL_COLOR, markersize=9, fillstyle="none",
                label="signal")
        ax.legend(loc="upper left")
    if phase1 < values.size:
        ax.axvline(phase1 + 0.5, color="grey", linestyle=PHASE_LINE_STYLE)
    ax.set_xlabel("subgroup")
    ax.set_ylabel(label)


def _chart_axes(ax, count: int):
    if ax is None:
        import matplotlib.pyplot as plt
        _, ax = plt.subplots(count, 1, figsize=(7.0, 2.6 * count), sharex=True)
    axes = list(np.ravel(ax)) if isinstance(ax, (list, tuple, np.ndarray)) else [ax]
    if len(axes) != count:
        raise StatlibError(f"this chart needs {count} axes, for example fig, axes = plt.subplots({count}, 1)")
    return axes


def _variable_chart(subgroups, phase1, ax, show: bool, spread: str) -> ChartResult:
    data, keys = _subgroups(subgroups)
    k, n = data.shape
    phase1 = _phase1(phase1, k)
    d2, d3, c4 = CONTROL_TABLE[n]
    means = data.mean(axis=1)
    if spread == "R":
        spreads = data.max(axis=1) - data.min(axis=1)
        unit_factor, sd_factor, name = d2, d3, "r-bar"
    else:
        spreads = data.std(axis=1, ddof=1)
        unit_factor, sd_factor, name = c4, math.sqrt(1.0 - c4 ** 2), "s-bar"
    center = float(means[:phase1].mean())
    spread_bar = float(spreads[:phase1].mean())
    sigma_hat = spread_bar / unit_factor
    half = SPC_SIGMA_LIMITS * sigma_hat / math.sqrt(n)
    lcl, ucl = center - half, center + half
    raw_low = spread_bar - SPC_SIGMA_LIMITS * sd_factor * spread_bar / unit_factor
    s_lcl = _cut_at_zero(raw_low)
    s_ucl = spread_bar + SPC_SIGMA_LIMITS * sd_factor * spread_bar / unit_factor
    signals, spread_signals = _beyond(means, lcl, ucl), _beyond(spreads, s_lcl, s_ucl)
    if show:
        d = _decimals_of(half)
        constant = "d2" if spread == "R" else "c4"
        print(f"  X-bar and {spread} chart: {k} subgroups of n = {n}; limits from subgroups 1-{phase1} "
              "(Phase I)" + ("" if phase1 == k else f"; subgroups {phase1 + 1}-{k} checked against them "
                                                    "(Phase II)"))
        print(f"  x-double-bar = {center:.{d}f}, {name} = {spread_bar:.{d + 1}f}; {constant} = "
              f"{unit_factor:.{CONSTANT_DECIMALS}f}" + (f", d3 = {d3:.{CONSTANT_DECIMALS}f}" if spread == "R"
                                                         else "") + f" (n = {n})")
        print(f"  sigma-hat = {name} / {constant} = {_fmt(sigma_hat)}")
        print(f"  X-bar chart: x-double-bar +- 3 sigma-hat / sqrt(n) = {center:.{d}f} +- {half:.{d + 1}f}: "
              f"LCL = {lcl:.{d}f}, UCL = {ucl:.{d}f}")
        formula = "r-bar +- 3 d3 r-bar / d2" if spread == "R" else "s-bar +- 3 s-bar sqrt(1 - c4^2) / c4"
        low_words = (f"LCL = {_fmt(s_lcl)}" if raw_low >= 0 else
                     f"LCL = 0 (the formula gives {_fmt(raw_low)}: a spread cannot be negative)")
        print(f"  {spread} chart: {formula}: UCL = {_fmt(s_ucl)}, {low_words}")
        listed = ", ".join(f"{g}: {means[g - 1]:.{d}f}" for g in signals) or "none"
        print(f"  signals on the X-bar chart (subgroup: mean): {listed}")
        print(f"  signals on the {spread} chart: " + (", ".join(str(g) for g in spread_signals) or "none"))
        if keys is not None and [str(key) for key in keys] != [str(g) for g in range(1, k + 1)]:
            print(f"  (subgroup numbers count the groups in order from 1 to {k}; the grouping's keys run "
                  f"from {keys[0]} to {keys[-1]})")
    if ax is not None or show:
        top, bottom = _chart_axes(ax, 2)
        _draw_chart(top, means, center, lcl, ucl, phase1, "subgroup mean", signals)
        _draw_chart(bottom, spreads, spread_bar, s_lcl, s_ucl, phase1, f"subgroup {spread}", spread_signals)
    return ChartResult(center, lcl, ucl, spread_bar, s_lcl, s_ucl, signals, spread_signals)


def xbar_r_chart(subgroups, *, phase1: int | None = None, ax=None, show: bool = True) -> ChartResult:
    """The X-bar and R charts (Ross 13.2-13.3, who prefers S; Devore 16.2-16.3). Phase I: the limits from the
    first ``phase1`` subgroups (all by default), sigma-hat = r-bar / d2; X-bar chart x-double-bar +- 3
    sigma-hat / sqrt(n); R chart r-bar +- 3 d3 r-bar / d2, a negative LCL replaced by 0 (said). Phase II: the
    other subgroups against those limits. Prints the limits and the signals (subgroup numbers from 1) and
    draws both charts (on ``ax``, two axes, or a new figure). Session 28, notebook 20."""
    return _variable_chart(subgroups, phase1, ax, show, "R")


def xbar_s_chart(subgroups, *, phase1: int | None = None, ax=None, show: bool = True) -> ChartResult:
    """The X-bar and s charts (Ross 13.3; Devore 16.3): sigma-hat = s-bar / c4; X-bar chart x-double-bar +- 3
    s-bar / (c4 sqrt(n)); s chart s-bar +- 3 s-bar sqrt(1 - c4^2) / c4, a negative LCL replaced by 0. As
    ``xbar_r_chart`` otherwise. Session 28 (seen), notebook 20."""
    return _variable_chart(subgroups, phase1, ax, show, "s")


def run_rules(values: ArrayLike, center: float) -> list[int]:
    """The supplementary rule of Devore 16.2 (rule 3): RUN_LENGTH successive points on the same side of the
    center line. Returns the subgroup numbers (from 1) at which such a run is complete (and every later point
    that continues it); a point on the center line breaks a run. Session 28 (seen), notebook 20."""
    points = _sample(values, "values")
    center = _finite("center", center)
    side = np.sign(points - center)
    found, run = [], 0
    for k, s in enumerate(side):
        run = run + 1 if k > 0 and s != 0 and s == side[k - 1] else (1 if s != 0 else 0)
        if run >= RUN_LENGTH:
            found.append(k + 1)
    return found


def average_run_length(shift: float, *, sigma: float, n: int, show: bool = True) -> float:
    """The average run length of an X-bar chart with 3-sigma limits after a shift of the mean (Ross 13.2;
    Devore 16.2): with k = shift sqrt(n) / sigma, a subgroup mean falls outside the limits with probability
    P = Phi(-3 + k) + Phi(-3 - k) (BOTH tails), and ARL = 1 / P subgroups (shift 0: P = 0.0027, ARL = 370.4).
    Session 28, notebook 20."""
    shift = _finite("shift", shift)
    sigma = _sd_value("sigma", sigma)
    n = _whole("n", n, 1)
    k = shift * math.sqrt(n) / sigma
    p = float(_stats.norm.cdf(-SPC_SIGMA_LIMITS + k) + _stats.norm.cdf(-SPC_SIGMA_LIMITS - k))
    arl = 1.0 / p
    if show:
        near, far = _stats.norm.cdf(-SPC_SIGMA_LIMITS + k), _stats.norm.cdf(-SPC_SIGMA_LIMITS - k)
        print(f"  k = shift sqrt(n) / sigma = {_fmt(shift)} x sqrt({n}) / {_fmt(sigma)} = "
              f"{k:.{STAT_DECIMALS}f}")
        print(f"  P(signal) = Phi(-3 + k) + Phi(-3 - k) = {near:.{STAT_DECIMALS}f} + "
              f"{far:.{STAT_DECIMALS}f} = {p:.{STAT_DECIMALS}f}")
        print(f"  ARL = 1 / P = {_fmt(arl)} subgroups")
    return arl


def _attribute_counts(counts, name: str) -> np.ndarray:
    values = _counts(counts, name)
    if values.size < MIN_GROUPS:
        raise StatlibError(f"a chart needs at least {MIN_GROUPS} points, got {values.size}")
    return values


def _attribute_chart(values: np.ndarray, center: float, sd: float, phase1: int, ax, show: bool,
                     words: dict) -> ChartResult:
    raw_low = center - SPC_SIGMA_LIMITS * sd
    lcl, ucl = _cut_at_zero(raw_low), center + SPC_SIGMA_LIMITS * sd
    signals = _beyond(values, lcl, ucl)
    if show:
        print(f"  {words['title']}: {values.size} points; center from points 1-{phase1}")
        print(f"  {words['center']} = {_fmt(center)}; limits {words['formula']}")
        low_words = (f"LCL = {_fmt(lcl)}" if raw_low >= 0 else
                     f"LCL = 0 (the formula gives {_fmt(raw_low)}: {words['negative']})")
        print(f"  UCL = {_fmt(ucl)}, {low_words}")
        listed = ", ".join(f"{g}: {_fmt(values[g - 1])}" for g in signals) or "none"
        print(f"  signals ({words['point']}: value): {listed}")
    if ax is not None or show:
        axis = _chart_axes(ax, 1)[0]
        _draw_chart(axis, values, center, lcl, ucl, phase1, words["axis"], signals)
        axis.set_xlabel(words["point"])
    return ChartResult(center, lcl, ucl, None, None, None, signals, [])


def _defectives(defective, n) -> tuple[np.ndarray, int]:
    counts = _attribute_counts(defective, "defective")
    n = _whole("n (the items inspected in each sample)", n, 1)
    if np.any(counts > n):
        raise StatlibError(f"a count of defective items is above n = {n}: check the data")
    return counts, n


def _pbar(counts: np.ndarray, n: int, phase1: int) -> float:
    """p-bar of the first phase1 samples; 0 or 1 refused in words: the limits would collapse onto the center
    (corrections of 2026-11-28, mathematics review M15)."""
    pbar = float(counts[:phase1].sum()) / (phase1 * n)
    if pbar in (0.0, 1.0):
        what = "no defective item" if pbar == 0.0 else "every item defective"
        raise StatlibError(f"p-bar is {pbar:g} ({what} in Phase I): the chart's SD is 0 and its limits are "
                           "not defined; inspect more items")
    return pbar


def p_chart(defective, n: int, *, phase1: int | None = None, ax=None, show: bool = True) -> ChartResult:
    """The p chart of the share defective (Ross 13.4; Devore 16.4): p-bar = total defective / total inspected
    (from the first ``phase1`` samples, all by default); limits p-bar +- 3 sqrt(p-bar (1 - p-bar) / n), a
    negative LCL replaced by 0 (said). ``defective``: the defective items of each sample of n. Prints the
    limits and the signals; draws the chart. Session 29, notebook 20."""
    counts, n = _defectives(defective, n)
    phase1 = _phase1(phase1, counts.size)
    pbar = _pbar(counts, n, phase1)
    return _attribute_chart(counts / n, pbar, math.sqrt(pbar * (1.0 - pbar) / n), phase1, ax, show, {
        "title": f"p chart, samples of n = {n}", "center": "p-bar = total defective / total inspected",
        "formula": "p-bar +- 3 sqrt(p-bar (1 - p-bar) / n)", "negative": "a share cannot be negative",
        "point": "sample", "axis": "share defective"})


def np_chart(defective, n: int, *, phase1: int | None = None, ax=None, show: bool = True) -> ChartResult:
    """The np chart: the same chart as ``p_chart`` in counts, n p-bar +- 3 sqrt(n p-bar (1 - p-bar)) (Devore
    16.4). Session 29 (seen), notebook 20."""
    counts, n = _defectives(defective, n)
    phase1 = _phase1(phase1, counts.size)
    pbar = _pbar(counts, n, phase1)
    return _attribute_chart(counts, n * pbar, math.sqrt(n * pbar * (1.0 - pbar)), phase1, ax, show, {
        "title": f"np chart, samples of n = {n}", "center": "n p-bar", "formula": "n p-bar +- 3 sqrt(n p-bar "
        "(1 - p-bar))", "negative": "a count cannot be negative", "point": "sample", "axis": "defective"})


def c_chart(counts, *, phase1: int | None = None, ax=None, show: bool = True) -> ChartResult:
    """The c chart of the number of defects (nonconformities) per unit, a Poisson count (Ross 13.5; Devore
    16.4): c-bar +- 3 sqrt(c-bar), a negative LCL replaced by 0 (said). Session 29, notebook 20."""
    values = _attribute_counts(counts, "counts")
    phase1 = _phase1(phase1, values.size)
    cbar = float(values[:phase1].mean())
    if cbar == 0:
        raise StatlibError("c-bar is 0 (no defect in Phase I): the chart's SD is 0 and its limits are not "
                           "defined; inspect more units")
    return _attribute_chart(values, cbar, math.sqrt(cbar), phase1, ax, show, {
        "title": "c chart", "center": "c-bar = mean count per unit", "formula": "c-bar +- 3 sqrt(c-bar)",
        "negative": "a count cannot be negative", "point": "unit", "axis": "defects per unit"})


def capability(data: ArrayLike | None = None, *, mean: float | None = None, sd: float | None = None,
               lsl: float, usl: float, show: bool = True) -> Capability:
    """Process capability (Devore 16.1, its exercises; the NIST/SEMATECH e-Handbook, Section 6.1.6): Cp =
    (USL - LSL) / (6 sigma) compares the tolerance with the spread; Cpk = min(USL - mu, mu - LSL) / (3 sigma)
    also sees the centring; the share out of specification Phi((LSL - mu)/sigma) + Phi((mu - USL)/sigma)
    holds only for a process IN CONTROL with NORMAL measurements (printed). Give the data (mu = x-bar, sigma =
    s), or mean= and sd= (for example sigma-hat = r-bar / d2). Session 29, notebook 20."""
    lsl, usl = _finite("lsl", lsl), _finite("usl", usl)
    if lsl >= usl:
        raise StatlibError(f"the lower specification limit must be below the upper one, got lsl = "
                           f"{_fmt(lsl)}, usl = {_fmt(usl)}")
    if data is not None:
        if mean is not None or sd is not None:
            raise StatlibError("give the data, or mean= and sd=, not both")
        values = _sample(data, "data", MIN_SD_SAMPLE)
        mean, sd = float(values.mean()), float(values.std(ddof=1))
        source = f"from the {values.size} values: x-bar and s"
    else:
        if mean is None or sd is None:
            raise StatlibError("give the data, or both mean= and sd=")
        source = "given"
    mean, sd = _finite("mean", mean), _sd_value("sd", sd)
    cp = (usl - lsl) / (2 * SPC_SIGMA_LIMITS * sd)
    cpk = min(usl - mean, mean - lsl) / (SPC_SIGMA_LIMITS * sd)
    share = float(_stats.norm.cdf((lsl - mean) / sd) + _stats.norm.sf((usl - mean) / sd))
    if show:
        print(f"  specification [{_fmt(lsl)}, {_fmt(usl)}]; mean {_fmt(mean)}, sigma {_fmt(sd)} ({source})")
        print(f"  Cp = (USL - LSL) / (6 sigma) = {_fmt(usl - lsl)} / (6 x {_fmt(sd)}) = "
              f"{cp:.{STAT_DECIMALS}f}")
        print(f"  Cpk = min(USL - mu, mu - LSL) / (3 sigma) = {_fmt(min(usl - mean, mean - lsl))} / (3 x "
              f"{_fmt(sd)}) = {cpk:.{STAT_DECIMALS}f}")
        if not lsl <= mean <= usl:
            print("  the mean is outside the specification: Cpk is negative, and most items are out")
        print(f"  share out of specification if normal: {_fmt(share)} ({_fmt(share * PER_MILLION)} per "
              "million)")
        print("  (Cp and Cpk need a process in control and normal data; Cp ignores the centring)")
    return Capability(cp, cpk, share)


# --- Session 30, notebook 21: the bootstrap --------------------------------------------------------
def _statistic_of(statistic, samples: np.ndarray) -> np.ndarray:
    """statistic applied to every row (one resample per row): with axis=1 if it takes it, row by row
    otherwise; one number per row, refused in words otherwise."""
    try:
        values = np.asarray(statistic(samples, axis=1), dtype=float)
    except TypeError:
        values = None
    except Exception as error:                  # any other failure, said in words (code review C3)
        raise StatlibError(f"the statistic failed on the resamples ({type(error).__name__}: {error}); give a "
                           "function of one array of numbers, for example np.mean or np.median") from None
    if values is None:
        try:
            values = np.array([float(statistic(row)) for row in samples])
        except (TypeError, ValueError):
            raise StatlibError("statistic must give one number per sample, for example np.mean or "
                               "np.median") from None
        except Exception as error:              # ZeroDivisionError, IndexError, AttributeError, ...
            raise StatlibError(f"the statistic failed on a resample ({type(error).__name__}: {error}); "
                               "give a function of one array of numbers, for example np.mean or "
                               "np.median") from None
    if values.shape != (samples.shape[0],):
        raise StatlibError("statistic must give one number per sample, for example np.mean or np.median")
    return values


def bootstrap(data: ArrayLike, statistic=np.mean, n_boot: int = DEFAULT_BOOTSTRAP,
              conf: float = DEFAULT_CONFIDENCE, seed: int | None = None, rng=None,
              show: bool = True) -> Bootstrap:
    """The (nonparametric) bootstrap of a statistic (Ross 15.7: the bootstrap estimate of a mean square error;
    Devore 6.1, 7.1, seen): n_boot resamples of the data, each of n values drawn WITH replacement; the
    statistic of each (a bootstrap replicate); the bootstrap SE = the SD of the replicates; the percentile
    interval = the middle conf share of the replicates (2.5 and 97.5 percentiles for 95 %). n_boot x n at
    most MAX_SIMULATIONS. Simulated: another seed gives slightly different numbers. Session 30, notebook
    21."""
    values = _sample(data, "data", MIN_SD_SAMPLE)
    n_boot = _whole("n_boot", n_boot, MIN_SD_SAMPLE)
    conf = _confidence(conf)
    if n_boot * values.size > MAX_SIMULATIONS:
        raise StatlibError(f"n_boot x n = {n_boot * values.size:,} draws is more than {MAX_SIMULATIONS:,}: "
                           f"use fewer resamples (n_boot at most {MAX_SIMULATIONS // values.size:,} for "
                           f"{values.size} values)")
    generator = _rng(seed, rng)
    resamples = generator.choice(values, size=(n_boot, values.size), replace=True)
    replicates = _statistic_of(statistic, resamples)
    estimate = float(_statistic_of(statistic, values[None, :])[0])
    se = float(replicates.std(ddof=1))
    tail = PERCENT * (1.0 - conf) / 2.0
    lower, upper = (float(v) for v in np.percentile(replicates, (tail, PERCENT - tail)))
    if show:
        name = getattr(statistic, "__name__", LAMBDA_NAME)
        name = "the statistic" if name == LAMBDA_NAME else name
        print(f"  bootstrap of {name}: {n_boot:,} resamples of the {values.size} values, drawn with "
              "replacement (simulated)")
        print(f"  estimate (the data) {_fmt(estimate)}; bootstrap SE (the SD of the replicates) {_fmt(se)}")
        print(f"  {_level_words(conf)} percentile interval [{_fmt(lower)}, {_fmt(upper)}] (the {_fmt(tail)} "
              f"and {_fmt(PERCENT - tail)} percentiles of the replicates)")
        if np.all(values == values[0]):
            print("  (the data are all equal: every resample is the same, so the SE is 0)")
    return Bootstrap(estimate, se, lower, upper, replicates)


def bootstrap_plot(ax: Axes, boot: Bootstrap) -> Axes:
    """The histogram of the bootstrap replicates, with the estimate and the percentile interval (Session 30,
    notebook 21)."""
    if not isinstance(boot, Bootstrap):
        raise StatlibError("give the result of sl.bootstrap")
    ax.hist(boot.replicates, bins=BOOTSTRAP_BINS, edgecolor=BAR_EDGE)
    ax.axvline(boot.estimate, color="black", label=f"estimate {_fmt(boot.estimate)}")
    for end in (boot.lower, boot.upper):
        ax.axvline(end, color=CHART_SIGNAL_COLOR, linestyle="--")
    ax.set_xlabel("bootstrap replicate")
    ax.set_ylabel("count")
    ax.set_title(f"percentile interval [{_fmt(boot.lower)}, {_fmt(boot.upper)}], SE {_fmt(boot.se)}")
    ax.legend()
    return ax


# ---------------------------------------------------------------------------
# Checking an answer found by hand (plan, Section 3.13; copied from odelib and adapted)
# ---------------------------------------------------------------------------
CHECK_TOLERANCE = 1e-6          # relative tolerance of check() and check_interval()
ZERO_SCALE = 1e-9               # below this size an expected value counts as 0 (absolute tolerance tol * it)
MAX_DECIMALS = 15               # a typed number has at most this many decimals (a double holds 15-16 digits)
DECIMALS_MATCH = 1e-9           # x "has d decimals": x rounded to d decimals equals x within this (relative)
MIN_ROUND_DIGITS = 2            # "you rounded" needs a value with at least two significant digits (not 0.6)
ROUND_SLACK = 1e-6              # half a unit "or a hair more": 16.5063 for 16.50625 is a rounding (floats)
SHOWN_DIGITS = 8                # a value typed by the student is repeated with at most this many digits
# The typical mistakes of notebooks 12-15 (beginner review of Block 3, B1): an answer cell computes the
# value each mistake gives and passes it to check(..., mistakes=[(value, MISTAKE_...)]); the reply names the
# mistake, never the right answer. A mistake's reply is given only to a value that is NOT accepted.
# Final pass (R2): worded so that it is true for a z, a probability, a margin or an SE typed with this mistake
MISTAKE_SD_FOR_SE = ("that uses the SD of ONE value where the SD of the mean is needed: the mean of n values "
                     "has SD SE = SD / sqrt(n) (its standard error)")
MISTAKE_DIVISOR_N = ("that is the value with divisor n (numpy's .std() and .var() divide by n unless told "
                     "otherwise); s divides by n - 1: write .std(ddof=1) or .var(ddof=1)")
MISTAKE_DIVISOR_N_MINUS_1 = ("that is the value with divisor n - 1 (s^2: pandas' .var() divides by n - 1 "
                             "unless told otherwise); for divisor n write .var(ddof=0)")
MISTAKE_VAR_FOR_SD = "that is a variance; the standard deviation is its square root"
MISTAKE_Z_FOR_T = ("that uses the normal's z; sigma is unknown here, so the value comes from the t "
                   "distribution with n - 1 degrees of freedom")
MISTAKE_T_FOR_Z = "that uses t; sigma is known here, so the value comes from the normal's z"
MISTAKE_ONE_TAIL = ("that is ONE tail; H1 here is two-sided, so the p-value counts both tails: twice the "
                    "one-tail area")
# Final pass (R7): also the reply to a false-alarm probability (15 E1), so neither "H1" nor "p-value" alone
MISTAKE_TWO_TAILS = ("that counts BOTH tails; here only one tail counts (the side of H1, or the alarm side), "
                     "so the area of one tail is the answer")
MISTAKE_TWO_SIDED_CRITICAL = ("that is the two-sided critical value (area alpha/2 in each tail); H1 here is "
                              "one-sided: the whole alpha is in one tail")
MISTAKE_ONE_SIDED_CRITICAL = ("that is the one-sided critical value (area alpha in one tail); a two-sided "
                              "test puts alpha/2 in each tail")
MISTAKE_COMPLEMENT = ("that is the other side: 1 minus the answer. Draw the curve and shade the area asked "
                      "(P(Z >= z) is the area to the RIGHT of z)")
MISTAKE_POWER_BETA = ("power and beta are swapped: beta is the chance of a miss (not rejecting a false H0), "
                      "power = 1 - beta")
MISTAKE_ROUNDED_DOWN = ("a sample size is rounded UP, never down: the whole number just below gives a margin "
                        "(or a power) that misses the target")
MISTAKE_NO_CORRECTION = ("that is the value without the continuity correction; a count takes whole values, "
                         "so P(X <= k) uses k + 0.5")
MISTAKE_WITH_CORRECTION = "that is the value with the continuity correction; this answer is asked without it"
MISTAKE_WRONG_HALF = ("the half unit went the wrong way: P(X <= k) includes the bar of k, which runs up to "
                      "k + 0.5")
MISTAKE_VARIANCE_INTERVAL = "that is the interval for sigma^2; for sigma take the square root of each end"
# The typical mistakes of notebooks 16-21 (Block 4): no number in them (H0 and H1 are names), true for any
# value typed
MISTAKE_X_ON_Y = ("that is Sxy / Syy, the slope of the line of x on y; the line of y on x has the slope "
                  "Sxy / Sxx")
MISTAKE_R_FOR_R2 = ("that is r, the correlation; the share of the variation explained by the line is its "
                    "square, R squared")
MISTAKE_R2_FOR_R = ("that is r squared (R squared, the share explained by the line); r is its square root, "
                    "with the sign of Sxy")
MISTAKE_SLOPE_ZERO = ("that tests the slope against zero; here H0 states another slope: subtract that slope "
                      "from the estimate before dividing by its SE")
MISTAKE_MEAN_FOR_NEW = ("that is the interval for the MEAN response (the height of the line); ONE new "
                        "reading also varies by s, so its interval has the extra 'one plus' inside the "
                        "square root and is wider")
MISTAKE_NEW_FOR_MEAN = ("that is the interval for ONE NEW reading (the prediction interval); the MEAN "
                        "response has no extra 'one plus' inside the square root and is narrower")
MISTAKE_DF_N_MINUS_2 = ("that uses n where the test of a correlation uses n minus two, the degrees of "
                        "freedom of a fitted line: t = r sqrt(n - two) / sqrt(one - r squared)")
MISTAKE_DIVIDE_BY_OBSERVED = ("that divides by the observed counts O; each term of chi-square divides by the "
                              "EXPECTED count: (O - E) squared / E")
MISTAKE_DF_CELLS = ("that uses as many degrees of freedom as classes; a goodness-of-fit test has the number "
                    "of classes minus one (the counts add to n), and one less for each estimated parameter")
MISTAKE_DF_NO_ESTIMATE = ("that forgets the estimated parameter: each parameter estimated from the data "
                          "(here the mean) takes one more degree of freedom away")
MISTAKE_YATES = ("that is the value with the continuity correction (Yates); the course's test of "
                 "independence uses none: the sum of (O - E) squared / E")
MISTAKE_SD_FOR_VAR = ("that uses the SDs where the variances are needed: SSE adds (n - one) times each SD "
                      "squared")
MISTAKE_RANGE_FOR_SIGMA = ("that uses the mean range r-bar as sigma; sigma-hat is r-bar divided by the range "
                           "constant d of the table for the subgroup size")
MISTAKE_ARL = "that is the probability P of a signal; the average run length is its reciprocal, ARL = one / P"
MISTAKE_C_CHART = ("that uses c-bar where its square root is needed: the SD of a Poisson count is the square "
                   "root of its mean, sqrt(c-bar)")
MISTAKE_CP_FOR_CPK = ("that is Cp, which ignores the centring; Cpk divides the distance from the mean to the "
                      "NEARER specification limit by three sigma")
MISTAKE_CPK_FOR_CP = ("that is Cpk, which also sees the centring; Cp compares the whole tolerance USL - LSL "
                      "with six sigma")
MISTAKE_CI_FOR_PI_WIDTH = ("that is the margin for the MEAN response; one new reading needs the wider margin "
                           "of the prediction interval")
# Corrections of 2026-11-28 (beginner review B3, B10, B20): three more typical mistakes of notebooks 16-21
MISTAKE_Z_FOR_T_LINE = ("that uses the normal's z; sigma is estimated by s here, so the value comes from the "
                        "t distribution with n minus two degrees of freedom (a fitted line)")
MISTAKE_T_SIGN = ("that has the wrong sign: t keeps the sign of the estimate minus the value of H0 (an "
                  "estimate below that value gives a negative t)")
MISTAKE_OTHER_CHART = ("that reads the X-bar chart drawn with the s chart (seen), whose limits come from "
                       "s-bar; this question reads the worked example's X-bar chart, whose limits come "
                       "from r-bar")
MISTAKE_SERIES_FOR_PARALLEL = ("that is the reliability of a SERIES system (every unit must work); in "
                               "parallel the system fails only if every unit fails: one minus the product of "
                               "the failure probabilities")


def _require_positive(name: str, value: float) -> float:
    value = float(value)
    if not value > 0:
        raise StatlibError(f"{name} must be positive, got {value:g}")
    return value


def _require_atol(atol: float) -> float:
    atol = float(atol)
    if not (atol >= 0 and math.isfinite(atol)):
        raise StatlibError(f"atol must be 0 or positive, got {atol:g}")
    return atol


def _within(got, want, tol: float, atol: float):
    """|got - want| <= tol |want| + atol (relative for every size; |want| at least ZERO_SCALE)."""
    return np.abs(got - want) <= tol * np.maximum(np.abs(want), ZERO_SCALE) + atol


def _half_away(value: float, decimals: int) -> float:
    scale = 10.0 ** decimals
    return math.copysign(math.floor(abs(value) * scale + HALF) / scale, value)


def _decimal_comma(value, expected):
    """The pair (3, 5) when 3,5 was typed where one number is expected (also inside a list), or None."""
    def pair(item):
        return (isinstance(item, tuple) and len(item) == 2
                and all(isinstance(part, int) and not isinstance(part, bool) for part in item)
                and item[1] >= 0)

    if pair(value) and np.ndim(expected) == 0:
        return value
    if isinstance(value, (list, tuple)) and np.ndim(expected) == 1:
        return next((item for item in value if pair(item)), None)
    return None


def _last_decimal(value: float) -> int | None:
    """The number of decimals of a typed number (2 for 2.39, -2 for 299900), or None for 0, for a value
    that is not finite and for one with more than MAX_DECIMALS decimals (an unrounded result)."""
    if value == 0 or not math.isfinite(value):
        return None
    for decimals in range(-MAX_DECIMALS, MAX_DECIMALS + 1):
        if abs(round(value, decimals) - value) <= DECIMALS_MATCH * abs(value):
            return decimals
    return None


def _rounded(got: float, want: float) -> bool:
    """Is got a genuine rounding of want? It must not be 0 (0 for 0.0478 is a wrong value, not a rounded
    one), it must have at least MIN_ROUND_DIGITS significant digits, and want must lie within half a unit
    of got's own last decimal: 2.39 for 2.390887 and 16.5063 for 16.50625 are roundings; 0.6 for 0.55 is
    not (one digit, and as close to 0.65), nor 4 for 3.5. Review of 2026-11-28 (B2, M2).
    At a tie (want half-way between two values of got's last decimal, within ROUND_SLACK: 27.5 for 27 or 28)
    got is a rounding when it is the value away from 0, as the course rounds, OR numpy's np.round of want
    (half to even, on the stored float), which a student may copy from a numpy or pandas printout: 28 is a
    rounding of 27.5 and 27 is not (np.round gives 28; final pass of Block 3, R3: 27 is the median of all 66
    values in 13 E4); for 16.50625 both 16.5063 and 16.5062 are (np.round gives 16.5062)."""
    decimals = _last_decimal(got)
    if decimals is None or got == want:
        return False
    digits = math.floor(math.log10(abs(got))) + 1 + decimals
    half_unit = HALF * 10.0 ** (-decimals)
    gap = abs(got - want)
    if digits < MIN_ROUND_DIGITS or gap > half_unit * (1.0 + ROUND_SLACK):
        return False
    tie = abs(gap - half_unit) <= half_unit * ROUND_SLACK
    numpy_rounding = abs(got - float(np.round(want, decimals))) <= DECIMALS_MATCH * abs(got)
    return not tie or abs(got) > abs(want) or numpy_rounding


def _shown(value) -> str:
    """A typed value as the reply repeats it: a number as a plain number with at most SHOWN_DIGITS digits
    (0.34203773, not np.float64(0.3420377271517863)); anything else as Python writes it."""
    if isinstance(value, (bool, np.bool_)):
        return repr(bool(value))
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)) or (isinstance(value, np.ndarray) and value.ndim == 0
                                                     and value.dtype.kind in "fiu"):
        return f"{float(value):.{SHOWN_DIGITS}g}"
    return repr(value)


def _result_advice(value, interval: bool = False) -> str | None:
    """Advice for a whole statlib result typed where a number (or an interval) is expected: which field to
    use (beginner review of Block 3, B3). None for anything else."""
    if not isinstance(value, RESULT_FIELDS_TYPES):
        return None
    name = type(value).__name__
    if interval and isinstance(value, Interval):
        return (f"you typed the whole result of the sl function ({name}): type its two ends, (r.lower, "
                "r.upper) with r the name you gave the result, or copy the two ends from its printout")
    if interval and isinstance(value, VarianceInterval):
        return (f"you typed the whole result of sl.variance_interval ({name}): for sigma type "
                "(r.sd_lower, r.sd_upper), for sigma^2 (r.var_lower, r.var_upper), r the name you gave the "
                "result; or copy the two ends from its printout")
    fields = ", ".join(f".{field}" for field in RESULT_FIELDS[type(value)])
    what = "two numbers in brackets, (lower, upper)" if interval else "one number"
    return (f"you typed the whole result of the sl function ({name}); {what} is expected: add the field you "
            f"want after the call or the name, one of {fields}, or copy the number from its printout")


def _mistake_pairs(mistakes, want: np.ndarray, tol: float, atol: float, shape: tuple) -> list:
    """The known wrong values of a check, as (array, reply) pairs; StatlibError (a mistake of the notebook)
    for a malformed list or for a wrong value that the check would accept as the answer."""
    if mistakes is None:
        return []
    if isinstance(mistakes, (str, bytes, Mapping)) or not isinstance(mistakes, (list, tuple)):
        raise StatlibError("mistakes must be a list of (value, reply) pairs")
    pairs = []
    for item in mistakes:
        if not (isinstance(item, (list, tuple)) and len(item) == 2 and isinstance(item[1], str) and item[1]):
            raise StatlibError(f"each mistake must be a pair (value, reply), got {item!r}")
        try:
            wrong = np.squeeze(np.asarray(item[0], dtype=float))
        except (TypeError, ValueError):
            raise StatlibError(f"a mistake's value must be numbers, got {item[0]!r}") from None
        if wrong.shape != shape or not np.all(np.isfinite(wrong)):
            raise StatlibError(f"a mistake's value must be finite and shaped as the answer, got {item[0]!r}")
        if np.all(_within(wrong, want, tol, atol)):
            raise StatlibError(f"the mistake {item[1]!r} has a value that the check accepts as the answer: "
                               "a known wrong value must lie outside the tolerance")
        pairs.append((wrong, item[1]))
    return pairs


def _check_mistakes(mistakes, expected, tol: float, atol: float, any_order: bool) -> list:
    """The mistakes of ``check``, validated before the answer is looked at (final pass of Block 3, R9: a
    malformed list fails at the first run, when every answer is still None)."""
    if mistakes is None:
        return []
    try:
        want = np.squeeze(np.asarray(expected, dtype=float))
    except (TypeError, ValueError):
        raise StatlibError(f"expected must be numbers when mistakes are given, got {expected!r}") from None
    if any_order and want.ndim == 1:
        want = np.sort(want)
    return _mistake_pairs(mistakes, want, tol, atol, want.shape)


def _rounding_of_answer(got: np.ndarray, want: np.ndarray, tol: float, atol: float) -> bool:
    """Does ``check`` call got the right answer rounded? A number: a genuine rounding of want; a list:
    every entry a rounding of its expected entry or within the tolerance, at least one a rounding."""
    if not (np.all(np.isfinite(got)) and np.all(np.isfinite(want))):
        return False
    if got.ndim == 0:
        return _rounded(float(got), float(want))
    if got.ndim != 1:
        return False
    pairs = [(float(g), float(w)) for g, w in zip(got, want, strict=True)]
    return all(_rounded(g, w) or bool(_within(g, w, tol, atol)) for g, w in pairs) and any(
        _rounded(g, w) for g, w in pairs)


def check(label: str, value, expected, tol: float = CHECK_TOLERANCE, atol: float = 0.0,
          any_order: bool = False, round_up: bool = False, mistakes=None) -> bool:
    """Compare an answer found by hand with the expected one, and say so in one line.

    Prints ``label: correct`` or ``label: not yet ...`` and returns True or False. It never raises for
    a wrong, missing (``None``) or non-numeric answer, so a notebook keeps running; the expected value
    is not printed. Every entry must satisfy |value - expected| <= tol |expected| + atol: relative for
    large and small values alike (a p-value 0.004 is not answered by 0). An answer read from a printed
    table is checked with the absolute tolerance the exercise states: half a unit of the last printed
    digit (four decimals: ``atol=5e-5``). A single number in brackets, [3.5], counts as 3.5.
    "Keep more digits" is said only when the answer IS the expected value rounded (not 0, and closer to it
    than half a unit of its own last decimal; for a list: every entry); "a percentage" when it is 100 times
    the expected share, rounded or not (its hundredth a genuine rounding of the share); "the sign" when only
    the sign is wrong; "a whole column" when a column arrives where one number is expected.
    ``any_order=True``: a list whose order does not matter (the modes of a data set), compared sorted.
    ``round_up=True``: the answer is the smallest whole number that reaches a target (the attempts needed):
    a value with decimals is told to round up. Typed values are repeated as plain numbers (B4).
    ``mistakes``: a list of (value, reply) pairs, the values that the typical mistakes of the exercise give
    (computed by the answer cell); a value that is not accepted but lies within the same tolerance of one of
    them (or is a genuine rounding of it) gets that reply. A mistake can never answer a value that is
    accepted, and a mistake's value that the check would accept is refused (Block 3 review, B1); a rounding
    of the right answer gets the "rounded" reply, never a mistake's (final pass, R1). A whole
    result of a function of notebooks 12-15 (a TestResult, an Interval, ...) gets the name of its fields (B3).
    """
    tol = _require_positive("tol", tol)
    atol = _require_atol(atol)
    known = _check_mistakes(mistakes, expected, tol, atol, any_order)
    if isinstance(value, (str, bytes)):
        print(f"{label}: not yet (type your answer without quotes; got {value!r})")
        return False
    if value is None:
        print(f"{label}: no answer yet (replace None with your value)")
        return False
    advice = _result_advice(value)
    if advice is not None:
        print(f"{label}: not yet ({advice})")
        return False
    comma = _decimal_comma(value, expected)
    if comma is not None:
        whole, decimals = comma
        print(f"{label}: not yet ({whole},{decimals} is read by Python as the two numbers {whole} and "
              f"{decimals}: write {whole}.{decimals}, with a point)")
        return False
    try:
        got = np.squeeze(np.asarray(value, dtype=float))
        want = np.squeeze(np.asarray(expected, dtype=float))
    except (TypeError, ValueError):
        print(f"{label}: not yet (a number is expected, got {value!r})")
        return False
    if got.shape != want.shape:
        if want.size == 1 and got.size > 1 and isinstance(value, (pd.Series, pd.DataFrame, np.ndarray)):
            print(f"{label}: not yet (you typed a whole column ({got.size} numbers); one number is expected: "
                  "put the expression in brackets and add .std(), .mean() or .sum(), as the exercise asks, "
                  "for example (0.5 * a + 0.5 * b).std())")
            return False
        if got.size == want.size:
            print(f"{label}: not yet ({want.size} values expected, arranged as {want.shape}, "
                  f"got {got.shape})")
            return False
        advice = ("; a comma separates two numbers, and decimals take a point: 0.5"
                  if isinstance(value, tuple) else "")
        print(f"{label}: not yet ({want.size} value(s) expected, got {got.size}{advice})")
        return False
    if any_order and got.ndim == 1:
        got, want = np.sort(got), np.sort(want)
    if np.all(_within(got, want, tol, atol)):
        print(f"{label}: correct")
        return True
    if got.ndim == 0 and np.isnan(got):
        print(f"{label}: not yet (your value is nan, 'not a number': a step went outside its range, such as "
              "a 0 / 0, or a function got the wrong kind of argument, for example a mean where a rate is "
              "asked: sl.exponential(1 / 4000), not sl.exponential(4000))")
        return False
    # Final pass of Block 3 (R1): a value that is a rounding of the RIGHT answer gets the "rounded" reply
    # below, never a mistake's reply (2240 for 2239 is not "rounded down" because 2238 is a mistake)
    for wrong, reply in ([] if _rounding_of_answer(got, want, tol, atol) else known):
        near = np.all(_within(got, wrong, tol, atol))
        if near or (got.ndim == 0 and np.isfinite(got) and _rounded(float(got), float(wrong))):
            print(f"{label}: not yet ({reply})")
            return False
    if got.ndim == 0 and np.isfinite(want) and np.isfinite(got):
        g, w = float(got), float(want)
        if round_up and not g.is_integer() and w.is_integer():
            print(f"{label}: not yet (the answer is a whole number: the smallest one that reaches the "
                  f"target, so round your value {_shown(value)} UP to the next whole number)")
            return False
        if g != 0 and w != 0 and bool(_within(-g, w, tol, atol)):
            print(f"{label}: not yet (your value has the right size but the wrong sign: if it is a standard "
                  "deviation, it is never negative, SD(aX + b) = |a| SD(X); if it is a z, a covariance or a "
                  "difference, check which value comes first)")
            return False
        if _rounded(g, w):
            print(f"{label}: not yet (your value {_shown(value)} is the right one rounded: keep more digits, "
                  "or type the expression, for example 1 / 3 or np.sqrt(2))")
            return False
        if 0 < w <= 1 and (bool(_within(g, w * PERCENT, tol, atol)) or _rounded(g / PERCENT, w)
                           or (g >= 1 and bool(_within(g / PERCENT, w, tol, atol)))):
            print(f"{label}: not yet (your value looks like a percentage: a share or a probability is "
                  "written between 0 and 1)")
            return False
    if got.ndim == 1 and _rounding_of_answer(got, want, tol, atol):
        print(f"{label}: not yet (your values are the right ones rounded: keep more digits, or type the "
              "line of code that the comment of the answer shows)")
        return False
    print(f"{label}: not yet (your value {_shown(value)}, try again)")
    return False


ANSWER_LATER = "(the printout of this cell appears once you have typed every answer above the line # ----)"
SOLVED_LATER = ("(the printout of this cell appears once every answer above the line # ---- is correct; "
                "if you are stuck, the Answers section at the end of the notebook has the solutions)")


def answered(*values) -> bool:
    """True when none of the answers of a cell is still None. Block 1's gate, kept for compatibility: the
    notebooks now use ``solved``, which also waits for the answers to be right."""
    done = all(value is not None for value in values)
    if not done:
        print(ANSWER_LATER)
    return done


def solved(*results) -> bool:
    """True when every check of a cell said "correct": the values returned by ``check``, ``check_choice``
    and ``check_interval``, one by one or as a list. A cell whose printout would give the answers away (a
    table, the steps of a computation) prints it only then; otherwise one line says so and points to the
    Answers section at the end of the notebook (the course's "show me" step). Review of 2026-11-28 (B1):
    with ``answered`` any typed answer, even a wrong one, unlocked the printout.
    """
    flat: list = []
    for result in results:
        flat.extend(result if isinstance(result, (list, tuple)) else [result])
    if not flat or not all(isinstance(result, (bool, np.bool_)) for result in flat):
        raise StatlibError("solved takes the True/False results of sl.check, sl.check_choice or "
                           "sl.check_interval")
    done = all(bool(result) for result in flat)
    if not done:
        print(SOLVED_LATER)
    return done


def check_interval(label: str, value, expected: tuple[float, float], tol: float = CHECK_TOLERANCE,
                   atol: float = 0.0, mistakes=None, say_rounded: bool = False) -> bool:
    """Check an interval (lower, upper) found by hand; one line, True or False, the answer never shown.

    Both ends must be within the tolerance of ``check`` (``tol`` relative, ``atol`` absolute). The usual
    mistakes are named: the ends in the wrong order; the center and the margin given instead of the
    interval; one end right and the other not; the ends written as percentages. ``expected`` must be two
    finite numbers, lower first (StatlibError otherwise: a mistake of the notebook). ``mistakes``: a list of
    ((lower, upper), reply) pairs, the intervals the typical mistakes give, as in ``check`` (never a reply to
    an accepted interval, nor to ends that are the right ones rounded). A whole result of an sl function gets
    the names of its ends (Block 3 review, B3). ``say_rounded=True`` (notebooks 16-21; corrections of
    2026-11-28, mathematics review M14, beginner review B5): ends that are the right ones rounded too far get
    "keep more digits", as ``check`` says for one number; the default keeps the replies of notebooks 12-15.
    """
    tol = _require_positive("tol", tol)
    atol = _require_atol(atol)
    try:
        want = np.asarray(expected, dtype=float)
    except (TypeError, ValueError):
        want = np.asarray([np.nan])
    if want.shape != (2,) or not np.all(np.isfinite(want)) or want[0] > want[1]:
        raise StatlibError("expected must be two finite numbers (lower, upper), lower first; "
                           f"got {expected!r}")
    known = _mistake_pairs(mistakes, want, tol, atol, want.shape)
    if value is None:
        print(f"{label}: no answer yet (replace None with your interval: (lower, upper))")
        return False
    advice = _result_advice(value, interval=True)
    if advice is not None:
        print(f"{label}: not yet ({advice})")
        return False
    try:
        got = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        print(f"{label}: not yet (an interval is two numbers in brackets: (lower, upper); got {value!r})")
        return False
    if got.shape != (2,):
        print(f"{label}: not yet (an interval is two numbers in brackets: (lower, upper); "
              f"got {got.size} value(s))")
        return False

    def close(a, b):
        return bool(_within(a, b, tol, atol))

    center, margin = (want[0] + want[1]) / 2.0, (want[1] - want[0]) / 2.0
    if close(got[0], want[0]) and close(got[1], want[1]):
        print(f"{label}: correct")
        return True
    # Final pass of Block 3 (R1): ends that are the right ones rounded never get a mistake's reply
    rounded_ends = np.all(np.isfinite(got)) and all(
        _rounded(float(g), float(w)) or close(g, w) for g, w in zip(got, want, strict=True))
    for wrong, reply in ([] if rounded_ends else known):
        if close(got[0], wrong[0]) and close(got[1], wrong[1]):
            print(f"{label}: not yet ({reply})")
            return False
    if say_rounded and rounded_ends:
        print(f"{label}: not yet (your ends are the right ones rounded: keep more digits, as many as the "
              "exercise asks, or type the expressions)")
        return False
    in_percent = got[1] >= 1 and close(got[0] / PERCENT, want[0]) and close(got[1] / PERCENT, want[1])
    if 0 <= want[0] and want[1] <= 1 and in_percent:
        print(f"{label}: not yet (your ends look like percentages: a share or a probability is written "
              "between 0 and 1)")
        return False
    if close(got[0], want[1]) and close(got[1], want[0]):
        print(f"{label}: not yet (the lower end comes first: (lower, upper))")
        return False
    if close(got[0], center) and close(got[1], margin):
        print(f"{label}: not yet (these look like the center and the margin: the interval is "
              "(center - margin, center + margin))")
        return False
    if close(got[0], want[0]) or close(got[1], want[1]):
        print(f"{label}: not yet (one end is right, the other is not)")
        return False
    print(f"{label}: not yet (try again)")
    return False


DECISION_REJECT = "reject H0"
DECISION_KEEP = "do not reject H0"
DECISION_WORDS = (DECISION_REJECT, DECISION_KEEP)
# read-only (a notebook cell cannot change it by accident): the course's other ways of saying the same
DECISION_SYNONYMS = MappingProxyType({
    "reject": DECISION_REJECT, "reject the null": DECISION_REJECT,
    "reject the null hypothesis": DECISION_REJECT,
    "do not reject": DECISION_KEEP, "fail to reject": DECISION_KEEP, "fail to reject H0": DECISION_KEEP,
    "don't reject": DECISION_KEEP, "don't reject H0": DECISION_KEEP, "not reject": DECISION_KEEP,
    "fail to reject the null": DECISION_KEEP, "do not reject the null": DECISION_KEEP,
    # Block 3 review (B6): the long forms
    "do not reject the null hypothesis": DECISION_KEEP, "fail to reject the null hypothesis": DECISION_KEEP,
    "don't reject the null hypothesis": DECISION_KEEP, "not reject the null hypothesis": DECISION_KEEP,
    "don't reject the null": DECISION_KEEP, "not reject H0": DECISION_KEEP,
    "we do not reject H0": DECISION_KEEP,
    # Final pass of Block 3 (R14): more ways of saying "do not reject H0"
    "we fail to reject H0": DECISION_KEEP, "we fail to reject the null hypothesis": DECISION_KEEP,
    "retain H0": DECISION_KEEP, "we retain H0": DECISION_KEEP, "H0 is retained": DECISION_KEEP,
    "we reject H0": DECISION_REJECT, "H0 is rejected": DECISION_REJECT, "H0 rejected": DECISION_REJECT,
    "H0 is not rejected": DECISION_KEEP, "H0 not rejected": DECISION_KEEP})
# A decision that says H0 holds: the reply explains that H0 is never accepted (Block 3 review, B6)
H0_TRUE_WORDS = ("h0 is true", "h0 true", "h0 holds", "keep h0", "h0 is correct", "h0 is right")
# The two errors of a test, and the answer "no error" (the decision is right): notebook 15
ERROR_NONE, ERROR_TYPE_I, ERROR_TYPE_II = "no error", "Type I", "Type II"
ERROR_WORDS = (ERROR_NONE, ERROR_TYPE_I, ERROR_TYPE_II)
ERROR_SYNONYMS = MappingProxyType({
    "type 1": ERROR_TYPE_I, "type i error": ERROR_TYPE_I, "type 1 error": ERROR_TYPE_I, "i": ERROR_TYPE_I,
    "1": ERROR_TYPE_I, "a type I error": ERROR_TYPE_I, "a false alarm": ERROR_TYPE_I,
    "false alarm": ERROR_TYPE_I,
    "type 2": ERROR_TYPE_II, "type ii error": ERROR_TYPE_II, "type 2 error": ERROR_TYPE_II,
    "ii": ERROR_TYPE_II,
    "2": ERROR_TYPE_II, "a type II error": ERROR_TYPE_II, "a miss": ERROR_TYPE_II, "miss": ERROR_TYPE_II,
    # not "no" (final pass, R6): to "is your decision right, or an error?" a "no" means "not right"
    "none": ERROR_NONE, "right": ERROR_NONE, "correct": ERROR_NONE,
    "the decision is right": ERROR_NONE, "the decision is correct": ERROR_NONE,
    "no error at all": ERROR_NONE})
# The methods of the course, for "choosing the method" (notebook 21, Block 4), and their other names
METHOD_WORDS = ("t interval", "t test", "proportion test", "regression", "correlation test",
                "chi-square goodness of fit", "chi-square independence", "one-way ANOVA", "control chart")
METHOD_SYNONYMS = MappingProxyType({
    "t confidence interval": "t interval", "confidence interval for a mean": "t interval",
    "one-sample t test": "t test", "one sample t test": "t test", "t-test": "t test",
    "test for a mean": "t test",
    "z test for a proportion": "proportion test", "one-proportion z test": "proportion test",
    "test for a proportion": "proportion test",
    "linear regression": "regression", "least squares": "regression",
    "simple linear regression": "regression",
    "pearson correlation test": "correlation test", "test of correlation": "correlation test",
    "correlation": "correlation test",
    "goodness of fit": "chi-square goodness of fit", "goodness-of-fit test": "chi-square goodness of fit",
    "chi-square goodness-of-fit test": "chi-square goodness of fit",
    "chi-square test of goodness of fit": "chi-square goodness of fit",
    "chi-square test of independence": "chi-square independence",
    "test of independence": "chi-square independence", "independence test": "chi-square independence",
    "contingency table test": "chi-square independence",
    "anova": "one-way ANOVA", "one way anova": "one-way ANOVA", "analysis of variance": "one-way ANOVA",
    "f test": "one-way ANOVA",
    "control charts": "control chart", "x-bar chart": "control chart", "p chart": "control chart",
    "c chart": "control chart"})


WORD_PUNCTUATION = re.compile(r"[.,;:!?'\"`()]")
NULL_HYPOTHESIS = re.compile(r"\bh ?[0o]\b")      # H0, H_0, H 0, Ho -> h0


def _word(text: str) -> str:
    """A word as it is compared: lower case, punctuation removed, "-" and "_" read as spaces, single
    spaces, and H0 written in any of the usual ways (H0, H_0, H 0, Ho) read as h0."""
    text = WORD_PUNCTUATION.sub("", text.lower().replace("-", " ").replace("_", " "))
    return NULL_HYPOTHESIS.sub("h0", " ".join(text.split()))


def check_choice(label: str, value, expected: str, choices: Sequence[str],
                 synonyms: Mapping[str, str] | None = None) -> bool:
    """Check an answer that is a word, such as "reject H0", and say so in one line.

    The same manners as ``check``: one line, True or False, the expected word is never shown and an
    answer never raises. The answer is normalised (capitals, spaces, punctuation, "-" and "_" do not
    matter; H0, H_0 and Ho are the same) and
    mapped through ``synonyms`` (for example DECISION_SYNONYMS: "fail to reject" is "do not reject H0").
    ValueError only for a mistake of the notebook (``expected`` not among ``choices``).
    """
    if isinstance(choices, str) or not all(isinstance(choice, str) for choice in choices):
        raise StatlibError(f"choices must be a list of words, got {choices!r}")
    words_only = isinstance(synonyms, Mapping) and all(
        isinstance(key, str) and isinstance(word, str) for key, word in synonyms.items())
    if synonyms is not None and not words_only:
        raise StatlibError(f"synonyms must map words to words, got {synonyms!r}")
    table = {_word(key): _word(word) for key, word in (synonyms or {}).items()}
    words = [_word(choice) for choice in choices]
    if not isinstance(expected, str) or table.get(_word(expected), _word(expected)) not in words:
        raise StatlibError(f"expected must be one of the choices {list(choices)!r}, got {expected!r}")
    if value is None:
        print(f"{label}: no answer yet (replace None with your answer, a word in quotes)")
        return False
    if isinstance(value, (bool, np.bool_)):
        print(f'{label}: not yet (the answer is a word, typed in quotes, such as "{choices[0]}": True and '
              "False "
              "are not words)")
        return False
    if not isinstance(value, str):
        print(f'{label}: not yet (type the word in quotes: "...", with your word in place of the dots)')
        return False
    answer = table.get(_word(value), _word(value))
    if answer not in words:
        if (answer.startswith("accept") or answer in H0_TRUE_WORDS) and _word(DECISION_KEEP) in words:
            print(f"{label}: not yet (H0 is never accepted: the data give a reason to reject it, or they do "
                  f"not; the words are: {', '.join(choices)})")
            return False
        print(f"{label}: not yet (not one of the words: {', '.join(choices)})")
        return False
    if answer == table.get(_word(expected), _word(expected)):
        print(f"{label}: correct")
        return True
    print(f"{label}: not yet, try again")
    return False


# ---------------------------------------------------------------------------
# The student guide: one text, shown by sl.guide(), by notebook 00 and by the home page of the site
# ---------------------------------------------------------------------------
GUIDE_START = (
    ("Open a notebook",
     "Click its name on the home page. The first time, the browser prepares Python: wait about a minute. "
     "What you see at first (numbers, plots) was stored when the notebook was made: nothing has run yet."),
    ("Run everything, first",
     "Click the button with two triangles (>>) in the bar at the top; a window asks about restarting "
     "the kernel (the Python behind the page): click Confirm Kernel Restart. Or use the menu Run > Run All "
     "Cells. Do this every time you open a notebook: each cell needs the cells above it. The run stops at "
     "the first red message."),
    ("Run one cell",
     "Click inside a grey box (a code cell) and press Shift+Enter, or click the single triangle in the bar "
     "at the top. Enter alone only starts a new line."),
    ("Answer an exercise",
     "Replace None with your answer and press Shift+Enter. The lines to change start with my_ and are above "
     "the line that starts with # ----; in a 'Fill in' exercise (from notebook 08 on) it is the line return "
     "None, and the cell "
     "below it does the check: run that one too. The reply is 'correct', 'not yet' (with the reason) or "
     "'no answer yet'. Try as many times as you like."),
    ("Keep your work",
     "Your changes stay in this browser on this computer only. To keep a notebook or hand it in: "
     "menu File > Download; the file to hand in is the one that ends with .ipynb."),
)

# on paper, in Python, the usual mistake
GUIDE_TYPING = (
    ("3.5", "3.5", "3,5 (a comma: Python reads the two numbers 3 and 5)"),
    ("2 to the power 10", "2 ** 10",
     "2^10 (no red message with whole numbers: Python computes something else, here 8)"),
    ("3x,  2(x + 1)", "3 * x,  2 * (x + 1)", "3x,  2(x + 1) (the product is always written)"),
    ("1 over 2n,  x to the power 1/2", "1 / (2 * n),  x ** (1 / 2)",
     "1 / 2 * n,  x ** 1 / 2 (brackets around a denominator and an exponent)"),
    ("one third, the square root of 2", "1 / 3,  np.sqrt(2)",
     "0.33,  1.41 (type the expression, not a rounded number)"),
    ("e to the power -2,  ln 5", "np.exp(-2),  np.log(5)", "e**(-2),  ln(5),  exp(-2)"),
    ("pi", "np.pi", "pi"),
    ("95%, as a probability", "0.95", "95 (probabilities and confidence levels are shares between 0 and 1)"),
    ("a list of numbers", "[2.1, 3.4, 1.8]", "2.1 3.4 1.8"),
    ("a column of a table", "df[\"speed [km/s]\"]",
     "df[speed],  df[\"speed\"] (in quotes, exactly as the header, unit included)"),
    ("an interval", "(0.21, 0.35)", "0.21-0.35,  [0.21; 0.35]"),
    ("a decision", "\"reject H0\"   or   \"do not reject H0\"", "reject (without quotes)"),
    ("a word answer: yes, no, a letter such as A", "\"yes\",  \"no\",  \"A\"",
     "yes,  A (without quotes Python looks for a name; every word or letter that is an answer is in quotes)"),
    ("true, false (Python's own yes and no)", "True, False", "true,  \"True\""),
)
GUIDE_TYPING_RULE = ("np. is for numbers (np.sqrt, np.exp, np.mean), pd. for tables (pd.read_csv), "
                     "stats. for the distributions of scipy (stats.norm.cdf) and sl. for the course library "
                     "(sl.summary, "
                     "sl.load). "
                     "A probability is always a share between 0 and 1, never a percentage.")

# what the last line of a red message says, what it means, what to do
GUIDE_ERRORS = (
    ("NameError: name 'np' is not defined   (or 'sl', 'pd', 'plt', 'stats', 'df', ...)",
     "The cell was run before the cells above it.",
     "Run the whole notebook: the >> button, or Run > Run All Cells."),
    ("NameError: name 'sqrt' is not defined   (or 'exp', 'log', 'mean', 'pi', ...)",
     "A function or a constant was typed without np. in front.",
     "Write np.sqrt(2), np.mean(x). See 'How to type mathematics'."),
    ("NameError: name 'my_x' is not defined",
     "The line my_x = ... was deleted, or was typed with two = signs.",
     "Type it again above the line # ----, with one = sign: my_x = None."),
    ("NameError: name '...' is not defined   (any other name)",
     "A name is used that Python does not know: often a typing mistake.",
     "Check the spelling, capital letters included."),
    ("KeyError: 'speed'   (a column name)",
     "A column of a table was asked for by a name that is not its header.",
     "Type the header exactly, unit included: df[\"speed [km/s]\"]. df.columns lists the headers (the table "
     "may have another name than df: the name on the left of sl.load(...))."),
    ("DataFileError: there is no data set called ...",
     "The name of a data set is misspelt, or the notebook was moved away from its data folder.",
     "Use the name the message suggests; sl.datasets() lists them all."),
    ("FileNotFoundError: ... No such file or directory",
     "A file was asked for that is not where the notebook looks for it.",
     "Course data: use sl.load(\"name\"). Your own file: upload it next to the notebook first (see 'How do "
     "I ... upload my own file?')."),
    ("ModuleNotFoundError: No module named 'statlib'   (or: The course files could not be reached)",
     "The browser did not let the site give Python the course files: a private window, or a locked school or "
     "company profile, can block it.",
     "Open the site in a normal (not private) window of Chrome, Edge or Firefox, reload the page and run "
     "everything again."),
    ("StatlibError: ...",
     "A course function was given something it cannot use (an empty list, 95 instead of 0.95, missing "
     "values).",
     "Read the words after StatlibError: they say what to change."),
    ("SyntaxError: invalid decimal literal",
     "A product without its sign (3x), or a unit after a number (3.5m).",
     "Write 3 * x; type the number without its unit."),
    ("SyntaxError: invalid syntax   or   '(' was never closed",
     "A bracket is missing, nothing is typed after =, or something that is not Python was typed "
     "(a word, %, :).",
     "Look at the place marked with ^ under the line, and at the line before it."),
    ("SyntaxError: invalid character ...",
     "A sign was pasted from a document: a long minus, a multiplication cross, a curly quote.",
     "Type the signs - * / and \" on the keyboard."),
    ("IndentationError: unexpected indent",
     "A line starts with a space.",
     "Lines start at the left edge; only the lines inside def or for are moved right, by four spaces."),
    ("TypeError: 'int' object is not callable   (or 'float', ...)",
     "A product without its sign before a bracket: 2(3 + 1).",
     "Write 2 * (3 + 1)."),
    ("AssertionError   (nothing after it)",
     "You changed a number in an example. The cell compares its result with a checked value, "
     "and they no longer agree. Nothing is broken.",
     "Put the old number back, or delete the line that starts with assert and go on."),
    ("... : not yet (...)",
     "This is not an error: the cell ran, and your answer is not the expected one.",
     "Read the words in brackets and try again."),
    ("A cell shows [*] and never finishes",
     "Python is busy, or stuck. (The first time you open the site, a minute or two of [*] is normal: wait.)",
     "Menu Kernel > Restart Kernel, then run everything again."),
)

# how do I ...
GUIDE_HOW = (
    ("get an empty cell (for sl.guide(), or for an 'Explore' exercise)",
     "click the + in the bar at the top: a new grey box appears under the cell you were in. Type in it, "
     "press Shift+Enter."),
    ("type in a cell that says # your code here",
     "a line that starts with # is a comment. Click at its end, press Enter, and type on the new line."),
    ("see the columns of a table",
     "type df.columns (or df.head() for the first rows) in a cell and run it."),
    ("know where a data set comes from",
     "type sl.source(\"name\"): it prints its source, licence and what the course changed in it."),
    ("upload my own file (Homework 6 and 12)",
     "click the folder icon on the left, then the Upload button (an arrow pointing up), and choose the file: "
     "it "
     "appears next to the notebooks. Then read it with sl.read_raw(\"my_file.csv\")."),
    ("undo a change",
     "Ctrl+Z (Cmd+Z on a Mac) inside the cell. To clear an answer, type None again."),
    ("repair a text cell that turned into strange symbols ($, **)",
     "you double-clicked it. Press Shift+Enter."),
    ("see what a cell is doing",
     "look at its left: [ ] not run yet, [*] running, a number such as [5] finished."),
    ("stop a cell that never finishes",
     "menu Kernel > Restart Kernel, then run everything again."),
    ("get the original notebook back, or a version corrected by my instructor",
     "the browser keeps showing your copy. Menu File > Open..., right-click the notebook, Delete; "
     "then open it again from the home page."),
)

GUIDE_WORDS = (
    ("cell", "one box of the notebook: text, or code (a grey box)"),
    ("to run a cell", "to make Python execute its code: Shift+Enter"),
    ("output", "what appears under a code cell after it has run: numbers, a plot, a red message"),
    ("kernel", "the Python that runs behind the notebook; 'restart the kernel' means: start it afresh "
               "(what you typed in the cells stays, what Python had computed is forgotten)"),
    ("# comment", "everything after # on a line is for the reader; Python ignores it"),
    ("variable", "a name for a value: n = 20"),
    ("None", "'nothing yet': the place where your answer goes"),
    ("DataFrame (df)",
     "a table: rows are the observations, columns the variables; headers carry the unit in brackets"),
    ("np, pd, plt, stats, sl", "the tools every notebook loads: NumPy (numbers), pandas (tables), plots, "
                               "scipy.stats (distributions), and the course library"),
    ("seed", "the starting number of a simulation: the same seed gives the same random numbers"),
    ("assert", "a line that stops the cell if a check fails: this is how the notebooks check themselves"),
)

GUIDE_TOPICS = {"start": "Five steps", "typing": "How to type mathematics", "errors": "When you see red",
                "how": "How do I ...", "words": "Words"}
GUIDE_WIDTH = 100               # characters per line of the printed guide


def guide(topic: str | None = None) -> None:
    """Print the student guide, or one part: "start", "typing", "errors", "how" or "words".

    The same text is on the home page of the course site and in notebook 00. Type ``sl.guide()``
    in any code cell, at any time; ``sl.guide("errors")`` shows only what the red messages mean.
    """
    import textwrap

    if topic is not None and topic not in GUIDE_TOPICS:
        print(f"sl.guide(): the parts are {', '.join(repr(name) for name in GUIDE_TOPICS)}; "
              "with nothing in the brackets the whole guide is printed")
        return
    wanted = GUIDE_TOPICS if topic is None else {topic: GUIDE_TOPICS[topic]}

    def wrapped(text: str, indent: str) -> str:
        return textwrap.fill(text, GUIDE_WIDTH, initial_indent=indent, subsequent_indent=indent)

    for name, title in wanted.items():
        print(title.upper())
        if name == "start":
            for number, (step, text) in enumerate(GUIDE_START, start=1):
                print(wrapped(f"{number}. {step}. {text}", "  "))
        elif name == "typing":
            for paper, python, mistake in GUIDE_TYPING:
                print(f"  {paper}")
                print(f"      write: {python}")
                if mistake:
                    print(wrapped("not:   " + mistake, "      "))
            print(wrapped(GUIDE_TYPING_RULE, "  "))
        elif name == "errors":
            print("  Read the LAST line of the red message, and the line that starts with 'Hint' next to it.")
            for message, meaning, remedy in GUIDE_ERRORS:
                print(f"  {message}")
                print(wrapped(meaning + " " + remedy, "      "))
        elif name == "how":
            for question, answer in GUIDE_HOW:
                print(wrapped(f"... {question}?", "  "))
                print(wrapped(answer[:1].upper() + answer[1:], "      "))
        else:
            for word, meaning in GUIDE_WORDS:
                print(wrapped(f"{word}: {meaning}", "  "))
        print()


# ---------------------------------------------------------------------------
# A hint next to the usual error messages of a beginner
# ---------------------------------------------------------------------------
HINT_LABEL = "Hint (MATH 205): "
FUNCTION_NAMES = {"exp": "exp", "sqrt": "sqrt", "log": "log", "ln": "log", "mean": "mean", "median": "median",
                  "std": "std", "var": "var", "abs": "abs", "sum": "sum", "root": "sqrt", "radq": "sqrt",
                  "average": "mean", "media": "mean"}
CONSTANT_NAMES = {"pi": "np.pi", "e": "np.e", "inf": "np.inf", "infinity": "np.inf"}
E_NAME = "e"                    # e^-0.9323 is np.exp(-0.9323), as the guide's typing table says (review B6)
E_ADVICE = ("e to a power is written np.exp(...): e^-2 is np.exp(-2), and e^(-t/5) is np.exp(-t / 5); the "
            "number e alone is np.e.")
ARRAY_TO_NUMBER = ("only length-1 arrays", "only 0-dimensional arrays",
                   "only size-1 arrays")                # numpy's words when math.sqrt gets an array
WORD_NAMES = {"true": "True", "false": "False", "none": "None"}
ANSWER_WORDS = ("yes", "no")    # a word answer typed without quotes
# Corrections of 2026-11-28 (beginner review B2): a decision or a method of notebooks 15-21 typed without
# quotes; single words only (a name of two words is a SyntaxError, see DECISION_HINT_WORDS)
ANSWER_NAMES = ("reject", "regression", "correlation", "anova", "goodness", "independence")
UNQUOTED_WORDS = re.compile(r"^my_\w*\s*=\s*[A-Za-z][\w\s'-]*$")     # my_x = reject H0 (no quotes, no signs)
COMMENT_SIGN = "#"              # the answer lines end with a comment: the hint reads the code before it
COUNTING_NAMES = {"perm": "math.perm(62, 8)", "comb": "math.comb(40, 5)", "factorial": "math.factorial(5)",
                  "binomial": "math.comb(40, 5)", "choose": "math.comb(40, 5)"}
GROUPBY_WORD = "GroupBy"         # np.var(groups) fails inside pandas: "GroupBy.var() got an unexpected ..."
GROUPBY_ADVICE = ("np.var, np.std and np.mean do not work on groups (the result of .groupby): use the "
                  "groups' own method, for example subgroups.var(ddof=0) (divisor n) or "
                  "subgroups.var(ddof=1) (divisor n - 1).")      # Block 3 review, B11
KEY_ERROR_PREFIX = "Column not found: "                  # pandas 3 writes KeyError('Column not found: x')
SETUP_NAMES = ("np", "pd", "plt", "stats", "sl", "interact", "FloatSlider", "IntSlider", "SEED", "rng")
GUIDE_PARTS_TYPED = ("guide", "errors", "typing", "start", "how", "words")
RUN_ALL = "run the whole notebook first (the >> button, or the menu Run > Run All Cells)"
SAMPLE = {"exp": "2", "log": "2", "sqrt": "2", "abs": "-2"}      # a number to show in "np.exp(2)"
TABLE_NAME_ADVICE = ("If that does not help: in this notebook the table may have another name: look for "
                     "the line ... = sl.load(...); "
                     "the name on its left is the name of the table")


def _syntax_hint(message: str) -> str | None:
    if "leading zeros" in message:
        return "a number cannot start with 0. If this is a decimal comma, write 3.05 with a point, not 3,05."
    if "decimal literal" in message or "imaginary literal" in message:
        return ("a product must be written with its sign: 3 * x, not 3x. If it is a unit after a number "
                "(3.5m), type the number only: the unit is in the column header.")
    if any(words in message for words in ("never closed", "unmatched", "does not match", "incomplete input")):
        return "count the brackets near the place marked with ^: every ( needs its ), every [ its ]."
    if "unterminated string" in message:
        return "a quote has no partner. Text and column names are written between two quotes, \"like this\"."
    if "invalid character" in message or "non-printable" in message:
        return ("a sign pasted from a document is not a keyboard sign. Type - * / ** and \" on the keyboard, "
                "and delete the spaces that came with the paste.")
    if "cannot assign" in message or "Maybe you meant '=='" in message:
        return "one = sign only, with the name (my_...) on its left: my_x = 3.5, not 3.5 = my_x."
    if "expected ':'" in message:
        return "a line that starts with def, for or if ends with a colon."
    if "indent" in message:
        return ("lines start at the left edge; only the lines inside def or for are moved right, "
                "by four spaces. Delete the spaces at the start of the line.")
    if message.startswith("invalid syntax"):
        return ("Python cannot read the place marked with ^. The usual causes: nothing after =, a product "
                "without its sign (2 x), a % sign after a number (write 0.95, not 95%), a unit after a "
                "number (write 6.6, not 6.6 m/s), a missing bracket.")
    return None


def _first_word(phrase: str) -> str:
    """The first word of a phrase as `_word` reads it ("one-way ANOVA" -> "one", "don't reject" -> "dont")."""
    words = _word(phrase).split()
    return words[0] if words else ""


# The first words of the decisions and the methods (final pass of Block 4, re-check N3): only a line that
# starts with one of them gets the quote hint, so my_x = sqrt 2 keeps the hint about a missing bracket
ANSWER_FIRST_WORDS = frozenset(_first_word(phrase) for phrase in (
    *DECISION_WORDS, *DECISION_SYNONYMS, *METHOD_WORDS, *METHOD_SYNONYMS))


def _word_hint(line: str) -> str | None:
    """Words typed without quotes after my_... = (my_decision = reject H0, my_method_4 = one-way ANOVA): a
    SyntaxError whose line is only words (corrections of 2026-11-28, beginner review B2). The trailing
    comment of the answer line is ignored, and the first word must start a decision or a method (final
    pass, re-check N1 and N3)."""
    code = line.split(COMMENT_SIGN, 1)[0].strip()
    if UNQUOTED_WORDS.match(code) and _first_word(code.split("=", 1)[1]) in ANSWER_FIRST_WORDS:
        return (f"a word answer is typed in quotes: \"{DECISION_REJECT}\" or \"{DECISION_KEEP}\" for a "
                "decision, a method of notebook 21 such as \"one-way ANOVA\".")
    return None


def hint_for(error: BaseException) -> str | None:
    """One sentence of advice for the errors a beginner meets most often, or None.

    Used by the notebooks to add a line next to the red message (see ``sl.guide("errors")``); it
    looks only at the kind of error and at its text.
    """
    text = str(error)
    if isinstance(error, SyntaxError):                    # IndentationError is one of them
        return _word_hint(error.text or "") or _syntax_hint(error.msg or "")
    if isinstance(error, (StatlibError, DataFileError)):
        return None                                       # its message already says what to do
    if isinstance(error, KeyError):
        name = text.strip("'\"")
        name = name[len(KEY_ERROR_PREFIX):] if name.startswith(KEY_ERROR_PREFIX) else name
        return (f"there is no column {name!r}: a column is asked for by its header, typed exactly, unit "
                "included "
                "(for example df[\"speed [km/s]\"]). Run df.columns to see the headers (use the name of your "
                "table, the name on the left of sl.load(...), in place of df). A name that holds a header "
                "(such as "
                "period in notebook 01) is typed without quotes.")
    if isinstance(error, FileNotFoundError):
        return ("the file is not next to the notebook. The course data sets are read with sl.load(\"name\") "
                "(sl.datasets() lists them); a file of your own must be uploaded next to the notebook first.")
    if isinstance(error, AssertionError):
        if text:
            return None                                   # the check says itself what failed
        return ("this cell compares its result with a checked value (the line that starts with assert). "
                "You changed something, so they no longer agree: nothing is broken. Put the old value back, "
                "or delete that line and go on.")
    if isinstance(error, NameError):
        name = text.split("'")[1] if text.count("'") >= 2 else ""
        small = name.lower()
        if name == "df":
            return (f"'df' is the usual name of a table, defined by a cell above: {RUN_ALL}. "
                    f"{TABLE_NAME_ADVICE}.")
        if name in SETUP_NAMES:
            return f"'{name}' is defined by a cell above: {RUN_ALL}."
        if name.startswith("my_"):
            return (f"the line {name} = ... is missing, or was typed with two = signs. Type it again above "
                    f"the line # ----, with one = sign, for example {name} = None.")
        if small in FUNCTION_NAMES:
            proper = FUNCTION_NAMES[small]
            return (f"write np.{proper}(...) with np. in front, your number in the brackets: "
                    f"np.{proper}({SAMPLE.get(proper, 'x')}).")
        if small == E_NAME:
            return E_ADVICE
        if small in CONSTANT_NAMES:
            return f"write {CONSTANT_NAMES[small]}."
        if small in ANSWER_WORDS:
            return (f"if the exercise asks for the word, write it in quotes: \"{small}\". (True and False, "
                    "with "
                    "a capital letter and no quotes, are Python's own yes and no.)")
        if small in ANSWER_NAMES:
            function = (f" If you meant the function, write sl.{small}(...) with sl. in front."
                        if callable(globals().get(small)) else "")       # sl.correlation (re-check N3)
            return (f"a word answer is typed in quotes: \"{name}\" (a decision: \"{DECISION_REJECT}\" or "
                    f"\"{DECISION_KEEP}\"; a method: one of sl.METHOD_WORDS, for example "
                    f"\"correlation test\").{function}")
        if small in WORD_NAMES and name != WORD_NAMES[small]:
            return f"write {WORD_NAMES[small]} (capital letter, no quotes)."
        if small in COUNTING_NAMES:
            return f"write {COUNTING_NAMES[small]}, with math. in front (the counting functions of Python)."
        if len(name) == 1 and name.isupper():
            return (f"a word or a letter that is an answer is written in quotes: \"{name}\". (C(n, k) and "
                    "P(n, k) of the counting rules are written math.comb(n, k) and math.perm(n, k).)")
        if name in GUIDE_PARTS_TYPED:
            return "the guide is called with sl. and quotes: sl.guide() or sl.guide(\"errors\")."
        return (f"Python does not know the name '{name}'. Either it is a typing mistake (capital letters "
                f"count), or the cell that defines it has not run: {RUN_ALL}.")
    if isinstance(error, TypeError):
        if "'NoneType' object is not callable" in text:
            return "the word None is still there: delete it, and type your answer in its place."
        if "is not callable" in text:
            return "a product must be written with its sign: 2 * (3 + 1), not 2(3 + 1)."
        if "unsupported operand type(s) for ^" in text:
            return "a power is written with two stars: x ** 3, not x^3."
        if GROUPBY_WORD in text and "unexpected keyword argument" in text:
            return GROUPBY_ADVICE
        if "NoneType" in text:
            return "a value is still None: replace None with your answer (or run the cell that computes it)."
        if any(words in text for words in ARRAY_TO_NUMBER):
            return ("a function of math. (math.sqrt, math.exp, math.log) takes one number; for a column or "
                    "an array write np.sqrt, np.exp, np.log.")
    if isinstance(error, AttributeError) and "module 'numpy'" in text:
        name = text.split("'")[3] if text.count("'") >= 4 else ""
        return f"np has nothing called '{name}': check the spelling (see sl.guide(\"typing\"))."
    return None


def _install_hints() -> bool:
    """In a notebook, print ``hint_for`` next to the red message of an error. Returns True when installed.

    A function is registered for IPython's event "post_run_cell" (as in MATH 331's odelib): the red
    message is shown and the notebook stops exactly as without this library; one line is added.
    """
    try:
        shell = get_ipython()                             # noqa: F821  (defined by IPython only)
    except NameError:
        return False
    if shell is None or not hasattr(shell, "events"):
        return False
    if getattr(shell, "_math205_hints", False):           # the library was imported twice: once is enough
        return True

    def after_cell(result):
        try:
            error = getattr(result, "error_in_exec", None) or getattr(result, "error_before_exec", None)
            hint = hint_for(error) if error is not None else None
            if hint:
                import sys
                print(HINT_LABEL + hint, file=sys.stderr)
        except Exception:                                 # a hint must never add an error of its own
            pass

    shell.events.register("post_run_cell", after_cell)
    shell._math205_hints = True
    return True


HINTS_INSTALLED = _install_hints()
