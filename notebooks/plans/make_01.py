"""Build notebook 01, "First steps with data: reading and curating a raw file", from the cells below.

    python plans/make_01.py              # write and execute (outputs are stored)
    python plans/make_01.py --no-run     # write only

Run from the notebooks folder. Session 1: the instructor runs the first cells on the screen. Session 4:
the first code students type (Part A, Exercises 1-2, in class). Part B (curating a raw file) at home,
and again at the start of the data projects (Homework 6 and 12), which point to its closing checklist.
"""

from nbbuild import Builder, setup_code

NOTEBOOK = Builder("01_First_Steps_with_Data.ipynb", __doc__)
md, code = NOTEBOOK.md, NOTEBOOK.code

md(r"""
# 01 - First steps with data: reading and curating a raw file

**MATH 205 - Statistics.** Lecture plan: Sessions 1 (demo) and 4 (your first code); the data projects.

**References.** Ross 1.2-1.4 (data collection, inference, populations and samples) and 2.1-2.2 (data
sets and how to show them); Devore 1.1 (populations, samples and processes). Data: a pendulum
laboratory generated for the course (`pendulum_lab`, and the same session as typed in, with mistakes:
`raw_pendulum_lab`); the EUR/USD exchange rate as delivered by FRED (`raw_eurusd_daily`).

**What you will learn.**
1. Run a cell; type a number and a formula in Python; keep a value in a variable.
2. Read a course data set into a table, and pick a column, a row, a group.
3. Curate a raw file: read it as text, find what is wrong, change it one logged step at a time, and say
   why.

**Plan.** In class (Session 4, 10 minutes): run everything, then Exercises 1 and 2 (**Part A**). At home
(about 50 minutes): Sections 3-5 (**Part B**, the curation) and Exercises 3-5. Notebook 03 is the other
notebook of Session 4: all of it at home. Notebook 00 explains the buttons; `sl.guide()` in any cell
prints the guide.
""")

md(r"""
## 1. Theory in brief

* **Population, sample, variable.** The population is everything we want to know about (every timing
  this pendulum could give); the sample is what we measured (48 timings); a variable is one property
  measured on each unit (length, period). Inference goes from the sample to the population (Ross 1.3-1.4).
* **A measurement has a unit.** In the course data the unit is in the column header, in brackets:
  `length [m]`, `period of 10 swings [s]`. A number without its unit is not a measurement.
* **A table (DataFrame).** Rows are the observations, columns the variables. `df["length [m]"]` is one
  column; `df.loc[3]` the row whose index is 3 (the index starts at 0); `df.groupby("operator")` makes
  groups.
* **Curation** is what turns a raw file into data that can be analysed: units written in the cells,
  decimal commas, missing values, numbers in the wrong unit, impossible values. The rule of the data
  projects: **every change is logged and justified; none is silent.** A value that cannot be told right
  is removed or marked, never guessed.
""")

code(setup_code(1))

md(r"""
## 2. The data first

`sl.load` reads a course data set and prints its columns, units and source. The pendulum laboratory:
3 operators (A, B, C) timed 10 swings of a pendulum, twice, at 8 lengths: 48 rows. A picture first:
the time of 10 swings against the length.
""")

code(r"""
df = sl.load("pendulum_lab")
period = "period of 10 swings [s]"
fig, ax = plt.subplots(figsize=FIGURE_SIZE)
for operator, group in df.groupby("operator"):
    ax.plot(group["length [m]"], group[period], "o", fillstyle="none", label=f"operator {operator}")
ax.set_xlabel("length [m]")
ax.set_ylabel(period)
ax.legend()
plt.show()
""")

md(r"""
The time grows with the length, but not along a straight line: it bends, as the model of Section 4
says (the square root of the length). The three operators agree to a fraction of a second.

A few ways to look at the table (run the cell): the first rows, one column, one row, one group.
""")

code(r"""
print(df.head())
print("one column, its mean:", df[period].mean())
print("the row with index 3 (the fourth row):")
print(df.loc[3])
print("operator A's rows:", len(df[df["operator"] == "A"]))
""")

md(r"""
## 3. Worked example (Part B): curating the raw file, step by step

The same laboratory session as it was typed in, with the mistakes of a real session. `sl.read_raw`
reads every column as **text** and reports what it sees; it changes nothing.
""")

code(r"""
raw = sl.read_raw("raw_pendulum_lab")
""")

md(r"""
The report: 48 rows; `length [m]`: 1 cell with a unit written in it; `period of 10 swings [s]`: 1 "n/a"
and 2 decimal commas. Now a `CurationLog`: each of its methods makes **one** change, prints it with its
reason, and records it.

**Steps 1 and 2: text to numbers.** In the length column, "0.200 m" (trial 18) loses its unit (the unit
is in the header). In the period column, the two decimal commas (trials 3 and 7) are read as points
and the "n/a" becomes a missing value: 3 rows. The log says "rows [20]": that is the **row index**,
which starts at 0, so row 20 is **trial 21**.
""")

code(r"""
log = sl.CurationLog("pendulum lab")
curated = log.to_numbers(raw, "length [m]", reason="numbers stored as text; the unit is in the header")
curated = log.to_numbers(curated, period, reason="numbers stored as text; decimal commas read as points")
""")

md(r"""
**Steps 3 and 4: a length in the wrong unit.** A laboratory pendulum is between 0.05 m and 3 m long.
`flag_impossible` lists the values outside that range and removes nothing: one value, 125 (trial 48),
which is 1.25 m typed in centimetres. `convert_units` multiplies that one row by 0.01.
""")

code(r"""
LENGTH_RANGE_M = (0.05, 3.0)            # a laboratory pendulum
CM_TO_M = 0.01
too_long = log.flag_impossible(curated, "length [m]", *LENGTH_RANGE_M,
                               reason="a lab pendulum is 0.05-3 m long")
curated = log.convert_units(curated, "length [m]", CM_TO_M, "m", rows=too_long,
                            reason="125 is 1.25 m typed in cm (the lengths of the session are 0.20-1.25 m)")
""")

md(r"""
**Steps 5 and 6: an impossible time.** A time of 10 swings is positive and below 100 s. One value is
outside: -17.91 s (trial 10). A sign slip cannot be told from a wrong reading of the watch, so the row
is **dropped**, and the log says why. (Flipping the sign would be a guess, even a plausible one.)
""")

code(r"""
PERIOD_RANGE_S = (0.0, 100.0)           # a time of 10 swings
negative = log.flag_impossible(curated, period, *PERIOD_RANGE_S, reason="a time is positive")
curated = log.drop_rows(curated, negative,
                        reason="negative time: a sign slip cannot be told from a wrong reading")
""")

md(r"""
**Step 7: the missing time.** Trial 21 has no time. Replacing it by a mean would invent a measurement:
the row is dropped.
""")

code(r"""
curated = log.drop_rows(curated, curated[period].isna(), reason="no time recorded (n/a in the raw file)")
print(f"{len(curated)} rows, {len(log.entries)} log entries")
print(f"mean period of 10 swings: curated {curated[period].mean():.4f} s; "
      f"the clean file {df[period].mean():.4f} s")
log.report();
""")

md(r"""
Result: **46 rows, 7 log entries**; the mean time of 10 swings is 16.5785 s. The clean file
`pendulum_lab` keeps the true values of the two rows we had to drop, and its mean is 16.5575 s. The
numbered list of `log.report()` is what goes into the one-page report of a data project.

**Check against the physics.** A simple pendulum of length L swings once in 2 pi sqrt(L / g) (g =
9.81 m/s^2): at L = 0.500 m, 1.4185 s, so 10 swings take 14.185 s. The 5 curated timings at 0.500 m
average 14.2380 s, 0.053 s longer: two of the five are operator C's, whose times run long (is that a
late stopwatch, or chance? Exercise 3 asks), and a difference this small can also be chance.
""")

code(r"""
G = 9.81                                # m/s^2
SWINGS = 10


def model_t10(length):
    # the time of 10 swings of a simple pendulum of this length [m]
    return SWINGS * 2 * np.pi * np.sqrt(length / G)


at_half = curated.loc[curated["length [m]"] == 0.5, period]
print(f"model at 0.500 m: one swing {model_t10(0.5) / SWINGS:.4f} s, 10 swings {model_t10(0.5):.3f} s")
print(f"the {len(at_half)} curated timings at 0.500 m: mean {at_half.mean():.4f} s")
""")

md(r"""
## 4. The model and where it fails

A range check finds only values **outside** the range. Suppose 0.53 m had been typed 0.35 m: it passes
every range check, but the model then expects 11.868 s for a timing near 14.604 s (the time at 0.53 m).
A comparison with the physics (the plot of the time against the length), or with the other timings at the
same length, shows such a row: it falls off the curve.

And a missing value is not repaired by a mean: that would add a measurement nobody made, and make the
data look more regular than they are. Curation **removes or marks**; it does not guess.
""")

code(r"""
print(f"model at 0.35 m: {model_t10(0.35):.3f} s; at 0.53 m: {model_t10(0.53):.3f} s")
""")

md(r"""
## 5. Slider: the model curve

Before you move it: if the length L doubles, does the time double?
""")

code(r"""
L_RANGE = (0.1, 2.0, 0.05)              # m: minimum, maximum, step
DEFAULT_L = 0.5


def show_model(L=DEFAULT_L):
    grid = np.linspace(L_RANGE[0], L_RANGE[1], 200)
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.plot(df["length [m]"], df[period], "o", fillstyle="none", label="the 48 timings")
    ax.plot(grid, model_t10(grid), "-", label="model 10 x 2 pi sqrt(L/g)")
    ax.plot([L, 2 * L], [model_t10(L), model_t10(2 * L)], "s", label="L and 2L")
    ax.set_xlabel("length [m]")
    ax.set_ylabel(period)
    ax.set_title(f"L = {L:.2f} m: {model_t10(L):.2f} s; 2L: {model_t10(2 * L):.2f} s "
                 f"(ratio {model_t10(2 * L) / model_t10(L):.4f})")
    ax.legend(loc="upper left")
    plt.show()


show_model()
""")

code(r"""
interact(show_model, L=FloatSlider(value=DEFAULT_L, min=L_RANGE[0], max=L_RANGE[1], step=L_RANGE[2],
                                   description="L [m]", continuous_update=False));
""")

md(r"""
*The static plot shows* L = 0.50 m: the model curve passes through the timings; at 2L = 1.00 m the time
is not twice as long. (Answer: no; the time grows by sqrt(2) = 1.4142 when L doubles.)

## 6. Exercises

Part A (Exercises 1 and 2) in class; Part B (Exercises 3-5) at home. Each has four steps: (a) predict,
on paper; (b) by hand, then check; (c) with code; (d) interpret, in one or two sentences.

**Reading a line of Python.** `my_power = None` keeps a value under a name: the name on the left, `=`,
the value on the right. Replace `None` by a number or a formula, for example `my_power = 2 ** 3`. Lines
that start with `#` are notes for the reader. In the cells you only run (with `for`, `def`, `df.loc`) you
do not need to understand every word yet: they come back when you need them.

**Exercise 1 - Python as a calculator.** (a) Predict what `3 + 4 * 2`, `(3 + 4) * 2`, `7 / 2`, `2 ** 3`
and `2 ^ 3` print. (b) Write the five values on paper. (c) In the answer cell type the Python for "two
to the third power"; once your answer is correct, the cell under it prints the five values: compare with
your paper. (d) Why is `^` not a power in Python? (See "How to type mathematics" in notebook 00.)
""")

code(r"""
my_power = None                 # two to the third, in Python

power_ok = sl.check("Exercise 1", my_power, 2 * 2 * 2)
""")

code(r"""
# (b) the five values, printed once your answer to (c) in the cell above is correct
if sl.solved(power_ok):
    print(3 + 4 * 2, (3 + 4) * 2, 7 / 2, 2 ** 3, 2 ^ 3)
""")

md(r"""
**Exercise 2 - A first formula (pendulum).** Operator A timed 10 swings at 0.200 m twice: 9.00 s and
9.05 s. (a) Predict: is one swing at 0.200 m more or less than 1 s? (b) By hand: the mean of the two
timings, then one swing (divide by 10). (c) Type the model for one swing at 0.200 m: `2 * np.pi *
np.sqrt(0.2 / 9.81)`. (d) Which is larger, the measured swing or the model, by how much, and one reason
why.
""")

code(r"""
my_mean_two = None              # s, mean of 9.00 and 9.05
my_one_swing = None             # s, one swing
my_model = None                 # s, the model 2 pi sqrt(L / g) at L = 0.2 m

two = df.loc[(df["operator"] == "A") & (df["length [m]"] == 0.2), period]
sl.check("Exercise 2, mean", my_mean_two, two.mean())
sl.check("Exercise 2, one swing", my_one_swing, two.mean() / SWINGS)
sl.check("Exercise 2, model", my_model, model_t10(0.2) / SWINGS);
""")

md(r"""
**Exercise 3 - A table: means by operator.** (a) Predict: whose mean time will be the largest? (b) The
cell below prints the three means; from them, by hand, C - A and C - B (to 4 decimals). (c) Type the
line that computes the three means: `df.groupby("operator")[period].mean()`. Here `period` (without
quotes) is the name that holds the header "period of 10 swings [s]" (Section 2); you may type the header
itself in quotes instead. (d) C's mean is the
largest, by about 0.05 s over A and 0.10 s over B: a late stopwatch, or chance? Say what would settle
it (Sessions 10 and 22 come back to it).
""")

code(r"""
for operator, mean in df.groupby("operator")[period].mean().items():
    print(f"operator {operator}: mean {mean:.4f} s")
""")

code(r"""
my_means = None                 # df.groupby("operator")[period].mean()
my_c_minus_a = None             # s, from the printed means
my_c_minus_b = None             # s, from the printed means

means = df.groupby("operator")[period].mean()
TABLE_ATOL = 1.5e-4             # two numbers read to 4 decimals: their difference is good to about 1e-4
sl.check("Exercise 3, means", my_means, means)
sl.check("Exercise 3, C - A", my_c_minus_a, means["C"] - means["A"], atol=TABLE_ATOL)
sl.check("Exercise 3, C - B", my_c_minus_b, means["C"] - means["B"], atol=TABLE_ATOL);
""")

md(r"""
**Exercise 4 - Curation counts.** (a) Look only at the report of `read_raw` (the first cell of Section 3)
and predict: how many rows will survive the curation? (b) Count on paper from that report (and the
impossible time it does not see).
(c) Type `len(curated)` and the mean time after curation, `curated[period].mean()`. (d) The curated mean
is not the clean file's mean: which two rows make the difference, and why?
""")

code(r"""
my_rows = None                  # rows after curation
my_curated_mean = None          # s

sl.check("Exercise 4, rows", my_rows, len(curated))
sl.check("Exercise 4, mean", my_curated_mean, curated[period].mean());
""")

md(r"""
**Exercise 5 - Curate a real file (EUR/USD, FRED).** The exchange rate as FRED delivers it has a row
for every weekday, with an empty cell when there was no rate. (a) Predict: why are some cells empty?
(b) Nothing by hand. (c) The next cell reads the file, converts the column to numbers and drops the
empty days, logging both; type the number of days with a rate, `len(fx)`, and the number of empty days
(the first log line, the one that starts with [1], prints it; or type `empty_days`). (d) Write the two
log lines a report would carry.
""")

code(r"""
raw_fx = sl.read_raw("raw_eurusd_daily")
log_fx = sl.CurationLog("EUR/USD 2015-2024")
fx = log_fx.to_numbers(raw_fx, "DEXUSEU",
                       reason="numbers stored as text; empty cells are days without a rate")
empty_days = int(fx["DEXUSEU"].isna().sum())
fx = log_fx.drop_rows(fx, fx["DEXUSEU"].isna(), reason="no rate on that day (a holiday)")
""", keep_output=False)

code(r"""
my_days = None                  # days with a rate
my_empty_days = None            # days without a rate

sl.check("Exercise 5, days", my_days, len(sl.load("eurusd_daily", show=False)))
sl.check("Exercise 5, empty", my_empty_days, empty_days)
print(f"raw rows {len(raw_fx)}")
""")

md(r"""
## 7. Your own raw file: the checklist (Homework 6 and 12)

0. Upload your file next to the notebook: the folder icon on the left, then the Upload button (an arrow
   pointing up).
1. `raw = sl.read_raw("your_file.csv")`: read everything as text and read the report.
2. `log = sl.CurationLog("name")`: one change per line, each with its reason (`reason="..."`).
3. Flag before you convert or drop: `flag_impossible` lists the values; you decide.
4. Never replace a missing or wrong value by a guess: drop it or mark it, and say so
   (`log.mark_missing(df, column, [999], reason="...")` turns a code such as 999 into a missing value).
5. Compare with what you know (a model, a plot): a range check misses wrong values inside the range.
6. `log.report()`: paste the numbered list in your report.

## Answers

<details><summary>Click to open (try first)</summary>

* Exercise 1: 11, 14, 3.5, 8, 1; two to the third is `2 ** 3`. In Python `^` is "exclusive or" on
  the bits of whole numbers (2 ^ 3 = 1), not a power.
* Exercise 2: mean 9.025 s; one swing 0.9025 s; the model 0.8971 s. Measured is longer, by 0.0054 s
  per swing (0.054 s on 10 swings), less than the timings at one length differ from each other (about
  0.1 s): it can be chance.
  A habit of starting or stopping the watch late is one possible systematic reason; only more timings
  can tell (Exercise 3).
* Exercise 3: A 16.5594 s, B 16.5063 s, C 16.6069 s; C - A = 0.0475 s, C - B = 0.1006 s. Chance or a
  late stopwatch cannot be told from two differences: it needs the spread of a mean (Session 10) and a
  test (Session 22).
* Exercise 4: 46 rows; 16.5785 s against 16.5575 s for the clean file. The dropped rows (trials 10 and
  21) are in the clean file with their true values.
* Exercise 5: 2609 raw rows, 111 empty days, 2498 days with a rate (the data set `eurusd_daily`).
  "1. text to numbers in 'DEXUSEU': 111 empty cells made missing. Reason: ..." and "2. rows removed:
  111. Reason: no rate on that day (a holiday)".
</details>
""")


# ================================================================================================
if __name__ == "__main__":
    NOTEBOOK.main()
