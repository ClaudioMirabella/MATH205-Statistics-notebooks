"""Build notebook 03, "Center and spread", from the cells below (replaces the Block 0 prototype).

    python plans/make_03.py              # write and execute (outputs are stored)
    python plans/make_03.py --no-run     # write only

Run from the notebooks folder. Session 4. The prototype's simulation of 10^5 means moves to notebook 12
(the central limit theorem); its trimmed-mean slider is kept.
"""

from nbbuild import Builder, setup_code

NOTEBOOK = Builder("03_Center_and_Spread.ipynb", __doc__)
md, code = NOTEBOOK.md, NOTEBOOK.code

md(r"""
# 03 - Center and spread

**MATH 205 - Statistics.** Lecture plan: Session 4.

**References.** Ross 2.3.1 (sample mean, median, mode), 2.3.2 (sample variance and standard deviation),
2.3.3 (sample percentiles and box plots); Devore 1.3 (measures of location, the trimmed mean) and 1.4
(measures of variability). Free companion: OpenIntro Statistics, Section 2.1. Data: Michelson's 100
determinations of the speed of light in air (1879, from the original publication); the EUR/USD daily log
returns 2015-2024 (FRED); the US unemployment rate 1948-2024 (FRED).

**What you will learn.**
1. Compute and read the mean, median, mode and trimmed mean.
2. The variance (with n - 1), the standard deviation s, the range, the quartiles by Ross's rule and the
   IQR, each with its unit.
3. Choose a resistant measure when the data have a long tail or a wrong value.

**Plan.** In class (Session 4): the 10 minutes of code go to notebook 01 (Part A); the instructor may
show Section 3 here on the screen. At home (about 55 minutes): run everything, Sections 2-5 and
Exercises 1, 2, 3 and 5. Exercise 4 is **Extra (optional)**.
""")

md(r"""
## 1. Theory in brief

For n values x_1, ..., x_n (Ross 2.3):

* **Mean** x-bar = (1/n) sum x_i. **Median**: the middle value of the sorted data (the average of the two
  middle ones when n is even). **Mode**: the most frequent value (there can be several, or none).
* **Trimmed mean** (Devore 1.3; Ross defines none): remove 10 % of the values at each end and average the
  rest; when 10 % of n is not whole, Devore interpolates (statlib does).
* **Sample variance** s^2 = sum (x_i - x-bar)^2 / (n - 1), in the unit squared; **standard deviation**
  s = sqrt(s^2), in the unit of the data. Computing formula: sum (x_i - x-bar)^2 = sum x_i^2 - n x-bar^2.
  **Coding**: subtracting a constant from every value changes neither s^2 nor s (and the mean by that
  constant): useful by hand.
* **Range** = max - min. **Quartiles by Ross's rule** (Ross 2.3.3): the sample 100p percentile is the
  value in position ceil(n p) of the sorted data when n p is not whole, and the average of positions
  n p and n p + 1 when it is. Q1 (p = 0.25), median (0.5), Q3 (0.75); **IQR** = Q3 - Q1.
  Devore's "fourths" (the medians of the lower and upper halves) and software defaults (numpy, Excel)
  can differ slightly from Ross's quartiles: the course uses Ross's.
""")

code(setup_code(3))

md(r"""
## 2. The data first

`sl.load` reads Michelson's data and prints the columns, their units and the source. A picture before
any number.
""")

code(r"""
m = sl.load("michelson_1879")
speed = m["speed [km/s]"]
fig, ax = plt.subplots(figsize=FIGURE_SIZE)
sl.histogram(ax, speed)
ax.set_title("Michelson 1879: 100 determinations of the speed of light in air")
plt.show()
""")

md(r"""
One hump between about 299750 and 299950 km/s, a little longer on the left, and one value above
300050 km/s.

## 3. Worked example: the ten values of 20 June 1879

By hand. The ten values, in km/s:
299880, 299910, 299850, 299870, 299840, 299840, 299850, 299840, 299840, 299840. **Code** them by subtracting
299800: 80, 110, 50, 70, 40, 40, 50, 40, 40, 40; their sum
is 560, so the mean of the coded values is 56 and **x-bar = 299856 km/s**.

* Sorted: 299840 (5 times), 299850, 299850, 299870, 299880, 299910. n = 10 is even: the **median** is
  (299840 + 299850)/2 = **299845 km/s**. The **mode** is **299840** (5 times).
* Deviations from 56 (coded): 24, 54, -6, 14, -16, -16, -6, -16, -16, -16; their squares add to
  **5040**, so **s^2 = 5040/9 = 560 (km/s)^2** and **s = sqrt(560) = 23.66 km/s**. Range: 299910 -
  299840 = 70 km/s.
* **Ross's quartiles**, n = 10: for Q1, n p = 2.5 is not whole, so Q1 is the 3rd sorted value,
  **299840**; for Q3, n p = 7.5: the 8th value, **299870**. IQR = 30 km/s.
* **10 % trimmed mean:** 10 % of 10 is 1 value at each end: remove 299840 and 299910 and average the
  other 8: **299851.25 km/s**.

Then `sl.summary` prints the same steps, and numpy checks two of them.
""")

code(r"""
june20 = m.loc[m["date"] == "1879-06-20", "speed [km/s]"]
print("the values:", june20.tolist())
result = sl.summary(june20)
print(f"two decimals: trimmed mean {result.trimmed_mean:.2f}, s {result.sd:.2f} km/s")
print("numpy: mean", np.mean(june20), "| s", round(np.std(june20, ddof=1), 2))
assert np.isclose(result.mean, 299856) and np.isclose(result.median, 299845)
assert np.isclose(result.variance, 560)
""")

md(r"""
**All 100 values.** The same summary for the whole table: x-bar 299852.4, median 299850, two modes
(299810 and 299880, each 10 times), trimmed mean 299852.25, s^2 6242.67, s 79.01, range 450, Q1 299805,
Q3 299895, IQR 90 km/s.
""")

code(r"""
everything = sl.summary(speed)
print(f"two decimals: trimmed mean {everything.trimmed_mean:.2f} km/s, "
      f"s^2 {everything.variance:.2f} (km/s)^2")
""")

md(r"""
## 4. The model and where it fails

Mean and s describe one symmetric hump well. They are not **resistant**: one wrong value moves them. The
pendulum lengths of notebook 01 have mean 0.725 m. If the length typed in centimetres (125 instead of
1.25 m) were left in the file, the mean would become 3.3031 m (longer than any pendulum of the session),
while the median stays 0.725 m. Curate first (notebook 01); when a long tail is real, report the median
or a trimmed mean too.
""")

code(r"""
lengths = sl.load("pendulum_lab", show=False)["length [m]"].to_numpy()
with_mistake = lengths.copy()
with_mistake[-1] = 125.0                   # the last length, 1.25 m, typed in cm
print(f"mean {lengths.mean():.4f} m, median {np.median(lengths):.4f} m")
print(f"with 125 left in: mean {with_mistake.mean():.4f} m, median {np.median(with_mistake):.4f} m")
""")

md(r"""
## 5. Sliders

### 5.1 The trimmed mean

Before you move it: when more values are cut at each end, does the trimmed mean move towards the median
or away from it?
""")

code(r"""
TRIM_RANGE = (0.0, 40.0, 5.0)               # per cent at each end: minimum, maximum, step


def show_trimmed(percent=sl.TRIM_PERCENT):
    values = np.sort(speed.to_numpy())
    k = int(np.floor(values.size * percent / sl.PERCENT))   # 100 values, steps of 5 per cent: k is whole
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.plot(values, np.zeros(values.size), "|", markersize=20, label="kept")
    ax.plot(np.concatenate([values[:k], values[values.size - k:]]), np.zeros(2 * k), "x", markersize=10,
            label=f"cut: {k} at each end")
    ax.axvline(sl.trimmed_mean(values, percent), linestyle="--",
               label=f"trimmed mean {sl.trimmed_mean(values, percent):.2f}")
    ax.axvline(np.median(values), linestyle=":", color="black", label="median")
    ax.set_yticks([])
    ax.set_xlabel("speed [km/s]")
    ax.legend(loc="upper left")
    plt.show()


show_trimmed()
""")

code(r"""
interact(show_trimmed, percent=FloatSlider(value=sl.TRIM_PERCENT, min=TRIM_RANGE[0], max=TRIM_RANGE[1],
                                           step=TRIM_RANGE[2], description="percent",
                                           continuous_update=False));
""")

md(r"""
*The static plot shows* 10 % at each end: the trimmed mean 299852.25, just right of the median 299850.
(Answer: it wanders, but ends at the median: at 40 % and more at each end only the middle values are
left. On a nearly symmetric hump like this one, the mean, the trimmed means and the median are all within
3 km/s of each other; the trimmed mean matters when there is a long tail or a wrong value, Section 4.)

### 5.2 One extra value

Add one value v to the ten values of 20 June. Before you move it: which of the mean, the median and s
moves most when v is far away?
""")

code(r"""
V_RANGE = (299000.0, 301000.0, 50.0)        # km/s
DEFAULT_V = 300800.0


def show_extra(v=DEFAULT_V):
    values = np.append(june20.to_numpy(), v)
    mean, median, s = values.mean(), np.median(values), values.std(ddof=1)
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.plot(values, np.zeros(values.size), "o", fillstyle="none")
    ax.axvline(mean, linestyle="--", label=f"mean {mean:.2f}")
    ax.axvline(median, linestyle=":", color="black", label=f"median {median:.0f}")
    ax.set_yticks([])
    ax.set_xlim(V_RANGE[0], V_RANGE[1])
    ax.set_xlabel("speed [km/s]")
    ax.set_title(f"v = {v:.0f}: s = {s:.1f} km/s")
    ax.legend(loc="upper left")
    plt.show()


show_extra()
""")

code(r"""
interact(show_extra, v=FloatSlider(value=DEFAULT_V, min=V_RANGE[0], max=V_RANGE[1], step=V_RANGE[2],
                                   description="v", continuous_update=False));
""")

md(r"""
*The static plot shows* v = 300800 km/s: the mean jumps to 299941.82, the median stays at 299850, and s
grows from 23.66 to 285.5 km/s. (Answer: s moves most, then the mean; the median hardly moves.)

## 6. Exercises

Each has four steps: (a) predict on paper; (b) by hand, then check; (c) with code; (d) interpret, with
units.

**Exercise 1 - Center (21 June 1879, 10 values).** The values are 299890, 299810, 299810, 299820,
299800, 299770, 299760, 299740, 299750, 299760 km/s. (a) Is the mean above or below the median?
(b) By hand (subtract 299700 first, and add it back at the end: the answers are in km/s): the mean, the
median, the mode(s) (a list, in any order), the 10 % trimmed mean. (c) In the cell after the answers,
type `sl.summary(june21)` and run it. (d) Why does the 299890 pull the mean?
""")

code(r"""
june21 = m.loc[m["date"] == "1879-06-21", "speed [km/s]"]          # the 10 values of 21 June
""")

code(r"""
my_mean_21 = None               # km/s
my_median_21 = None             # km/s
my_modes_21 = None              # km/s, a list such as [299000, 299100]
my_trimmed_21 = None            # km/s

found = sl.summary(june21, show=False)
sl.check("Exercise 1, mean", my_mean_21, found.mean)
sl.check("Exercise 1, median", my_median_21, found.median)
sl.check("Exercise 1, modes", my_modes_21, found.modes, any_order=True)
sl.check("Exercise 1, trimmed mean", my_trimmed_21, found.trimmed_mean);
""")

code(r"""
# (c) type sl.summary(june21) on the next line and press Shift+Enter
""")

md(r"""
**Exercise 2 - Spread (27 June 1879, 6 values).** The values are 299780, 299810, 299760, 299810, 299790,
299810 km/s. (a) Is s nearer 5, 20 or 50 km/s? (b) By hand with the computing formula: coded (minus
299700) the values add to 560 and their squares to 54400; find the mean, s^2 and s, and the range.
(c) Type `np.std(june27, ddof=1)` (`ddof=1` makes numpy divide by n - 1, as in s^2; without it numpy
divides by n). (d) The units of s^2 and of s.
""")

code(r"""
june27 = m.loc[m["date"] == "1879-06-27", "speed [km/s]"]          # the 6 values of 27 June
""")

code(r"""
my_mean_27 = None               # km/s
my_variance_27 = None           # (km/s)^2
my_s_27 = None                  # km/s
my_range_27 = None              # km/s
my_s_numpy = None               # np.std(june27, ddof=1)

sl.check("Exercise 2, mean", my_mean_27, june27.mean())
sl.check("Exercise 2, s^2", my_variance_27, june27.var(ddof=1))
sl.check("Exercise 2, s", my_s_27, june27.std(ddof=1))
sl.check("Exercise 2, range", my_range_27, june27.max() - june27.min())
sl.check("Exercise 2, numpy", my_s_numpy, june27.std(ddof=1));
""")

md(r"""
**Exercise 3 - Quartiles by Ross's rule (EUR/USD, the first 10 daily log returns of 2015).** The cell
prints them, sorted. (a) Is the median negative? (b) By hand: Q1 (position 3), the median (average of
positions 5 and 6), Q3 (position 8), the IQR. (c) `sl.quartiles(first10)` in the answer cell (numpy's
`np.percentile` uses another rule and gives other quartiles: use `sl.quartiles`). (d) What does an IQR
of about 1 % a day mean for someone holding euros?
""")

code(r"""
fx = sl.load("eurusd_daily")
first10 = fx["log return [%]"].iloc[:10]
print("sorted:", sorted(first10))
""")

code(r"""
my_q1 = None                    # %
my_median = None                # %
my_q3 = None                    # %
my_iqr = None                   # %
my_quartiles = None             # sl.quartiles(first10)

q1, q2, q3 = sl.quartiles(first10)
sl.check("Exercise 3, Q1", my_q1, q1)
sl.check("Exercise 3, median", my_median, q2)
sl.check("Exercise 3, Q3", my_q3, q3)
sl.check("Exercise 3, IQR", my_iqr, q3 - q1)
sl.check("Exercise 3, sl.quartiles", my_quartiles, (q1, q2, q3));
""")

md(r"""
**Exercise 4 - Extra (optional) - Spread by year (EUR/USD 2015-2024).** (a) Which year was the calmest? (b)
Nothing by
hand. (c) Type the line that gives s of the returns year by year:
`fx.groupby(year)["log return [%]"].std()`, and the calmest year. (d) One sentence each on the most
turbulent and the calmest year.
""")

code(r"""
year = fx["date"].str[:4]                                          # the year of each day, as text
""")

code(r"""
my_s_by_year = None             # fx.groupby(year)["log return [%]"].std()
my_calmest_year = None          # a number, such as 2016

by_year = fx.groupby(year)["log return [%]"].std()
sl.check("Exercise 4, s by year", my_s_by_year, by_year)
sl.check("Exercise 4, calmest year", my_calmest_year, int(by_year.idxmin()))
print(f"all days: s = {fx['log return [%]'].std():.4f} %")
""")

md(r"""
**Exercise 5 - Skew (US unemployment, 924 months).** (a) Is the mean or the median larger? (b) Nothing
by hand. (c) Run `sl.summary` on the rate (the cell does it) and type the mean and the median as
printed. (d) Which describes a "typical" month better, and why?
""")

code(r"""
u = sl.load("us_unemployment_inflation")
unemployment = sl.summary(u["unemployment rate [%]"])
""")

code(r"""
my_mean_u = None                # %, as printed
my_median_u = None              # %, as printed

PRINTED_ATOL = 5e-4             # summary prints 4 significant digits: a value read from it is good to 0.0005
sl.check("Exercise 5, mean", my_mean_u, unemployment.mean, atol=PRINTED_ATOL)
sl.check("Exercise 5, median", my_median_u, unemployment.median, atol=PRINTED_ATOL);
""")

md(r"""
## Answers

<details><summary>Click to open (try first)</summary>

* Exercise 1: mean 299791 km/s; median 299785; two modes, 299760 and 299810; 10 % trimmed mean
  299785 km/s. The mean is above the median: 299890 lies far above the rest and pulls it.
* Exercise 2: mean 299793.33 km/s; s^2 = (54400 - 6 x (560/6)^2) / 5 = 1280/3 = 426.67 (km/s)^2;
  s = 20.66 km/s; range 50 km/s.
* Exercise 3: Q1 -0.8106 %; median -0.26255 % (negative); Q3 0.1509 %; IQR 0.9615 %: the middle half of
  the daily returns lies in a band 0.96 percentage points wide (from -0.81 % to +0.15 %).
* Exercise 4 (extra): the largest s in 2015 (0.7593 %), the smallest in 2019 (0.2981 %); all days 0.4971 %.
* Exercise 5: mean 5.683 %, median 5.5 %, trimmed mean 5.534 %. A few months of very high unemployment
  (a long right tail) pull the mean up: the median describes a typical month better.
</details>
""")


# ================================================================================================
if __name__ == "__main__":
    NOTEBOOK.main()
