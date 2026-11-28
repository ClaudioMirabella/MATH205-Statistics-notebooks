"""Build notebook 04, "Pictures, outliers, scatter", from the cells below.

    python plans/make_04.py              # write and execute (outputs are stored)
    python plans/make_04.py --no-run     # write only

Run from the notebooks folder. Session 5. The fences of the boxplot are Devore's rule (1.5 and 3 IQR)
applied to Ross's quartiles: said in the theory and in the worked example.
"""

from nbbuild import Builder, setup_code

NOTEBOOK = Builder("04_Pictures_Outliers_Scatter.ipynb", __doc__)
md, code = NOTEBOOK.md, NOTEBOOK.code

md(r"""
# 04 - Pictures, outliers, scatter

**MATH 205 - Statistics.** Lecture plan: Session 5.

**References.** Ross 2.2 (frequency tables, histograms, stem-and-leaf plots), 2.3.3 (box plots), 2.4
(Chebyshev's inequality), 2.5 (normal data sets, the empirical rule), 2.6 (paired data, the scatter
diagram; the sample correlation coefficient, seen here); Devore 1.2 (pictorial and tabular methods) and
1.4 (boxplots and outliers). Free companion: OpenIntro Statistics, Sections 2.1-2.2. Data: Newcomb's 66
passage times of light (1882), Michelson's speed of light (1879), EUR/USD daily log returns 2015-2024,
the NASA planetary fact sheet, US unemployment and inflation 1948-2024.

**What you will learn.**
1. Draw and read a histogram, a stem-and-leaf display and a boxplot.
2. Find outliers with fences, and decide what to do with them.
3. Compare the share of data within k standard deviations with Chebyshev's bound and the empirical rule.
4. Read a scatter plot, and a log-log one.

**Plan.** In class (Session 5, 10 minutes): run everything, Section 3 (the boxplot and the fences) and
the slider 5.2. At home (about 55 minutes): the rest, and Exercises 1-5.
""")

md(r"""
## 1. Theory in brief

* **Frequency table and histogram** (Ross 2.2): classes of equal width, the count (or share) in each;
  a class holds its lower limit, not its upper one (the last holds both). About sqrt(n) classes is a
  start. **Stem-and-leaf:** each value split into a stem and a last digit, the leaf; it keeps the values.
* **Boxplot.** Ross 2.3.3: a line from the smallest to the largest value, with a box from Q1 to Q3 and
  the median inside. Devore 1.4 and statlib draw the modified boxplot (Tukey's): whiskers only to the
  last values inside the inner fences, the outliers marked one by one. **Fences** (Devore 1.4): inner fences
  Q1 - 1.5 IQR and Q3 + 1.5 IQR, outer fences
  Q1 - 3 IQR and Q3 + 3 IQR; a value beyond an inner fence is a **mild** outlier, beyond an outer fence
  an **extreme** one. Ross does not define fences: the course applies Devore's rule to **Ross's
  quartiles** (notebook 03). Devore builds them on his "fourths" (medians of the two halves); for some n
  the two differ, and so can the fences.
* **Chebyshev's inequality** (Ross 2.4): for ANY data, at least 1 - 1/k^2 of the values lie within k
  standard deviations of the mean (k > 1). **Empirical rule** (Ross 2.5): for bell-shaped (normal) data
  about 68 %, 95 %, 99.7 % lie within 1, 2, 3 s.
* **Scatter plot** (Ross 2.6): one point per pair (x_i, y_i). A power law y = c x^b is a straight line of
  slope b in log10 y against log10 x. The sample correlation r (between -1 and 1) measures how close the
  points are to a line: seen here, studied in Session 25.
""")

code(setup_code(4))

md(r"""
## 2. The data first

Newcomb's 66 measurements of the time light took to travel about 7.4 km and back (Washington, 1882),
written as the time minus 24800 nanoseconds, as statisticians have used them since. A histogram first.
""")

code(r"""
newcomb = sl.load("newcomb_1882")
passage = newcomb["passage time - 24800 [ns]"]
fig, ax = plt.subplots(figsize=FIGURE_SIZE)
sl.histogram(ax, passage)
ax.set_title("Newcomb 1882: 66 passage times of light")
plt.show()
""")

md(r"""
Most values lie between about 15 and 40 ns; two lie far to the left, one of them very far (-44).

## 3. Worked example: Newcomb's outliers

By hand, from the sorted values: n = 66, mean 26.21 ns, median 27, s 10.75. **Ross's quartiles**: for
Q1, n p = 16.5 is not whole: the 17th value, **24**; for Q3, n p = 49.5: the 50th value, **31**; IQR =
**7** ns. Fences (Devore's rule on Ross's quartiles): inner Q1 - 1.5 x 7 = **13.5** and Q3 + 1.5 x 7 =
**41.5**; outer Q1 - 3 x 7 = **3** and Q3 + 3 x 7 = **52**. Below 3: **-44 and -2 are extreme outliers**;
there is no mild one. For n = 66 Devore's fourths are also 24 and 31: here the two rules coincide.
""")

code(r"""
summary = sl.summary(passage)
fences = sl.outliers(passage)
values = np.sort(passage.to_numpy())
half = values.size // 2
print("Devore's fourths (medians of the lower and upper 33 values):",
      np.median(values[:half]), np.median(values[half:]))
assert (fences.lower_fence, fences.upper_fence) == (13.5, 41.5) and list(fences.extreme) == [-44, -2]
""")

code(r"""
fig, ax = plt.subplots(figsize=(4.0, 3.6))
sl.boxplot(ax, passage, labels=["Newcomb 1882"])
ax.set_title("o: mild, *: extreme outliers")
plt.show()
""")

md(r"""
**What to do with them?** Leaving them in moves the mean and s; removing them changes the data. Without
-44: mean 27.29 ns, s 6.25; without both (n = 64): mean 27.75, s 5.08. Newcomb himself gave -44 the
weight 0 in his own mean (the weight he wrote is in the data set, from the original publication) and
kept -2: a decision about a measurement, recorded and explained, not a deletion by a rule.
""")

code(r"""
without_44 = passage[passage != passage.min()]
without_both = passage[passage > 0]
for label, kept in (("without -44", without_44), ("without both", without_both)):
    print(f"{label}: n = {kept.size}, mean {kept.mean():.2f}, s {kept.std(ddof=1):.2f}")
extreme_rows = newcomb.loc[passage < fences.lower_extreme_fence]
print(extreme_rows[["date", "passage time - 24800 [ns]", "weight (Newcomb)"]])
""")

md(r"""
**A stem-and-leaf display** keeps the values. Michelson's 20 values of 13 and 14 June 1879, with stems of
100 km/s and leaves of 10 km/s (the first line `2998 | 0 1 3 3 4 5 8 8 8 8` reads 299800, 299810,
299830, ...).
""")

code(r"""
m = sl.load("michelson_1879", show=False)
two_days = m.loc[m["date"].isin(["1879-06-13", "1879-06-14"]), "speed [km/s]"]
sl.stem_and_leaf(two_days, 100);
""")

md(r"""
## 4. The model and where it fails: fat tails

The empirical rule assumes a bell shape. The 2498 daily EUR/USD log returns: within 2 s lie 94.3 % of
the days (normal 95.4 %, Chebyshev at least 75.0 %); within 3 s, 98.8 % (normal 99.7 %, Chebyshev at
least 88.9 %). But **29 days (1.16 %) lie beyond 3 s, about 4.3 times the normal 0.27 %**: the tails
are fatter than the normal's. Chebyshev's bound is never violated (it holds for any data); the empirical
rule is only a model.
""")

code(r"""
fx = sl.load("eurusd_daily")
returns = fx["log return [%]"]
for k in (2, 3):
    sl.chebyshev(returns, k)
z = sl.z_scores(returns)
beyond = np.abs(z) > 3
normal_beyond = 2 * stats.norm.sf(3)
print(f"beyond 3 s: {beyond.sum()} days = {sl.PERCENT * beyond.mean():.2f} %; normal "
      f"{sl.PERCENT * normal_beyond:.2f} %; ratio {beyond.mean() / normal_beyond:.1f}")
""")

md(r"""
## 5. Sliders

### 5.1 How many classes?

Before you move it: with too few classes, and with too many, what disappears from the histogram of the
returns?
""")

code(r"""
BINS_RANGE = (3, 150, 1)
DEFAULT_BINS = sl.course_bins(returns.size)


def show_bins(bins=DEFAULT_BINS):
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    sl.histogram(ax, returns, bins=bins)
    ax.set_title(f"{bins} classes (the course's start: about sqrt(n) = {DEFAULT_BINS})")
    plt.show()


show_bins()
""")

code(r"""
interact(show_bins, bins=IntSlider(value=DEFAULT_BINS, min=BINS_RANGE[0], max=BINS_RANGE[1],
                                   step=BINS_RANGE[2], description="classes", continuous_update=False));
""")

md(r"""
*The static plot shows* 50 classes: a narrow peak and long thin tails. (Answer: with 3-5 classes the
shape of the peak disappears; with 150 the tails break into isolated bars and the peak becomes ragged.)

### 5.2 The fence multiplier

Before you move it: Newcomb's -2 is flagged with the multiplier 1.5 (and 3). From which multiplier is it
no longer flagged?
""")

code(r"""
MULTIPLIER_RANGE = (1.0, 4.0, 0.05)


def show_fence(multiplier=sl.OUTLIER_FENCE):
    q1, _, q3 = sl.quartiles(passage)
    lower = q1 - multiplier * (q3 - q1)
    flagged = values[values < lower]
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.plot(values, np.zeros(values.size), "|", markersize=20)
    ax.plot(flagged, np.zeros(flagged.size), "x", markersize=12, label="below the lower fence")
    ax.axvline(lower, linestyle="--", color="black", label=f"Q1 - {multiplier:.2f} IQR = {lower:.2f}")
    ax.set_yticks([])
    ax.set_xlabel("passage time - 24800 [ns]")
    ax.set_title(f"flagged: {', '.join(f'{v:g}' for v in flagged) or 'none'}")
    ax.legend(loc="upper left")
    plt.show()


show_fence()
""")

code(r"""
interact(show_fence, multiplier=FloatSlider(value=sl.OUTLIER_FENCE, min=MULTIPLIER_RANGE[0],
                                            max=MULTIPLIER_RANGE[1], step=MULTIPLIER_RANGE[2],
                                            description="multiplier", continuous_update=False));
""")

md(r"""
*The static plot shows* the multiplier 1.5: the fence at 13.5 flags -44 and -2. (Answer: -2 stays
flagged while 24 - multiplier x 7 > -2, that is up to (24 + 2)/7 = 3.714.)

### 5.3 Is Chebyshev's bound ever violated?
""")

code(r"""
K_RANGE = (1.0, 5.0, 0.1)
K_GRID = np.linspace(K_RANGE[0], K_RANGE[1], 200)
z_abs = np.abs(sl.z_scores(returns))


DEFAULT_K = 2.0


def show_chebyshev(k=DEFAULT_K):
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.plot(K_GRID, [np.mean(z_abs <= g) for g in K_GRID], label="share of the returns within k s")
    ax.plot(K_GRID, 1 - 1 / K_GRID ** 2, "--", label="Chebyshev: at least 1 - 1/k^2")
    ax.plot(K_GRID, 2 * stats.norm.cdf(K_GRID) - 1, ":", label="normal: 2 Phi(k) - 1")
    ax.axvline(k, color="black", linewidth=0.8)
    ax.set_xlabel("k")
    ax.set_ylabel("share")
    ax.set_title(f"k = {k:.1f}: data {np.mean(z_abs <= k):.3f}, bound {max(0, 1 - 1 / k ** 2):.3f}, "
                 f"normal {2 * stats.norm.cdf(k) - 1:.3f}")
    ax.legend(loc="lower right")
    plt.show()


show_chebyshev()
""")

code(r"""
interact(show_chebyshev, k=FloatSlider(value=DEFAULT_K, min=K_RANGE[0], max=K_RANGE[1], step=K_RANGE[2],
                                       description="k", continuous_update=False));
""")

md(r"""
*The static plot shows* k = 2: the data (0.943) above Chebyshev's bound (0.750), a little below the
normal curve (0.954). (Answer: never: the solid curve stays above the dashed one for every k.)

## 6. Exercises

Each has four steps: (a) predict; (b) by hand, then check; (c) with code; (d) interpret.

**Exercise 1 - A frequency table (Michelson, 13-14 June, 20 values).** Classes of 50 km/s,
[299750, 299800), [299800, 299850), ..., [300000, 300050]. (a) Which class is the fullest? (b) Count by
hand from the stem-and-leaf display of Section 3 (leaves 0-4 go in the first half of a stem, 5-9 in the
second; type the six counts as a list). (c) Once your answer is correct, the cell prints `sl.frequency_table`
and draws `sl.histogram` with these classes. (d) Does the histogram show two days, or one?
""")

code(r"""
EDGES = np.arange(299750, 300051, 50)        # km/s: the class limits
""")

code(r"""
my_counts = None                # a list of 6 counts, such as [1, 2, 3, 4, 5, 6]

table = sl.frequency_table(two_days, bins=EDGES, show=False)
counts_ok = sl.check("Exercise 1", my_counts, table["count"])
if sl.solved(counts_ok):
    sl.frequency_table(two_days, bins=EDGES)
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    sl.histogram(ax, two_days, bins=EDGES)
    plt.show()
""")

md(r"""
**Exercise 2 - Outliers depend on the reference (EUR/USD, 17 June - 1 July 2016, 11 returns).** On
24 June 2016, the day after the United Kingdom voted to leave the European Union, the log return was
-2.1957 %. (a) Is it an outlier? (b) By hand from the sorted values printed below: Ross's Q1, median and
Q3 (positions 3, 6, 9), the IQR and the lower inner fence; and say whether -2.1957 is an outlier among
these 11 days ("yes" or "no"). (c) Once your answers are correct, the cell runs `sl.outliers` on the 11 days
and on all 2498. (d) Why
does the answer change with the reference set?
""")

code(r"""
window = fx.loc[(fx["date"] >= "2016-06-17") & (fx["date"] <= "2016-07-01"), "log return [%]"]
print("sorted:", sorted(window))
""")

code(r"""
my_q1_2016 = None               # %
my_median_2016 = None           # %
my_q3_2016 = None               # %
my_iqr_2016 = None              # %
my_fence_2016 = None            # %, the lower inner fence
my_outlier_2016 = None          # "yes" or "no": is -2.1957 an outlier among the 11 days?

q1, q2, q3 = sl.quartiles(window)
checks = [sl.check("Exercise 2, Q1", my_q1_2016, q1),
          sl.check("Exercise 2, median", my_median_2016, q2),
          sl.check("Exercise 2, Q3", my_q3_2016, q3),
          sl.check("Exercise 2, IQR", my_iqr_2016, q3 - q1),
          sl.check("Exercise 2, fence", my_fence_2016, q1 - sl.OUTLIER_FENCE * (q3 - q1)),
          sl.check_choice("Exercise 2, outlier", my_outlier_2016,
                          "yes" if window.min() < q1 - sl.OUTLIER_FENCE * (q3 - q1) else "no", ["yes", "no"])]
if sl.solved(checks):
    print("the 11 days:")
    sl.outliers(window)
    print("all 2498 days:")
    sl.outliers(returns)
""")

md(r"""
**Exercise 3 - Chebyshev (the returns).** (a) Is the share of the days within 2.5 s above 84 %?
(b) By hand: Chebyshev's bound 1 - 1/2.5^2 (in Python `1 - 1 / 2.5 ** 2`). (c) Type
`sl.chebyshev(returns, 2.5).share`. (d) The bound,
the data, the normal value: which one is the "worst case", and why can the data never fall below it?
""")

code(r"""
my_bound = None                 # 1 - 1 / 2.5 ** 2
my_share = None                 # sl.chebyshev(returns, 2.5).share

K_EXERCISE = 2.5
found = sl.chebyshev(returns, K_EXERCISE, show=False)
sl.check("Exercise 3, bound", my_bound, found.bound)
sl.check("Exercise 3, share", my_share, found.share)
print(f"normal: {sl.PERCENT * found.normal:.1f} %")
""")

md(r"""
**Exercise 4 - A log-log scatter (planets, NASA).** (a) Predict the slope of log T against log a.
(b) By hand from the four printed values: the ratio of the distances and of the periods of Jupiter
and the Earth, and the slope log10(ratio of periods) / log10(ratio of distances). (c) Type the slope of
the straight line through all 9 bodies: `np.polyfit(np.log10(a), np.log10(T), 1)[0]`. (d) Kepler's
third law says T^2 is proportional to a^3: what slope does it predict?
""")

code(r"""
planets = sl.load("planets_nasa").set_index("body")
a = planets["distance from the Sun [10^6 km]"]
T = planets["orbital period [d]"]
print(planets.loc[["Earth", "Jupiter"], ["distance from the Sun [10^6 km]", "orbital period [d]"]])
fig, ax = plt.subplots(figsize=FIGURE_SIZE)
sl.scatter(ax, np.log10(a), np.log10(T))
ax.set_xlabel("log10 distance [10^6 km]")
ax.set_ylabel("log10 period [d]")
plt.show()
""")

code(r"""
my_slope_two = None             # from the Earth and Jupiter
my_slope_all = None             # np.polyfit(np.log10(a), np.log10(T), 1)[0]

SLOPE_ATOL = 5e-4               # the four printed values give the slope to about 3 decimals
two = np.log10(T["Jupiter"] / T["Earth"]) / np.log10(a["Jupiter"] / a["Earth"])
checks = [sl.check("Exercise 4, two planets", my_slope_two, two, atol=SLOPE_ATOL),
          sl.check("Exercise 4, all bodies", my_slope_all, np.polyfit(np.log10(a), np.log10(T), 1)[0])]
if sl.solved(checks):
    print(f"ratios: distances {a['Jupiter'] / a['Earth']:.3f}, periods {T['Jupiter'] / T['Earth']:.3f}")
""")

md(r"""
**Exercise 5 - A scatter without a law (US unemployment and inflation).** (a) Will the 924 months fall
along a clear line? (b) Nothing by hand. (c) The cell draws the scatter; type r for all months,
`np.corrcoef(x, y)[0, 1]` (`np.corrcoef` returns a 2 x 2 table of correlations; `[0, 1]` picks r from
it), and r for the months of 1961-1969: the table `sixties` holds them, with the same two columns (the
line is in the comment of the answer cell). (d) A pattern in one decade is not a law of
1948-2024: say why in one sentence.
""")

code(r"""
macro = sl.load("us_unemployment_inflation")
x = macro["unemployment rate [%]"]
y = macro["inflation over 12 months [%]"]
sixties = macro[(macro["month"] >= "1961-01") & (macro["month"] <= "1969-12")]
fig, ax = plt.subplots(figsize=FIGURE_SIZE)
sl.scatter(ax, x, y)
ax.plot(sixties["unemployment rate [%]"], sixties["inflation over 12 months [%]"], ".",
        label="1961-1969")
ax.legend()
plt.show()
""")

code(r"""
my_r = None                     # np.corrcoef(x, y)[0, 1]
my_r_sixties = None             # np.corrcoef(sixties["unemployment rate [%]"],
#                                             sixties["inflation over 12 months [%]"])[0, 1]

sl.check("Exercise 5, all months", my_r, np.corrcoef(x, y)[0, 1])
sl.check("Exercise 5, 1961-1969", my_r_sixties,
         np.corrcoef(sixties["unemployment rate [%]"], sixties["inflation over 12 months [%]"])[0, 1]);
""")

md(r"""
## Answers

<details><summary>Click to open (try first)</summary>

* Exercise 1: counts 1, 5, 5, 3, 4, 2. The two days are not separated by the histogram: it shows one
  spread-out group. Yet the two days differ by about 100 km/s (medians 299960 on 13 June, 299845 on 14
  June): a day-to-day shift that the pooled histogram hides; a histogram per day shows it.
* Exercise 2: Q1 -0.7675 %, median 0.2718 %, Q3 0.7679 %, IQR 1.5354 %, lower inner fence -3.0706 %:
  "no", not an outlier among these 11 turbulent days. Among all 2498 days the fences are -1.0914 (inner)
  and -1.9072 (outer): -2.1957 is an extreme outlier. An outlier is far from the rest of a reference
  set: change the set, and the answer can change.
* Exercise 3: bound 84.0 % (0.84); data 97.2 %; normal 98.8 %. The bound is the worst case over every
  possible data set, so no data set falls below it.
* Exercise 4: ratio of distances 5.204, of periods 11.859; slope 1.499 from the two planets and from
  all 9 bodies; Kepler's law T^2 ~ a^3 predicts 3/2.
* Exercise 5: r = 0.05 for 1948-2024 (no line); r = -0.81 for 1961-1969. A short period can show a
  relation that later decades do not follow.
</details>
""")


# ================================================================================================
if __name__ == "__main__":
    NOTEBOOK.main()
