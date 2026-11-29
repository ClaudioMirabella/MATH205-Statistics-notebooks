"""Build notebook 18, "Chi-square tests: goodness of fit and independence", from the cells below.

    python plans/make_18.py              # write and execute (outputs are stored)
    python plans/make_18.py --no-run     # write only

Run from the notebooks folder. Session 26: the goodness-of-fit test (stated shares; a Poisson model with its
mean estimated; the course's pooling rule) and the test of independence in a contingency table. Data:
rutherford_geiger_1910 (real), raw_usgs_earthquakes (USGS, real), photon_counts and defects_by_shift
(generated for the course, models stated), eurusd_daily (FRED, real). The pumps and the castings are made
up.
"""

from nbbuild import Builder, setup_code

NOTEBOOK = Builder("18_Chi_Square_Tests.ipynb", __doc__)
md, code = NOTEBOOK.md, NOTEBOOK.code

md(r"""
# 18 - Chi-square tests: goodness of fit and independence

**MATH 205 - Statistics.** Lecture plan: Session 26, Week 13.

**References.** Ross 11.1-11.4 (11.2-11.3 goodness of fit, with and without estimated parameters; 11.4
independence); Devore 14.1-14.3. Free companion: OpenIntro Statistics, Section 6.3-6.4.

Data: `rutherford_geiger_1910` (real), `raw_usgs_earthquakes` (USGS ComCat 2024, real), `photon_counts` and
`defects_by_shift` (**generated for the course**, models stated: not data of any real camera or factory),
`eurusd_daily` (FRED, real). The returned pumps of Section 3 and the castings of Exercise 1 are **made up**.

**What you will learn.**
1. The goodness-of-fit statistic chi^2 = sum (O - E)^2/E compares observed counts with the expected counts of
   a model; under H0 it is about chi-square with k - 1 degrees of freedom, one fewer for each parameter
   estimated from the data.
2. Every expected count must be at least 5: pool end classes first, by a rule fixed before the result.
3. The test of independence in a contingency table: E = row total x column total / n, (r - 1)(c - 1)
   degrees of freedom, no continuity correction.
4. The test needs independent observations: clustered events break it.

**Taught here before use.** "observed and expected count", "goodness of fit", "pooling", "contingency
table", "independence": Section 1; `sl.chisq_gof`: Section 3; `sl.pool_cells`: Section 4;
`sl.chisq_independence`, `pd.crosstab` (notebook 03 used `two_way`; one comment): Section 5.

**Plan.** Session 26, in class (10 minutes): run everything, worked example 1 (Section 3, the pumps'
failure causes by hand) and slider 7.2; at home: the rest and Exercises 1-3, about 42 minutes (63 for the
weakest student).
""")

md(r"""
## 1. Theory in brief

* **Counts in classes.** n observations fall into k classes; O_i is the **observed count** of class i. A
  model gives each class a probability p_i, so the **expected count** is E_i = n p_i.
* **Goodness of fit** (Ross 11.2; Devore 14.1): H0: the model holds. The statistic
  **chi^2 = sum (O - E)^2 / E** is near 0 when the counts follow the model; under H0 it is about
  chi-square with **k - 1** degrees of freedom (the counts add to n), and **one fewer for each parameter
  estimated from the data** (Ross 11.3; Devore 14.2), for example the mean of a Poisson model. Reject for a
  large chi^2: the critical value chi-square_(0.05, df) is in Devore's Table A.7, or `sl.critical("chi2",
  0.05, df=...)`. "Not rejected" says the data are consistent with the model, not that the model is true.
* **Every E at least 5** (Devore 14.1): otherwise the chi-square approximation is poor. **The course's
  pooling rule, fixed before the test:** from the upper end, join the last class to its neighbour while its
  E is below 5; then the same from the lower end. `sl.pool_cells(observed, expected)` does it and prints the
  joined classes ("11 or more").
* **Independence** (Ross 11.4; Devore 14.3): a **contingency table** counts n items by two variables (r rows,
  c columns). H0: the two variables are independent. Then **E = row total x column total / n**, and chi^2 =
  sum (O - E)^2/E over all r c cells is about chi-square with **(r - 1)(c - 1)** degrees of freedom. The
  course uses no continuity correction (Yates's correction, which some books apply to 2 x 2 tables, is a
  typical mistake here).
* `sl.chisq_gof(observed, probs=...)` or `expected=..., estimated=1`; `sl.chisq_independence(table)` with a
  table of counts (`pd.crosstab(a, b)`).
""")

code(setup_code(18))

md(r"""
## 2. The data first: Rutherford and Geiger's counts

Notebook 10's picture, recalled: alpha particles counted in 2608 intervals of 7.5 s (bars), beside the
expected counts of a Poisson model with the same mean (dots). Does the model fit? A number in Section 4.
""")

code(r"""
rg = sl.load("rutherford_geiger_1910", show=False)
k, intervals = rg["particles per interval"], rg["intervals"]
lam_rg = (k * intervals).sum() / intervals.sum()
fig, ax = plt.subplots(figsize=FIGURE_SIZE)
ax.bar(k, intervals, alpha=0.6, edgecolor="black", label="observed")
ax.plot(k, intervals.sum() * sl.poisson(lam_rg).pmf(k), "o", color="C3", label="Poisson, same mean")
ax.set_xlabel("particles per interval")
ax.set_ylabel("intervals")
ax.legend()
plt.show()
""")

md(r"""
## 3. Worked example 1 (reliability, made up): failure causes by hand

150 returned pumps failed by bearing, seal, motor, other: 70, 36, 29, 15. The design analysis expects the
shares 0.42, 0.28, 0.18, 0.12. H0: the returns follow these shares.

**By hand.** E = 150 x shares = 63, 42, 27, 18 (all at least 5). chi^2 = 49/63 + 36/42 + 4/27 + 9/18 =
**2.2831** on 4 - 1 = 3 degrees of freedom; chi-square_(0.05, 3) = **7.815** (Devore's Table A.7); p =
**0.5158**: **do not reject H0**: the returns are consistent with the design analysis.
""")

code(r"""
CAUSES = ["bearing", "seal", "motor", "other"]
RETURNED = [70, 36, 29, 15]
DESIGN_SHARES = [0.42, 0.28, 0.18, 0.12]
pumps = sl.chisq_gof(RETURNED, probs=DESIGN_SHARES, labels=CAUSES)
check = stats.chisquare(RETURNED, np.array(DESIGN_SHARES) * sum(RETURNED))
print(f"scipy: chi^2 = {check.statistic:.4f}, p = {check.pvalue:.4f}")
assert np.isclose(pumps.statistic, check.statistic)
""")

md(r"""
## 4. Worked example 2 (physics, real): is Rutherford and Geiger's table Poisson?

lambda-hat = 10097/2608 = **3.8715** particles per interval, estimated from the data: one degree of freedom
more is lost. The expected counts are 2608 P(X = k) (the last class takes the whole upper tail). The course's
pooling joins 11, 12, 13, 14 into "11 or more" (E = **5.80**): 12 classes; chi^2 = **12.96** on 12 - 1 - 1 =
**10** degrees of freedom; chi-square_(0.05, 10) = **18.307**; p = **0.2258**: do not reject: the Poisson
model fits.

Notebook 10 had pooled "10 or more" (chi-square **12.87** on **9** degrees of freedom, p = **0.1685**): the
conclusion does not depend on a reasonable pooling, which must be chosen BEFORE the result is seen.
""")

code(r"""
table_rg = sl.expected_counts(k, intervals, sl.poisson(lam_rg), show=False)
print(f"lambda-hat = {intervals @ k} / {intervals.sum()} = {lam_rg:.4f}")
observed_rg, expected_rg, labels_rg = sl.pool_cells(table_rg["observed"], table_rg["expected"],
                                                    labels=table_rg.index)
print(f"the pooled class '{labels_rg[-1]}': E = {expected_rg[-1]:.2f}")
fit_rg = sl.chisq_gof(observed_rg, expected=expected_rg, estimated=1, labels=labels_rg)
NOTEBOOK_10_CLASSES = 10                       # notebook 10: 0, ..., 9 and "10 or more"
table_10 = sl.expected_counts(k, intervals, sl.poisson(lam_rg), pool_from=NOTEBOOK_10_CLASSES, show=False)
fit_10 = sl.chisq_gof(table_10["observed"], expected=table_10["expected"], estimated=1, show=False)
print(f"notebook 10's pooling: chi-square {fit_10.statistic:.2f} on {fit_10.df} degrees of freedom, "
      f"p = {fit_10.p_value:.4f}")
""")

md(r"""
## 5. Worked example 3 (manufacturing quality, generated): defects by shift

`defects_by_shift` (**generated**, the model in the catalog): 400 defects by shift (day, evening, night) and
type (scratch, dimension, porosity, assembly). H0: the type of a defect is independent of the shift.
chi^2 = **15.65** on (3 - 1)(4 - 1) = **6** degrees of freedom; chi-square_(0.05, 6) = **12.592**; p =
**0.0157**: **reject H0**. The largest part of chi^2 is the night shift's dimension defects: **50** observed
against **36.6** expected (**4.906** of the 15.65): where to look first (the generator made the night shift's
dimension share 0.40 against 0.25, catalog). `pd.pivot` makes the 3 x 4 table from the long file (the
function `pd.crosstab` makes the same kind of table from two columns of single items).
""")

code(r"""
defects = sl.load("defects_by_shift", show=False)
SHIFTS, TYPES = ["day", "evening", "night"], ["scratch", "dimension", "porosity", "assembly"]
by_shift = defects.pivot(index="shift", columns="defect type", values="count").loc[SHIFTS, TYPES]
shift_test = sl.chisq_independence(by_shift)
parts = (by_shift - shift_test.table) ** 2 / shift_test.table
print(f"night, dimension: observed {by_shift.loc['night', 'dimension']}, expected "
      f"{shift_test.table.loc['night', 'dimension']:.1f}, part {parts.loc['night', 'dimension']:.3f} of "
      f"{shift_test.statistic:.2f}")
check = stats.chi2_contingency(by_shift, correction=False)
assert np.isclose(check.statistic, shift_test.statistic)
""")

md(r"""
## 6. The model and where it fails: events that come in clusters (geophysics, real)

**(a)** The 1507 earthquakes of magnitude 5 or more of 2024, counted per day over the 366 days (notebook 10:
mean **4.1175** per day, variance **8.657**, about twice the mean). A Poisson fit with lambda estimated,
pooled by the course's rule to **10** classes, gives chi^2 = **23.50** on **8** degrees of freedom, p =
**0.0028**:
reject. Aftershocks make the events dependent: the Poisson model of independent events at a constant rate
fails, and the test sees it.

**(b)** Even the four quarters of the day (UTC: **420**, **392**, **329**, **366** events) "reject" equal
shares (chi^2 = **11.94**, p = **0.0076**): but the events are not independent draws (a burst of
aftershocks falls in one quarter), so the test's condition fails, and its small p-value does not show an
effect of the time of day.
""")

code(r"""
quakes = sl.load("raw_usgs_earthquakes", show=False)
times = pd.to_datetime(quakes["time"])
days = pd.date_range("2024-01-01", "2024-12-31", freq="D", tz=times.dt.tz)
per_day = times.dt.floor("D").value_counts().reindex(days, fill_value=0).to_numpy()
print(f"{per_day.size} days, {per_day.sum()} events: mean {per_day.mean():.4f}, "
      f"variance {per_day.var(ddof=1):.3f}")
counts_day = np.bincount(per_day)
table_q = sl.expected_counts(np.arange(counts_day.size), counts_day, sl.poisson(per_day.mean()), show=False)
observed_q, expected_q, labels_q = sl.pool_cells(table_q["observed"], table_q["expected"],
                                                 labels=table_q.index, show=False)
fit_q = sl.chisq_gof(observed_q, expected=expected_q, estimated=1, labels=labels_q, show=False)
print(f"Poisson per day: {len(labels_q)} classes, chi^2 = {fit_q.statistic:.2f} on {fit_q.df} degrees of "
      f"freedom, p = {fit_q.p_value:.4f}")
HOURS_PER_QUARTER, QUARTERS = 6, 4
quarter = (times.dt.hour // HOURS_PER_QUARTER).value_counts().sort_index()
fit_quarter = sl.chisq_gof(quarter, probs=[1 / QUARTERS] * QUARTERS, show=False)
print(f"quarters of the day {list(quarter)}: chi^2 = {fit_quarter.statistic:.2f}, "
      f"p = {fit_quarter.p_value:.4f}")
""")

md(r"""
## 7. Sliders

### 7.1 The chi-square density and its 5 % tail

The chi-square density with the chosen degrees of freedom, the upper 5 % shaded, the critical value in the
title. Before you move it: what is the critical value at 3 degrees of freedom? At 10?
""")

code(r"""
DF_RANGE = (1, 30, 1)


def show_chi2(df=DF_RANGE[0]):
    dist = sl.chi2_dist(df)
    cut = sl.critical("chi2", sl.DEFAULT_ALPHA, df=df)
    axis = np.linspace(0.01, max(cut * 1.6, 8.0), 400)
    tail = axis[axis >= cut]
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.plot(axis, dist.pdf(axis))
    ax.fill_between(tail, dist.pdf(tail), color="C3", alpha=0.5)
    ax.set_xlabel("chi-square")
    ax.set_ylabel("density")
    ax.set_title(f"{df} degrees of freedom: the 5 % tail starts at {cut:.3f}")
    plt.show()


show_chi2()
""")

code(r"""
interact(show_chi2, df=IntSlider(value=DF_RANGE[0], min=DF_RANGE[0], max=DF_RANGE[1], step=DF_RANGE[2],
                                 description="df", continuous_update=False));
""")

md(r"""
*The static plot shows* 1 degree of freedom. (Answer: 7.815 at 3 degrees of freedom; 18.307 at 10.)

### 7.2 The same shares with more data

A 2 x 2 table of 40 items, (12, 8 / 8, 12), multiplied by m: the same shares with m times the data; chi^2
and p in the title. Before you move it: from which m does the same table reject independence at 0.05?
""")

code(r"""
BASE_TABLE = np.array([[12, 8], [8, 12]])
M_RANGE = (1, 10, 1)


def show_multiplier(m=M_RANGE[0]):
    test = sl.chisq_independence(m * BASE_TABLE, show=False)
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.bar(["A, yes", "A, no", "B, yes", "B, no"], (m * BASE_TABLE).ravel(), edgecolor="black")
    ax.set_ylabel("count")
    ax.set_title(f"m = {m} (n = {m * BASE_TABLE.sum()}): chi^2 = {test.statistic:.2f}, "
                 f"p = {test.p_value:.4f}")
    plt.show()


show_multiplier()
""")

code(r"""
interact(show_multiplier, m=IntSlider(value=M_RANGE[0], min=M_RANGE[0], max=M_RANGE[1], step=M_RANGE[2],
                                      description="m", continuous_update=False));
""")

md(r"""
*The static plot shows* m = 1 (chi^2 = 1.6). (Answer: m = 3, n = 120, chi^2 = 4.8 against 3.841: with fixed
shares chi^2 grows with n: "significant" is not "large".)

## 8. Exercises

Each has four steps: (a) predict; (b) by hand, then check; (c) with code; (d) interpret. Each says how many
decimals are enough. A decision is typed as a word in quotes: `"reject H0"` or `"do not reject H0"`. If a
cell says that a name is not defined (a `NameError`), the cells above have not run: run the whole notebook
first.

**Exercise 1 - A supplier's grades (manufacturing quality, made up).** A supplier says that 50 % of its
castings are grade A, 30 % grade B and 20 % grade C. Of 200 castings received: 88, 70 and 42.
(a) Predict: is there evidence against the claim?
(b) By hand: the expected counts; chi^2 (four decimals); the degrees of freedom; chi-square_(0.05, df) from
the table (three decimals); the decision. Then run the cell.
(c) With code: `sl.chisq_gof([88, 70, 42], probs=[0.5, 0.3, 0.2])`: the p-value (printed once your answers
are correct).
(d) Interpret your decision: what does it say, and not say, about the supplier's claim?
""")

code(r"""
GRADES = [88, 70, 42]
CLAIMED = [0.5, 0.3, 0.2]
""")

code(r"""
my_chi_grades = None            # chi^2 = sum (O - E)^2 / E
my_critical_grades = None       # chi-square_(0.05, df)
my_decision_grades = None       # "reject H0" or "do not reject H0", in quotes

_res = sl.chisq_gof(GRADES, probs=CLAIMED, show=False)
_e = np.array(CLAIMED) * sum(GRADES)
checks = [sl.check("Exercise 1, chi-square", my_chi_grades, _res.statistic, atol=5e-4,
                   mistakes=[(((np.array(GRADES) - _e) ** 2 / np.array(GRADES)).sum(),
                              sl.MISTAKE_DIVIDE_BY_OBSERVED)]),
          sl.check("Exercise 1, critical value", my_critical_grades, _res.critical, atol=1e-3,
                   mistakes=[(sl.critical("chi2", sl.DEFAULT_ALPHA, df=len(GRADES)), sl.MISTAKE_DF_CELLS)]),
          sl.check_choice("Exercise 1, decision", my_decision_grades,
                          sl.DECISION_REJECT if _res.reject else sl.DECISION_KEEP, sl.DECISION_WORDS,
                          sl.DECISION_SYNONYMS)]
if sl.solved(checks):
    sl.chisq_gof(GRADES, probs=CLAIMED, labels=["A", "B", "C"])
""")

md(r"""
**Exercise 2 - Are the sky counts Poisson? (astronomy, generated data).** The 200 sky exposures of
`photon_counts` (notebook 10) were generated as Poisson.
(a) Predict: will the test agree?
(b) By hand: lambda-hat, the mean count, `sky.mean()` (three decimals); the expected count of 0 photons,
200 P(X = 0) = 200 e^(-lambda-hat) (three decimals): must it be pooled? The degrees of freedom after the
course's pooling (read the classes that `sl.pool_cells` prints in the cell below). Then run the cell.
(c) With code: `sl.chisq_gof(observed_sky, expected=expected_sky, estimated=1)` on the pooled classes
printed below: chi^2 (three decimals) and the decision.
(d) Interpret your decision: what does it say about the Poisson model, and what can no test of fit say?
""")

code(r"""
photons = sl.load("photon_counts", show=False)
sky = photons.loc[photons["target"] == "sky", "counts [photons]"].to_numpy()
counts_sky = np.bincount(sky)
table_sky = sl.expected_counts(np.arange(counts_sky.size), counts_sky, sl.poisson(sky.mean()), show=False)
observed_sky, expected_sky, labels_sky = sl.pool_cells(table_sky["observed"], table_sky["expected"],
                                                       labels=table_sky.index)
""")

code(r"""
my_lambda_sky = None            # lambda-hat (the mean count)
my_e0_sky = None                # 200 P(X = 0)
my_df_sky = None                # degrees of freedom after pooling
my_chi_sky = None               # chi^2 of the pooled classes
my_decision_sky = None          # the decision, in quotes

_res = sl.chisq_gof(observed_sky, expected=expected_sky, estimated=1, labels=labels_sky, show=False)
checks = [sl.check("Exercise 2, lambda-hat", my_lambda_sky, sky.mean(), atol=5e-4),
          sl.check("Exercise 2, E(0)", my_e0_sky, sky.size * sl.poisson(sky.mean()).pmf(0), atol=5e-3),
          sl.check("Exercise 2, df", my_df_sky, _res.df, mistakes=[(_res.df + 1, sl.MISTAKE_DF_NO_ESTIMATE)]),
          sl.check("Exercise 2, chi-square", my_chi_sky, _res.statistic, atol=5e-3),
          sl.check_choice("Exercise 2, decision", my_decision_sky,
                          sl.DECISION_REJECT if _res.reject else sl.DECISION_KEEP, sl.DECISION_WORDS,
                          sl.DECISION_SYNONYMS)]
if sl.solved(checks):
    sl.chisq_gof(observed_sky, expected=expected_sky, estimated=1, labels=labels_sky)
""")

md(r"""
**Exercise 3 - Up today after up yesterday? (finance, real data).** The EUR/USD daily log returns: is the
euro's direction today (up, not up) independent of yesterday's?
(a) Predict: does an up day make another up day more likely?
(b) By hand, from the margins printed below: the expected count of (up yesterday, up today), E = row total x
column total / n (two decimals). Then (c).
(c) With code: `sl.chisq_independence(pd.crosstab(yesterday_up, today_up))`: chi^2 (four decimals) and the
decision. Then run the cell.
(d) Interpret: how do this test and notebook 15's trading rule (its Exercise 5) ask related questions?
""")

code(r"""
fx_returns = sl.load("eurusd_daily", show=False)["log return [%]"].to_numpy()
up = fx_returns > 0
yesterday_up, today_up = pd.Series(up[:-1], name="up yesterday"), pd.Series(up[1:], name="up today")
print(f"{yesterday_up.size} pairs of consecutive days; up yesterday: {yesterday_up.sum()}, up today: "
      f"{today_up.sum()}")
""")

code(r"""
my_e_up_up = None               # E(up, up) = row total x column total / n
my_chi_up = None                # chi^2, no continuity correction
my_decision_up = None           # the decision, in quotes

_table = pd.crosstab(yesterday_up, today_up)
_res = sl.chisq_independence(_table, show=False)
checks = [sl.check("Exercise 3, E(up, up)", my_e_up_up, _res.table.loc[True, True], atol=5e-3),
          sl.check("Exercise 3, chi-square", my_chi_up, _res.statistic, atol=5e-4,
                   mistakes=[(stats.chi2_contingency(_table, correction=True).statistic, sl.MISTAKE_YATES)]),
          sl.check_choice("Exercise 3, decision", my_decision_up,
                          sl.DECISION_REJECT if _res.reject else sl.DECISION_KEEP, sl.DECISION_WORDS,
                          sl.DECISION_SYNONYMS)]
if sl.solved(checks):
    sl.chisq_independence(_table)
""")

md(r"""
## Answers

<details><summary>Click to open (try first)</summary>

* Exercise 1: E = 100, 60, 40; chi^2 = 144/100 + 100/60 + 4/40 = 3.2067 on 2 degrees of freedom;
  chi-square_(0.05, 2) = 5.991; "do not reject H0" (p = 0.2012). (Dividing by O gives 3.1602; 3 degrees of
  freedom give 7.815.) "Not rejected": these 200 castings are consistent with the claim; it is not shown
  true (another claim, say 45, 35, 20 %, would pass too).
* Exercise 2: lambda-hat = 4.055; E(0) = 200 e^(-4.055) = 3.467, below 5: pooled with class 1 ("1 or
  fewer"); after the pooling 8 classes, 8 - 1 - 1 = 6 degrees of freedom (7 forgets the estimated lambda);
  chi^2 = 8.774, "do not reject H0". Passing says only that these 200 counts do not contradict the model; the
  model was true here by construction, but a test cannot know that.
* Exercise 3: E(up, up) = 1210 x 1210/2497 = 586.34; chi^2 = 0.7290 (with Yates's correction 0.6622, not the
  course's test); "do not reject H0": yesterday's direction says nothing about today's. Notebook 15 tested
  P(up today | up yesterday) = 0.5; this test asks whether that probability is the same after an up day and
  after a day that was not up.
</details>
""")


# ================================================================================================
if __name__ == "__main__":
    NOTEBOOK.main()
