"""Build notebook 19, "One-way analysis of variance", from the cells below.

    python plans/make_19.py              # write and execute (outputs are stored)
    python plans/make_19.py --no-run     # write only

Run from the notebooks folder. Session 27: one-way ANOVA (SSTr, SSE, F), the F distribution, the conditions,
and why many t tests are not one F test. Data: michelson_1879 (real), machining_processes (generated for the
course, model stated), eurusd_daily (FRED, real). The injectors and the bolts are made up.
"""

from nbbuild import Builder, setup_code

NOTEBOOK = Builder("19_One_Way_ANOVA.ipynb", __doc__)
md, code = NOTEBOOK.md, NOTEBOOK.code

md(r"""
# 19 - One-way analysis of variance

**MATH 205 - Statistics.** Lecture plan: Session 27, Week 14. Homework 11 due, Homework 12 (the data project)
posted.

**References.** Ross 10.1-10.3 (one-way analysis of variance), 5.8.3 (the F distribution); Devore 10.1
(single-factor ANOVA; Table A.9 of F). Free companion: OpenIntro Statistics, Section 7.5.

Data: `michelson_1879` (real), `machining_processes` (**generated for the course**, model stated: not data
of any real workshop), `eurusd_daily` (FRED, real). The injectors of Section 3 and the bolts of Exercise 1
are **made up**.

**What you will learn.**
1. One-way ANOVA compares k means by splitting the total variation SST into the variation between groups
   (SSTr, k - 1 degrees of freedom) and within groups (SSE, N - k); F = MSTr/MSE.
2. Under H0 (all means equal) F has the F distribution with (k - 1, N - k) degrees of freedom; reject for a
   large F.
3. The conditions: independent samples, normal populations with equal variances (boxplots, the ratio of
   the SDs).
4. ANOVA says that some mean differs, not which; many t tests on the same groups make a false alarm likely.

**Taught here before use.** "factor", "treatment", "between and within groups", "F distribution", "ANOVA
table": Section 1; `sl.f_dist`, `sl.critical("F", ...)`, `sl.anova_oneway`: Sections 1 and 3;
`df.groupby(...)[col]` with `.mean()`, `.var()` (pandas divides by n - 1): Section 4.

**Plan.** Session 27, in class (10 minutes): run everything, worked example 1 (Section 3, three injectors
by hand) and slider 6.2; at home: the rest and Exercises 1-3, about 39 minutes (58 for the weakest student).
""")

md(r"""
## 1. Theory in brief

* **One factor, k groups** (Ross 10.1-10.3; Devore 10.1): a **factor** (the design of an injector, the
  machining process) at k levels, the **treatments**; group i has n_i values with mean x-bar_i and SD s_i; N =
  n_1 + ... + n_k values in all, with the grand mean x-double-bar. H0: mu_1 = ... = mu_k; H1: at least one
  mean differs.
* **Between and within groups.** SST = sum of (x - x-double-bar)^2 over all N values splits into
  * **SSTr** = sum n_i (x-bar_i - x-double-bar)^2, the variation **between** the group means, k - 1 degrees of
    freedom;
  * **SSE** = sum (n_i - 1) s_i^2, the variation **within** the groups, N - k degrees of freedom.
  MSTr = SSTr/(k - 1), MSE = SSE/(N - k) (MSE is the pooled variance); **F = MSTr/MSE**.
* **The F distribution** (Ross 5.8.3): the distribution of a ratio of two independent variances (each a
  chi-square divided by its degrees of freedom). Under H0, F has the F distribution with (k - 1, N - k)
  degrees of freedom; a large F (the means farther apart than the scatter within explains) rejects H0. The
  upper point F_(alpha, k - 1, N - k): Devore's Table A.9 or `sl.critical("F", 0.05, df=(2, 9))`;
  `sl.f_dist(d1, d2)` is the distribution.
* **The ANOVA table**: source (treatments, error, total), SS, df, MS, F. `sl.anova_oneway(a, b, c)` prints it
  (Devore's names: SSTr, SSE, MSTr, MSE; Ross writes SS_b and SS_W). With summary numbers:
  `sl.anova_oneway(summary=(n, means, sds))`.
* **Conditions**: independent random samples; normal populations; equal variances (a common rule of thumb:
  largest SD / smallest SD at most 2). ANOVA "finds a difference", never proves one, and does not say which
  mean differs (the pairwise comparisons of Devore 10.2 are not taught).
""")

code(setup_code(19))

md(r"""
## 2. The data first: Michelson's five blocks

Michelson's 100 speeds of light (notebook 03) in five blocks of 20, in the order of his table (the column
`experiment`): notebook 14 noted that their t intervals disagree. Boxplots first:
""")

code(r"""
michelson = sl.load("michelson_1879", show=False)
SPEED = "speed [km/s]"
blocks = [group[SPEED] for _, group in michelson.groupby("experiment")]
fig, ax = plt.subplots(figsize=FIGURE_SIZE)
sl.boxplot(ax, *blocks, labels=[f"block {k}" for k in range(1, len(blocks) + 1)], unit="km/s")
plt.show()
""")

md(r"""
## 3. Worked example 1 (mechanical design, made up): three fuel injectors by hand

Flow in mL/min of four injectors of each design: A 10, 12, 11, 13; B 14, 13, 15, 14; C 11, 10, 12, 11.

**By hand.** Means 11.5, 14, 11; the grand mean x-double-bar = 146/12 = **12.1667**.
* SSTr = 4 [(11.5 - 12.1667)^2 + (14 - 12.1667)^2 + (11 - 12.1667)^2] = 4 (0.4444 + 3.3611 + 1.3611) =
  **20.667** on 3 - 1 = 2 degrees of freedom;
* SSE = 5 + 2 + 2 = **9** (the sums of squared deviations within A, B, C) on 12 - 3 = 9 degrees of freedom;
* MSTr = 20.667/2 = **10.333**, MSE = 9/9 = **1**; F = **10.333**;
* F_(0.05, 2, 9) = **4.256** (Devore's Table A.9: 4.26); p = **0.0047**: **reject H0**: the designs differ in
  mean flow.
""")

code(r"""
INJECTOR_A = [10, 12, 11, 13]                  # mL/min (made up)
INJECTOR_B = [14, 13, 15, 14]
INJECTOR_C = [11, 10, 12, 11]
INJECTOR_NAMES = ["A", "B", "C"]
injectors = sl.anova_oneway(INJECTOR_A, INJECTOR_B, INJECTOR_C, labels=INJECTOR_NAMES)
INJECTOR_DF = (injectors.df_treatment, injectors.df_error)          # (2, 9)
print(f"F_(0.05, 2, 9) = {sl.critical('F', sl.DEFAULT_ALPHA, df=INJECTOR_DF):.3f}; "
      f"scipy f_oneway: F = {stats.f_oneway(INJECTOR_A, INJECTOR_B, INJECTOR_C).statistic:.4f}")
assert np.isclose(injectors.f, stats.f_oneway(INJECTOR_A, INJECTOR_B, INJECTOR_C).statistic)
""")

md(r"""
## 4. Worked example 2 (mechanical design, generated): three machining processes

`machining_processes` (**generated**, the model in the catalog): the surface roughness Ra (the average height
of the surface's tiny ridges and grooves) of 10 parts from each of the processes A, B, C, in um (micrometres:
thousandths of a mm). Means **1.630**, **1.484**, **1.875** um; F = **9.667** on (2, 27) degrees of
freedom, p = **0.0007** (F_(0.05, 2, 27) = **3.354**): reject; the boxplots show C rougher (the generator's
means 1.60, 1.50, 1.85 um, catalog). pandas' `groupby` gives the groups, `.mean()` and `.std()` (divisor n -
1) the summaries.
""")

code(r"""
parts = sl.load("machining_processes", show=False)
ROUGHNESS = "roughness Ra [um]"
by_process = parts.groupby("process")[ROUGHNESS]
print(by_process.mean().round(3).to_dict(), by_process.std().round(4).to_dict())
processes = sl.anova_oneway(by_process)
fig, ax = plt.subplots(figsize=FIGURE_SIZE)
sl.boxplot(ax, *[group for _, group in by_process], labels=["A", "B", "C"], unit="um")
plt.show()
""")

md(r"""
## 5. The model and where it fails: ten t tests instead of one F test

Five groups of 20 from the SAME normal population, compared in pairs: 10 two-sample t tests at 0.05. In 10000
simulated studies at least one pair "differs" in about **0.287** of them (simulated), while the F test rejects
in about **0.051** (simulated; 0.05 exactly in theory); the bound 10 x 0.05 = **0.5** says how bad it can be.
ANOVA first; the comparisons of pairs (Devore 10.2) are not taught. (Run the cell; nothing to type.)
""")

code(r"""
STUDIES, GROUPS, SIZE = 10_000, 5, 20
rng = np.random.default_rng(SEED)
data = rng.normal(0.0, 1.0, (STUDIES, GROUPS, SIZE))
any_pair = np.zeros(STUDIES, dtype=bool)
for i in range(GROUPS):
    for j in range(i + 1, GROUPS):
        any_pair |= stats.ttest_ind(data[:, i, :], data[:, j, :], axis=1).pvalue <= sl.DEFAULT_ALPHA
f_rejects = stats.f_oneway(*[data[:, g, :] for g in range(GROUPS)], axis=1).pvalue <= sl.DEFAULT_ALPHA
print(f"at least one of the 10 pairs 'differs': {any_pair.mean():.3f} (simulated); the F test rejects: "
      f"{f_rejects.mean():.3f} (simulated)")
""")

md(r"""
## 6. Sliders

### 6.1 The F distribution

The F density with 2 numerator degrees of freedom and the chosen denominator degrees of freedom, its 5 % tail
shaded, the critical value in the title. Before you move it: what is F_(0.05, 2, 9)? Where does the critical
value settle as the denominator degrees of freedom grow?
""")

code(r"""
DENOMINATOR_RANGE = (5, 200, 1)
NUMERATOR = 2
F_AXIS = np.linspace(0.01, 8.0, 400)


def show_f(d2=DENOMINATOR_RANGE[0]):
    dist = sl.f_dist(NUMERATOR, d2)
    cut = sl.critical("F", sl.DEFAULT_ALPHA, df=(NUMERATOR, d2))
    tail = F_AXIS[F_AXIS >= cut]
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.plot(F_AXIS, dist.pdf(F_AXIS))
    ax.fill_between(tail, dist.pdf(tail), color="C3", alpha=0.5)
    ax.set_xlabel("F")
    ax.set_ylabel("density")
    ax.set_title(f"F with ({NUMERATOR}, {d2}) degrees of freedom: the 5 % tail starts at {cut:.3f}")
    plt.show()


show_f()
""")

code(r"""
interact(show_f, d2=IntSlider(value=DENOMINATOR_RANGE[0], min=DENOMINATOR_RANGE[0], max=DENOMINATOR_RANGE[1],
                              step=DENOMINATOR_RANGE[2], description="d2", continuous_update=False));
""")

md(r"""
*The static plot shows* 5 denominator degrees of freedom. (Answer: F_(0.05, 2, 9) = 4.256; as the denominator
degrees of freedom grow the critical value settles near 3 (3.041 at the slider's end, 200; for very many
degrees of freedom 2.996, which is chi-square_(0.05, 2)/2).)

### 6.2 The same means, more scatter

Worked example 1's three means (11.5, 14, 11 mL/min, four injectors each) with a common within-group SD s:
MSE = s^2, so F = 10.333/s^2; F and p in the title. Before you move it: from which s do the same three means
stop being significant at 0.05?
""")

code(r"""
SD_RANGE = (0.5, 3.0, 0.01)                     # mL/min
MEANS_W1 = [np.mean(INJECTOR_A), np.mean(INJECTOR_B), np.mean(INJECTOR_C)]


def show_scatter(s=SD_RANGE[0]):
    result = sl.anova_oneway(summary=(len(INJECTOR_A), MEANS_W1, [s] * len(MEANS_W1)), show=False)
    rng_plot = np.random.default_rng(SEED)
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    for position, mean in enumerate(MEANS_W1):
        ax.plot(position + 0.05 * rng_plot.normal(size=len(INJECTOR_A)),
                mean + s * rng_plot.normal(size=len(INJECTOR_A)), "o", fillstyle="none")
        ax.plot([position - 0.2, position + 0.2], [mean, mean], color="black")
    ax.set_xticks(range(len(MEANS_W1)), INJECTOR_NAMES)
    ax.set_ylabel("flow [mL/min]")
    ax.set_title(f"s = {s:.2f}: F = {result.f:.3f}, p = {result.p_value:.4f}")
    plt.show()


show_scatter()
""")

code(r"""
interact(show_scatter, s=FloatSlider(value=SD_RANGE[0], min=SD_RANGE[0], max=SD_RANGE[1], step=SD_RANGE[2],
                                     description="s [mL/min]", continuous_update=False));
""")

md(r"""
*The static plot shows* s = 0.50 (the points are an illustration drawn with that SD). (Answer: s = 1.558
mL/min: F = 10.333/s^2 falls to 4.256 there; the same differences of the means are significant only if the
scatter within the groups is small enough.)

## 7. Exercises

Each has four steps: (a) predict; (b) by hand, then check; (c) with code; (d) interpret. Each says how many
decimals are enough. A decision is typed as a word in quotes: `"reject H0"` or `"do not reject H0"`. If a
cell says that a name is not defined (a `NameError`), the cells above have not run: run the whole notebook
first.

**Exercise 1 - Bolts from three suppliers (mechanical design, made up).** Six bolts from each supplier; mean
tensile strengths 812, 798, 805 MPa, SDs 14, 11, 12 MPa.
(a) Predict: do the suppliers' mean strengths differ?
(b) By hand: the grand mean; SSTr; SSE = (n - 1)(s_1^2 + s_2^2 + s_3^2); F (three decimals); F_(0.05, 2, 15)
from the table (two decimals; Devore's Table A.9) or from `sl.critical("F", 0.05, df=(2, 15))` (three
decimals); the decision. Then run the cell.
(c) With code: `sl.anova_oneway(summary=(6, [812, 798, 805], [14, 11, 12]))` (printed once your answers are
correct).
(d) Interpret your decision: what does it say about the suppliers, and what does it not say?
""")

code(r"""
BOLTS = 6
MEANS = [812.0, 798.0, 805.0]                  # MPa (made up)
SDS = [14.0, 11.0, 12.0]
""")

code(r"""
my_f_bolts = None               # F = MSTr / MSE
my_critical_bolts = None        # F_(0.05, 2, 15)
my_decision_bolts = None        # "reject H0" or "do not reject H0", in quotes

_res = sl.anova_oneway(summary=(BOLTS, MEANS, SDS), show=False)
checks = [sl.check("Exercise 1, F", my_f_bolts, _res.f, atol=5e-4,
                   mistakes=[(_res.mstr / np.mean(SDS), sl.MISTAKE_SD_FOR_VAR)]),
          sl.check("Exercise 1, critical value", my_critical_bolts, _res.critical, atol=5e-3),
          sl.check_choice("Exercise 1, decision", my_decision_bolts,
                          sl.DECISION_REJECT if _res.reject else sl.DECISION_KEEP, sl.DECISION_WORDS,
                          sl.DECISION_SYNONYMS)]
if sl.solved(checks):
    sl.anova_oneway(summary=(BOLTS, MEANS, SDS), labels=["supplier 1", "supplier 2", "supplier 3"])
""")

md(r"""
**Exercise 2 - Michelson's five blocks (physics, real data).** Notebook 14 found that block 1's interval and
block 4's do not overlap.
(a) Predict: will ANOVA reject equal means?
(c) With code first: `sl.anova_oneway` on the five blocks (cell below).
(b) The degrees of freedom; F_(0.05, 4, 95) from `sl.critical("F", 0.05, df=(4, 95))`; from the printed table
F (three decimals) and p (four decimals); the decision. Then run the cell.
(d) Interpret your decision: the blocks are runs on different days, with different temperatures and image
quality (Michelson's own columns). What does your decision say about the day of a run?
""")

code(r"""
michelson_anova = sl.anova_oneway(*blocks, labels=[f"block {k}" for k in range(1, len(blocks) + 1)])
""")

code(r"""
my_f_blocks = None              # F of the five blocks
my_p_blocks = None              # its p-value
my_decision_blocks = None       # the decision, in quotes

checks = [sl.check("Exercise 2, F", my_f_blocks, michelson_anova.f, atol=5e-4),
          sl.check("Exercise 2, p-value", my_p_blocks, michelson_anova.p_value, atol=5e-5),
          sl.check_choice("Exercise 2, decision", my_decision_blocks,
                          sl.DECISION_REJECT if michelson_anova.reject else sl.DECISION_KEEP,
                          sl.DECISION_WORDS, sl.DECISION_SYNONYMS)]
if sl.solved(checks):
    print(f"F = {michelson_anova.f:.3f} > F_(0.05, 4, 95) = {michelson_anova.critical:.3f}; "
          f"p = {michelson_anova.p_value:.4f}")
""")

md(r"""
**Exercise 3 - A weekday effect? (finance, real data).** Do the EUR/USD daily log returns have different means
on Monday, Tuesday, ..., Friday?
(a) Predict: does the euro gain more on some weekday?
(b) The degrees of freedom (k = 5 weekdays, N = 2498 days); from the printed F and p (cell below; F three
decimals, p four decimals), the decision. Then run the cell.
(c) With code: `sl.anova_oneway(fx.groupby(weekday)[RETURN])`, with
`weekday = pd.to_datetime(fx["date"]).dt.day_of_week` (0 is Monday).
(d) Interpret your decision for a trader. The SDs of the weekdays go from 0.4455 to 0.5892: is the condition
of equal variances plausible?
""")

code(r"""
fx = sl.load("eurusd_daily", show=False)
RETURN = "log return [%]"
weekday = pd.to_datetime(fx["date"]).dt.day_of_week
weekday_anova = sl.anova_oneway(fx.groupby(weekday)[RETURN])
""")

code(r"""
my_f_weekday = None             # F of the five weekdays
my_p_weekday = None             # its p-value
my_decision_weekday = None      # the decision, in quotes

checks = [sl.check("Exercise 3, F", my_f_weekday, weekday_anova.f, atol=5e-4),
          sl.check("Exercise 3, p-value", my_p_weekday, weekday_anova.p_value, atol=5e-4),
          sl.check_choice("Exercise 3, decision", my_decision_weekday,
                          sl.DECISION_REJECT if weekday_anova.reject else sl.DECISION_KEEP, sl.DECISION_WORDS,
                          sl.DECISION_SYNONYMS)]
if sl.solved(checks):
    print(f"weekday means of the log return [%]: {weekday_anova.means.round(4).to_dict()}")
""")

md(r"""
## Answers

<details><summary>Click to open (try first)</summary>

* Exercise 1: x-double-bar = 805; SSTr = 6 (49 + 49 + 0) = 588 on 2 degrees of freedom; SSE = 5 (196 + 121 +
  144) = 2305 on 15; MSTr = 294, MSE = 153.67; F = 1.913; F_(0.05, 2, 15) = 3.682 (the table's 3.68 is
  accepted); "do not reject H0" (p = 0.1819). (The SDs in place of the variances give 23.84.) With six bolts
  each the test cannot see a difference of a few MPa; the suppliers may well differ: "not shown" is not
  "equal".
* Exercise 2: 4 and 95 degrees of freedom; F_(0.05, 4, 95) = 2.467; F = 4.288, p = 0.0031: "reject H0": the
  block means differ. The days differ, for example in temperature (notebook 16's slope) and in the image
  quality Michelson noted: a systematic effect of the day, whatever its cause.
* Exercise 3: 4 and 2493 degrees of freedom; F = 1.230, p = 0.2960: "do not reject H0": no weekday effect in
  the mean; a trader cannot expect more on one weekday. SDs from 0.4455 to 0.5892: the ratio 1.32 is below
  2, the condition is plausible (and with about 500 days per group the F test is robust to it).
</details>
""")


# ================================================================================================
if __name__ == "__main__":
    NOTEBOOK.main()
