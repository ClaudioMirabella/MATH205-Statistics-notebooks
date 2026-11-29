"""Build notebook 21, "Simulation and the bootstrap; choosing the method", from the cells below.

    python plans/make_21.py              # write and execute (outputs are stored)
    python plans/make_21.py --no-run     # write only

Run from the notebooks folder. Session 30 (the mock final is worked in class, without code; this notebook is
done at home, before or after it): Monte Carlo against an exact answer, the number of runs, the bootstrap
(seen) and where it fails, and a synthesis table for choosing the method. Data: newcomb_1882 (real),
component_lifetimes and muon_decays (generated for the course, models stated). The synthesis names one data
set of the course per discipline.
"""

from nbbuild import Builder, setup_code

NOTEBOOK = Builder("21_Simulation_Bootstrap_Synthesis.ipynb", __doc__)
md, code = NOTEBOOK.md, NOTEBOOK.code

md(r"""
# 21 - Simulation and the bootstrap; choosing the method

**MATH 205 - Statistics.** Lecture plan: Session 30, Week 15, the last session. **The mock final exam is
worked in class, without code**; this notebook is done at home, before or after it. It is a synthesis, not
exam material: it repeats no exam item.

**References.** Ross 15.1-15.3 (random numbers and simulation), 15.7 (the bootstrap and the number of runs);
Devore 6.1 and 7.1 (the bootstrap, seen). Free companion: OpenIntro Statistics, Section 5.2 (bootstrap).

Data: `newcomb_1882` (real), `component_lifetimes` and `muon_decays` (**generated for the course**, models
stated: not data of any real valve, pump or detector).

**What you will learn.**
1. Monte Carlo: a probability estimated by the share of simulated runs, with the standard error sqrt(p (1 -
   p)/N); the runs needed for a margin (notebook 14's sample size for a proportion).
2. The bootstrap (seen): resample the data with replacement to see the variability of a statistic that has
   no formula in the course (the median); the bootstrap SE and the percentile interval.
3. Where the bootstrap fails: a sample maximum; a sample that does not represent the population.
4. Choosing the method: the question, the type of data, the method, the notebook where it was taught.

**Taught here before use.** "Monte Carlo", "runs": Section 1; "resample", "bootstrap replicate",
"percentile interval": Section 1; `rng.choice(x, size, replace=True)` (one comment), `sl.bootstrap`,
`sl.bootstrap_plot`: Section 4; `sl.relative_frequency` (notebook 05) and `sl.sample_size_proportion`
(notebook 14) reused: Section 3.

**Plan.** Session 30, in class: no code (the mock final). At home, before or after it: everything, about 39
minutes (58 for the weakest student).
""")

md(r"""
## 1. Theory in brief

* **Monte Carlo** (Ross 15.1-15.3): to find a probability that has no easy formula, simulate the random
  experiment many times (**runs**) and take the share of runs in which the event happened. With N runs the
  share has standard error sqrt(p (1 - p)/N) (notebook 05); for a margin m at 95 %, N = 1.96^2 p (1 - p)/m^2,
  rounded up (notebook 14's sample size for a proportion). Ten times smaller a margin needs 100 times the
  runs.
* **The bootstrap** (Ross 15.7; Devore 6.1, 7.1, seen). One sample of n values; a statistic (the median) with
  no formula for its standard error in the course. **Resample**: draw n values from the sample WITH
  replacement (some values twice, some not at all), compute the statistic: a **bootstrap replicate**. Repeat B
  times. The SD of the B replicates is the **bootstrap SE**; the middle 95 % of them (the 2.5 and 97.5
  percentiles) is the **percentile interval**. `sl.bootstrap(data, np.median, seed=SEED)`. Devore 7.1 builds
  another interval from the bootstrap differences (named here, not taught).
* **What the bootstrap cannot do.** It only reuses the sample: it fails for a statistic decided by one extreme
  value (a maximum), and it cannot repair a small or biased sample.
""")

code(setup_code(21))

md(r"""
## 2. The data first: Newcomb's passage times

Newcomb's 66 measurements of the time light took to cross 7.4 km and back (notebook 04), as deviations from
24800 ns. The two outliers are marked.
""")

code(r"""
newcomb = sl.load("newcomb_1882", show=False)
passage = newcomb["passage time - 24800 [ns]"]
lowest = passage.nsmallest(2)
fig, ax = plt.subplots(figsize=FIGURE_SIZE)
ax.plot(passage.index + 1, passage, "o", fillstyle="none")
ax.plot(lowest.index + 1, lowest, "o", color="C3", markersize=10, fillstyle="none", label="the two outliers")
ax.set_xlabel("measurement")
ax.set_ylabel("passage time - 24800 [ns]")
ax.legend()
plt.show()
""")

md(r"""
## 3. Worked example 1 (reliability): Monte Carlo against an exact answer

The mean lifetime of 5 valves (exponential, mean 4000 h: `component_lifetimes`' model) is below 2000 h with
probability **0.1088** (exact: notebook 12 used the gamma distribution of a sum). 10000 simulated sets of 5
valves give a share near it (about 0.1097, simulated) with standard error sqrt(0.1088 x 0.8912/10000) =
**0.0031**. The runs for a margin of 0.005 at 95 %, with p rounded to 0.1088 (four decimals): 1.96^2 x 0.1088
x 0.8912/0.005^2, rounded up: **14900** (the unrounded p gives a slightly different whole number).
""")

code(r"""
VALVE_MEAN, LEVEL, VALVES, RUNS = 4000.0, 2000.0, 5, 10_000        # h; h; valves; runs
exact = stats.gamma(VALVES, scale=VALVE_MEAN / VALVES).cdf(LEVEL)
rng = np.random.default_rng(SEED)
sets = rng.exponential(VALVE_MEAN, size=(RUNS, VALVES))
below = sets.mean(axis=1) < LEVEL
sl.relative_frequency(below, exact=exact, label="mean of 5 valves < 2000 h")
print(f"exact {exact:.4f}; standard error of {RUNS} runs sqrt(p (1 - p) / N) = "
      f"{np.sqrt(exact * (1 - exact) / RUNS):.4f}")
MARGIN = 0.005
sl.sample_size_proportion(MARGIN, p=round(exact, 4));
""")

md(r"""
## 4. Worked example 2 (history of science, real): the bootstrap of Newcomb's median

n = 66, median **27** ns, mean **26.21**, s = **10.75**: the mean's standard error s/sqrt(66) = **1.3227** ns
(a formula); the median's has no formula in the course. `sl.bootstrap(passage, np.median, seed=SEED)`: 10000
resamples; the bootstrap SE of the median is about **0.69** ns and the 95 % percentile interval about **[26,
28.5]** ns (simulated); the bootstrap SE of the mean is about **1.30** (simulated), near the formula's 1.3227:
the bootstrap agrees where a formula exists. `sl.bootstrap_plot` draws the replicates (the gaps: a median of
66 values takes few values). Each resample is `rng.choice(passage, size=66, replace=True)`.
""")

code(r"""
print(f"n = {passage.size}, median {passage.median():g}, mean {passage.mean():.2f}, s {passage.std():.2f}; "
      f"s / sqrt(n) = {passage.std() / np.sqrt(passage.size):.4f} ns")
boot_median = sl.bootstrap(passage, np.median, seed=SEED)
boot_mean = sl.bootstrap(passage, np.mean, seed=SEED, show=False)
print(f"bootstrap SE of the mean {boot_mean.se:.2f} ns (simulated), formula "
      f"{passage.std() / np.sqrt(passage.size):.4f}")
fig, ax = plt.subplots(figsize=FIGURE_SIZE)
sl.bootstrap_plot(ax, boot_median)
plt.show()
""")

md(r"""
## 5. The model and where it fails: the bootstrap of a maximum

A resample of n values misses the sample's largest value with probability (1 - 1/n)^n, so the resampled
maximum EQUALS the sample maximum with probability 1 - (1 - 1/66)^66 = **0.6349** (near 1 - 1/e = **0.6321**
for large n): the bootstrap distribution of a maximum is a spike at one value, not the sampling distribution
of a maximum. The bootstrap also cannot invent what the sample lacks (a small or biased sample).
""")

code(r"""
boot_max = sl.bootstrap(passage, np.max, seed=SEED, show=False)
share_at_max = np.mean(boot_max.replicates == passage.max())
print(f"replicates equal to the sample maximum: {share_at_max:.4f} (simulated); exact 1 - (1 - 1/66)^66 = "
      f"{1 - (1 - 1 / passage.size) ** passage.size:.4f}; 1 - 1/e = {1 - np.exp(-1):.4f}")
""")

md(r"""
## 6. Choosing the method (synthesis)

| Question | Data | Method | statlib | NB | Example (discipline) |
|---|---|---|---|---|---|
| a mean: how large? | numbers | t interval | `sl.t_interval` | 14 | Michelson's speeds (physics) |
| a mean: equal to a value? | numbers | t test | `sl.t_test` | 15 | the shafts' mean diameter (mechanical design) |
| a proportion | yes/no | proportion test | `sl.proportion_test` | 14-15 | up days of the euro (finance) |
| a variance | numbers | chi-square, variance | `sl.variance_test` | 15 | GNSS fixes (navigation) |
| two or more means | groups | one-way ANOVA | `sl.anova_oneway` | 19 | Michelson's five blocks (physics) |
| classes and a model | counts | chi-square goodness of fit | `sl.chisq_gof` | 18 | Rutherford-Geiger (physics) |
| two categorical variables: related? | counts in a two-way table | chi-square independence | `sl.chisq_independence` | 18 | up after up (finance) |
| two variables: related? | pairs | correlation test | `sl.correlation_test` | 17 | a stock's beta (finance) |
| predict y from x | pairs | regression | `sl.fit_line` | 16 | the spring (physics) |
| a process over time | subgroups | control chart | `sl.xbar_r_chart` | 20 | the shafts (mechanical design) |
| no formula at all | a model | Monte Carlo | `sl.relative_frequency` | 05, 21 | the valves (reliability) |

The type of data decides first (numbers, counts, two variables, time order); then the question.
""")

md(r"""
## 7. Sliders

### 7.1 How many runs?

The 95 % margin 1.96 sqrt(p (1 - p)/N) of worked example 1's Monte Carlo (p = 0.1088) against the number of
runs N (the slider moves log10 N from 2 to 5, so N from 100 to 100000). Before you move it: how many runs make
the margin ten times smaller than with 100 runs?
""")

code(r"""
P_VALVES = round(exact, 4)
LOG_RUNS_RANGE = (2.0, 5.0, 0.1)
Z95 = sl.critical("z", (1 - sl.DEFAULT_CONFIDENCE) / 2)
RUN_AXIS = np.logspace(LOG_RUNS_RANGE[0], LOG_RUNS_RANGE[1], 200)


def show_runs(log_runs=LOG_RUNS_RANGE[0]):
    runs = 10 ** log_runs
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.plot(RUN_AXIS, Z95 * np.sqrt(P_VALVES * (1 - P_VALVES) / RUN_AXIS))
    ax.plot([runs], [Z95 * np.sqrt(P_VALVES * (1 - P_VALVES) / runs)], "o", color="C3")
    ax.set_xscale("log")
    ax.set_xlabel("runs N (log scale)")
    ax.set_ylabel("95 % margin")
    ax.set_title(f"N = {runs:.0f}: margin {Z95 * np.sqrt(P_VALVES * (1 - P_VALVES) / runs):.4f}")
    plt.show()


show_runs()
""")

code(r"""
interact(show_runs, log_runs=FloatSlider(value=LOG_RUNS_RANGE[0], min=LOG_RUNS_RANGE[0],
                                         max=LOG_RUNS_RANGE[1], step=LOG_RUNS_RANGE[2], description="log10 N",
                                         continuous_update=False));
""")

md(r"""
*The static plot shows* N = 100. (Answer: 10000 runs, 100 times as many: the margin shrinks as 1/sqrt(N).)

### 7.2 The bootstrap replicates of a median

The histogram of B bootstrap replicates of Newcomb's median (B from 100 to 10000). Before you move it: why
does the histogram of the medians have gaps?
""")

code(r"""
REPLICATES_RANGE = (100, 10_000, 100)


def show_replicates(replicates=REPLICATES_RANGE[0]):
    boot = sl.bootstrap(passage, np.median, n_boot=replicates, seed=SEED, show=False)
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    sl.bootstrap_plot(ax, boot)
    plt.show()


show_replicates()
""")

code(r"""
interact(show_replicates, replicates=IntSlider(value=REPLICATES_RANGE[0], min=REPLICATES_RANGE[0],
                                               max=REPLICATES_RANGE[1], step=REPLICATES_RANGE[2],
                                               description="B", continuous_update=False));
""")

md(r"""
*The static plot shows* B = 100. (Answer: a median of 66 values is the mean of the 33rd and 34th values of the
resample, which take only a few values (whole nanoseconds and their halves).)

## 8. Exercises

Each has four steps: (a) predict; (b) by hand, then check; (c) with code; (d) interpret. Each says how many
decimals are enough. A method is typed as its name in quotes, one of the nine words of `sl.METHOD_WORDS`. If a
cell says that a name is not defined (a `NameError`), the cells above have not run: run the whole notebook
first.

**Exercise 1 - Two pumps in parallel (reliability).** Each pump lasts a Weibull time with shape 1.5 and scale
3000 h (`component_lifetimes`' model); the system works while at least one pump works.
(a) Predict: is the system's reliability for a 2000 h mission above 0.8?
(b) By hand: R = exp(-(2000/3000)^1.5) for one pump; the system's 1 - (1 - R)^2; the standard error of an
estimate from 10000 runs, sqrt(p (1 - p)/10000) (four decimals each); the runs for a margin of 0.01 at 95 %
(a whole number, rounded up: `sl.sample_size_proportion(0.01, p=...)`). Then run the cell.
(c) With code: 10000 simulated pairs of pumps (`rng.weibull`): the share of pairs whose longer life is above
2000 h (printed once your answers are correct; simulated: near the exact).
(d) Interpret: why is simulation the tool when the system is too complex for a formula?
""")

code(r"""
SHAPE, SCALE, MISSION, PUMPS = 1.5, 3000.0, 2000.0, 2           # Weibull shape, scale (h); h; pumps
E1_RUNS, E1_MARGIN = 10_000, 0.01
""")

code(r"""
my_r_pump = None                # one pump: exp(-(2000 / 3000)^1.5)
my_r_system = None              # two in parallel: 1 - (1 - R)^2
my_se_system = None             # sqrt(p (1 - p) / 10000)
my_runs_system = None           # runs for a margin of 0.01 at 95 % (rounded up)

_r = np.exp(-(MISSION / SCALE) ** SHAPE)
_system = 1 - (1 - _r) ** PUMPS
_runs = sl.sample_size_proportion(E1_MARGIN, p=_system, show=False)
checks = [sl.check("Exercise 1, R", my_r_pump, _r, atol=5e-5),
          sl.check("Exercise 1, system", my_r_system, _system, atol=5e-5,
                   mistakes=[(_r ** PUMPS, sl.MISTAKE_SERIES_FOR_PARALLEL)]),
          sl.check("Exercise 1, SE", my_se_system, np.sqrt(_system * (1 - _system) / E1_RUNS), atol=5e-5),
          sl.check("Exercise 1, runs", my_runs_system, _runs, round_up=True,
                   mistakes=[(_runs - 1, sl.MISTAKE_ROUNDED_DOWN)])]
if sl.solved(checks):
    _lives = np.random.default_rng(SEED + 1).weibull(SHAPE, size=(E1_RUNS, PUMPS)) * SCALE
    print(f"simulated: {np.mean(_lives.max(axis=1) > MISSION):.4f} of {E1_RUNS} pairs (exact {_system:.4f})")
""")

md(r"""
**Exercise 2 - The muons' median (physics, generated data).** The 300 decay times of notebook 13
(`muon_decays`, exponential with mean 2.197 us).
(a) Predict: is the bootstrap SE of the mean close to the formula s/sqrt(n)?
(b) By hand or with one line each: the sample median (three decimals); s/sqrt(300) (four decimals); the
model's median 2.197 ln 2 (four decimals; ln 2 = 0.6931 is accepted). Then run the cell.
(c) With code: `sl.bootstrap(times, np.mean, n_boot=3000)` and `np.median` (3000 resamples of 300 values:
statlib refuses more than a million draws); the simulated SEs are printed, not checked.
(d) Interpret: why is the median below the mean for an exponential?
""")

code(r"""
times = sl.load("muon_decays", show=False)["decay time [us]"]
MUON_MEAN_LIFE = 2.197                         # us (the generator's model)
MUON_RESAMPLES = 3000                          # 3000 x 300 draws: below statlib's limit of a million
""")

code(r"""
my_median_muons = None          # the sample median, us
my_se_muons = None              # s / sqrt(300), us
my_model_median = None          # 2.197 ln 2, us

_se = times.std() / np.sqrt(times.size)
checks = [sl.check("Exercise 2, median", my_median_muons, times.median(), atol=5e-4),
          sl.check("Exercise 2, SE of the mean", my_se_muons, _se, atol=5e-5,
                   mistakes=[(times.std(ddof=0) / np.sqrt(times.size), sl.MISTAKE_DIVISOR_N)]),
          sl.check("Exercise 2, model median", my_model_median, MUON_MEAN_LIFE * np.log(2), atol=5e-4)]
if sl.solved(checks):
    sl.bootstrap(times, np.mean, n_boot=MUON_RESAMPLES, seed=SEED + 2)
    sl.bootstrap(times, np.median, n_boot=MUON_RESAMPLES, seed=SEED + 2)
""")

md(r"""
**Exercise 3 - Choosing the method (synthesis).** For each question, type the method's name in quotes, one of
`sl.METHOD_WORDS` (cell below):
1. satellite navigation: "are receiver B's east and north errors related?";
2. manufacturing quality: "is the share of each defect type the same on the three shifts?";
3. astronomy: "do the sky counts follow a Poisson law?";
4. mechanical design: "do four cutting fluids give the same mean tool life?";
5. finance: "is the mean daily return of EUR/USD zero?".
(c) With code (not checked): the statlib function of each method, one line each (Section 6).
(d) Interpret: why does the type of data (numbers, counts, two variables, time order) decide first?
""")

code(r"""
print(sl.METHOD_WORDS)
""")

code(r"""
my_method_1 = None              # navigation: east and north errors related?
my_method_2 = None              # quality: defect types the same on the shifts?
my_method_3 = None              # astronomy: Poisson law?
my_method_4 = None              # mechanical design: four cutting fluids
my_method_5 = None              # finance: mean daily return zero?

_KEY_POSITIONS = (4, 6, 5, 7, 1)    # positions in sl.METHOD_WORDS (its order): no method word typed here
_key = [sl.METHOD_WORDS[k] for k in _KEY_POSITIONS]
_typed = [my_method_1, my_method_2, my_method_3, my_method_4, my_method_5]
checks = [sl.check_choice(f"Exercise 3, question {k}", typed, word, sl.METHOD_WORDS, sl.METHOD_SYNONYMS)
          for k, (typed, word) in enumerate(zip(_typed, _key, strict=True), 1)]
if sl.solved(checks):
    print("the notebooks: 17 (correlation), 18 (both chi-square tests), 19 (ANOVA), 15 (t test)")
""")

md(r"""
## Answers

<details><summary>Click to open (try first)</summary>

* Exercise 1: R = exp(-(2/3)^1.5) = 0.5802; the system 1 - (1 - 0.5802)^2 = 0.8238, above 0.8 (R^2 = 0.3367
  would be two pumps in SERIES); SE = sqrt(0.8238 x 0.1762/10000) = 0.0038; runs for a margin of 0.01:
  1.96^2 x 0.8238 x 0.1762/0.01^2 = 5576.x, rounded UP: 5577 (the table's 1.96 gives the same). A real system
  (pumps that wear each other, repairs, switches) has no formula; its simulation is a few lines.
* Exercise 2: median 1.488 us; s/sqrt(300) = 0.1262 us (the bootstrap SE of the mean is near it; divisor n
  gives 0.1260); the model's
  median 2.197 ln 2 = 1.5228 us (with ln 2 = 0.6931: 1.5227). An exponential is skewed to the right: a few
  long lifetimes pull the mean up, the median stays at the middle value.
* Exercise 3: 1 "correlation test" (two numerical variables); 2 "chi-square independence" (counts of two
  variables); 3 "chi-square goodness of fit" (counts against a model); 4 "one-way ANOVA" (four means); 5 "t
  test" (one mean).
</details>
""")


# ================================================================================================
if __name__ == "__main__":
    NOTEBOOK.main()
