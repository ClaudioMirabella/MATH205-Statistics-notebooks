"""Build notebook 14, "Confidence intervals" (two parts), from the cells below.

    python plans/make_14.py              # write and execute (outputs are stored)
    python plans/make_14.py --no-run     # write only

Run from the notebooks folder. One notebook, one week: Part 1 for Session 19 (intervals for a mean: z and
t; coverage), Part 2 for Session 20 (a proportion, sample sizes, the chi-square interval for sigma). Data:
shaft_diameters, gnss_fixes, component_lifetimes (generated for the course, models stated); Michelson's
speeds of light (1879) and EUR/USD (real). The tensile test and the poll are made up and said so.
"""

from nbbuild import SHAFT_PROCESS_LINE, Builder, setup_code

NOTEBOOK = Builder("14_Confidence_Intervals.ipynb", __doc__)
md, code = NOTEBOOK.md, NOTEBOOK.code

md(r"""
# 14 - Confidence intervals

**MATH 205 - Statistics.** Lecture plan: Sessions 19 (Part 1; Quiz 3 at the end of the session) and 20
(Part 2), Week 10.

**References.** Part 1: Ross 7.3 (7.3.1, the t interval); Devore 7.1 (the meaning of an interval, sigma
known), 7.3 (the t interval). Part 2: Ross 7.3.3 (the interval for a variance), 7.5 (a proportion); Devore
7.2 (a proportion, sample sizes), 7.4 (the chi-square interval). Free companion: OpenIntro Statistics,
Sections 5.2 and 7.1.

Data: `shaft_diameters`, `gnss_fixes` and `component_lifetimes` (**generated for the course**, models
stated: not data of any real shaft, receiver or valve), Michelson's 100 speeds of light (1879, real),
`eurusd_daily` (FRED, real). The tensile test and the poll are **made up**.

**What you will learn.**
1. A 95 % confidence interval is a RULE that, used on many samples, covers the true value in 95 % of them;
   it is NOT "mu is in this interval with probability 0.95".
2. sigma known: x-bar +- z_(alpha/2) sigma/sqrt(n); sigma unknown: x-bar +- t_(alpha/2, n-1) s/sqrt(n)
   (the t distribution: wider tails, n - 1 degrees of freedom).
3. A proportion: p-hat +- z_(alpha/2) sqrt(p-hat (1 - p-hat)/n), when n p-hat >= 10 and n (1 - p-hat) >= 10.
4. The sample size for a margin E: n = (z sigma/E)^2 and n = z^2 p (1 - p)/E^2, rounded UP.
5. The chi-square interval for sigma^2 (and sigma) of a normal population.
6. An interval covers the random error only, not a systematic one.

**Taught here before use.** "confidence level", "margin of error", "coverage", "degrees of freedom", "t
distribution" (Section 1, its density drawn), "chi-square distribution" (Section 9, its density drawn);
where the tables are (the course's statistical tables: Devore's Table A.3 for z, A.5 for t, A.7 for
chi-square) and `sl.critical` beside them (Sections 1 and 9); `sl.z_interval` (Section 3), `sl.t_interval`
(Section 4), `sl.coverage` and `sl.interval_plot` (Section 5); `sl.proportion_interval` and
`sl.sample_size_proportion` (Section 11), `sl.variance_interval` (Section 12), `sl.sample_size_mean`
(Section 9); `sl.check_interval`, which checks an interval typed as `(lower, upper)` (Section 8).

**Plan.** Session 19, in class (10 minutes): run everything, Section 3 (the shafts' z interval) and slider
7.1; at home 38 minutes (57 for the weakest): the rest of Part 1 and Exercises 1-3. Quiz 3 is at the end of
the session: it rests on the deck and the homework; this notebook is practice. Session 20, in class (10
minutes): Section 11 (the share of up days) and slider 14.1; at home 35 minutes (52 for the weakest): the
rest of Part 2 and Exercises 4-6.
""")

md(r"""
# Part 1 - Session 19: intervals for a mean

## 1. Theory in brief

* **An interval as a procedure.** A sample gives x-bar; another sample gives another x-bar. A **95 %
  confidence interval** is a rule, x-bar +- margin, built so that 95 % of the samples give an interval
  that contains the true mean mu (its **coverage**). Once computed, one interval either contains mu or
  not: the 95 % describes the rule, not this interval. 95 % is the **confidence level** 1 - alpha.
* **sigma known** (Ross 7.3; Devore 7.1): X-bar is N(mu, sigma^2/n) (notebook 12), so
  **x-bar +- z_(alpha/2) sigma/sqrt(n)**; the **margin of error** is z_(alpha/2) sigma/sqrt(n). z_(alpha/2)
  is the upper-tail point with area alpha/2 above it: z_0.025 = 1.960 for 95 %, z_0.005 = 2.576 for 99 %.
* **sigma unknown** (Ross 7.3.1; Devore 7.3): s replaces sigma, and the number (X-bar - mu)/(S/sqrt(n))
  of a normal sample follows the **t distribution with n - 1 degrees of freedom** ("df": the n deviations
  from x-bar add to 0, so only n - 1 of them are free). It is bell-shaped like the normal, with wider
  tails because s itself varies; for large df it is the normal. So **x-bar +- t_(alpha/2, n-1)
  s/sqrt(n)**.
* **Where the numbers are.** The course's statistical tables: Devore's Table A.3 (Phi, the normal), Table
  A.5 (t critical values: a row for each df, a column for each upper-tail area) and Table A.7 (chi-square,
  Part 2). In Python, `sl.critical("t", 0.025, df=13)` gives t_(0.025, 13), the same number as the table:
  2.160. `sl.critical("z", 0.025)` gives 1.960.
* **Assumptions.** Independent measurements; for the t interval a normal population (or a large n).
  An interval measures the RANDOM error; a bias of the instrument is outside its reach (Section 6).

The cell after the setup draws the t densities with 4 and 19 degrees of freedom beside the normal.
""")

code(setup_code(14))

code(r"""
T_DFS = (4, 19)                                  # degrees of freedom drawn
Z_LIMIT, CURVE_POINTS = 4, 400                   # the picture: -4 to 4, 400 points
Z_AXIS = np.linspace(-Z_LIMIT, Z_LIMIT, CURVE_POINTS)
fig, ax = plt.subplots(figsize=FIGURE_SIZE)
ax.plot(Z_AXIS, stats.norm.pdf(Z_AXIS), label="normal N(0, 1)")
for df, style in zip(T_DFS, ("--", ":"), strict=True):
    ax.plot(Z_AXIS, sl.t_dist(df).pdf(Z_AXIS), style, label=f"t with {df} degrees of freedom")
ax.set_xlabel("value")
ax.set_ylabel("density")
ax.set_title("the t densities: wider tails than the normal, closer to it as df grows")
ax.legend()
plt.show()
AREA_95, AREA_99 = 0.025, 0.005                  # alpha/2 for a 95 % and a 99 % interval
print(f"z_0.025 = {sl.critical('z', AREA_95):.3f}; z_0.005 = {sl.critical('z', AREA_99):.3f}; "
      f"t_(0.025, 4) = {sl.critical('t', AREA_95, df=T_DFS[0]):.3f}; "
      f"t_(0.025, 19) = {sl.critical('t', AREA_95, df=T_DFS[1]):.3f}")
""")

md(r"""
## 2. The data first: Michelson's speeds of light

Michelson's 100 determinations of the speed of light in air (1879; notebook 03), as a histogram, and the
same values in their five blocks of 20 (table order). No number yet.
""")

code(r"""
light = sl.load("michelson_1879", show=False)
SPEED = "speed [km/s]"
speeds = light[SPEED]
BLOCKS = sorted(light["experiment"].unique())
blocks = [light.loc[light["experiment"] == b, SPEED] for b in BLOCKS]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
sl.histogram(axes[0], speeds)
axes[0].set_title(f"{len(speeds)} speeds")
sl.boxplot(axes[1], *blocks, labels=[f"block {b}" for b in BLOCKS])
axes[1].set_title("the five blocks of 20")
plt.show()
""")

md(r"""
## 3. Worked example 1 (mechanical design): a z interval, sigma known

The lathe of `shaft_diameters` is known from long records to have SD **0.010 mm** (catalog:
`sl.source("shaft_diameters")`). The last 35 shafts (subgroups 19-25) have x-bar = 25.0117 mm.

**By hand.** z_0.025 = 1.960; margin = 1.960 x 0.010/sqrt(35) = **0.003313 mm**; the 95 % interval is
25.0117 +- 0.0033 = **[25.0084, 25.0150] mm**. The target 25.000 is outside it: the process mean has moved
(notebook 15 tests it).

`sl.z_interval(late, sigma=0.010)` prints the same steps; scipy's `stats.norm.interval` checks.
""")

code(r"""
shafts = sl.load("shaft_diameters", show=False)
DIAMETER = "diameter [mm]"
""" + SHAFT_PROCESS_LINE + r"""
IN_CONTROL = 18                                  # subgroups 1-18 on target; 19-25 later
late = shafts.loc[shafts["subgroup"] > IN_CONTROL, DIAMETER]
z_int = sl.z_interval(late, sigma=PROCESS_SD)
print(f"n = {len(late)}, x-bar = {late.mean():.4f} mm, margin = {z_int.margin:.6f} mm, "
      f"interval [{z_int.lower:.4f}, {z_int.upper:.4f}] mm; target {TARGET:.3f} inside: "
      f"{z_int.lower <= TARGET <= z_int.upper}")
low, high = stats.norm.interval(z_int.conf, loc=late.mean(), scale=PROCESS_SD / np.sqrt(len(late)))
print(f"scipy: [{low:.4f}, {high:.4f}]")
assert np.isclose(low, z_int.lower) and np.isclose(high, z_int.upper)
""")

md(r"""
## 4. Worked example 2 (physics): a t interval, sigma unknown

Michelson's block 1 (20 values): x-bar = 299909.0 km/s, s = 104.93 km/s. sigma is not known: the t
interval, with n - 1 = 19 degrees of freedom.

**By hand.** t_(0.025, 19) = 2.093 (Table A.5, row 19, column 0.025); margin = 2.093 x 104.93/sqrt(20) =
**49.11 km/s**; the 95 % interval **[299859.9, 299958.1] km/s**.

By code, `sl.t_interval(block1)`, and the same for the five blocks: their intervals disagree (block 4:
[299792.4, 299848.6], which does not even overlap block 1's), a first hint that the blocks differ by more
than chance (Session 27).
""")

code(r"""
block1 = blocks[0]
t_int = sl.t_interval(block1)
print(f"block 1: x-bar = {block1.mean():.1f}, s = {block1.std():.2f}, t_(0.025, 19) = {t_int.critical:.3f}, "
      f"margin = {t_int.margin:.2f}")
block_intervals = {b: sl.t_interval(x, show=False) for b, x in zip(BLOCKS, blocks, strict=True)}
for b, interval in block_intervals.items():
    print(f"block {b}: [{interval.lower:.1f}, {interval.upper:.1f}] km/s")
low, high = stats.t.interval(t_int.conf, len(block1) - 1, loc=block1.mean(), scale=stats.sem(block1))
assert np.isclose(low, t_int.lower) and np.isclose(high, t_int.upper)
""")

md(r"""
## 5. Coverage by simulation: what "95 %" means

`sl.coverage("t", sl.normal(0, 1), n=10, reps=10000, conf=0.95, seed=SEED)` draws 10000 samples of 10 from
N(0, 1), builds the 95 % t interval of each, and counts how many contain mu = 0: the share comes out near
0.95 (a simulation: your run in the browser prints a value near it, not exactly the same).
`sl.interval_plot` draws the first 50 of these intervals; the ones that miss mu are dashed.
""")

code(r"""
COVER_N = 10                                     # observations per simulated sample
COVER_REPS = 10_000
SHOWN = 50                                       # intervals drawn
cover = sl.coverage("t", sl.normal(0, 1), n=COVER_N, reps=COVER_REPS, conf=z_int.conf, seed=SEED)
fig, ax = plt.subplots(figsize=(7.0, 5.0))
sl.interval_plot(ax, "t", sl.normal(0, 1), n=COVER_N, count=SHOWN, conf=z_int.conf, seed=SEED)
plt.show()
""")

md(r"""
## 6. The model and where it fails

**(a) z with s at small n.** Using 1.960 with s in place of sigma, x-bar +- 1.960 s/sqrt(n), at n = 5
covers mu with probability P(|T_4| <= 1.960) = **0.8784** (T_4 is a variable with the t distribution with 4
degrees of freedom, n - 1 for n = 5; exact), not 0.95: the t value is wider because s itself varies from
sample to sample.

**(b) Skewed data.** For the valves of `component_lifetimes` (exponential, mean 4000 h) and n = 10, the 95 %
t interval covers the true mean only about 0.90 of the time (one run of 100000 simulated samples gave
0.901; yours will be near it): below 0.95, because a sample of 10 skewed lifetimes is far from normal.

**(c) A systematic error.** Michelson's own corrections (catalog: +12 km/s for temperature, +80 km/s for
the vacuum) shift every block interval by 92 km/s: the lowest corrected lower end is **299884.4 km/s**,
above the speed of light c = 299792.458 km/s (exact by the SI definition of the metre). Every corrected
interval misses c. An interval measures the random error of the readings; a bias of the apparatus is
outside its reach.
""")

code(r"""
SMALL_N = 5
Z_95 = sl.critical("z", AREA_95)
exact_small = 2 * sl.t_dist(SMALL_N - 1).cdf(Z_95) - 1
print(f"(a) x-bar +- {Z_95:.3f} s / sqrt({SMALL_N}): coverage P(|T_4| <= {Z_95:.3f}) = {exact_small:.4f}")
VALVE_MEAN = 4000                                # h
VALVE_REPS = 100_000
life = sl.load("component_lifetimes", show=False)
print("(b) valves, t interval, n = 10:")
sl.coverage("t", sl.exponential(1 / VALVE_MEAN), n=COVER_N, reps=VALVE_REPS, seed=SEED + 1)
TEMPERATURE, VACUUM = 12, 80                     # km/s, Michelson's corrections (catalog)
C_LIGHT = 299792.458                             # km/s, exact (SI)
corrected = {b: interval.lower + TEMPERATURE + VACUUM for b, interval in block_intervals.items()}
print(f"(c) corrected lower ends: {', '.join(f'{v:.1f}' for v in corrected.values())} km/s; "
      f"lowest {min(corrected.values()):.1f} km/s, c = {C_LIGHT} km/s")
""")

md(r"""
## 7. Sliders

### 7.1 The confidence level and the number of shafts

The z interval of the shafts (sigma 0.010 mm, centred at the x-bar of Section 3) for a confidence level
and a number of shafts n. Before you move them: how much wider is a 99 % interval than a 95 % one? Starting
from n = 25, how many shafts halve the width?
""")

code(r"""
LEVEL_RANGE = (0.80, 0.99, 0.01)
N_RANGE = (5, 100, 1)
DEFAULT_LEVEL, DEFAULT_N = sl.DEFAULT_CONFIDENCE, len(late)
AXIS_HALF_WIDTH = 0.012                          # mm, half the width of the picture
SHAFT_AXIS = (late.mean() - AXIS_HALF_WIDTH, late.mean() + AXIS_HALF_WIDTH)


def show_level(conf=DEFAULT_LEVEL, n=DEFAULT_N):
    interval = sl.z_interval(n=n, xbar=late.mean(), sigma=PROCESS_SD, conf=conf, show=False)
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.plot([interval.lower, interval.upper], [1, 1], linewidth=6)
    ax.plot(late.mean(), 1, "ko")
    ax.axvline(TARGET, color="C3", linestyle="--", label=f"target {TARGET:.3f} mm")
    ax.set_xlim(*SHAFT_AXIS)
    ax.set_yticks([])
    ax.set_xlabel("diameter [mm]")
    ax.set_title(f"{conf:.2f} level, n = {n}: z = {interval.critical:.3f}, "
                 f"width {2 * interval.margin:.5f} mm")
    ax.legend()
    plt.show()


show_level()
""")

code(r"""
interact(show_level,
         conf=FloatSlider(value=DEFAULT_LEVEL, min=LEVEL_RANGE[0], max=LEVEL_RANGE[1], step=LEVEL_RANGE[2],
                          description="level", continuous_update=False),
         n=IntSlider(value=DEFAULT_N, min=N_RANGE[0], max=N_RANGE[1], step=N_RANGE[2], description="n",
                     continuous_update=False));
""")

md(r"""
*The static plot shows* 95 % and n = 35. (Answer: 2.576/1.960 = 1.3142 times wider; the width goes as
1/sqrt(n), so 4 times as many shafts halve it: from 25 to 100.)

### 7.2 z used with s: the exact coverage

The exact coverage of x-bar +- 1.960 s/sqrt(n) (the mistake of Section 6 (a)) for normal data, against the
0.95 of the t interval. Before you move it: from which n does using z with s cover at least 0.94?
""")

code(r"""
SMALL_RANGE = (2, 60, 1)
DEFAULT_SMALL = SMALL_N
COVERAGE_TARGET = 0.94
sizes = np.arange(SMALL_RANGE[0], SMALL_RANGE[1] + 1)
z_with_s = 2 * stats.t.cdf(Z_95, sizes - 1) - 1  # exact: P(|T_(n-1)| <= 1.960)


def show_small(n=DEFAULT_SMALL):
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.plot(sizes, z_with_s, ".-", label="z with s (exact coverage)")
    ax.axhline(z_int.conf, color="black", linewidth=1, label=f"t interval: {z_int.conf:.2f}")
    ax.axhline(COVERAGE_TARGET, color="C3", linestyle=":", label=f"{COVERAGE_TARGET:.2f}")
    ax.plot(n, z_with_s[n - SMALL_RANGE[0]], "o", markersize=10)
    ax.set_xlabel("n")
    ax.set_ylabel("coverage")
    ax.set_title(f"n = {n}: coverage of x-bar +- 1.960 s / sqrt(n) = {z_with_s[n - SMALL_RANGE[0]]:.4f}")
    ax.legend(loc="lower right")
    plt.show()


show_small()
""")

code(r"""
interact(show_small, n=IntSlider(value=DEFAULT_SMALL, min=SMALL_RANGE[0], max=SMALL_RANGE[1],
                                 step=SMALL_RANGE[2], description="n", continuous_update=False));
""")

md(r"""
*The static plot shows* n = 5: 0.8784. (Answer: from n = 30 (coverage 0.9403); at n = 5 only 0.8784. For
small samples the t value is not a detail.)

## 8. Exercises of Part 1 (Session 19)

Each has four steps: (a) predict; (b) by hand, then check; (c) with code; (d) interpret. Each says how
many decimals are enough. An interval is typed as two numbers in brackets, lower first: `(480.5, 494.1)`;
`sl.check_interval` checks both ends. If a cell says that a name is not defined (a
`NameError`), the cells above have not run: run the whole notebook first.

**Exercise 1 - A tensile test (mechanical design).** A tensile test pulls a steel specimen until it starts
to stretch for good; the stress at that point is the steel's yield strength. 14 specimens of a steel (made
up): x-bar = 487.3 MPa, s = 11.8 MPa (the yield strengths).
(a) Predict: is the 99 % interval wider than the 95 % one?
(b) By hand: the 95 % margin with t_(0.025, 13) = 2.160 from the table (three decimals are enough; the
table's t is accepted); the 95 % interval (two decimals); the 99 % margin with t_(0.005, 13) = 3.012 (three
decimals; the table's t is accepted). Then run the cell.
(c) With code: `sl.t_interval(n=14, xbar=487.3, s=11.8)` with `conf=0.95` and `conf=0.99` (printed once
your answers are correct).
(d) Interpret: say "95 % confident" in one sentence about the procedure, not about this one interval.
""")

code(r"""
SPECIMENS, XBAR_STEEL, S_STEEL = 14, 487.3, 11.8       # MPa
LEVEL_99 = 0.99
""")

code(r"""
my_margin_95 = None             # the 95 % margin
my_interval_95 = None           # the 95 % interval, (lower, upper)
my_margin_99 = None             # the 99 % margin

_steel = {conf: sl.t_interval(n=SPECIMENS, xbar=XBAR_STEEL, s=S_STEEL, conf=conf, show=False)
          for conf in (z_int.conf, LEVEL_99)}
_z_steel = {conf: sl.z_interval(n=SPECIMENS, xbar=XBAR_STEEL, sigma=S_STEEL, conf=conf, show=False)
            for conf in (z_int.conf, LEVEL_99)}                # the mistake: z used with s
_t95 = _steel[z_int.conf].critical
checks = [sl.check("Exercise 1, 95 % margin", my_margin_95, _steel[z_int.conf].margin, atol=2e-3,
                   mistakes=[(_z_steel[z_int.conf].margin, sl.MISTAKE_Z_FOR_T),
                             (_t95 * S_STEEL, sl.MISTAKE_SD_FOR_SE),
                             (round(_t95, sl.TABLE_DECIMALS) * S_STEEL, sl.MISTAKE_SD_FOR_SE)]),
          sl.check_interval("Exercise 1, 95 % interval", my_interval_95,
                            (_steel[z_int.conf].lower, _steel[z_int.conf].upper), atol=1e-2,
                            mistakes=[((_z_steel[z_int.conf].lower, _z_steel[z_int.conf].upper),
                                       sl.MISTAKE_Z_FOR_T)]),
          sl.check("Exercise 1, 99 % margin", my_margin_99, _steel[LEVEL_99].margin, atol=1e-3,
                   mistakes=[(_z_steel[LEVEL_99].margin, sl.MISTAKE_Z_FOR_T)])]
if sl.solved(checks):
    for conf in (z_int.conf, LEVEL_99):
        sl.t_interval(n=SPECIMENS, xbar=XBAR_STEEL, s=S_STEEL, conf=conf, unit="MPa")
""")

md(r"""
**Exercise 2 - Michelson's 100 (physics, real data).** All 100 speeds of Section 2; the cell below prints
their x-bar and s (notebook 03's).
(a) Predict: with 5 times as many values, will the interval of all 100 be about sqrt(5) = 2.24 times
narrower than block 1's?
(b) By hand: t_(0.025, 99) = 1.9842 (from `sl.critical("t", 0.025, df=99)`: Table A.5 has no row 99) and
the printed x-bar and s: the margin (two decimals) and the 95 % interval (one decimal; an interval made
with z = 1.960 is not accepted). Then run the cell.
(c) With code: `sl.t_interval(speeds)`; the ratio of block 1's margin (Section 4) to this margin (three
decimals; printed once your answers are correct).
(d) Interpret: why is the ratio above sqrt(5)?
""")

code(r"""
EXACT_ONLY = 1e-12                               # the check of the interval: the absolute tolerance only
print(f"all {len(speeds)} speeds: x-bar = {speeds.mean():.1f} km/s, s = {speeds.std():.2f} km/s; "
      f"t_(0.025, {len(speeds) - 1}) = {sl.critical('t', AREA_95, df=len(speeds) - 1):.4f}")
""")

code(r"""
my_margin_all = None            # the 95 % margin of all 100
my_interval_all = None          # the 95 % interval, (lower, upper)
my_ratio = None                 # block 1's margin / this margin

_all = sl.t_interval(speeds, show=False)
_z_all = sl.z_interval(speeds, sigma=speeds.std(), show=False)       # the mistake: z used with s
checks = [sl.check("Exercise 2, margin", my_margin_all, _all.margin, atol=5e-3,
                   mistakes=[(_z_all.margin, sl.MISTAKE_Z_FOR_T)]),
          sl.check_interval("Exercise 2, interval", my_interval_all, (_all.lower, _all.upper), tol=EXACT_ONLY,
                            atol=1e-1, mistakes=[((_z_all.lower, _z_all.upper), sl.MISTAKE_Z_FOR_T)]),
          sl.check("Exercise 2, ratio", my_ratio, t_int.margin / _all.margin, atol=5e-4)]
if sl.solved(checks):
    sl.t_interval(speeds)
    print(f"block 1: s = {block1.std():.2f}, t_(0.025, 19) = {t_int.critical:.3f}; "
          f"all: s = {speeds.std():.2f}, "
          f"t_(0.025, 99) = {_all.critical:.4f}")
""")

md(r"""
**Exercise 3 - Is receiver B biased? (navigation, generated data).** Receivers A and B made 500 fixes each
on a surveyed point (notebook 11, `gnss_fixes`). The cell below prints B's mean north error and its s.
(a) Predict: notebook 11 said that receiver B was built with a bias north. Will B's interval leave out 0?
And A's?
(b) By hand: t_(0.025, 499) = 1.9647; B's 95 % interval from its printed x-bar and s (four decimals; the
z value 1.960 in place of t is accepted at 499 degrees of freedom). Then run the cell.
(c) With code: A's interval, `sl.t_interval(north["A"])` (`north["A"]` is A's column of north errors): type
the two ends it prints, `(lower, upper)`; then the receiver whose interval leaves out 0, `my_biased = "A"`
or `"B"` (both intervals printed once your answers are correct).
(d) Interpret: why do 500 fixes make the interval so narrow?
""")

code(r"""
fixes = sl.load("gnss_fixes", show=False)
NORTH = "north error [m]"
RECEIVERS = ("A", "B")
north = {r: fixes.loc[fixes["receiver"] == r, NORTH] for r in RECEIVERS}
north_b = north["B"]
print(f"receiver B, north: n = {len(north_b)}, x-bar = {north_b.mean():.4f} m, s = {north_b.std():.4f} m; "
      f"t_(0.025, {len(north_b) - 1}) = {sl.critical('t', AREA_95, df=len(north_b) - 1):.4f}")
""")

code(r"""
my_interval_b = None            # B's 95 % interval, (lower, upper)
my_interval_a = None            # A's 95 % interval, (lower, upper)
my_biased = None                # "A" or "B", in quotes

_gnss = {r: sl.t_interval(north[r], show=False) for r in RECEIVERS}
_biased = next(r for r in RECEIVERS if not _gnss[r].lower <= 0 <= _gnss[r].upper)
checks = [sl.check_interval("Exercise 3, B", my_interval_b, (_gnss["B"].lower, _gnss["B"].upper), atol=5e-4),
          sl.check_interval("Exercise 3, A", my_interval_a, (_gnss["A"].lower, _gnss["A"].upper), atol=5e-4),
          sl.check_choice("Exercise 3, biased receiver", my_biased, _biased, RECEIVERS)]
if sl.solved(checks):
    for r in RECEIVERS:
        print(f"receiver {r}:")
        sl.t_interval(north[r])
""")

md(r"""
---

# Part 2 - Session 20: proportions, sample sizes, the interval for sigma

## 9. Theory in brief

* **A proportion** (Ross 7.5; Devore 7.2): with X successes in n trials, p-hat = X/n is approximately
  N(p, p (1 - p)/n) when n p-hat >= 10 and n (1 - p-hat) >= 10 (the rule of notebook 12). The interval
  **p-hat +- z_(alpha/2) sqrt(p-hat (1 - p-hat)/n)**; its standard error uses p-hat, since p is unknown.
  Devore's main formula is the "score" interval (not taught here; Section 13 shows why it exists).
* **Sample size for a margin E** (rounded UP, never to the nearest: rounding down would give a margin
  larger than E): for a mean, **n = (z_(alpha/2) sigma/E)^2** (`sl.sample_size_mean(sigma, E)`); for a
  proportion, **n = z_(alpha/2)^2 p (1 - p)/E^2** (`sl.sample_size_proportion(E, p=...)`). With no idea
  of p, p = 0.5 is the safe choice: p (1 - p) is largest there.
* **The chi-square distribution** (Ross 7.3.3; Devore 7.4): for a NORMAL sample, (n - 1) S^2/sigma^2
  follows the chi-square distribution with n - 1 degrees of freedom (only positive values, skewed to the
  right; its density is drawn below). Its upper-tail points chi-square_(alpha, df) are in Devore's Table
  A.7, and `sl.critical("chi2", 0.025, df=19)` gives them. The 95 % interval for sigma^2 is **(n - 1)
  s^2/chi-square_(0.025, n-1) to (n - 1) s^2/chi-square_(0.975, n-1)**; for sigma, take square roots. It is
  not symmetric around s, and it needs a normal population.
""")

code(r"""
CHI_DFS = (19, 24)
CHI_LIMIT = 50                                   # the picture: 0 to 50
CHI_AXIS = np.linspace(CHI_LIMIT / CURVE_POINTS, CHI_LIMIT, CURVE_POINTS)
fig, ax = plt.subplots(figsize=FIGURE_SIZE)
for df, style in zip(CHI_DFS, ("-", "--"), strict=True):
    ax.plot(CHI_AXIS, sl.chi2_dist(df).pdf(CHI_AXIS), style, label=f"chi-square, {df} degrees of freedom")
ax.set_xlabel("value")
ax.set_ylabel("density")
ax.set_title("the chi-square densities: positive and skewed to the right")
ax.legend()
plt.show()
""")

md(r"""
## 10. The data first: up and down days of EUR/USD

The daily log returns of EUR/USD (notebooks 03-04): bars of the days with a rise, a fall and no change.
No number yet.
""")

code(r"""
returns = sl.load("eurusd_daily", show=False)["log return [%]"]
moves = {"rise": int((returns > 0).sum()), "fall": int((returns < 0).sum()),
         "no change": int((returns == 0).sum())}
fig, ax = plt.subplots(figsize=FIGURE_SIZE)
ax.bar(list(moves), list(moves.values()), edgecolor="black")
ax.set_ylabel("days")
ax.set_title("EUR/USD, 2015-2024: days by direction")
plt.show()
""")

md(r"""
## 11. Worked example 3 (finance): a proportion

Of 2498 days, 1210 rose, 1268 fell, 20 did not move.

**By hand.** p-hat = 1210/2498 = **0.4844**; n p-hat and n (1 - p-hat) are far above 10; SE =
sqrt(0.4844 x 0.5156/2498) = 0.0100; margin = 1.960 x 0.0100 = **0.0196**; the 95 % interval **[0.4648,
0.5040]**. It contains 0.5: the data do not show that the euro rose on fewer than half of the days
(notebook 15 tests it). (With the 20 days of no change, "rose on half of the days" is not quite "rose as
often as it fell".)

**Planning.** A margin of 0.01 with no prior idea of p (p = 0.5): n = 1.960^2 x 0.25/0.01^2, rounded up:
**9604** (`sl.sample_size_proportion(0.01)`).
""")

code(r"""
DAYS = len(returns)
UP = moves["rise"]
up_int = sl.proportion_interval(UP, DAYS)
print(f"{UP} up, {moves['fall']} down, {moves['no change']} unchanged of {DAYS}: "
      f"p-hat = {up_int.estimate:.4f}, "
      f"SE = {up_int.margin / up_int.critical:.4f}, margin = {up_int.margin:.4f}, "
      f"[{up_int.lower:.4f}, {up_int.upper:.4f}]")
UP_MARGIN = 0.01
sl.sample_size_proportion(UP_MARGIN)
low, high = stats.norm.interval(up_int.conf, loc=up_int.estimate,
                                scale=np.sqrt(up_int.estimate * (1 - up_int.estimate) / DAYS))
assert np.isclose(low, up_int.lower) and np.isclose(high, up_int.upper)
""")

md(r"""
## 12. Worked example 4 (mechanical design): the chi-square interval for sigma

The first 20 shafts (subgroups 1-4): s = 0.007678 mm. chi-square_(0.025, 19) = 32.852 and
chi-square_(0.975, 19) = 8.907 (Table A.7). The 95 % interval for sigma: [sqrt(19 s^2/32.852),
sqrt(19 s^2/8.907)] = **[0.005839, 0.011214] mm**: not symmetric around s. With all 90 shafts of subgroups
1-18 (by code): [0.008627, 0.011592] mm, which contains the process value 0.010. `sl.variance_interval`
prints both the sigma^2 and the sigma lines.
""")

code(r"""
FIRST_SHAFTS = 20                                # subgroups 1-4
first = shafts[DIAMETER].iloc[:FIRST_SHAFTS]
var_first = sl.variance_interval(first)
print(f"s = {first.std():.6f} mm; chi-square: {var_first.chi2_upper_tail:.3f} and "
      f"{var_first.chi2_lower_tail:.3f}; "
      f"sigma in [{var_first.sd_lower:.6f}, {var_first.sd_upper:.6f}] mm")
on_target = shafts.loc[shafts["subgroup"] <= IN_CONTROL, DIAMETER]
var_all = sl.variance_interval(on_target, show=False)
print(f"all {len(on_target)} shafts of subgroups 1-{IN_CONTROL}: sigma in [{var_all.sd_lower:.6f}, "
      f"{var_all.sd_upper:.6f}] mm; contains {PROCESS_SD:.3f}: "
      f"{var_all.sd_lower <= PROCESS_SD <= var_all.sd_upper}")
df_first = FIRST_SHAFTS - 1
assert np.isclose(var_first.sd_lower, np.sqrt(df_first * first.var() / stats.chi2.ppf(1 - AREA_95, df_first)))
""")

md(r"""
## 13. The model and where it fails: a small n p

The proportion interval relies on the normal approximation. Its exact coverage (all the outcomes 0, 1,
..., 30 of the binomial enumerated, each with its probability) at n = 30 is **0.7821** when p = 0.05 and
**0.9572** when p = 0.5: with few successes expected (n p = 1.5 at p = 0.05) the "95 %" interval misses
far more often than 5 % of the time. Devore's score interval (named, not taught) is the remedy. (The
chi-square interval of Section 12 also needs a normal population: for heavy-tailed data it fails badly.)
""")

code(r"""
POLL_N = 30
SMALL_P, HALF_P = 0.05, 0.5


def exact_coverage(n, p, conf=up_int.conf):
    # every outcome k = 0, ..., n: is p inside its interval? weighted by P(X = k)
    k = np.arange(n + 1)
    p_hat = k / n
    z = sl.critical("z", (1 - conf) / 2)
    covered = np.abs(p_hat - p) <= z * np.sqrt(p_hat * (1 - p_hat) / n)
    return float((sl.binomial(n, p).pmf(k) * covered).sum())


for p in (SMALL_P, HALF_P):
    print(f"n = {POLL_N}, p = {p}: n p = {POLL_N * p:g}, exact coverage {exact_coverage(POLL_N, p):.4f}")
""")

md(r"""
## 14. Sliders

### 14.1 The size of a poll

A poll with p = 0.5 (the safe planning value): the 95 % margin 1.960 sqrt(0.25/n) against the number of
people n. Before you move it: how many people give a margin of 0.03?
""")

code(r"""
POLL_RANGE = (100, 3000, 10)
DEFAULT_POLL = 500
POLL_AXIS = np.arange(POLL_RANGE[0], POLL_RANGE[1] + 1)
SLIDER_MARGIN = 0.03


def poll_margin(n):
    return Z_95 * np.sqrt(HALF_P * (1 - HALF_P) / n)


def show_poll(n=DEFAULT_POLL):
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.plot(POLL_AXIS, poll_margin(POLL_AXIS), label="95 % margin, p = 0.5")
    ax.axhline(SLIDER_MARGIN, color="C3", linestyle=":", label=f"margin {SLIDER_MARGIN}")
    ax.plot(n, poll_margin(n), "o", markersize=10)
    ax.set_xlabel("people asked, n")
    ax.set_ylabel("margin")
    ax.set_title(f"n = {n}: margin {poll_margin(n):.4f}")
    ax.legend()
    plt.show()


show_poll()
""")

code(r"""
interact(show_poll, n=IntSlider(value=DEFAULT_POLL, min=POLL_RANGE[0], max=POLL_RANGE[1], step=POLL_RANGE[2],
                                description="n", continuous_update=False));
""")

md(r"""
*The static plot shows* n = 500. (Answer: 1068: n = 1.960^2 x 0.25/0.03^2 = 1067.1, rounded up
(`sl.sample_size_proportion(0.03)`); the slider moves in steps of 10, so it shows 1060 and 1070 around it.)

### 14.2 The coverage of the proportion interval

The exact coverage of the 95 % proportion interval at n = 30, for the true p. Before you move it: where
is the coverage far from 0.95?
""")

code(r"""
P_RANGE = (0.01, 0.50, 0.01)
DEFAULT_P = HALF_P
P_AXIS = np.arange(P_RANGE[0], P_RANGE[1] + P_RANGE[2] / 2, P_RANGE[2])
coverages = np.array([exact_coverage(POLL_N, p) for p in P_AXIS])


def show_coverage(p=DEFAULT_P):
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.plot(P_AXIS, coverages, ".-", label=f"exact coverage, n = {POLL_N}")
    ax.axhline(up_int.conf, color="black", linewidth=1, label=f"{up_int.conf:.2f}")
    ax.plot(p, exact_coverage(POLL_N, p), "o", markersize=10)
    ax.set_xlabel("true p")
    ax.set_ylabel("coverage")
    ax.set_title(f"p = {p:.2f}: coverage {exact_coverage(POLL_N, p):.4f}")
    ax.legend(loc="lower right")
    plt.show()


show_coverage()
""")

code(r"""
interact(show_coverage, p=FloatSlider(value=DEFAULT_P, min=P_RANGE[0], max=P_RANGE[1], step=P_RANGE[2],
                                      description="p", continuous_update=False));
""")

md(r"""
*The static plot shows* p = 0.5: 0.9572. (Answer: at small p: 0.7821 at p = 0.05 (0.9572 at p = 0.5);
the curve jumps up and down because the binomial takes only whole values.)

## 15. Exercises of Part 2 (Session 20)

Each has four steps: (a) predict; (b) by hand, then check; (c) with code; (d) interpret. Each says how
many decimals are enough. A sample size is a whole number, rounded UP. If a cell says that a
name is not defined (a `NameError`), the cells above have not run: run the whole notebook first.

**Exercise 4 - A poll (economics).** 296 of 800 buyers asked prefer a new brand (made up).
(a) Predict: is the 95 % margin about 3 points (0.03)?
(b) By hand: p-hat (exact); SE (four decimals); the margin (four decimals; 1.96 x your four-decimal SE is
accepted); the 95 % interval (four decimals); the n for a margin of 0.02 planned with this p-hat (rounded
up). Then run the cell.
(c) With code: `sl.proportion_interval(296, 800)`; `sl.sample_size_proportion(0.02, p=0.37)` (printed once
your answers are correct).
(d) Interpret: why is planning with p = 0.5 the safe choice when nothing is known?
""")

code(r"""
POLL_YES, POLL_ASKED = 296, 800
PLAN_MARGIN = 0.02
""")

code(r"""
my_p_hat = None                 # p-hat
my_se = None                    # its standard error
my_margin_poll = None           # the 95 % margin
my_interval_poll = None         # the 95 % interval, (lower, upper)
my_n_poll = None                # n for the planned margin, with this p-hat

_poll = sl.proportion_interval(POLL_YES, POLL_ASKED, show=False)
_n_poll = sl.sample_size_proportion(PLAN_MARGIN, p=_poll.estimate, show=False)
checks = [sl.check("Exercise 4, p-hat", my_p_hat, POLL_YES / POLL_ASKED),
          sl.check("Exercise 4, SE", my_se, _poll.margin / _poll.critical, atol=5e-5),
          sl.check("Exercise 4, margin", my_margin_poll, _poll.margin, atol=5e-4),
          sl.check_interval("Exercise 4, interval", my_interval_poll, (_poll.lower, _poll.upper), atol=5e-4),
          sl.check("Exercise 4, n", my_n_poll, _n_poll, round_up=True,
                   mistakes=[(_n_poll - 1, sl.MISTAKE_ROUNDED_DOWN)])]
if sl.solved(checks):
    sl.proportion_interval(POLL_YES, POLL_ASKED)
    sl.sample_size_proportion(PLAN_MARGIN, p=_poll.estimate)
""")

md(r"""
**Exercise 5 - A receiver's SD per axis (navigation, generated data).** The specification of receiver A
says SD 1.5 m per axis. The cell below takes its first 25 east errors and prints their s.
(a) Predict: from 25 fixes, can we tell whether the SD is 1.5 m?
(b) By hand: s = 1.3481 m (printed); chi-square_(0.025, 24) = 39.364 and chi-square_(0.975, 24) = 12.401
(Table A.7); the 95 % interval for sigma (three decimals; s rounded to 1.348 is accepted); does it contain
1.5? Type `my_contains = "yes"` or `"no"`. Then run the cell.
(c) With code: `sl.variance_interval(east[:25])` (printed once your answers are correct).
(d) Interpret: what would make the interval narrower?
""")

code(r"""
EAST = "east error [m]"
FIRST_FIXES = 25
SPEC_SD = 1.5                                    # m per axis, the specification
YES_NO = ("yes", "no")
east = fixes.loc[fixes["receiver"] == "A", EAST]
print(f"receiver A, east, first {FIRST_FIXES} fixes: s = {east[:FIRST_FIXES].std():.4f} m")
""")

code(r"""
my_sigma_interval = None        # the 95 % interval for sigma, (lower, upper)
my_contains = None              # does it contain 1.5? "yes" or "no", in quotes

_spread = sl.variance_interval(east[:FIRST_FIXES], show=False)
_inside = YES_NO[0] if _spread.sd_lower <= SPEC_SD <= _spread.sd_upper else YES_NO[1]
checks = [sl.check_interval("Exercise 5, interval for sigma", my_sigma_interval,
                            (_spread.sd_lower, _spread.sd_upper), atol=2e-3,
                            mistakes=[((_spread.var_lower, _spread.var_upper),
                                       sl.MISTAKE_VARIANCE_INTERVAL)]),
          sl.check_choice("Exercise 5, contains the specification", my_contains, _inside, YES_NO)]
if sl.solved(checks):
    sl.variance_interval(east[:FIRST_FIXES])
""")

md(r"""
**Exercise 6 - How many shafts? (mechanical design).** To estimate the mean diameter within 0.004 mm
(sigma 0.010 mm, 95 %).
(a) Predict: more or fewer than 30 shafts?
(b) By hand: n = (1.960 x 0.010/0.004)^2 before rounding (two decimals); the sample size (rounded up); the
same at 99 % (z_0.005 = 2.576; rounded up). Then run the cell.
(c) With code: `sl.sample_size_mean(0.010, 0.004)` and with `conf=0.99` (printed once your answers are
correct).
(d) Interpret: why is a sample size always rounded up, never to the nearest whole number?
""")

code(r"""
MEAN_MARGIN = 0.004                              # mm
""")

code(r"""
my_raw = None                   # (1.960 x 0.010 / 0.004)^2, before rounding
my_n_95 = None                  # the sample size at 95 %
my_n_99 = None                  # the sample size at 99 %

_z = sl.critical("z", AREA_95)
_n95 = sl.sample_size_mean(PROCESS_SD, MEAN_MARGIN, show=False)
_n99 = sl.sample_size_mean(PROCESS_SD, MEAN_MARGIN, conf=LEVEL_99, show=False)
checks = [sl.check("Exercise 6, raw n", my_raw, (_z * PROCESS_SD / MEAN_MARGIN) ** 2, atol=5e-3),
          sl.check("Exercise 6, n at 95 %", my_n_95, _n95, round_up=True,
                   mistakes=[(_n95 - 1, sl.MISTAKE_ROUNDED_DOWN)]),
          sl.check("Exercise 6, n at 99 %", my_n_99, _n99, round_up=True,
                   mistakes=[(_n99 - 1, sl.MISTAKE_ROUNDED_DOWN)])]
if sl.solved(checks):
    sl.sample_size_mean(PROCESS_SD, MEAN_MARGIN)
    sl.sample_size_mean(PROCESS_SD, MEAN_MARGIN, conf=LEVEL_99)
""")

md(r"""
## Answers

<details><summary>Click to open (try first)</summary>

* Exercise 1: yes, wider. Margin 2.160 x 11.8/sqrt(14) = 6.813 MPa (with the table's 2.160: 6.812; both
  accepted); the 95 % interval [480.49, 494.11] MPa; t_(0.005, 13) = 3.012, the 99 % margin 9.500 MPa
  (9.499 with the table's t). "95 % confident" means: the method used, applied to many samples of 14,
  gives intervals that contain the true mean strength in 95 % of them; this one interval contains it or
  not.
* Exercise 2: t_(0.025, 99) = 1.9842; margin 1.9842 x 79.01/sqrt(100) = 15.68 km/s; the interval
  [299836.7, 299868.1] km/s (with z = 1.960 the margin would be 15.49, and the ends 0.19 off: not
  accepted). The ratio 49.11/15.68 = 3.132, above sqrt(5) = 2.24: block 1 has the largest s of the five
  blocks (104.93 against 79.01), and t_(0.025, 19) = 2.093 is above t_(0.025, 99) = 1.9842.
* Exercise 3: B's interval [0.7474, 1.0849] m (with z = 1.960: lower end 0.7478, accepted); A's [-0.0469,
  0.2135] m; t_(0.025, 499) = 1.9647. B's interval does not contain 0: `"B"` is biased (the generator put
  a bias of 1 m north). With 500 fixes the standard error is s/sqrt(500) = 1.9208/22.36 = 0.086 m and
  the margin about 2 x 0.086 = 0.17 m (1.9647 x 0.0859 = 0.1688): small next to a 1 m bias.
* Exercise 4: p-hat = 296/800 = 0.37; SE = sqrt(0.37 x 0.63/800) = 0.0171; margin 1.960 x 0.0171 = 0.0335
  (about 3 points: yes); the interval [0.3365, 0.4035]; n = 1.960^2 x 0.37 x 0.63/0.02^2 = 2238.6, so 2239.
  With p = 0.5 the planning n would be larger (2401): p (1 - p) is largest at 0.5, so the margin is met
  whatever the true p.
* Exercise 5: s = 1.3481 m; [sqrt(24 x 1.3481^2/39.364), sqrt(24 x 1.3481^2/12.401)] = [1.053, 1.875] m;
  it contains 1.5: `"yes"`: 25 fixes cannot tell 1.3 m from 1.5 m. More fixes (the interval shrinks
  about as 1/sqrt(n)) would make it narrower.
* Exercise 6: (1.960 x 0.010/0.004)^2 = 24.01, so 25 shafts (fewer than 30; the table's z gives the
  same); at 99 %: (2.576 x 2.5)^2 = 41.47, so 42. Rounding 24.01 down to 24 would give a margin a little
  larger than 0.004 mm: the requirement would not be met.
</details>
""")


# ================================================================================================
if __name__ == "__main__":
    NOTEBOOK.main()
