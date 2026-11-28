"""Build notebook 15, "Hypothesis tests, p-values, power" (two parts), from the cells below.

    python plans/make_15.py              # write and execute (outputs are stored)
    python plans/make_15.py --no-run     # write only

Run from the notebooks folder. One notebook, one week: Part 1 for Session 21 (the test in five steps, the
two errors, the z test), Part 2 for Session 22 (the t test, a proportion, a variance; power and sample size;
two samples and paired data seen). Data: sensor_trials, shaft_diameters, photon_counts, gnss_fixes,
pendulum_lab (generated for the course, models stated) and eurusd_daily (real). The tensile and
heat-treatment numbers are made up and said so.
"""

from nbbuild import SHAFT_PROCESS_LINE, SHAFT_SHIFT_LINE, Builder, setup_code

NOTEBOOK = Builder("15_Hypothesis_Tests_Power.ipynb", __doc__)
md, code = NOTEBOOK.md, NOTEBOOK.code

md(r"""
# 15 - Hypothesis tests, p-values, power

**MATH 205 - Statistics.** Lecture plan: Sessions 21 (Part 1) and 22 (Part 2), Week 11. **Quiz 4** at the
end of Session 22.

**References.** Part 1: Ross 8.1, 8.2, 8.3 (8.3.1 the z test, its OC curve; 8.3.1.1 one-sided tests); Devore
8.1, 8.2. Part 2: Ross 8.3.2 (the t test), 8.4 (two samples, seen), 8.5 (a variance), 8.6 (a proportion);
Devore 8.3-8.5, 9.1-9.3 (seen). Free companion: OpenIntro Statistics, Sections 5.3 and 7.1.

Data: `sensor_trials` (the life-raft radar of notebook 07), `shaft_diameters`, `photon_counts`,
`gnss_fixes` and `pendulum_lab` (all **generated for the course**, their models stated: not data of any
real radar, shaft, camera, receiver or laboratory), `eurusd_daily` (FRED, real). The steel specimens of
Exercise 4 are **made up**.

**What you will learn.**
1. A test in five steps: H0 and H1, the test statistic, its distribution when H0 holds, the p-value (or the
   critical value), the decision in words.
2. Two errors: type I (a false alarm, probability alpha) and type II (a miss, probability beta); the power
   1 - beta; moving the threshold trades one for the other.
3. One- and two-tailed tests; a two-sided test and an interval are two views of the same thing.
4. The z test (sigma known), the t test, the test for a proportion, the chi-square test for a variance.
5. The power of a z test and the sample size that gives a power you want.
6. Seen: two independent samples (Welch) against paired data.
7. "Do not reject H0" is not "H0 is true"; many tests make a false alarm likely.

**Taught here before use.** "null and alternative hypothesis", "test statistic", "p-value", "significance
level", "type I / type II error", "power", "one-/two-tailed": Section 1; the decision words "reject H0" and
"do not reject H0": Section 1; `sl.critical` and the tables: Section 1; `sl.z_test`: Section 4; `sl.t_test`,
`sl.proportion_test`, `sl.variance_test`, `sl.power_z`, `sl.power_curve`, `sl.simulate_power`,
`sl.sample_size_power`: Section 8 and Sections 10-13; `sl.two_sample_t`, `sl.paired_t`: Section 14 only
(optional).

**Plan.** Session 21, in class (10 minutes): run everything, Section 3 (the raft detector as a test) and
slider 6.1; at home: the rest of Part 1 and Exercises 1-3, about 41 minutes (62 for the weakest student).
Session 22, in class (10 minutes): Section 10 (the t test) and slider 16.1; at home: the rest of Part 2 and
Exercises 4-6, about 43 minutes (65 for the weakest). Section 14 and Exercise 7 are Extra (optional),
about 12 minutes more (18 for the weakest).
""")

md(r"""
# Part 1 - Session 21: the test in five steps; the two errors

## 1. Theory in brief

* **Hypotheses.** H0, the **null hypothesis**, is the "nothing special" claim (no raft; the line is on
  target: mu = mu_0). H1, the **alternative**, is what we look for. A test never proves H0; it asks whether
  the data are hard to explain if H0 holds.
* **The five steps** (Ross 8.1-8.3; Devore 8.1-8.2):
  1. state H0 and H1;
  2. compute the **test statistic**, a number from the data, for example z = (x-bar - mu_0)/(sigma/sqrt(n));
  3. say its distribution **when H0 holds** (here N(0, 1));
  4. compute the **p-value**: the probability, when H0 holds, of a statistic at least as far from H0 as
     the one observed (or compare the statistic with a **critical value**). The p-value is computed
     ASSUMING H0 is true: it is NOT the probability that H0 is true, and 1 - p is NOT the probability that
     H1 is true. A small p says only that data like these would be unusual if H0 held;
  5. decide at the **significance level** alpha (usually 0.05): if p-value <= alpha, **"reject H0"**;
     otherwise **"do not reject H0"**. These are the only two decision words: H0 is never "accepted".
* **Two errors.** A **type I error** rejects a true H0 (a false alarm): its probability is alpha. A
  **type II error** does not reject a false H0 (a miss): its probability is beta. The **power** = 1 - beta
  is the chance of rejecting H0 when it is false. With the same data, a stricter alpha means a larger beta.
* **One- or two-tailed.** H1: mu > mu_0 (one-tailed, upper): p-value = P(Z >= z). H1: mu < mu_0: P(Z <= z).
  H1: mu is not mu_0 (two-tailed): p-value = 2 P(Z >= |z|). Choose H1 BEFORE looking at the data.
* **Critical values** are upper-tail points, as in the printed tables (Devore's Table A.3 for the normal,
  A.5 for t, A.7 for chi-square): z_alpha has area alpha above it. `sl.critical("z", 0.05)` gives
  z_0.05 = 1.645; `sl.critical("t", 0.05, df=9)` the t value with 9 degrees of freedom.
* **Tests and intervals.** A two-sided test at alpha rejects H0: mu = mu_0 exactly when the 1 - alpha
  interval of notebook 14 does not contain mu_0.
* `sl.z_test(data, sigma=..., mu0=..., alternative="two-sided")` prints the five steps; `alternative` is
  "two-sided", "greater" (H1: mu > mu_0) or "less".
""")

code(setup_code(15))

md(r"""
## 2. The data first: the raft detector's calibration passes

The 1000 calibration passes of the search radar of notebook 07 (`sensor_trials`, generated): 500 with a
life raft in the test area, 500 without. The signal is measured in standard deviations of the sea noise;
notebook 07 raised an alarm above the threshold 1.5 (dashed).
""")

code(r"""
trials = sl.load("sensor_trials")
SIGNAL, PRESENT = "signal [noise sd]", "raft present"
signal = trials[SIGNAL]
present = trials[PRESENT] == 1
THRESHOLD_07 = 1.5                              # noise sd: the alarm rule of notebook 07
CLASSES = np.arange(-4.0, 6.51, 0.5)
fig, ax = plt.subplots(figsize=FIGURE_SIZE)
ax.hist(signal[~present], bins=CLASSES, alpha=0.6, label="no raft", edgecolor="black")
ax.hist(signal[present], bins=CLASSES, alpha=0.6, label="raft present", edgecolor="black")
ax.axvline(THRESHOLD_07, color="black", linestyle="--", label=f"threshold {THRESHOLD_07}")
ax.set_xlabel(SIGNAL)
ax.set_ylabel("passes")
ax.legend()
plt.show()
""")

md(r"""
## 3. Worked example 1 (search and rescue): detection is a test

The model of the generator (catalog): without a raft the signal is N(0, 1); with a raft it is N(2.5, 1).
**H0: no raft** (signal N(0, 1)); **H1: a raft** (N(2.5, 1)). An alarm is "reject H0".

**By hand**, with notebook 07's threshold 1.5:
* alpha = P(signal > 1.5 | no raft) = 1 - Phi(1.5) = **0.0668** (a false alarm, type I);
* beta = P(signal <= 1.5 | raft) = Phi(1.5 - 2.5) = Phi(-1) = **0.1587** (a missed raft, type II);
* power = 1 - beta = **0.8413**. In the data: 0.068 of the passes without a raft gave an alarm, 0.166 of
  those with a raft gave none.

For **alpha = 0.05** the threshold must be z_0.05 = **1.645** (the table's 1.645): fewer false alarms,
and beta grows to Phi(1.645 - 2.5) = **0.1962**.

**A p-value.** A pass gives signal 2.1. Its p-value is P(Z >= 2.1) = 1 - Phi(2.1) = **0.0179**, below 0.05:
an alarm (reject H0). Here `sl.z_test` is not needed (one observation with sigma = 1):
`sl.normal(0, 1).sf(2.1)` and the picture.
""")

code(r"""
SEPARATION = 2.5                                # raft: signal N(2.5, 1) (catalog)
ALPHA = sl.DEFAULT_ALPHA                        # 0.05
SIGNAL_SEEN = 2.1
noise = sl.normal(0, 1)
raft = sl.normal(SEPARATION, 1)
alpha_07, beta_07 = noise.sf(THRESHOLD_07), raft.cdf(THRESHOLD_07)
print(f"threshold {THRESHOLD_07}: alpha = {alpha_07:.4f}, beta = {beta_07:.4f}, power = {1 - beta_07:.4f}")
print(f"data: false alarms {(signal[~present] > THRESHOLD_07).mean():.3f}, "
      f"misses {(signal[present] <= THRESHOLD_07).mean():.3f}")
c_05 = sl.critical("z", ALPHA)
print(f"z_0.05 = {c_05:.3f}: alpha = {noise.sf(c_05):.4f}, beta = {raft.cdf(c_05):.4f}")
p_seen = noise.sf(SIGNAL_SEEN)
print(f"signal {SIGNAL_SEEN}: p-value = P(Z >= {SIGNAL_SEEN}) = {p_seen:.4f} -> "
      f"{sl.DECISION_REJECT if p_seen <= ALPHA else sl.DECISION_KEEP}")
assert np.isclose(alpha_07, 1 - stats.norm.cdf(THRESHOLD_07))
""")

md(r"""
## 4. Worked example 2 (mechanical design): is the line on target?

The shafts of notebook 11 (`shaft_diameters`, generated): the lathe's SD is known from long records,
sigma = 0.010 mm, and the target is 25.000 mm. Subgroup 19 (5 shafts) has x-bar = 25.0132 mm.

**By hand.** H0: mu = 25.000, H1: mu is not 25.000 (two-sided). z = (25.0132 - 25.000)/(0.010/sqrt(5)) =
0.0132/0.004472 = **2.9516**; if H0 holds, z is N(0, 1); the two-sided p-value 2 P(Z >= 2.9516) = **0.0032**
(had H1: mu > 25.000 been chosen in advance, before the data, the p-value would be 0.0016: one tail);
0.0032 <= 0.05: **reject H0**: the mean has moved.

All 35 shafts of subgroups 19-25 give z = 6.93 (p below 0.0001), and notebook 14's 95 % interval [25.0084,
25.0150] mm does not contain 25.000: a two-sided test at alpha rejects exactly when the 1 - alpha interval
misses mu_0. `sl.z_test(sub19, sigma=0.010, mu0=25.0)` prints the five steps.
""")

code(r"""
shafts = sl.load("shaft_diameters", show=False)
DIAMETER = "diameter [mm]"
""" + SHAFT_PROCESS_LINE + r"""
IN_CONTROL = 18                                 # subgroups 1-18 on target (catalog)
SUBGROUP_19 = 19


def p_words(p):
    return f"below {sl.P_FLOOR}" if p < sl.P_FLOOR else f"= {p:.4f}"


sub19 = shafts.loc[shafts["subgroup"] == SUBGROUP_19, DIAMETER]
res19 = sl.z_test(sub19, sigma=PROCESS_SD, mu0=TARGET)
one19 = sl.z_test(sub19, sigma=PROCESS_SD, mu0=TARGET, alternative=sl.GREATER, show=False)
print(f"x-bar = {sub19.mean():.4f} mm; z = {res19.statistic:.4f}; two-sided p = {res19.p_value:.4f}; "
      f"one-sided p = {one19.p_value:.4f}")
late = shafts.loc[shafts["subgroup"] > IN_CONTROL, DIAMETER]
res35 = sl.z_test(late, sigma=PROCESS_SD, mu0=TARGET, show=False)
interval35 = sl.z_interval(late, sigma=PROCESS_SD, show=False)
print(f"all {len(late)} shafts: z = {res35.statistic:.2f}, p {p_words(res35.p_value)}; "
      f"95 % interval [{interval35.lower:.4f}, {interval35.upper:.4f}] mm")
print(f"scipy: 2 P(Z >= z) = {2 * stats.norm.sf(res19.statistic):.4f}")
assert np.isclose(res19.p_value, 2 * stats.norm.sf(res19.statistic))
assert res35.reject == (not interval35.lower <= TARGET <= interval35.upper)
""")

md(r"""
## 5. The model and where it fails: many tests

Test each of the 18 in-control subgroups (1-18) at alpha = 0.05. They are on target by construction (the
generator), so every rejection is a false alarm. One test has a 0.05 chance of a false alarm; 18
independent tests have a chance 1 - 0.95^18 = **0.6028** of at least one, and 18 x 0.05 = 0.9 false alarms
are expected; the data have 1. A test controls the false alarms of ONE test: this is why the control
charts of Session 28 use limits at 3 SDs, not at 1.96.
""")

code(r"""
SUBGROUP_SIZE = 5
means = shafts.groupby("subgroup")[DIAMETER].mean()
z_in_control = (means[means.index <= IN_CONTROL] - TARGET) / (PROCESS_SD / np.sqrt(SUBGROUP_SIZE))
false_alarms = int((np.abs(z_in_control) > sl.critical("z", ALPHA / 2)).sum())
print(f"{IN_CONTROL} tests: P(at least one false alarm) = 1 - 0.95^{IN_CONTROL} = "
      f"{1 - (1 - ALPHA) ** IN_CONTROL:.4f}; expected {IN_CONTROL * ALPHA:.1f}; in the data {false_alarms}")
""")

md(r"""
## 6. Sliders

### 6.1 The threshold and the two errors

The two signal curves (no raft, raft) and the threshold c: the false-alarm area (no raft, signal above c)
and the miss area (raft, signal at or below c) are shaded; no numbers are printed. Before you move it:
where are the two areas equal? What does moving c to the right do to each? Can both be 0.01 at this
separation?
""")

code(r"""
THRESHOLD_RANGE = (0.0, 4.0, 0.05)
SIGNAL_AXIS = np.linspace(-3.5, 6.0, 400)


def show_threshold(c=THRESHOLD_07):
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.plot(SIGNAL_AXIS, noise.pdf(SIGNAL_AXIS), label="no raft: N(0, 1)")
    ax.plot(SIGNAL_AXIS, raft.pdf(SIGNAL_AXIS), label=f"raft: N({SEPARATION}, 1)")
    above, below = SIGNAL_AXIS[SIGNAL_AXIS > c], SIGNAL_AXIS[SIGNAL_AXIS <= c]
    ax.fill_between(above, noise.pdf(above), alpha=0.4, hatch="//", label="false alarm (type I)")
    ax.fill_between(below, raft.pdf(below), alpha=0.4, hatch="\\\\", label="miss (type II)")
    ax.axvline(c, color="black", linestyle="--")
    ax.set_xlabel(SIGNAL)
    ax.set_ylabel("density")
    ax.set_title("the threshold c (dashed) and the two error areas")
    ax.legend(loc="upper right")
    plt.show()


show_threshold()
""")

code(r"""
interact(show_threshold, c=FloatSlider(value=THRESHOLD_07, min=THRESHOLD_RANGE[0], max=THRESHOLD_RANGE[1],
                                       step=THRESHOLD_RANGE[2], description="threshold c",
                                       continuous_update=False));
""")

md(r"""
*The static plot shows* c = 1.5 (notebook 07). (Answer: at c = 1.25, half the separation, both areas are
1 - Phi(1.25) = 0.1056; moving c to the right shrinks the false alarms and grows the misses; no: both 0.01
need c = z_0.01 = 2.326 above 0 AND 2.326 below the raft's mean, a separation of 2 x 2.326 = 4.653, a better
sensor.)

### 6.2 The rejection regions of a z test

N(0, 1), the distribution of z when H0 holds; left the two-sided rejection region (both tails, alpha/2
each), right the one-sided one (H1: mu > mu_0, the whole alpha in the upper tail). Before you move it:
which z values reject at alpha = 0.05, two-sided and one-sided? At 0.01?
""")

code(r"""
ALPHA_RANGE = (0.01, 0.10, 0.01)
DEFAULT_ALPHA_SLIDER = 0.10
Z_AXIS = np.linspace(-4.0, 4.0, 400)


def show_regions(alpha=DEFAULT_ALPHA_SLIDER):
    two, one = sl.critical("z", alpha / 2), sl.critical("z", alpha)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, (name, cut, tails) in zip(axes, (("two-sided", two, 2), ("one-sided, upper", one, 1)),
                                      strict=True):
        ax.plot(Z_AXIS, stats.norm.pdf(Z_AXIS))
        upper = Z_AXIS[Z_AXIS >= cut]
        ax.fill_between(upper, stats.norm.pdf(upper), color="C3", alpha=0.5)
        if tails == 2:
            lower = Z_AXIS[Z_AXIS <= -cut]
            ax.fill_between(lower, stats.norm.pdf(lower), color="C3", alpha=0.5)
            ax.set_title(f"{name}: reject when |z| > {cut:.3f}")
        else:
            ax.set_title(f"{name}: reject when z > {cut:.3f}")
        ax.set_xlabel("z")
    axes[0].set_ylabel(f"density (alpha = {alpha:.2f})")
    plt.show()


show_regions()
""")

code(r"""
interact(show_regions, alpha=FloatSlider(value=DEFAULT_ALPHA_SLIDER, min=ALPHA_RANGE[0], max=ALPHA_RANGE[1],
                                         step=ALPHA_RANGE[2], description="alpha", continuous_update=False));
""")

md(r"""
*The static plot shows* alpha = 0.10. (Answer: at 0.05, |z| beyond 1.960 (two-sided) and z beyond 1.645
(one-sided); at 0.01, 2.576 and 2.326. A one-sided test puts all of alpha in one tail, so its critical
value is smaller.)

## 7. Exercises of Part 1 (Session 21)

Each has four steps: (a) predict; (b) by hand, then check; (c) with code; (d) interpret. Each says how
many decimals are enough. A decision is typed as a word in quotes: `"reject H0"` or `"do not reject H0"`.
If a cell says that a name is not defined (a `NameError`), the cells above have not run: run the whole
notebook first.

**Exercise 1 - A stricter alarm (search and rescue, generated data).** The radar of Section 3, with the
threshold raised from 1.5 to 2.0.
(a) Predict: will there be fewer false alarms and more missed rafts?
(b) By hand, with the normal table (Devore's Table A.3) or `stats.norm.cdf(z)`, four decimals: alpha =
1 - Phi(2.0); beta = Phi(2.0 - 2.5); the power 1 - beta. Then run the cell.
(c) With code (three decimals): the share of false alarms at 2.0 among the passes without a raft,
`(signal[~present] > 2.0).mean()` (`~` means "not": `~present` picks the passes without a raft), and the
share of misses among the passes with a raft, `(signal[present] <= 2.0).mean()`.
(d) Interpret: which error costs more at sea, and what would lower both (a better sensor: slider 6.1)?
""")

code(r"""
THRESHOLD_E1 = 2.0
""")

code(r"""
my_alpha_2 = None               # alpha = 1 - Phi(2.0)
my_beta_2 = None                # beta = Phi(2.0 - 2.5)
my_power_2 = None               # 1 - beta
my_alarm_share = None           # data: false alarms among the passes without a raft
my_miss_share = None            # data: misses among the passes with a raft

_alpha, _beta = noise.sf(THRESHOLD_E1), raft.cdf(THRESHOLD_E1)
checks = [sl.check("Exercise 1, alpha", my_alpha_2, _alpha, atol=5e-5,
                   mistakes=[(2 * _alpha, sl.MISTAKE_TWO_TAILS), (1 - _alpha, sl.MISTAKE_COMPLEMENT)]),
          sl.check("Exercise 1, beta", my_beta_2, _beta, atol=5e-5,
                   mistakes=[(1 - _beta, sl.MISTAKE_POWER_BETA)]),
          sl.check("Exercise 1, power", my_power_2, 1 - _beta, atol=5e-5,
                   mistakes=[(_beta, sl.MISTAKE_POWER_BETA)]),
          sl.check("Exercise 1, data false alarms", my_alarm_share, (signal[~present] > THRESHOLD_E1).mean(),
                   atol=5e-4),
          sl.check("Exercise 1, data misses", my_miss_share, (signal[present] <= THRESHOLD_E1).mean(),
                   atol=5e-4)]
if sl.solved(checks):
    for threshold in (THRESHOLD_07, THRESHOLD_E1):
        print(f"threshold {threshold}: alpha {noise.sf(threshold):.4f} (data "
              f"{(signal[~present] > threshold).mean():.3f}), beta {raft.cdf(threshold):.4f} (data "
              f"{(signal[present] <= threshold).mean():.3f})")
""")

md(r"""
**Exercise 2 - Subgroup 20 (mechanical design, generated data).** Subgroup 20's mean is 25.0070 mm (5
shafts, sigma = 0.010 mm known, target 25.000 mm).
(a) Predict: is that far enough from 25.000 to reject H0: mu = 25.000 at 0.05 (two-sided)?
(b) By hand: z (four decimals); the two-sided p-value (four decimals; a value read from the normal table,
with z rounded to two decimals, is accepted); the decision, `"reject H0"` or `"do not reject H0"`. Then run
the cell.
(c) With code: `sl.z_test` on the 5 shafts (printed once your answers are correct).
(d) Interpret: the generator shifted the mean by 0.012 mm from subgroup 19 on (catalog:
`sl.source("shaft_diameters")`). Is your decision right, or is it an error? Type `"no error"` (the
decision is right), `"Type I"` or `"Type II"`.
""")

code(r"""
SUBGROUP_20 = 20
""" + SHAFT_SHIFT_LINE + r"""
sub20 = shafts.loc[shafts["subgroup"] == SUBGROUP_20, DIAMETER]
print(f"subgroup {SUBGROUP_20}: x-bar = {sub20.mean():.4f} mm")
""")

code(r"""
my_z_20 = None                  # z of subgroup 20
my_p_20 = None                  # two-sided p-value
my_decision_20 = None           # "reject H0" or "do not reject H0", in quotes
my_error_20 = None              # "no error", "Type I" or "Type II", in quotes

_res = sl.z_test(sub20, sigma=PROCESS_SD, mu0=TARGET, show=False)
_h0_false = SUBGROUP_20 > IN_CONTROL                       # the generator shifted these subgroups
if _res.reject:                                            # rejected: Type I if H0 is true, else no error
    _error = sl.ERROR_NONE if _h0_false else sl.ERROR_TYPE_I
else:                                                      # kept: Type II if H0 is false, else no error
    _error = sl.ERROR_TYPE_II if _h0_false else sl.ERROR_NONE
checks = [sl.check("Exercise 2, z", my_z_20, _res.statistic, atol=5e-4,
                   mistakes=[(_res.statistic / np.sqrt(len(sub20)), sl.MISTAKE_SD_FOR_SE)]),
          sl.check("Exercise 2, p-value", my_p_20, _res.p_value, atol=2e-3,
                   mistakes=[(_res.p_value / 2, sl.MISTAKE_ONE_TAIL),
                             (1 - _res.p_value, sl.MISTAKE_COMPLEMENT)]),
          sl.check_choice("Exercise 2, decision", my_decision_20,
                          sl.DECISION_REJECT if _res.reject else sl.DECISION_KEEP, sl.DECISION_WORDS,
                          sl.DECISION_SYNONYMS),
          sl.check_choice("Exercise 2, error", my_error_20, _error, sl.ERROR_WORDS, sl.ERROR_SYNONYMS)]
if sl.solved(checks):
    sl.z_test(sub20, sigma=PROCESS_SD, mu0=TARGET)
    print(f"the generator moved the mean by {SHIFT} mm from subgroup 19 on: H0 is false here")
""")

md(r"""
**Exercise 3 - Is a source there? (astronomy, generated data).** The sky gives Poisson counts with mean 4
and SD 2 photons per 1-s exposure (long calibration, notebook 10). A stack of 25 exposures at a new position
has mean 4.9 photons. H0: mu = 4 (only sky), H1: mu > 4 (a source adds photons), at 0.05.
(a) Predict: is 4.9 far enough above 4 with 25 exposures?
(b) By hand, with the CLT of notebook 12 (X-bar is about N(4, 2^2/25)): z (exact: type the number or the
expression); the one-sided p-value (four decimals); the decision. Then run the cell.
(c) With code: the first 25 sky exposures and the first 25 star exposures of `photon_counts` (cell below):
z of the sky exposures, `(sky25.mean() - 4) / (2 / np.sqrt(25))`, and its decision; z of the star exposures.
The means are printed once your answers are correct.
(d) Interpret: why is the test one-sided here?
""")

code(r"""
photons = sl.load("photon_counts", show=False)
COUNTS = "counts [photons]"
SKY_MEAN, SKY_SD = 4.0, 2.0                     # photons per 1-s exposure (calibration)
STACK, STACK_MEAN = 25, 4.9                     # the new position: 25 exposures, mean 4.9
sky25 = photons.loc[photons["target"] == "sky", COUNTS].to_numpy()[:STACK]
star25 = photons.loc[photons["target"] == "star", COUNTS].to_numpy()[:STACK]
""")

code(r"""
my_z_stack = None               # z of the stack
my_p_stack = None               # one-sided p-value
my_decision_stack = None        # the decision for the stack, in quotes
my_z_sky = None                 # z of the first 25 sky exposures
my_decision_sky = None          # their decision, in quotes
my_z_star = None                # z of the first 25 star exposures

_stack = sl.z_test(n=STACK, xbar=STACK_MEAN, sigma=SKY_SD, mu0=SKY_MEAN, alternative=sl.GREATER, show=False)
_sky = sl.z_test(sky25, sigma=SKY_SD, mu0=SKY_MEAN, alternative=sl.GREATER, show=False)
_star = sl.z_test(star25, sigma=SKY_SD, mu0=SKY_MEAN, alternative=sl.GREATER, show=False)


def _word(result):
    return sl.DECISION_REJECT if result.reject else sl.DECISION_KEEP


checks = [sl.check("Exercise 3, z", my_z_stack, _stack.statistic,
                   mistakes=[(_stack.statistic / np.sqrt(STACK), sl.MISTAKE_SD_FOR_SE)]),
          sl.check("Exercise 3, p-value", my_p_stack, _stack.p_value, atol=5e-5,
                   mistakes=[(2 * _stack.p_value, sl.MISTAKE_TWO_TAILS),
                             (1 - _stack.p_value, sl.MISTAKE_COMPLEMENT)]),
          sl.check_choice("Exercise 3, decision", my_decision_stack, _word(_stack), sl.DECISION_WORDS,
                          sl.DECISION_SYNONYMS),
          sl.check("Exercise 3, sky z", my_z_sky, _sky.statistic),
          sl.check_choice("Exercise 3, sky decision", my_decision_sky, _word(_sky), sl.DECISION_WORDS,
                          sl.DECISION_SYNONYMS),
          sl.check("Exercise 3, star z", my_z_star, _star.statistic)]
if sl.solved(checks):
    print(f"means of the first {STACK}: sky {sky25.mean():.1f}, star {star25.mean():.2f} photons")
    print(f"z: stack {_stack.statistic:.2f} (p {_stack.p_value:.4f}), sky {_sky.statistic:.1f}, "
          f"star {_star.statistic:.0f}")
""")

md(r"""
---

# Part 2 - Session 22: the t test, proportions, variances; power

## 8. Theory in brief

* **The t test** (Ross 8.3.2; Devore 8.2) for H0: mu = mu_0 when sigma is unknown (a normal population):
  t = (x-bar - mu_0)/(s/sqrt(n)) has, when H0 holds, the t distribution with n - 1 degrees of freedom
  (notebook 14); the critical values from Devore's Table A.5 or `sl.critical("t", alpha, df=n - 1)`.
  `sl.t_test(data, mu0=...)` or `sl.t_test(n=..., xbar=..., s=..., mu0=...)`.
* **A proportion** (Ross 8.6; Devore 8.4): H0: p = p_0; z = (p-hat - p_0)/sqrt(p_0 (1 - p_0)/n), about
  N(0, 1) when n p_0 >= 10 and n (1 - p_0) >= 10. The standard error uses **p_0** (the value H0 states);
  the interval of notebook 14 used p-hat. `sl.proportion_test(successes, n, p0)`.
* **A variance** (Ross 8.5) of a normal population: H0: sigma = sigma_0; chi-square = (n - 1) s^2/sigma_0^2
  has n - 1 degrees of freedom when H0 holds (Devore's Table A.7). `sl.variance_test(data, sigma0=...)`.
* **Power of a z test** (Ross 8.3.1; Devore 8.2): if the true mean is mu_1, with k = (mu_1 - mu_0)
  sqrt(n)/sigma, the two-sided test rejects with probability Phi(k - z_(alpha/2)) + Phi(-k - z_(alpha/2))
  (both tails). `sl.power_z`, `sl.power_curve` (power against the true mean), `sl.simulate_power` (the
  same by simulation).
* **Sample size for a power:** n = ((z_(alpha/2) + z_beta) sigma/delta)^2, rounded UP, for a shift delta,
  beta = 1 - power (the far tail ignored). `sl.sample_size_power(delta, sigma=..., power=...)`.
* **Seen (optional Section 14):** two independent samples (Welch's t, `sl.two_sample_t`) against paired
  data (the differences as one sample, `sl.paired_t`).
* **Not rejected is not true.** "Do not reject H0" says only that the data do not contradict H0; a test
  with little power misses real effects.
""")

md(r"""
## 9. The data first: the north errors of two receivers

Receivers A and B of notebook 11 (`gnss_fixes`, generated): the north error of each of their 500 fixes,
with zero (no bias) drawn.
""")

code(r"""
fixes = sl.load("gnss_fixes", show=False)
EAST, NORTH = "east error [m]", "north error [m]"
north_a = fixes.loc[fixes["receiver"] == "A", NORTH].to_numpy()
north_b = fixes.loc[fixes["receiver"] == "B", NORTH].to_numpy()
east_a = fixes.loc[fixes["receiver"] == "A", EAST].to_numpy()
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
for ax, values, name in ((axes[0], north_a, "A"), (axes[1], north_b, "B")):
    sl.histogram(ax, values, bins=np.arange(-8.0, 8.01, 0.5), unit="m")
    ax.axvline(0, color="black")
    ax.set_title(f"receiver {name}: {len(values)} north errors")
plt.show()
""")

md(r"""
## 10. Worked example 3 (navigation): the t test

Is receiver B biased north? Its first 20 north errors: x-bar = 1.2785 m, s = 2.8202 m (sigma unknown).

**By hand.** H0: mu = 0 (no bias), H1: mu is not 0. t = 1.2785/(2.8202/sqrt(20)) = **2.027** on 19 degrees
of freedom; t_(0.025, 19) = **2.093** (Table A.5); 2.027 < 2.093, so **do not reject H0** at 0.05 (p =
0.0569). With all 500 fixes t = 10.66 (p below 0.0001): reject H0. The bias is there (1 m north, catalog);
20 fixes did not have the power to show it. `sl.t_test(north_b[:20], mu0=0)`; scipy's `ttest_1samp`
checks.
""")

code(r"""
FIRST_FIXES = 20
res20 = sl.t_test(north_b[:FIRST_FIXES], mu0=0, unit="m")
t_19 = sl.critical("t", ALPHA / 2, df=FIRST_FIXES - 1)
print(f"x-bar = {north_b[:FIRST_FIXES].mean():.4f} m, s = {north_b[:FIRST_FIXES].std(ddof=1):.4f} m; "
      f"t = {res20.statistic:.3f}; t_(0.025, {FIRST_FIXES - 1}) = {t_19:.3f}; p = {res20.p_value:.4f}")
res500 = sl.t_test(north_b, mu0=0, show=False)
print(f"all {len(north_b)} fixes: t = {res500.statistic:.2f}, p {p_words(res500.p_value)}")
reference = stats.ttest_1samp(north_b[:FIRST_FIXES], 0.0)
print(f"scipy: t = {reference.statistic:.3f}, p = {reference.pvalue:.4f}")
assert np.isclose(reference.pvalue, res20.p_value)
""")

md(r"""
## 11. Worked example 4 (finance): a test for a proportion

The share of up days of EUR/USD (notebook 14, Section 11): p-hat = 1210/2498 = 0.4844. H0: p = 0.5 (the
euro rose on half of the days), H1: p is not 0.5.

**By hand.** z = (0.4844 - 0.5)/sqrt(0.5 x 0.5/2498) = **-1.5606**; the two-sided p-value 2 P(Z >= 1.5606)
= **0.1186**: do not reject H0. The standard error uses p_0 = 0.5 (the test) where the interval of notebook
14 used p-hat; both agree that the data do not show a difference from 0.5.

**A one-sided p-value with a negative z.** Had the question been "does the euro rise on MORE than half of
the days?" (H1: p > 0.5, chosen before the data), the p-value would be P(Z >= -1.5606): the area to the
RIGHT of a negative z, which is more than half of the curve: 1 - Phi(-1.5606) = Phi(1.5606) = **0.9407**.
Draw the bell curve and shade the area to the right of -1.56 to see it. A sample on the wrong side of
p_0 never supports a one-sided H1.
""")

code(r"""
returns = sl.load("eurusd_daily", show=False)["log return [%]"]
up = returns > 0
P_HALF = 0.5
res_up = sl.proportion_test(int(up.sum()), len(returns), P_HALF)
print(f"{int(up.sum())} of {len(returns)} days up: p-hat = {up.mean():.4f}; z = {res_up.statistic:.4f}, "
      f"p = {res_up.p_value:.4f}")
more_than_half = sl.proportion_test(int(up.sum()), len(returns), P_HALF, alternative=sl.GREATER, show=False)
print(f"one-sided, H1: p > {P_HALF}: P(Z >= {more_than_half.statistic:.4f}) = {more_than_half.p_value:.4f}")
""")

md(r"""
## 12. Worked example 5 (navigation): the acceptance test for a variance

A receiver's specification: SD at most 1.5 m per axis. H0: sigma = 1.5, H1: sigma > 1.5 (only too much
spread fails the receiver). Receiver A, east errors, 500 fixes: s = 1.5437 m.

**By hand.** chi-square = 499 s^2/1.5^2 = **528.48** on 499 degrees of freedom; the critical value
chi-square_(0.05, 499) = 552.07 (by software: no table goes so far); p = **0.1746**: do not reject H0: the
receiver passes the acceptance test (H0 is not rejected: the data do not show too much spread; that is not
a proof that sigma is at most 1.5). `sl.variance_test(east_a, sigma0=1.5, alternative="greater")`.
""")

code(r"""
SPEC_SD = 1.5                                   # m per axis: the specification
res_var = sl.variance_test(east_a, sigma0=SPEC_SD, alternative=sl.GREATER)
print(f"s = {east_a.std(ddof=1):.4f} m; chi-square = {res_var.statistic:.2f}; critical "
      f"{res_var.critical:.2f}; p = {res_var.p_value:.4f}")
assert np.isclose(res_var.p_value, stats.chi2.sf(res_var.statistic, len(east_a) - 1))
""")

md(r"""
## 13. Power and sample size (mechanical design)

The production line again: sigma = 0.010 mm, subgroups of 5, the two-sided z test at 0.05. If the mean has
moved by 0.012 mm (the generator's shift), k = 0.012 sqrt(5)/0.010 = 2.6833 and the power is Phi(-1.960 +
2.6833) + Phi(-1.960 - 2.6833) = **0.7653**; at alpha = 0.01 only 0.5428.

To detect a shift of 0.005 mm with power 0.90: z_beta = z_0.10 = 1.2816 and n = ((1.960 + 1.2816) x
0.010/0.005)^2 = 42.03, rounded UP: **43 shafts**. `sl.power_z`, `sl.power_curve`, `sl.sample_size_power`;
`sl.simulate_power` checks by simulation (a number near the exact one).
""")

code(r"""
STRICT_ALPHA = 0.01
POWER_SHIFT, POWER_TARGET = 0.005, 0.90         # mm; the power wanted
power_5 = sl.power_z(TARGET + SHIFT, mu0=TARGET, sigma=PROCESS_SD, n=SUBGROUP_SIZE)
power_5_strict = sl.power_z(TARGET + SHIFT, mu0=TARGET, sigma=PROCESS_SD, n=SUBGROUP_SIZE,
                            alpha=STRICT_ALPHA, show=False)
print(f"power at alpha = {STRICT_ALPHA}: {power_5_strict:.4f}")
z_beta = sl.critical("z", 1 - POWER_TARGET)
raw = ((sl.critical("z", ALPHA / 2) + z_beta) * PROCESS_SD / POWER_SHIFT) ** 2
print(f"z_beta = {z_beta:.4f}; raw n = {raw:.2f}")
n_power = sl.sample_size_power(POWER_SHIFT, sigma=PROCESS_SD, power=POWER_TARGET)
sl.simulate_power(TARGET + SHIFT, mu0=TARGET, sigma=PROCESS_SD, n=SUBGROUP_SIZE, seed=SEED)
fig, ax = plt.subplots(figsize=FIGURE_SIZE)
sl.power_curve(ax, mu0=TARGET, sigma=PROCESS_SD, n=SUBGROUP_SIZE)
ax.axvline(TARGET + SHIFT, color="C3", linestyle="--", label=f"shift {SHIFT} mm")
ax.set_xlabel("true mean [mm]")
ax.legend()
plt.show()
""")

md(r"""
## 14. Two samples and paired data (Extra reading, optional; not needed for the exercises)

Notebook 09 left a question for Session 22: does operator C's late stop of the stopwatch (0.12 s,
catalog) show in the pendulum timings? Each operator timed the same 8 lengths twice (16 periods of 10
swings each).

**As two independent samples** (C against B, Welch's t, `sl.two_sample_t(c, b)`): t = 0.064, Welch's df
29.9993 (29 for a table: Devore rounds it DOWN), p = 0.949. Nothing shows: the periods range over the 8
lengths from 8.83 s to 22.64 s, and that spread hides a delay of a tenth of a second.

**Paired** by length and repeat (both operators timed the same lengths, `sl.paired_t(c, b)`): the 16
differences C - B have mean 0.1006 s and SD 0.1671 s, t = 2.409, p = 0.0293: the delay shows. Pairing
removes the lengths from the comparison. The same design for C - A (mean 0.0475 s) gives p = 0.165: not
rejected although C has the delay (Section 15); A against B (no delay for either) gives p = 0.097.
""")

code(r"""
pendulum = sl.load("pendulum_lab", show=False)
PERIOD = "period of 10 swings [s]"
by_operator = {name: pendulum.loc[pendulum["operator"] == name, PERIOD].to_numpy() for name in "ABC"}
c_times, b_times, a_times = by_operator["C"], by_operator["B"], by_operator["A"]
welch = sl.two_sample_t(c_times, b_times)
both = np.concatenate([c_times, b_times])
print(f"Welch: t = {welch.statistic:.3f}, df {welch.df:.4f}, p = {welch.p_value:.3f}; periods from "
      f"{both.min():.2f} s to {both.max():.2f} s")
paired = sl.paired_t(c_times, b_times)
difference = c_times - b_times
print(f"paired C - B: mean {difference.mean():.4f} s, SD {difference.std(ddof=1):.4f} s, "
      f"t = {paired.statistic:.3f}, p = {paired.p_value:.4f}")
paired_ca = sl.paired_t(c_times, a_times, show=False)
paired_ab = sl.paired_t(a_times, b_times, show=False)
print(f"paired C - A: mean {(c_times - a_times).mean():.4f} s, p = {paired_ca.p_value:.3f}; "
      f"A - B: p = {paired_ab.p_value:.3f}")
assert np.isclose(paired.p_value, stats.ttest_rel(c_times, b_times).pvalue)
assert np.isclose(welch.p_value, stats.ttest_ind(c_times, b_times, equal_var=False).pvalue)
""")

md(r"""
## 15. The model and where it fails: "not rejected" is not "true"

In the paired test of C against A (Section 14) the delay of 0.12 s is real (catalog). With the timing SD
0.10 s per timing, a difference of two timings has SD sqrt(2) x 0.10 s, and with 16 pairs the t test has
power 0.887 (computed with the noncentral t, the distribution of t when the true mean difference is not 0:
`stats.nct`). This sample still missed it: a **type II error**. "Do not reject H0" did not show that C has
no delay.

Many tests again: a trader who tries 20 rules on the same past data, each at 0.05, finds at least one
"significant" rule (one whose test rejects H0 at the level alpha) by chance with probability 1 - 0.95^20 =
**0.6415** when none works. A fair test states ONE rule before looking at the data (Exercise 5).
""")

code(r"""
DELAY_C, TIMING_SD = 0.12, 0.10                 # s: the generator's delay of C and timing SD (catalog)
PAIRS = len(difference)
RULES_TRIED = 20
SIMULATED_PAIRS = 10_000
noncentrality = DELAY_C / (np.sqrt(2) * TIMING_SD / np.sqrt(PAIRS))
t_crit = sl.critical("t", ALPHA / 2, df=PAIRS - 1)
paired_power = (stats.nct.sf(t_crit, PAIRS - 1, noncentrality)
                + stats.nct.cdf(-t_crit, PAIRS - 1, noncentrality))
print(f"power of the paired test with {PAIRS} pairs: {paired_power:.3f}")
rng = np.random.default_rng(SEED)
d = rng.normal(DELAY_C, np.sqrt(2) * TIMING_SD, size=(SIMULATED_PAIRS, PAIRS))
t_sim = d.mean(axis=1) / (d.std(axis=1, ddof=1) / np.sqrt(PAIRS))
print(f"simulation of {SIMULATED_PAIRS} experiments: rejected in a share "
      f"{np.mean(np.abs(t_sim) > t_crit):.3f}")
print(f"{RULES_TRIED} rules tried at {ALPHA}: P(at least one false 'discovery') = "
      f"{1 - (1 - ALPHA) ** RULES_TRIED:.4f}")
""")

md(r"""
## 16. Sliders

### 16.1 Shafts for a power of 0.90

The two-sided z test at 0.05 of the production line (sigma = 0.010 mm), with n shafts; the power curve
against the true mean is drawn for the current n, and the shift is fixed at 0.005 mm (dashed). Before you
move it: how many shafts give power 0.90 for this shift?
""")

code(r"""
N_RANGE = (1, 80, 1)
CURVE_POINTS = 201
SHIFTS_SHOWN = 3                                # the axis: the target +- 3 shifts of 0.005 mm


def show_power_n(n=SUBGROUP_SIZE):
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    half_width = SHIFTS_SHOWN * POWER_SHIFT
    sl.power_curve(ax, mu0=TARGET, sigma=PROCESS_SD, n=n,
                   mu_values=np.linspace(TARGET - half_width, TARGET + half_width, CURVE_POINTS))
    ax.axvline(TARGET + POWER_SHIFT, color="C3", linestyle="--", label=f"shift {POWER_SHIFT} mm")
    ax.axhline(POWER_TARGET, color="C2", linestyle=":", label=f"power {POWER_TARGET:.2f}")
    ax.legend(loc="lower right")
    power = sl.power_z(TARGET + POWER_SHIFT, mu0=TARGET, sigma=PROCESS_SD, n=n, show=False)
    ax.set_xlabel("true mean [mm]")
    ax.set_title(f"n = {n}: power {power:.4f} at a shift of {POWER_SHIFT} mm")
    plt.show()


show_power_n()
""")

code(r"""
interact(show_power_n, n=IntSlider(value=SUBGROUP_SIZE, min=N_RANGE[0], max=N_RANGE[1], step=N_RANGE[2],
                                   description="shafts n", continuous_update=False));
""")

md(r"""
*The static plot shows* n = 5. (Answer: 43 shafts (power 0.9064; 42 give a little less than 0.90), as the
formula of Section 13 says.)

### 16.2 What a stricter alpha costs

Subgroups of 5 and the generator's shift of 0.012 mm; alpha from 0.01 to 0.10. Before you move it: what
does a stricter alpha cost in power?
""")

code(r"""
def show_alpha_power(alpha=ALPHA):
    alphas = np.linspace(ALPHA_RANGE[0], ALPHA_RANGE[1], CURVE_POINTS)
    powers = [sl.power_z(TARGET + SHIFT, mu0=TARGET, sigma=PROCESS_SD, n=SUBGROUP_SIZE, alpha=a, show=False)
              for a in alphas]
    here = sl.power_z(TARGET + SHIFT, mu0=TARGET, sigma=PROCESS_SD, n=SUBGROUP_SIZE, alpha=alpha, show=False)
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.plot(alphas, powers)
    ax.plot([alpha], [here], "o", color="C3")
    ax.set_xlabel("alpha (the false-alarm probability)")
    ax.set_ylabel("power")
    ax.set_title(f"alpha = {alpha:.2f}: power {here:.4f} (n = {SUBGROUP_SIZE}, shift {SHIFT} mm)")
    plt.show()


show_alpha_power()
""")

code(r"""
interact(show_alpha_power, alpha=FloatSlider(value=ALPHA, min=ALPHA_RANGE[0], max=ALPHA_RANGE[1],
                                             step=ALPHA_RANGE[2], description="alpha",
                                             continuous_update=False));
""")

md(r"""
*The static plot shows* alpha = 0.05: power 0.7653. (Answer: from 0.7653 at 0.05 to 0.5428 at 0.01: fewer
false alarms, more misses, as slider 6.1 showed for the raft.)

## 17. Exercises of Part 2 (Session 22)

Each has four steps: (a) predict; (b) by hand, then check; (c) with code; (d) interpret. Each says how
many decimals are enough. Exercise 7 is **Extra (optional)**. If a cell says that a name is
not defined (a `NameError`), the cells above have not run: run the whole notebook first.

**Exercise 4 - A heat treatment (mechanical design, made up).** The yield strength of a steel is the stress
at which it starts to stretch for good (measured by a tensile test, notebook 14). 10 treated steel
specimens have x-bar = 268.4 MPa and s = 9.6 MPa. The requirement is a mean yield strength above 262 MPa.
(a) Predict: is the evidence enough at 0.05?
(b) By hand: H0: mu = 262, H1: mu > 262; t (four decimals); t_(0.05, 9) from Devore's Table A.5 (three
decimals); the decision. Then run the cell.
(c) With code: `sl.t_test(n=10, xbar=268.4, s=9.6, mu0=262, alternative="greater")`: the p-value (four
decimals).
(d) Interpret: what does "reject H0" claim here, and what does it not claim?
""")

code(r"""
SPECIMENS, YIELD_MEAN, YIELD_SD, REQUIRED = 10, 268.4, 9.6, 262.0       # n, x-bar [MPa], s [MPa], mu_0
""")

code(r"""
my_t_yield = None               # t
my_t_critical = None            # t_(0.05, 9) from the table
my_decision_yield = None        # "reject H0" or "do not reject H0", in quotes
my_p_yield = None               # the one-sided p-value

_res = sl.t_test(n=SPECIMENS, xbar=YIELD_MEAN, s=YIELD_SD, mu0=REQUIRED, alternative=sl.GREATER, show=False)
_z_route = sl.z_test(n=SPECIMENS, xbar=YIELD_MEAN, sigma=YIELD_SD, mu0=REQUIRED, alternative=sl.GREATER,
                     show=False)                                       # the mistake: z used with s
_two_sided = sl.t_test(n=SPECIMENS, xbar=YIELD_MEAN, s=YIELD_SD, mu0=REQUIRED, show=False)
checks = [sl.check("Exercise 4, t", my_t_yield, _res.statistic, atol=5e-4),
          sl.check("Exercise 4, critical value", my_t_critical, _res.critical, atol=5e-4,
                   mistakes=[(_z_route.critical, sl.MISTAKE_Z_FOR_T),
                             (_two_sided.critical, sl.MISTAKE_TWO_SIDED_CRITICAL)]),
          sl.check_choice("Exercise 4, decision", my_decision_yield,
                          sl.DECISION_REJECT if _res.reject else sl.DECISION_KEEP, sl.DECISION_WORDS,
                          sl.DECISION_SYNONYMS),
          sl.check("Exercise 4, p-value", my_p_yield, _res.p_value, atol=5e-5,
                   mistakes=[(_two_sided.p_value, sl.MISTAKE_TWO_TAILS),
                             (_z_route.p_value, sl.MISTAKE_Z_FOR_T)])]
if sl.solved(checks):
    sl.t_test(n=SPECIMENS, xbar=YIELD_MEAN, s=YIELD_SD, mu0=REQUIRED, alternative=sl.GREATER, unit="MPa")
""")

md(r"""
**Exercise 5 - A trading rule (finance, real data).** One rule, stated BEFORE looking at the data: "after
an up day, the euro rises more often than not". The cell below counts, over the 2498 days of EUR/USD, the
days that followed an up day and how many of them were up days too: the euro rose on 597 of the 1210 days
that followed an up day. This is a test of one stated rule on past data, not advice of any kind.
(a) Predict: better than a coin (p = 0.5)?
(b) By hand: p-hat (four decimals); z with p_0 = 0.5 (four decimals; the value from your four-decimal p-hat
is accepted); the one-sided p-value for H1: p > 0.5 (four decimals: P(Z >= z), the area to the RIGHT of
your z, as at the end of Section 11); the decision. Then run the cell.
(c) With code: `sl.proportion_test(597, 1210, 0.5, alternative="greater")` (printed once your answers are
correct).
(d) Interpret: why is one pre-stated rule a fair test, and twenty tried rules not (Section 15)?
""")

code(r"""
after_up = up.to_numpy()[1:][up.to_numpy()[:-1]]       # the days that follow an up day
rule_days, rule_up = len(after_up), int(after_up.sum())
print(f"days after an up day: {rule_days}; up among them: {rule_up}")
""")

code(r"""
my_p_hat_rule = None            # p-hat
my_z_rule = None                # z with p_0 = 0.5
my_p_rule = None                # one-sided p-value
my_decision_rule = None         # the decision, in quotes

_res = sl.proportion_test(rule_up, rule_days, P_HALF, alternative=sl.GREATER, show=False)
checks = [sl.check("Exercise 5, p-hat", my_p_hat_rule, rule_up / rule_days, atol=5e-5),
          sl.check("Exercise 5, z", my_z_rule, _res.statistic, atol=1e-3),
          sl.check("Exercise 5, p-value", my_p_rule, _res.p_value, atol=5e-4,
                   mistakes=[(1 - _res.p_value, sl.MISTAKE_COMPLEMENT),
                             (2 * (1 - _res.p_value), sl.MISTAKE_TWO_TAILS)]),
          sl.check_choice("Exercise 5, decision", my_decision_rule,
                          sl.DECISION_REJECT if _res.reject else sl.DECISION_KEEP, sl.DECISION_WORDS,
                          sl.DECISION_SYNONYMS)]
if sl.solved(checks):
    sl.proportion_test(rule_up, rule_days, P_HALF, alternative=sl.GREATER)
""")

md(r"""
**Exercise 6 - Power with 8 shafts (mechanical design).** The line of Section 13 (sigma = 0.010 mm,
two-sided z test at 0.05) is now tested with 8 shafts at a time.
(a) Predict: is a shift of 0.008 mm detected more often than not (better than a coin flip)?
(b) By hand: the power Phi(-1.960 + k) + Phi(-1.960 - k), k = 0.008 sqrt(8)/0.010 (four decimals; a value
read from the normal table is accepted); the n for power 0.95 at this shift, n = ((1.960 + z_0.05) x
0.010/0.008)^2, rounded UP (z_0.05 = 1.645). Then run the cell.
(c) With code: `sl.power_z`, `sl.sample_size_power(0.008, sigma=0.010, power=0.95)`; `sl.simulate_power`
(printed once your answers are correct).
(d) Interpret: what does a larger subgroup buy, and what does it cost?
""")

code(r"""
E6_SHAFTS, E6_SHIFT, E6_POWER = 8, 0.008, 0.95  # shafts per test; mm; the power wanted
""")

code(r"""
my_power_8 = None               # the power with 8 shafts
my_n_95 = None                  # the n for power 0.95 (rounded up)

_n_power = sl.sample_size_power(E6_SHIFT, sigma=PROCESS_SD, power=E6_POWER, show=False)
_power_8 = sl.power_z(TARGET + E6_SHIFT, mu0=TARGET, sigma=PROCESS_SD, n=E6_SHAFTS, show=False)
checks = [sl.check("Exercise 6, power", my_power_8, _power_8, atol=2e-3,
                   mistakes=[(1 - _power_8, sl.MISTAKE_POWER_BETA)]),
          sl.check("Exercise 6, n", my_n_95, _n_power, round_up=True,
                   mistakes=[(_n_power - 1, sl.MISTAKE_ROUNDED_DOWN)])]
if sl.solved(checks):
    sl.power_z(TARGET + E6_SHIFT, mu0=TARGET, sigma=PROCESS_SD, n=E6_SHAFTS)
    sl.sample_size_power(E6_SHIFT, sigma=PROCESS_SD, power=E6_POWER)
    sl.simulate_power(TARGET + E6_SHIFT, mu0=TARGET, sigma=PROCESS_SD, n=E6_SHAFTS, seed=SEED + 6)
""")

md(r"""
**Exercise 7 - Extra (optional): receiver B on acceptance (navigation, generated data).** The
specification of Section 12: SD at most 1.5 m per axis. The first 25 fixes of receiver B, north errors:
the cell below prints s.
(a) Predict: notebook 11 built receiver B with a larger north spread than A. Will the test say that B
fails "SD at most 1.5 m"?
(b) By hand: chi-square = 24 s^2/1.5^2 (two decimals; s rounded to three decimals is accepted); the
critical value chi-square_(0.05, 24) = 36.415 (Devore's Table A.7); the decision. Then run the cell.
(c) With code: `sl.variance_test(north_b[:25], sigma0=1.5, alternative="greater")` (printed once your
answers are correct).
(d) Interpret: why is the test one-sided (only too much spread fails the receiver)?
""")

code(r"""
E7_FIXES = 25
north_b25 = north_b[:E7_FIXES]
print(f"receiver B, first {E7_FIXES} north errors: s = {north_b25.std(ddof=1):.4f} m; "
      f"chi-square_(0.05, {E7_FIXES - 1}) = {sl.critical('chi2', ALPHA, df=E7_FIXES - 1):.3f}")
""")

code(r"""
my_chi_b = None                 # chi-square = 24 s^2 / 1.5^2
my_decision_b = None            # the decision, in quotes

_res = sl.variance_test(north_b25, sigma0=SPEC_SD, alternative=sl.GREATER, show=False)
checks = [sl.check("Exercise 7, chi-square", my_chi_b, _res.statistic, atol=0.05),
          sl.check_choice("Exercise 7, decision", my_decision_b,
                          sl.DECISION_REJECT if _res.reject else sl.DECISION_KEEP, sl.DECISION_WORDS,
                          sl.DECISION_SYNONYMS)]
if sl.solved(checks):
    sl.variance_test(north_b25, sigma0=SPEC_SD, alternative=sl.GREATER)
""")

md(r"""
## Answers

<details><summary>Click to open (try first)</summary>

* Exercise 1: alpha = 1 - Phi(2.0) = 0.0228 (the table: 1 - 0.9772); beta = Phi(-0.5) = 0.3085; power
  0.6915. Data: 0.022 false alarms, 0.318 misses (at 1.5: 0.068 and 0.166). Fewer false alarms, more
  missed rafts. At sea a missed raft can cost a life, a false alarm costs a second look: the threshold
  should not be too strict. Only a larger separation (a better sensor) lowers both.
* Exercise 2: z = 0.0070/(0.010/sqrt(5)) = 1.5652; two-sided p = 0.1175 (table z = 1.57: 2 x (1 - 0.9418)
  = 0.1164; both accepted); 0.1175 > 0.05: "do not reject H0". (The p-value 0.1175 is NOT the probability
  that the line is on target: it is computed assuming that it is.) The generator shifted the mean by 0.012 mm,
  so H0 is false: not rejecting it is a "Type II" error (a miss). With 5 shafts the test has power 0.7653
  only (Section 13): about one shifted subgroup in four is missed.
* Exercise 3: z = (4.9 - 4)/(2/5) = 2.25; p = 1 - Phi(2.25) = 0.0122; "reject H0": a source is there. Data:
  the first 25 sky exposures have mean 3.8, z = -0.5, "do not reject H0" (only sky, as it should be); the
  star exposures give z = 12, far beyond any table. One-sided: a source can only ADD photons, so only a
  large count is evidence for H1.
* Exercise 4: t = (268.4 - 262)/(9.6/sqrt(10)) = 2.1082; t_(0.05, 9) = 1.833; 2.1082 > 1.833: "reject
  H0"; p = 0.0321. The data are evidence that the mean yield strength of the treated steel is above 262
  MPa; they do not say by how much, nor that every specimen is above 262 MPa.
* Exercise 5: p-hat = 597/1210 = 0.4934; z = (0.4934 - 0.5)/sqrt(0.25/1210) = -0.4600 (-0.4592 from the
  four-decimal p-hat, accepted); p = P(Z >= -0.46) = 0.6772; "do not reject H0": after an up day the euro
  rose LESS than half of the time; the rule does no better than a coin. One rule stated in advance has a
  false-alarm chance of 0.05; twenty rules tried on the same data have 0.6415 (Section 15).
* Exercise 6: k = 0.008 sqrt(8)/0.010 = 2.2627; power Phi(0.3027) + Phi(-4.2227) = 0.6190 (the table at
  z = 0.30: Phi(0.30) = 0.6179, accepted): better than a coin flip, but a shift is still missed about 4
  times in 10. The sample size: n = ((1.960 + 1.645) x 0.010/0.008)^2 = 20.31, rounded up: 21 (the exact z
  values give 20.30, the same 21; 20 shafts are not enough). A larger subgroup detects shifts more often;
  it costs more measuring time per test.
* Exercise 7 (optional): s = 2.5638 m; chi-square = 24 x 2.5638^2/1.5^2 = 70.11 (s rounded to 2.564:
  70.12, accepted); 70.11 > 36.415: "reject H0": receiver B does not meet the specification (its north SD
  is 2 m by the generator). One-sided: a receiver with LESS spread than 1.5 m is welcome; only too much
  spread fails it.
</details>
""")


# ================================================================================================
if __name__ == "__main__":
    NOTEBOOK.main()
