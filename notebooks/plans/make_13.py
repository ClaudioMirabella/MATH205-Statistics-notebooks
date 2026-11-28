"""Build notebook 13, "Point estimation: bias, MSE, moments, maximum likelihood", from the cells below.

    python plans/make_13.py              # write and execute (outputs are stored)
    python plans/make_13.py --no-run     # write only

Run from the notebooks folder. One session (Session 18, Week 9). Data: muon_decays (generated for the
course, idealised, model stated), shaft_diameters (generated), rutherford_geiger_1910 and newcomb_1882
(real, historical). The five decay times of the worked example and the two gauges are made up and said so.
"""

from nbbuild import SHAFT_DECIMALS, SHAFT_SD_MM, SHAFT_TARGET_MM, Builder, setup_code

NOTEBOOK = Builder("13_Estimation.ipynb", __doc__)
md, code = NOTEBOOK.md, NOTEBOOK.code

md(r"""
# 13 - Point estimation: bias, MSE, moments, maximum likelihood

**MATH 205 - Statistics.** Lecture plan: Session 18, Week 9.

**References.** Ross 7.1 (estimators), 7.2 (maximum likelihood estimators: Bernoulli, Poisson, normal,
uniform), 6.4 (the sample variance: E[S^2] = sigma^2), 7.7 (bias and mean square error; a starred section);
Devore 6.1 (unbiased estimators, the standard error, the MSE), 6.2 (the method of moments, maximum
likelihood). Free companion: OpenIntro Statistics, Section 5.1 (point estimates).

Data: `muon_decays` (300 decay times, **generated for the course**, idealised: the model is stated; not
data of any real detector), `shaft_diameters` (**generated for the course**, notebook 11),
`rutherford_geiger_1910` (alpha particles, real, 1910; notebook 10) and `newcomb_1882` (Newcomb's passage
times of light, real, 1882; notebook 04). The five decay times of Section 3 and the two gauges of Exercise 2
are **made up**.

**What you will learn.**
1. An **estimator** is a rule applied to a random sample (so it is a random variable); an **estimate** is
   the number the rule gives on the data.
2. Its **bias** E[theta-hat] - theta, its **standard error** SD(theta-hat), and its **mean square error**
   MSE = Var(theta-hat) + bias^2. X-bar and s^2 (divisor n - 1) are unbiased; the variance with divisor n is
   not.
3. **Consistency** (as n grows the estimate settles on the true value; a simple way to see it: the MSE
   goes to 0) and **efficiency** (among unbiased estimators, the one with the smaller variance: the mean
   against the median for normal data).
4. Two ways to find an estimator: the **method of moments** and **maximum likelihood**, one example each,
   computed on a grid and seen on a plot (no derivative is needed).

**Taught here before use.** The words "estimator", "estimate", "bias", "MSE", "consistent", "efficient",
"likelihood" and "log-likelihood" (Section 1); why the logarithm is used (Section 1); `np.linspace` for a
grid of values (Section 3; notebook 08 used it) and `np.argmax`, "the position of the largest value"
(Section 3); `np.var(x)`, which divides by n, against `x.var()` of pandas and `np.var(x, ddof=1)`, which
divide by n - 1 (Section 4); `sl.likelihood_grid` (Section 3) and `sl.mse_study` (Section 5).

**Plan.** In class (10 minutes): run everything, Section 3 (the decay times, by hand and on the grid) and
slider 7.1. At home: the rest, about 42 minutes for an average student (63 for the weakest): reading of
Sections 4-7 and Exercises 1-3. The efficiency paragraph of Section 5 is Extra reading and Exercise 4 is
**Extra (optional)**, about 7 minutes more (11 for the weakest).
""")

md(r"""
## 1. Theory in brief

* **Estimator and estimate** (Ross 7.1; Devore 6.1). A parameter theta of a model (a mean mu, a rate
  lambda, a variance sigma^2) is unknown. An **estimator** theta-hat is a rule computed from the random
  sample X_1, ..., X_n, for example X-bar: it changes from sample to sample, so it is a random variable
  with a distribution (notebook 12). The **estimate** is its value on the data we have, a number, for
  example x-bar = 2.2024 us.
* **Bias** = E[theta-hat] - theta: an unbiased estimator is right on average. **Standard error** =
  SD(theta-hat), estimated from the data (for X-bar: s/sqrt(n), notebook 12). **Mean square error**:
  MSE = E[(theta-hat - theta)^2] = Var(theta-hat) + bias^2: the spread and the bias together.
* **The sample variance** s^2 = sum (x_i - x-bar)^2 / (n - 1) is unbiased: E[S^2] = sigma^2 (Ross 6.4).
  The same sum divided by n has E = (n - 1)/n sigma^2: it is too small on average by sigma^2/n. In Python
  `np.var(x)` divides by **n**, while `x.var()` of pandas and `np.var(x, ddof=1)` divide by **n - 1**.
* **Consistent:** as n grows the estimate settles on theta (the chance that it is more than any small
  distance from theta goes to 0); a simple way to see it is that the MSE goes to 0. **Efficient:** among
  unbiased estimators, the one with the smallest variance.
* **Method of moments** (Devore 6.2): set the sample moments equal to the model's: the sample mean to E[X],
  the mean of the squares to E[X^2], and solve for the parameters.
* **Maximum likelihood** (Ross 7.2; Devore 6.2): the **likelihood** L(theta) is the probability (or the
  density) of the observed data, seen as a function of theta: for independent values, the product
  f(x_1; theta) x ... x f(x_n; theta), where f(x; theta) is read "the density (or the probability) of the
  value x when the parameter is theta". The maximum likelihood estimate (MLE) is the theta that makes the
  observed data most probable. We use the **log-likelihood** l(theta) = ln L(theta): a product of many
  small numbers becomes a sum, and the maximum is at the same place because ln grows with its argument.
  (For a few thousand values the product itself is smaller than a computer can store: for the 2608
  intervals of Exercise 1 it is about 10^(-2324); the sum of logarithms has no such problem.) Here the
  maximum is found on a **grid** of values and seen on a plot.
* Notation: theta-hat, lambda-hat, mu-hat, sigma-hat for estimators; E[X], Var(X), SD(X) as in notebooks
  08-12.
""")

code(setup_code(13, "import math\nfrom scipy import integrate, optimize"))

md(r"""
## 2. The data first: decay times of muons

A **muon** is a short-lived particle. When one stops in a detector it decays after a random time T. The
300 decay times of `muon_decays` were **generated for the course**, in **us (microseconds: millionths of
a second)**: exponential with mean 2.197 us (the muon's mean lifetime, a physical constant, rounded), with
no background and every decay recorded (an
idealised detector; `sl.source("muon_decays")` says so). A histogram, no number yet.
""")

code(r"""
muons = sl.load("muon_decays")
t = muons["decay time [us]"]
MUONS = len(t)
fig, ax = plt.subplots(figsize=FIGURE_SIZE)
sl.histogram(ax, t)
ax.set_title(f"{MUONS} decay times: most decays come early, a few come late")
plt.show()
""")

md(r"""
## 3. Worked example 1 (physics): the decay constant by maximum likelihood

The decay time T of a muon at rest is exponential with rate lambda (the **decay constant**): its density
is lambda e^(-lambda t).

**By hand, five times** (made up): 0.83, 3.12, 1.47, 0.36, 2.22 us, sum 8.00 us. The likelihood is the
product of the five densities: L(lambda) = lambda e^(-0.83 lambda) x ... x lambda e^(-2.22 lambda) =
lambda^5 e^(-8.00 lambda). Its logarithm is l(lambda) = 5 ln(lambda) - 8.00 lambda. A small table:

| lambda (per us) | 0.5 | 0.625 | 0.8 |
|---|---|---|---|
| l(lambda) | -7.4657 | -7.3500 | -7.5157 |

The largest is at lambda = 5/8.00 = **0.625 per us**, that is 1/t-bar (t-bar = 8.00/5 = 1.6 us).

**Now the 300 times.** l(lambda) = 300 ln(lambda) - lambda (t_1 + ... + t_300). `np.linspace(0.2, 0.8,
1001)` makes a grid of 1001 equally spaced values of lambda; `sl.likelihood_grid` computes l at each of
them, finds the largest with `np.argmax` (the position of the largest value) and draws the curve. The grid
gives the maximum to within one grid step; the formula gives **lambda-hat = 1/t-bar = 1/2.2024 = 0.4541 per
us**: the mean lifetime estimate is t-bar = **2.2024 us** (the generator's 2.197 us), with standard error
t-bar/sqrt(300) = **0.1272 us** (the SD of an exponential equals its mean). `scipy.optimize` finds the same
maximum.

(Seen, for those who know derivatives: setting dl/dlambda = 5/lambda - 8.00 = 0 gives the same 0.625;
nothing in this notebook needs it.)
""")

code(r"""
MINI_TIMES = np.array([0.83, 3.12, 1.47, 0.36, 2.22])     # us, made up
MINI_GRID = (0.5, 0.625, 0.8)                             # per us
mini_sum = MINI_TIMES.sum()
print(f"sum of the five times: {mini_sum:.2f} us")
for lam in MINI_GRID:
    print(f"l({lam}) = {MINI_TIMES.size} ln({lam}) - {mini_sum:.2f} x {lam} = "
          f"{MINI_TIMES.size * np.log(lam) - lam * mini_sum:.4f}")
print(f"largest at 5 / {mini_sum:.2f} = {MINI_TIMES.size / mini_sum:.3f} per us")
""")

code(r"""
LOW, HIGH = 0.2, 0.8                                      # per us: the grid of lambda


def loglik(lam):
    return MUONS * np.log(lam) - lam * t.sum()


fig, ax = plt.subplots(figsize=FIGURE_SIZE)
grid_result = sl.likelihood_grid(loglik, LOW, HIGH, ax=ax)
ax.set_xlabel("lambda [per us]")
plt.show()
t_bar = t.mean()
lambda_hat = 1 / t_bar
print(f"t-bar = {t_bar:.4f} us; lambda-hat = 1 / t-bar = {lambda_hat:.4f} per us; "
      f"SE of t-bar = t-bar / sqrt({MUONS}) = {t_bar / np.sqrt(MUONS):.4f} us")
best = optimize.minimize_scalar(lambda lam: -loglik(lam), bounds=(LOW, HIGH), method="bounded")
print(f"scipy.optimize: the maximum at {best.x:.4f} per us")
assert abs(grid_result.best - lambda_hat) <= grid_result.step
assert np.isclose(best.x, lambda_hat, atol=1e-5)
""")

md(r"""
## 4. Worked example 2 (mechanical design): the method of moments for the shaft process

The 90 shafts of subgroups 1-18 of `shaft_diameters` (notebook 11), a normal process with mean mu and SD
sigma. Two moments: the sample mean equals mu, and the sample mean square (1/n) sum x_i^2 equals E[X^2] =
sigma^2 + mu^2. Solving: **mu-hat = x-bar = 25.0000 mm** and sigma-hat^2 = (1/n) sum (x_i - x-bar)^2, the
variance with divisor n: **sigma-hat = 0.009836 mm** (`np.std(d)`), while **s = 0.009891 mm** (`d.std()`
of pandas, divisor n - 1). The ratio of the two variances is (n - 1)/n = 89/90 = **0.9889**. The moment
estimator of sigma^2 is the variance with divisor n (for normal data it is also the maximum likelihood
estimator).
""")

code(r"""
shafts = sl.load("shaft_diameters", show=False)
IN_CONTROL = 18                                           # subgroups 1-18 (on target)
d = shafts.loc[shafts["subgroup"] <= IN_CONTROL, "diameter [mm]"]
mean_square = np.mean(d ** 2)
sigma_moments = np.sqrt(mean_square - d.mean() ** 2)
print(f"n = {len(d)}; mu-hat = x-bar = {d.mean():.4f} mm")
print(f"sigma-hat (moments) = sqrt(mean square - x-bar^2) = {sigma_moments:.6f} mm; "
      f"np.std(d) = {np.std(d):.6f} mm (divisor n)")
print(f"s = d.std() = {d.std():.6f} mm (divisor n - 1); np.std(d, ddof=1) = {np.std(d, ddof=1):.6f} mm")
print(f"np.var(d) / d.var() = {np.var(d) / d.var():.4f} = (n - 1) / n = {(len(d) - 1) / len(d):.4f}")
assert np.isclose(sigma_moments, np.std(d))
""")

md(r"""
## 5. Bias, variance and MSE, by formula and by simulation

Samples of **n = 4** from a normal process with **sigma = 10 um** (sigma^2 = 100 um^2). Two estimators of
sigma^2: s^2 (divisor n - 1) and the variance with divisor n.

* **Bias.** E[s^2] = sigma^2: unbiased. The divisor-n variance has E = (n - 1)/n sigma^2 = 75 um^2: bias
  -sigma^2/n = **-25** um^2.
* **Variance** (normal data; two known results, taken as given here and not needed for the exercises):
  Var(s^2) = 2 sigma^4/(n - 1) = **6666.7**; Var(divisor n) = 2 (n - 1) sigma^4/n^2 = **3750**.
* **MSE.** s^2: 6666.7 + 0 = 6666.7. Divisor n: 3750 + 25^2 = **4375**. The biased estimator has the
  smaller MSE: unbiased is not always best by MSE. The course keeps s^2 because the intervals and tests of
  notebooks 14-15 are built on it.

`sl.mse_study` simulates 10000 samples of 4 and prints the mean, the bias, the variance and the MSE of each
estimator (simulated: near the formulas, not equal).

**Extra reading (optional; not needed for the exercises): efficiency.** For normal samples of 5, both the
mean and the median are unbiased for mu, but the median's variance is **1.434** times the mean's (computed
exactly, by integration, in the cell after the next one: you only run it; for large n the ratio tends to
pi/2 = **1.571**): the mean is the efficient one.
""")

code(r"""
STUDY_N, STUDY_SIGMA = 4, 10.0                            # samples of 4; sigma in um
STUDY_REPS = 10_000
SIGMA2 = STUDY_SIGMA ** 2
print(f"bias of the divisor-n variance: -sigma^2 / n = {-SIGMA2 / STUDY_N:.0f} um^2")
var_s2 = 2 * SIGMA2 ** 2 / (STUDY_N - 1)
var_n = 2 * (STUDY_N - 1) * SIGMA2 ** 2 / STUDY_N ** 2
print(f"Var(s^2) = {var_s2:.1f}; Var(divisor n) = {var_n:.0f}; "
      f"MSE(divisor n) = {var_n:.0f} + {SIGMA2 / STUDY_N:.0f}^2 = {var_n + (SIGMA2 / STUDY_N) ** 2:.0f}")
process = sl.normal(0, STUDY_SIGMA)
study = sl.mse_study({"s^2": "s2", "divisor n": "var_n"}, process, n=STUDY_N, reps=STUDY_REPS,
                     true_value=SIGMA2, seed=SEED)
""")

code(r"""
# Extra (optional): efficiency. The variance of the median of 5 standard normal values, by integration of
# z^2 times the density of the middle value (the 3rd of 5 in order); the mean's variance is 1/5.
EFFICIENCY_N = 5


def median_density(z, m=EFFICIENCY_N):
    k = (m + 1) // 2
    count = math.factorial(m) / (math.factorial(k - 1) * math.factorial(m - k))
    return count * stats.norm.cdf(z) ** (k - 1) * stats.norm.sf(z) ** (m - k) * stats.norm.pdf(z)


median_var = integrate.quad(lambda z: z ** 2 * median_density(z), -np.inf, np.inf)[0]
print(f"Var(median of {EFFICIENCY_N}) / Var(mean of {EFFICIENCY_N}) = "
      f"{median_var / (1 / EFFICIENCY_N):.3f}; for large n: pi/2 = {np.pi / 2:.3f}")
""")

md(r"""
## 6. The model and where it fails (physics): a detector with a time window

The likelihood of Section 3 assumes that every decay is recorded. A real detector often records decays
only during a time window after the stop, here up to 5 us (a common gate), and loses the late ones. Of
the 300 times, **267** are below 5 us; the model loses e^(-5/2.197) = **0.1027** of them. Their mean is
**1.6149** us and 1/t-bar gives **0.6192** per us, far above 0.4541. Yet the model's mean of a decay time
that falls below 5 us (an exponential cut at 5 us, "truncated") is **1.6247** us: the data agree with that.
1/t-bar is the maximum likelihood rule of the FULL model; with a window the model changes, and so must the
likelihood: it must use the cut density, lambda e^(-lambda t)/(1 - e^(-5 lambda)) for t below 5 us. With it
the 267 kept times give lambda-hat = 0.4611 per us, a mean lifetime of 2.17 us again (the cell finds the
maximum with `scipy.optimize`). (A second failure is in Exercise 4: outliers pull the mean.)
""")

code(r"""
WINDOW = 5.0                                              # us: the detector records decays up to 5 us
TAU = 2.197                                               # us: the generator's mean lifetime
kept = t[t < WINDOW]
lost = np.exp(-WINDOW / TAU)
model_mean = TAU - WINDOW * lost / (1 - lost)
print(f"below {WINDOW:g} us: {len(kept)} of {MUONS}; the model loses e^(-{WINDOW:g}/{TAU}) = {lost:.4f}")
print(f"their mean {kept.mean():.4f} us; 1 / mean = {1 / kept.mean():.4f} per us (all 300: "
      f"{lambda_hat:.4f})")
print(f"the model's mean of a time below {WINDOW:g} us: {model_mean:.4f} us")


def cut_loglik(lam):
    # the log-likelihood of the kept times under the cut (truncated) exponential density
    return len(kept) * np.log(lam) - lam * kept.sum() - len(kept) * np.log1p(-np.exp(-WINDOW * lam))


cut = optimize.minimize_scalar(lambda lam: -cut_loglik(lam), bounds=(LOW, HIGH), method="bounded")
print(f"the cut model's maximum likelihood: lambda-hat = {cut.x:.4f} per us, mean lifetime "
      f"{1 / cut.x:.2f} us")
""")

md(r"""
## 7. Sliders

### 7.1 The log-likelihood of the 300 decays

The curve l(lambda) = 300 ln(lambda) - lambda (t_1 + ... + t_300) and a point at the lambda of the slider.
Before you move it: where is the curve highest? Is it at 1/t-bar?
""")

code(r"""
LAMBDA_RANGE = (LOW, HIGH, 0.005)
DEFAULT_LAMBDA = 0.3
CURVE = np.linspace(LOW, HIGH, sl.GRID_POINTS)


def show_lambda(lam=DEFAULT_LAMBDA):
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.plot(CURVE, loglik(CURVE), label="log-likelihood of the 300 decays")
    ax.plot([lam], [loglik(lam)], "o", color="C3", label="the slider's lambda")
    ax.set_xlabel("lambda [per us]")
    ax.set_ylabel("l(lambda)")
    ax.set_title(f"lambda = {lam:.3f} per us: l = {loglik(lam):.2f}")
    ax.legend()
    plt.show()


show_lambda()
""")

code(r"""
interact(show_lambda, lam=FloatSlider(value=DEFAULT_LAMBDA, min=LAMBDA_RANGE[0], max=LAMBDA_RANGE[1],
                                      step=LAMBDA_RANGE[2], description="lambda", readout_format=".3f",
                                      continuous_update=False));
""")

md(r"""
*The static plot shows* lambda = 0.3. (Answer: the curve is highest at lambda-hat = 0.4541 per us, which
is 1/t-bar = 1/2.2024; near the top the curve is flat, so values a little away are almost as likely.)

### 7.2 The bias of the divisor-n variance as n grows

2000 simulated samples of n values from the process of Section 5 (sigma = 10 um, sigma^2 = 100 um^2); the
histograms of their s^2 and of their divisor-n variances, the bias and the MSE of each in the title.
Before you move it: from which n is the bias of the divisor-n estimator at most 5 % of sigma^2? Which
estimator has the smaller MSE?
""")

code(r"""
N_RANGE = (10, 100, 5)
DEFAULT_N = N_RANGE[0]
SLIDER_REPS = 2000
SLIDER_SEED = SEED + 1                                    # the slider's own random numbers
HIST_TOP = 3                                              # the histograms reach 3 sigma^2
HIST_BINS = 40
SHADE = 0.5                                               # opacity of the two histograms


def show_bias(n=DEFAULT_N):
    samples = np.random.default_rng(SLIDER_SEED).normal(0, STUDY_SIGMA, size=(SLIDER_REPS, n))
    unbiased, divisor_n = samples.var(axis=1, ddof=1), samples.var(axis=1)
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    bins = np.linspace(0, HIST_TOP * SIGMA2, HIST_BINS)
    ax.hist(unbiased, bins=bins, alpha=SHADE, label="s^2 (divisor n - 1)")
    ax.hist(divisor_n, bins=bins, alpha=SHADE, label="divisor n")
    ax.axvline(SIGMA2, color="black", linewidth=1)
    ax.set_xlabel("estimate of sigma^2 [um^2]")
    ax.legend()
    parts = []
    for name, values in (("s^2", unbiased), ("divisor n", divisor_n)):
        bias = values.mean() - SIGMA2
        parts.append(f"{name}: bias {bias:.1f}, MSE {values.var() + bias ** 2:.0f}")
    ax.set_title(f"n = {n}; " + "; ".join(parts), fontsize=9)
    plt.show()


show_bias()
""")

code(r"""
interact(show_bias, n=IntSlider(value=DEFAULT_N, min=N_RANGE[0], max=N_RANGE[1], step=N_RANGE[2],
                                description="n", continuous_update=False));
""")

md(r"""
*The static plot shows* n = 10. (Answer: the bias of the divisor-n variance is -sigma^2/n, at most 5 % of
sigma^2 from **n = 20** on (5 um^2 at n = 20); the simulated bias wobbles around it. The divisor-n one has
the smaller MSE, at every n: its MSE (2n - 1) sigma^4/n^2 is below 2 sigma^4/(n - 1). Both MSEs go to 0 as
n grows: both estimators are consistent.)

## 8. Exercises

Each has four steps: (a) predict; (b) by hand, then check; (c) with code; (d) interpret. Each says how
many decimals are enough. Exercise 4 is **Extra (optional)**. If a cell says that a name is
not defined (a `NameError`), the cells above have not run: run the whole notebook first.

**Exercise 1 - Alpha particles by maximum likelihood (physics, real data).** Rutherford and Geiger's 2608
intervals held 10097 particles (notebook 10). For a Poisson model with mean lambda, the log-likelihood of
the counts is l(lambda) = 10097 ln(lambda) - 2608 lambda (plus a number that does not depend on lambda).
(a) Predict: will the likelihood peak at the mean count?
(b) By hand: lambda-hat as the mean count, 10097 / 2608 (four decimals are enough); the difference
l(3.9) - l(3.8): type `10097 * np.log(3.9 / 3.8) - 2608 * 0.1` (two decimals are enough; logarithms
rounded to four decimals lose it: they give 1.72); which of the two values of lambda is more likely, the
lower 3.8 or the higher 3.9: `my_more_likely = "lower"` or `"higher"` (in quotes). Then run the cell.
(c) With code: `sl.likelihood_grid(lambda lam: 10097 * np.log(lam) - 2608 * lam, 3.0, 4.8,
points=1801)` (a grid from 3.0 to 4.8 in steps of 0.001): its best grid value (three decimals: the
"largest at" line of its printout, or `.best` of its result); the standard error sqrt(lambda-hat / 2608)
(four decimals). The curve is drawn once your answers are correct.
(d) Interpret: why is the maximum of the likelihood at the mean count here (look at the curve, no
derivative)?
""")

code(r"""
rg = sl.load("rutherford_geiger_1910", show=False)
TOTAL = int((rg["particles per interval"] * rg["intervals"]).sum())     # particles
INTERVALS = int(rg["intervals"].sum())
GRID_LOW, GRID_HIGH, GRID_STEP = 3.0, 4.8, 0.001
GRID_COUNT = round((GRID_HIGH - GRID_LOW) / GRID_STEP) + 1
LAMBDA_PAIR = (3.8, 3.9)                                  # the two values of lambda of (b)
PAIR_WORDS = ("lower", "higher")                          # how the answer names them


def rg_loglik(lam):
    return TOTAL * np.log(lam) - INTERVALS * lam


print(f"{INTERVALS} intervals, {TOTAL} particles")
""")

code(r"""
my_lambda_hat = None            # the mean count
my_l_difference = None          # l(3.9) - l(3.8)
my_more_likely = None           # the more likely value, in quotes
my_grid_best = None             # the best value on the grid
my_se = None                    # sqrt(lambda-hat / intervals)

_low, _high = LAMBDA_PAIR
_likelier = PAIR_WORDS[int(rg_loglik(_high) > rg_loglik(_low))]
_grid = sl.likelihood_grid(rg_loglik, GRID_LOW, GRID_HIGH, points=GRID_COUNT, show=False)
checks = [sl.check("Exercise 1, lambda-hat", my_lambda_hat, TOTAL / INTERVALS, atol=5e-5),
          sl.check("Exercise 1, l difference", my_l_difference, rg_loglik(_high) - rg_loglik(_low),
                   atol=5e-3),
          sl.check_choice("Exercise 1, more likely", my_more_likely, _likelier, PAIR_WORDS),
          sl.check("Exercise 1, grid maximum", my_grid_best, _grid.best, atol=1e-3),
          sl.check("Exercise 1, SE", my_se, np.sqrt(TOTAL / INTERVALS / INTERVALS), atol=5e-5,
                   mistakes=[(np.sqrt(TOTAL / INTERVALS), sl.MISTAKE_SD_FOR_SE)])]
if sl.solved(checks):
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    sl.likelihood_grid(rg_loglik, GRID_LOW, GRID_HIGH, points=GRID_COUNT, ax=ax)
    ax.set_xlabel("lambda [particles per interval]")
    plt.show()
""")

md(r"""
**Exercise 2 - Two gauges (mechanical design, metrology).** Two gauges measure the same shaft (made up).
Gauge A is unbiased with SD 6 um; gauge B reads 3 um too high (bias 3 um) with SD 3 um. A reading's error
has MSE = SD^2 + bias^2 (in um^2).
(a) Predict: which gauge is better for one reading? For the mean of 4 readings?
(b) By hand (exact: type the number or the expression; a square is written 3 ** 2): the MSE of one
reading of A and of B; the MSE of
the mean of 4 readings of each (Var(X-bar) = sigma^2/n, notebook 12; the bias stays); the n at which the
two MSEs of the mean of n readings are equal; the value below which B's MSE never goes, however many
readings are averaged. Then run the cell.
(c) With code: `sl.mse_study` with both gauges simulated (printed once your answers are correct); type the
better gauge for 4 readings: `my_better = "A"` or `"B"`.
(d) Interpret: what happens to each MSE as the readings grow (notebook 09's operator C had a delay of the
same kind)?
""")

code(r"""
BIAS_A, SD_A = 0.0, 6.0                                   # um: gauge A
BIAS_B, SD_B = 3.0, 3.0                                   # um: gauge B
READINGS = 4
GAUGES = ("A", "B")
E2_REPS = 10_000
E2_SEED = SEED + 2                                        # the simulation of this exercise
""")

code(r"""
my_mse_a_one = None             # MSE of one reading of A
my_mse_b_one = None             # MSE of one reading of B
my_mse_a_four = None            # MSE of the mean of 4 readings of A
my_mse_b_four = None            # MSE of the mean of 4 readings of B
my_equal_n = None               # the n with equal MSEs
my_b_floor = None               # B's MSE never goes below this
my_better = None                # the better gauge for 4 readings, in quotes


def _mse(sd, bias, n=1):
    return sd ** 2 / n + bias ** 2


_four = {"A": _mse(SD_A, BIAS_A, READINGS), "B": _mse(SD_B, BIAS_B, READINGS)}
checks = [sl.check("Exercise 2, A one reading", my_mse_a_one, _mse(SD_A, BIAS_A)),
          sl.check("Exercise 2, B one reading", my_mse_b_one, _mse(SD_B, BIAS_B)),
          sl.check("Exercise 2, A four readings", my_mse_a_four, _four["A"]),
          sl.check("Exercise 2, B four readings", my_mse_b_four, _four["B"]),
          sl.check("Exercise 2, equal n", my_equal_n, (SD_A ** 2 - SD_B ** 2) / (BIAS_B ** 2 - BIAS_A ** 2)),
          sl.check("Exercise 2, B's floor", my_b_floor, BIAS_B ** 2),
          sl.check_choice("Exercise 2, better gauge", my_better, min(_four, key=_four.get), GAUGES)]
if sl.solved(checks):
    for name, bias, sd in (("A", BIAS_A, SD_A), ("B", BIAS_B, SD_B)):
        print(f"gauge {name}, the mean of {READINGS} readings (true value 0):")
        sl.mse_study(["mean"], sl.normal(bias, sd), n=READINGS, true_value=0.0, reps=E2_REPS, seed=E2_SEED)
    for n in range(1, 2 * READINGS + 1):
        print(f"n = {n}: MSE A {_mse(SD_A, BIAS_A, n):.2f}, B {_mse(SD_B, BIAS_B, n):.2f}")
""")

md(r"""
**Exercise 3 - The divisor n in subgroups of 5 (mechanical design, generated data).** The shaft process
has sigma = 10 um, sigma^2 = 100 um^2 (catalog). Each of the subgroups 1-18 holds 5 shafts.
(a) Predict: will the average of the 18 divisor-5 variances be near 100 um^2?
(b) By hand (exact): E[divisor-5 variance] = (n - 1)/n sigma^2 with n = 5; the factor that makes it
unbiased (the number to multiply it by). Then run the cell.
(c) With code: the cell below makes `subgroups`, the 18 subgroups with the diameters in um measured from
25.000 mm. `subgroups.var(ddof=0)` gives their 18 divisor-5 variances (what `np.var` computes on one
array; `np.var(subgroups)` does not work on groups) and `subgroups.var(ddof=1)` their 18 values of s^2;
type the mean of each, `subgroups.var(ddof=0).mean()` and the same with `ddof=1` (two decimals are
enough).
(d) Interpret: why does s^2 use n - 1, and why do control charts carry constants for small subgroups
(Session 28)?
""")

TARGET_TEXT = f"{SHAFT_TARGET_MM:.{SHAFT_DECIMALS}f}"       # the shaft process, as nbbuild writes it
SD_TEXT = f"{SHAFT_SD_MM:.{SHAFT_DECIMALS}f}"
code(r"""
UM_PER_MM = 1000
TARGET = """ + TARGET_TEXT + r"""                                           # mm (catalog)
SUBGROUP_SIZE = 5
PROCESS_SIGMA_UM = """ + SD_TEXT + r""" * UM_PER_MM                       # the process SD, 10 um
first = shafts[shafts["subgroup"] <= IN_CONTROL]
diameters_um = (first["diameter [mm]"] - TARGET) * UM_PER_MM
subgroups = diameters_um.groupby(first["subgroup"])
print(f"{subgroups.ngroups} subgroups of {SUBGROUP_SIZE}, diameters in um from {TARGET:.3f} mm")
""")

code(r"""
my_expected_var_n = None        # E[divisor-5 variance]
my_factor = None                # the factor that makes it unbiased
my_mean_var_n = None            # mean of the 18 divisor-5 variances
my_mean_s2 = None               # mean of the 18 values of s^2

_n = SUBGROUP_SIZE
_var_n, _s2 = subgroups.var(ddof=0), subgroups.var(ddof=1)
checks = [sl.check("Exercise 3, E[divisor n]", my_expected_var_n, (_n - 1) / _n * PROCESS_SIGMA_UM ** 2),
          sl.check("Exercise 3, factor", my_factor, _n / (_n - 1)),
          sl.check("Exercise 3, mean divisor n", my_mean_var_n, _var_n.mean(), atol=5e-3,
                   mistakes=[(_s2.mean(), sl.MISTAKE_DIVISOR_N_MINUS_1)]),
          sl.check("Exercise 3, mean s^2", my_mean_s2, _s2.mean(), atol=5e-3,
                   mistakes=[(_var_n.mean(), sl.MISTAKE_DIVISOR_N)])]
if sl.solved(checks):
    print(f"the ratio of the two means: {_s2.mean() / _var_n.mean():.4f} (each subgroup's ratio is the "
          "same factor)")
    print("the 18 divisor-5 variances [um^2]:", ", ".join(f"{v:.1f}" for v in _var_n))
""")

md(r"""
**Exercise 4 - Extra (optional): Newcomb's outliers (history of science, real data).** Newcomb's 66
passage times of light (notebook 04, in ns after 24800 ns) hold two outliers, -44 and -2 ns. Notebook 04
found, for all 66: mean 26.21, median 27, 10 % trimmed mean 27.40 ns. Now remove the outliers, and trim
more.
(a) Predict: which estimate of the centre moves most when the outliers go: the mean, the median or a
trimmed mean?
(b) By hand, from the printed sum and the sorted values (two decimals are enough): the mean without the
lowest value -44 only (65 values); the median without both outliers (64 values: the average of the 32nd and
the 33rd of them, counting from 1). Then run the cell.
(c) With code: the 20 % trimmed mean (notebook 03's rule with 20 % at each end), `sl.trimmed_mean(times,
20)`, of all 66 and of the 64 without the two lowest (`times[2:]`, the times are sorted) (two decimals).
(d) Interpret: the mean is the efficient estimator for normal data (Section 5), but it is not **robust**:
the choice depends on the data.
""")

code(r"""
times = np.sort(sl.load("newcomb_1882", show=False)["passage time - 24800 [ns]"].to_numpy())
OUTLIERS = 2                                              # the two lowest values
TRIM_MORE = 20                                            # per cent at each end
print(f"{times.size} times, sum {times.sum()} ns; sorted:")
print(", ".join(str(v) for v in times))
""")

code(r"""
my_mean_without_one = None      # the mean without -44 only
my_median_without = None        # the median without both outliers
my_trimmed_more = None          # the 20 % trimmed mean of all 66
my_trimmed_more_without = None  # the 20 % trimmed mean without both outliers

_one_out, _rest = times[1:], times[OUTLIERS:]
checks = [sl.check("Exercise 4, mean without -44", my_mean_without_one, _one_out.mean(), atol=5e-3),
          sl.check("Exercise 4, median without both", my_median_without, np.median(_rest), atol=5e-3),
          sl.check("Exercise 4, 20 % trimmed", my_trimmed_more, sl.trimmed_mean(times, TRIM_MORE), atol=5e-3),
          sl.check("Exercise 4, 20 % trimmed without both", my_trimmed_more_without,
                   sl.trimmed_mean(_rest, TRIM_MORE), atol=5e-3)]
if sl.solved(checks):
    for name, values in (("all 66", times), ("without -44", _one_out), ("without both", _rest)):
        print(f"{name}: mean {values.mean():.2f}, median {np.median(values):.2f}, 10 % trimmed "
              f"{sl.trimmed_mean(values):.2f}, 20 % trimmed {sl.trimmed_mean(values, TRIM_MORE):.2f} ns")
""")

md(r"""
## Answers

<details><summary>Click to open (try first)</summary>

* Exercise 1: lambda-hat = 10097/2608 = 3.8715 particles per interval, the mean count; l(3.9) - l(3.8) =
  10097 ln(3.9/3.8) - 260.8 = 1.4745 (logarithms rounded to four decimals give 1.72: the difference of two
  large numbers loses its digits); it is positive, so the higher value 3.9 is more likely than 3.8
  (`"higher"`); the grid's best value 3.872 (one grid step of 0.001 from 3.8715); SE = sqrt(3.8715/2608)
  = 0.0385. The curve rises up to the mean count and falls after it: for the Poisson, l(lambda) = (sum of
  counts) ln(lambda) - n lambda is largest at (sum of counts)/n, the mean count, as Section 3 found 1/t-bar
  for the exponential.
* Exercise 2: one reading: A 6^2 + 0 = 36, B 3^2 + 3^2 = 18 (B is better); the mean of 4: A 36/4 = 9, B
  9/4 + 9 = 11.25 (A is better: `"A"`); equal when 36/n = 9/n + 9, n = 3; B's MSE never goes below its
  bias^2 = 9, however many readings: averaging removes random error, not a bias (A's MSE goes to 0: A is
  consistent, B is not). As operator C's delay in notebook 09, a bias does not average out.
* Exercise 3: E = (4/5) x 100 = 80 um^2; the factor 5/4 = 1.25 (exact); the data: the mean of the 18
  divisor-5 variances 72.30 um^2, of the 18 values of s^2 90.37 um^2 (exactly 1.25 times more). Both are
  below 100 by chance (18 subgroups are few), but the divisor-5 average is too small also on average: s^2
  uses n - 1 to remove that bias; control charts with subgroups of 5 carry constants that correct small-
  sample estimates the same way.
* Exercise 4 (optional): without -44 only, the mean is (1730 + 44)/65 = 27.29 ns (26.21 with it: one
  value moves the mean by more than 1 ns); without both outliers the median is (27 + 28)/2 = 27.5 ns (27
  with them); the 20 % trimmed mean is 27.34 ns for all 66 and 27.53 ns without the two (the 10 % trimmed
  mean: 27.40 and 27.65; the mean without both: 27.75). The outliers pull the mean down by 1.5 ns, the
  20 % trimmed mean by 0.19 ns and the median by 0.5 ns: the trimmed means and the median are robust, the
  mean is not.
</details>
""")


# ================================================================================================
if __name__ == "__main__":
    NOTEBOOK.main()
