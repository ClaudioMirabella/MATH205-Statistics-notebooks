"""Build notebook 12, "Sampling distributions and the central limit theorem", from the cells below.

    python plans/make_12.py              # write and execute (outputs are stored)
    python plans/make_12.py --no-run     # write only

Run from the notebooks folder. One notebook for Session 17 (Week 9, after the midterm). Data:
photon_counts, gnss_fixes, component_lifetimes, shaft_diameters (generated for the course, models stated);
EUR/USD (real, FRED) in the optional Exercise 4. The market survey of Exercise 3 is made up and said so.
"""

from nbbuild import SHAFT_PROCESS_LINE, Builder, setup_code

NOTEBOOK = Builder("12_Sampling_Distributions_CLT.ipynb", __doc__)
md, code = NOTEBOOK.md, NOTEBOOK.code

md(r"""
# 12 - Sampling distributions and the central limit theorem

**MATH 205 - Statistics.** Lecture plan: Session 17, Week 9.

**References.** Ross 6.1 (statistics), 6.2 (the sample mean), 6.3 (the central limit theorem, with the
normal approximation to the binomial and its continuity correction); Devore 5.3 (statistics and their
distributions), 5.4 (the distribution of the sample mean, the CLT) and the end of 4.3 (the normal
approximation to the binomial). Free companion: OpenIntro Statistics, Sections 5.1 and 4.3.

Data: `photon_counts` (1-s exposures of a photon-counting camera), `gnss_fixes` (two GNSS receivers),
`component_lifetimes` (valves) and `shaft_diameters` (a turning process): all **generated for the
course**, models stated (not data of any real camera, receiver, valve or shaft); `eurusd_daily` (FRED,
real) in Exercise 4. The market survey of Exercise 3 is **made up**.

**What you will learn.**
1. A statistic computed from a random sample (such as the sample mean X-bar) is a random variable; its
   distribution, the sampling distribution, can be seen by simulating many samples.
2. E[X-bar] = mu and SD(X-bar) = sigma/sqrt(n) for independent draws: averaging n measurements shrinks the
   spread by sqrt(n).
3. The central limit theorem (CLT): X-bar is approximately N(mu, sigma^2/n) for large n, whatever the
   population (exactly normal when the population is normal); how large n must be depends on the skewness.
4. The normal approximation to the binomial with the continuity correction, and the rule n p >= 10 and
   n (1 - p) >= 10.

**Taught here before use.** "statistic", "sampling distribution", "standard error", "central limit
theorem" (Section 1); `.reshape(-1, n)` and `.mean(axis=1)` to cut a column into samples of n and average
each (Section 2: you only run that cell); `sl.sample_means` and `sl.clt_plot` (Section 3);
`sl.normal_approximation` and the continuity correction (Section 4).

**Plan.** In class (10 minutes): run everything, Section 3 (stacking exposures) and slider 6.1. At home:
the rest, about 42 minutes for an average student (63 for the weakest): the reading of Sections 4-6
(about 16 minutes), Exercises 1-3 (about 26). The exact binomial of Section 4 is Extra reading and Exercise
4 is **Extra (optional)**, about 8 minutes more (12 for the weakest).
""")

md(r"""
## 1. Theory in brief

* A **statistic** is a number computed from a sample: the sample mean X-bar = (X_1 + ... + X_n)/n, the
  sample SD s, a share. Before the sample is drawn it is a random variable (Ross 6.1); its distribution is
  the **sampling distribution**. X-bar (capital) is the random sample mean, x-bar (small) the number of one
  sample.
* **The mean of n independent copies** (notebook 09's rule for a linear combination): a sum of n
  independent copies of X has mean n mu and SD sqrt(n) sigma; the mean divides both by n:
  **E[X-bar] = mu, Var(X-bar) = sigma^2/n, SD(X-bar) = sigma/sqrt(n)** (Ross 6.2; Devore 5.4 writes an
  expectation with round brackets, E(X); the course writes E[X]). SD(X-bar) is called the **standard
  error** of the mean; from data it is estimated by s/sqrt(n).
* **The central limit theorem** (Ross 6.3; Devore 5.4): for n large, X-bar is approximately N(mu,
  sigma^2/n), whatever the shape of the population; so P(X-bar <= x) is about Phi((x - mu)/(sigma/sqrt(n))).
  For a normal population X-bar is exactly normal for every n. For a skewed population n must be larger
  (Devore's rule of thumb "n > 30" is a rough guide, not a law).
* **The normal approximation to the binomial.** X ~ Bin(n, p) is a sum of n trials, so for large n it is
  approximately normal with mean n p and SD sqrt(n p (1 - p)). The course's rule: good when **n p >= 10
  and n (1 - p) >= 10** (Devore 4.3; Ross 6.3 asks n p (1 - p) >= 10, a stricter rule). **Continuity
  correction:** X takes whole values, so P(X <= k) is computed as P(normal <= k + 0.5) (half a unit).
""")

code(setup_code(12))

md(r"""
## 2. The data first: sky exposures, one by one and in tens

The 200 exposures of empty sky of `photon_counts` (generated: Poisson with mean 4 photons per 1-s
exposure). Top: the counts, whole photons, skewed to the right. Bottom: the 20 means of 10 consecutive
exposures. No number asked yet: compare the two shapes and widths.
""")

code(r"""
photons = sl.load("photon_counts")
COUNTS = "counts [photons]"
sky = photons.loc[photons["target"] == "sky", COUNTS].to_numpy()
star = photons.loc[photons["target"] == "star", COUNTS].to_numpy()
GROUP = 10                                       # exposures averaged together
# reshape(-1, GROUP) cuts the 200 values into rows of 10 consecutive ones; mean(axis=1) averages each row
means_of_ten = sky.reshape(-1, GROUP).mean(axis=1)
print(f"{len(sky)} sky exposures, sample mean {sky.mean():.3f} photons; {len(means_of_ten)} means of {GROUP}")
fig, axes = plt.subplots(2, 1, figsize=(7.0, 5.4), sharex=True)
EDGES = np.arange(-0.5, sky.max() + 1.5, 1.0)    # one class per whole photon
axes[0].hist(sky, bins=EDGES, edgecolor="black")
axes[0].set_title("one exposure: counts")
axes[1].hist(means_of_ten, bins=np.arange(-0.5, sky.max() + 1.5, 0.25), edgecolor="black")
axes[1].set_title(f"means of {GROUP} consecutive exposures")
axes[1].set_xlabel("photons")
plt.show()
""")

md(r"""
## 3. Worked example 1 (astronomy): stacking exposures of a faint star

Each 1-s exposure with the star in the aperture counts N photons, Poisson with mean 10 (star 6 + sky 4,
the model of `photon_counts`, notebook 10 Exercise 5): mu = 10, sigma = sqrt(10) = 3.1623 photons.
Astronomers average ("stack") exposures.

**By hand.** The mean of 16 exposures: E[X-bar] = 10, SD(X-bar) = 3.1623/sqrt(16) = 3.1623/4 = 0.7906.
By the CLT, P(X-bar <= 9) = Phi((9 - 10)/0.7906) = Phi(-1.2649) = **0.1030**.

**Exact (seen).** The sum of the 16 counts is Poisson with mean 160, so P(X-bar <= 9) = P(sum <= 144) =
0.1089, a little above the CLT's 0.1030: X-bar moves in steps of 1/16 photon, and "X-bar <= 9" holds the
whole step at 9. The continuity correction of Section 4 is the cure, applied to the sum (a count): P(sum <=
144.5) = Phi((144.5 - 160)/sqrt(160)) = 0.1102, much closer to 0.1089 (for X-bar itself the half unit is
half a step, 1/32 photon).

**How many exposures for SD(X-bar) <= 0.5?** sigma/sqrt(n) <= 0.5 gives n >= 10/0.5^2 = 40 (rounded up,
as every sample size).

`sl.sample_means(sl.poisson(10), 16, 10000, seed=SEED)` simulates 10000 stacks: the share at or below 9
is near the exact value (a simulated number, not an answer). `sl.clt_plot` draws simulated means with
the normal curve N(10, 0.7906^2).
""")

code(r"""
STAR_RATE = 10                                   # photons per exposure: star 6 + sky 4
STACK = 16                                       # exposures averaged
LEVEL = 9                                        # P(X-bar <= 9)
SD_TARGET = 0.5                                  # photons: the SD(X-bar) wanted
SIMULATED_STACKS = 10_000
exposure = sl.poisson(STAR_RATE)
sigma = exposure.std()
se = sigma / np.sqrt(STACK)
z = (LEVEL - STAR_RATE) / se
clt_value = stats.norm.cdf(z)
exact = sl.poisson(STACK * STAR_RATE).cdf(STACK * LEVEL)
print(f"sigma = sqrt({STAR_RATE}) = {sigma:.4f}; SD(X-bar) = {sigma:.4f} / sqrt({STACK}) = {se:.4f}")
print(f"z = ({LEVEL} - {STAR_RATE}) / {se:.4f} = {z:.4f}; CLT: Phi({z:.4f}) = {clt_value:.4f}")
print(f"exact: P(sum of {STACK} <= {STACK * LEVEL}) = {exact:.4f}")
half_step = STACK * LEVEL + sl.CONTINUITY                # the correction on the sum: 144.5
corrected = stats.norm.cdf((half_step - STACK * STAR_RATE) / np.sqrt(STACK * STAR_RATE))
print(f"with the correction on the sum: P(sum <= {half_step}) = {corrected:.4f}")
stacks = sl.sample_means(exposure, STACK, SIMULATED_STACKS, seed=SEED)
print(f"simulated: {np.mean(stacks <= LEVEL):.4f} of {SIMULATED_STACKS} stacks at or below {LEVEL}")
print(f"exposures for SD(X-bar) <= {SD_TARGET}: n >= {STAR_RATE} / {SD_TARGET}^2 = "
      f"{int(np.ceil(STAR_RATE / SD_TARGET ** 2))}")
print(f"scipy: norm.cdf({LEVEL}, {STAR_RATE}, {se:.4f}) = {stats.norm.cdf(LEVEL, STAR_RATE, se):.4f}")
assert np.isclose(se, np.sqrt(STAR_RATE / STACK))
fig, ax = plt.subplots(figsize=FIGURE_SIZE)
sl.clt_plot(ax, exposure, STACK, seed=SEED, unit="photons")
ax.set_title(f"means of {STACK} exposures: simulated, and the CLT curve")
plt.show()
""")

md(r"""
## 4. Worked example 2 (navigation): misses of a GNSS receiver, with the continuity correction

Receiver A of `gnss_fixes` (notebook 11's model: east and north errors N(0, 1.5^2) m) misses by more than 3
m with probability p = exp(-3^2/(2 x 1.5^2)) = e^(-2) = 0.135335 (`sl.within_radius` of notebook 11 gives
1 - p). In a run of 500 independent fixes the number of misses X is Bin(500, 0.135335): mean n p = 67.668,
variance n p (1 - p) = 58.510, SD 7.6492. The rule: n p = 67.668 and n (1 - p) = 432.3 are both at least
10. The receiver passes the run if X <= 80.

**By hand.** With the correction: z = (80.5 - 67.668)/7.6492 = 1.6776, P = 0.9533. Without it: z = (80 -
67.668)/7.6492 = 1.6122, P = 0.9465.

*Extra reading (optional; not needed for the exercises):* the exact binomial,
`sl.binomial(500, p).cdf(80)`, is 0.9507: the correction brings the value closer, an error of 0.0026
against 0.0041.

`sl.normal_approximation(500, p, b=80)` prints the same lines. Receiver A's 500 stored fixes have 73
misses beyond 3 m: it passes.
""")

code(r"""
fixes = sl.load("gnss_fixes")
EAST, NORTH = "east error [m]", "north error [m]"
SIGMA_A = 1.5                                    # m per axis (receiver A)
MISS = 3.0                                       # m
RUN = 500                                        # fixes in the run
PASS = 80                                        # at most 80 misses
p = 1 - sl.within_radius(MISS, SIGMA_A, show=False)
mean, var = RUN * p, RUN * p * (1 - p)
sd = np.sqrt(var)
print(f"p = {p:.6f}; mean {mean:.3f}, variance {var:.3f}, SD {sd:.4f}; n (1 - p) = {RUN * (1 - p):.1f}")
with_cc = sl.normal_approximation(RUN, p, b=PASS)
without_cc = sl.normal_approximation(RUN, p, b=PASS, correction=False, show=False)
exact_run = sl.binomial(RUN, p).cdf(PASS)
print(f"z with the correction {(PASS + sl.CONTINUITY - mean) / sd:.4f}, without {(PASS - mean) / sd:.4f}")
print(f"with the correction {with_cc:.4f}, without {without_cc:.4f}, exact {exact_run:.4f}; errors "
      f"{abs(with_cc - exact_run):.4f} and {abs(without_cc - exact_run):.4f}")
rx_a = fixes[fixes["receiver"] == "A"]
misses = int((np.hypot(rx_a[EAST], rx_a[NORTH]) > MISS).sum())
print(f"receiver A: {misses} of {len(rx_a)} fixes beyond {MISS:g} m")
print(f"scipy: norm.cdf({PASS} + 0.5, {mean:.3f}, {sd:.4f}) = "
      f"{stats.norm.cdf(PASS + sl.CONTINUITY, mean, sd):.4f}")
assert np.isclose(p, np.exp(-MISS ** 2 / (2 * SIGMA_A ** 2)))
""")

md(r"""
## 5. The model and where it fails: skewed lifetimes and small n

The valves of `component_lifetimes` are exponential with mean 4000 h (so SD 4000 h; catalog). The mean of
5 valves: the CLT says P(X-bar <= 2000 h) = Phi((2000 - 4000)/(4000/sqrt(5))) = 0.1318, but the exact
value is 0.1088 (the sum of 5 exponentials is a gamma, notebook 11's "seen" part:
`sl.gamma(5, 5 / 4000).cdf(2000)`). Worse, the CLT gives X-bar a negative value with probability
Phi(-sqrt(5)) = 0.0127, impossible for a lifetime. With 30 valves the CLT gives 0.0031 and the exact value
is 0.0004: the left tail of a skewed population converges slowly. The normal model of X-bar is good in the
middle, poor in the tails, for small n and skewed data.

A second failure, in one line: measurements correlated in time (real GNSS fixes drift slowly, notebook
11) do not shrink as sigma/sqrt(n).
""")

code(r"""
VALVE_MEAN = 4000                                # h: mean and SD of an exponential lifetime
VALVE_LEVEL = 2000                               # h
FEW, MANY = 5, 30                                # valves averaged
for count in (FEW, MANY):
    clt = stats.norm.cdf((VALVE_LEVEL - VALVE_MEAN) / (VALVE_MEAN / np.sqrt(count)))
    exact_mean = sl.gamma(count, count / VALVE_MEAN).cdf(VALVE_LEVEL)
    print(f"{count} valves: P(X-bar <= {VALVE_LEVEL} h): CLT {clt:.4f}, exact (gamma) {exact_mean:.4f}")
print(f"CLT: P(X-bar < 0) for {FEW} valves = Phi(-sqrt({FEW})) = {stats.norm.cdf(-np.sqrt(FEW)):.4f}")
""")

md(r"""
## 6. Sliders

### 6.1 Averaging valves

The mean of n valves (exponential, mean 4000 h): 2000 simulated means with the CLT curve. The title gives
the exact P(X-bar <= mu - SD(X-bar)) against the CLT's value Phi(-1) = 0.1587, which is the same for
every n. Before you move it: from which n is the exact probability within 0.01 of the CLT's value (and
stays there)?
""")

code(r"""
VALVES_RANGE = (1, 40, 1)
DEFAULT_VALVES = FEW
SLIDER_DRAWS = 2000
valve = sl.exponential(1 / VALVE_MEAN)


def show_valves(n=DEFAULT_VALVES):
    se_n = VALVE_MEAN / np.sqrt(n)
    exact_n = sl.gamma(n, n / VALVE_MEAN).cdf(VALVE_MEAN - se_n)
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    sl.clt_plot(ax, valve, n, reps=SLIDER_DRAWS, seed=SEED, unit="h")
    ax.set_title(f"n = {n}: exact P(X-bar <= mu - SD(X-bar)) = {exact_n:.4f}, CLT {stats.norm.cdf(-1):.4f}")
    plt.show()


show_valves()
""")

code(r"""
interact(show_valves, n=IntSlider(value=DEFAULT_VALVES, min=VALVES_RANGE[0], max=VALVES_RANGE[1],
                                  step=VALVES_RANGE[2], description="valves n", continuous_update=False));
""")

md(r"""
*The static plot shows* n = 5: exact 0.1468 against the CLT's 0.1587. (Answer: n = 6, and it stays within
0.01 from there on (at n = 1 the exact value is 0, since a lifetime is never negative; at n = 5 it is
0.1468). Notice the histogram's long right tail at small n.)

### 6.2 The normal curve over the binomial

Receiver A's misses in a run of n fixes: Bin(n, e^-2) as bars, with the normal curve. The title gives the
largest error of the normal cdf with the continuity correction. Before you move it (click the slider, then
use the arrow keys for single steps): from which n does the rule n p >= 10 hold? How large is the worst
error there, and at 500?
""")

code(r"""
FIXES_RANGE = (10, 500, 1)
DEFAULT_FIXES = 100


def worst_error(n):
    k = np.arange(n + 1)
    approx = stats.norm.cdf((k + sl.CONTINUITY - n * p) / np.sqrt(n * p * (1 - p)))
    return np.abs(sl.binomial(n, p).cdf(k) - approx).max()


def show_fixes(n=DEFAULT_FIXES):
    k = np.arange(n + 1)
    centre, spread = n * p, np.sqrt(n * p * (1 - p))
    shown = k[k <= centre + 5 * spread]
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.bar(shown, sl.binomial(n, p).pmf(shown), color="C0", alpha=0.6, label=f"Bin({n}, e^-2)")
    grid = np.linspace(0, shown.max(), 300)
    ax.plot(grid, stats.norm.pdf(grid, centre, spread), "C3", label="normal curve")
    ax.set_xlabel("misses in the run")
    ax.legend()
    ax.set_title(f"n = {n}: n p = {centre:.1f}; largest cdf error (with the correction) {worst_error(n):.4f}")
    plt.show()


show_fixes()
""")

code(r"""
interact(show_fixes, n=IntSlider(value=DEFAULT_FIXES, min=FIXES_RANGE[0], max=FIXES_RANGE[1],
                                 step=FIXES_RANGE[2], description="fixes n", continuous_update=False));
""")

md(r"""
*The static plot shows* n = 100. (Answer: n = 74 (n p = 74 x 0.1353 = 10.0); the worst error is 0.0162 at
n = 74 and 0.0064 at n = 500: the rule marks where the approximation becomes usable, and it improves, not
steadily, as n grows.)

## 7. Exercises

Each has four steps: (a) predict; (b) by hand, then check; (c) with code; (d) interpret. Each says how
many decimals are enough. Exercise 4 is **Extra (optional)**. If a cell says that a name is
not defined (a `NameError`), the cells above have not run: run the whole notebook first.

**Exercise 1 - Averaging sky exposures (astronomy, generated data).** The sky gives Poisson counts with
mean 4 (SD 2). Let X-bar_n be the mean of n exposures.
(a) Predict: is the mean of 4 exposures half as spread as one exposure?
(b) By hand (four decimals are enough): SD(X-bar_4) and SD(X-bar_10); by the CLT (no correction),
P(X-bar_10 >= 5) = 1 - Phi((5 - 4)/SD(X-bar_10)) (the table's z with two decimals is accepted). Then run
the cell.
(c) With code: the cell below makes the 50 means of 4 and the 20 means of 10 of the 200 sky exposures
(sample SD 1.9778); type their SDs, `means_of_four.std(ddof=1)` and `means_of_ten.std(ddof=1)` (four
decimals). These are numpy arrays: `.std()` alone divides by n, `.std(ddof=1)` divides by n - 1 as s does
(notebook 13 explains why).
(d) Interpret: what does stacking buy an astronomer? Why does the CLT value differ from the exact one
(printed once your answers are correct)?
""")

code(r"""
SKY_RATE = 4                                     # photons per exposure (the model)
FOUR, TEN = 4, GROUP                             # exposures averaged (GROUP = 10, Section 2)
SKY_LEVEL = 5                                    # P(X-bar_10 >= 5)
# numpy arrays: .std() divides by n; .std(ddof=1) divides by n - 1, as s does (notebook 13)
means_of_four = sky.reshape(-1, FOUR).mean(axis=1)
means_of_ten = sky.reshape(-1, TEN).mean(axis=1)
print(f"{len(sky)} sky exposures: sample SD {sky.std(ddof=1):.4f}; {len(means_of_four)} means of {FOUR}, "
      f"{len(means_of_ten)} means of {TEN}")
""")

code(r"""
my_sd_four = None               # SD(X-bar_4), model
my_sd_ten = None                # SD(X-bar_10), model
my_p_clt = None                 # P(X-bar_10 >= 5) by the CLT
my_sd_four_data = None          # SD of the means of four (data)
my_sd_ten_data = None           # SD of the means of ten (data)

_sky = sl.poisson(SKY_RATE)
_key = 1 - stats.norm.cdf((SKY_LEVEL - SKY_RATE) / (_sky.std() / np.sqrt(TEN)))
_one = [(_sky.std(), sl.MISTAKE_SD_FOR_SE)]                     # the SD of one exposure
_p_mistakes = [(1 - _key, sl.MISTAKE_COMPLEMENT),
               (1 - stats.norm.cdf((SKY_LEVEL - SKY_RATE) / _sky.std()), sl.MISTAKE_SD_FOR_SE)]
checks = [sl.check("Exercise 1, SD(X-bar_4)", my_sd_four, _sky.std() / np.sqrt(FOUR), atol=5e-5,
                   mistakes=_one),
          sl.check("Exercise 1, SD(X-bar_10)", my_sd_ten, _sky.std() / np.sqrt(TEN), atol=5e-5,
                   mistakes=_one),
          sl.check("Exercise 1, P(X-bar_10 >= 5)", my_p_clt, _key, atol=5e-4, mistakes=_p_mistakes),
          sl.check("Exercise 1, SD of the means of four", my_sd_four_data, means_of_four.std(ddof=1),
                   atol=5e-5, mistakes=[(means_of_four.std(), sl.MISTAKE_DIVISOR_N)]),
          sl.check("Exercise 1, SD of the means of ten", my_sd_ten_data, means_of_ten.std(ddof=1),
                   atol=5e-5, mistakes=[(means_of_ten.std(), sl.MISTAKE_DIVISOR_N)])]
if sl.solved(checks):
    _exact = sl.poisson(TEN * SKY_RATE).sf(TEN * SKY_LEVEL - 1)
    print(f"exact (the sum of {TEN} counts is Poisson): P(X-bar_{TEN} >= {SKY_LEVEL}) = {_exact:.4f}; "
          f"CLT {_key:.4f}")
""")

md(r"""
**Exercise 2 - Shafts in subgroups of 5 (mechanical design, generated data).** The turning process of
`shaft_diameters` gives diameters N(25.000, 0.010^2) mm; quality control measures subgroups of 5 shafts.
(a) Predict: is a subgroup mean above 25.008 mm as likely as one shaft above it?
(b) By hand: SD(X-bar_5) (six decimals); the z of 25.008 for the mean (four decimals); P(one shaft >
25.008) and P(X-bar_5 > 25.008) (four decimals; a probability read from the normal table, with z rounded
to two decimals, is accepted). The population is normal, so X-bar_5 is exactly normal: no CLT needed. Then
run the cell.
(c) With code: the cell below makes the 18 subgroup means of subgroups 1-18 (a numpy array); type their SD
(`subgroup_means.std(ddof=1)`, six decimals) and how many are above 25.008
(`(subgroup_means > LIMIT).sum()`).
(d) Interpret: why does a control chart (Session 28) plot subgroup means rather than single shafts?
""")

code(r"""
shafts = sl.load("shaft_diameters", show=False)
DIAMETER = "diameter [mm]"
""" + SHAFT_PROCESS_LINE + r"""
SUBGROUP = 5                                     # shafts per subgroup
LIMIT = 25.008                                   # mm
IN_CONTROL = 18                                  # subgroups 1-18 (the later ones are for notebooks 14-15)
subgroup_means = shafts[shafts["subgroup"] <= IN_CONTROL].groupby("subgroup")[DIAMETER].mean().to_numpy()
print(f"{len(subgroup_means)} subgroup means of {SUBGROUP} shafts (subgroups 1-{IN_CONTROL})")
""")

code(r"""
my_sd_mean = None               # SD(X-bar_5)
my_z_mean = None                # z of the limit for the mean
my_p_one = None                 # P(one shaft above the limit)
my_p_mean = None                # P(X-bar_5 above the limit)
my_sd_means_data = None         # SD of the 18 subgroup means
my_count_above = None           # subgroup means above the limit

_se = PROCESS_SD / np.sqrt(SUBGROUP)
_one_shaft = sl.normal(TARGET, PROCESS_SD).sf(LIMIT)
_mean_above = sl.normal(TARGET, _se).sf(LIMIT)
# z: atol 1e-4 accepts z computed from the six-decimal SD(X-bar_5)
checks = [sl.check("Exercise 2, SD(X-bar_5)", my_sd_mean, _se, atol=5e-7,
                   mistakes=[(PROCESS_SD, sl.MISTAKE_SD_FOR_SE)]),
          sl.check("Exercise 2, z", my_z_mean, (LIMIT - TARGET) / _se, atol=1e-4,
                   mistakes=[((LIMIT - TARGET) / PROCESS_SD, sl.MISTAKE_SD_FOR_SE)]),
          sl.check("Exercise 2, one shaft", my_p_one, _one_shaft, atol=5e-5,
                   mistakes=[(1 - _one_shaft, sl.MISTAKE_COMPLEMENT)]),
          sl.check("Exercise 2, subgroup mean", my_p_mean, _mean_above, atol=5e-4,
                   mistakes=[(_one_shaft, sl.MISTAKE_SD_FOR_SE), (1 - _mean_above, sl.MISTAKE_COMPLEMENT)]),
          sl.check("Exercise 2, SD of the means", my_sd_means_data, subgroup_means.std(ddof=1), atol=5e-6,
                   mistakes=[(subgroup_means.std(), sl.MISTAKE_DIVISOR_N)]),
          sl.check("Exercise 2, means above", my_count_above, int((subgroup_means > LIMIT).sum()))]
if sl.solved(checks):
    print("subgroup means above the limit:", np.round(subgroup_means[subgroup_means > LIMIT], 4))
""")

md(r"""
**Exercise 3 - A market share (economics; made up).** A brand has 40 % of a market; in a survey of 150
buyers, X of them choose it (X ~ Bin(150, 0.40)).
(a) Predict: is "50 or fewer" rare?
(b) By hand: E[X] and SD(X) (exact); P(X <= 50) with the continuity correction and without it (four
decimals; the table's z of each is accepted). Then run the cell.
(c) With code: the exact binomial P(X <= 50) with `sl.binomial(150, 0.40).cdf(50)` (four decimals);
`sl.normal_approximation(150, 0.40, b=50)` prints its steps once your answers are correct.
(d) Interpret: which approximation is closer to the exact value, and why does the half unit matter for a
count?
""")

code(r"""
BUYERS, SHARE = 150, 0.40
AT_MOST = 50                                     # P(X <= 50)
""")

code(r"""
my_mean_x = None                # E[X]
my_sd_x = None                  # SD(X)
my_p_with = None                # P(X <= 50) with the continuity correction
my_p_without = None             # P(X <= 50) without it
my_p_exact = None               # the exact binomial value

_with = sl.normal_approximation(BUYERS, SHARE, b=AT_MOST, show=False)
_without = sl.normal_approximation(BUYERS, SHARE, b=AT_MOST, correction=False, show=False)
_wrong_half = sl.normal_approximation(BUYERS, SHARE, b=AT_MOST - 1, show=False)     # 49.5: the wrong way
checks = [sl.check("Exercise 3, E[X]", my_mean_x, BUYERS * SHARE),
          sl.check("Exercise 3, SD(X)", my_sd_x, np.sqrt(BUYERS * SHARE * (1 - SHARE)),
                   mistakes=[(BUYERS * SHARE * (1 - SHARE), sl.MISTAKE_VAR_FOR_SD)]),
          sl.check("Exercise 3, with the correction", my_p_with, _with, atol=5e-4,
                   mistakes=[(_without, sl.MISTAKE_NO_CORRECTION), (_wrong_half, sl.MISTAKE_WRONG_HALF),
                             (1 - _with, sl.MISTAKE_COMPLEMENT)]),
          sl.check("Exercise 3, without the correction", my_p_without, _without, atol=5e-4,
                   mistakes=[(_with, sl.MISTAKE_WITH_CORRECTION), (1 - _without, sl.MISTAKE_COMPLEMENT)]),
          sl.check("Exercise 3, exact", my_p_exact, sl.binomial(BUYERS, SHARE).cdf(AT_MOST), atol=5e-5)]
if sl.solved(checks):
    sl.normal_approximation(BUYERS, SHARE, b=AT_MOST)
""")

md(r"""
**Exercise 4 - Extra (optional): fat tails average out (finance, real data).** EUR/USD daily log returns
have fat tails (notebook 11, Exercise 5). The cell below keeps the 417 complete weeks (2085 days, as
notebook 09) and their weekly sums of 5 days.
(a) Predict: do the weekly sums have fat tails as much as the days?
(b) By hand: the normal share beyond 2 SDs, 2 Phi(-2) (four decimals; `2 * stats.norm.cdf(-2)`). Then run
the cell.
(c) With code (four decimals): the share of the days more than 2 SDs from their mean,
`(abs(daily - daily.mean()) > 2 * daily.std()).mean()`, and the same for `weekly`.
(d) Interpret: what does the CLT say about sums of 5 days, and what does it not say?
""")

code(r"""
fx = sl.load("eurusd_daily", show=False)
WEEK_DAYS = 5
TAIL_SDS = 2                                     # beyond 2 SDs
iso = pd.to_datetime(fx["date"]).dt.isocalendar()
fx["week"] = (iso.year.astype(str) + "-" + iso.week.astype(str)).to_numpy()
complete = fx[fx.groupby("week")["week"].transform("size") == WEEK_DAYS]
daily = complete["log return [%]"]
weekly = complete.groupby("week")["log return [%]"].sum()
print(f"{len(daily)} days in {len(weekly)} complete weeks")
""")

code(r"""
my_normal_share = None          # 2 Phi(-2)
my_daily_share = None           # share of the days beyond 2 SDs
my_weekly_share = None          # share of the weekly sums beyond 2 SDs


def _beyond(x):
    return float((abs(x - x.mean()) > TAIL_SDS * x.std()).mean())


checks = [sl.check("Exercise 4, normal", my_normal_share, 2 * stats.norm.cdf(-TAIL_SDS), atol=5e-4),
          sl.check("Exercise 4, days", my_daily_share, _beyond(daily), atol=5e-4),
          sl.check("Exercise 4, weekly sums", my_weekly_share, _beyond(weekly), atol=5e-4)]
if sl.solved(checks):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    sl.normal_plot(axes[0], daily)
    axes[0].set_title("days")
    sl.normal_plot(axes[1], weekly)
    axes[1].set_title("weekly sums")
    plt.show()
""")

md(r"""
## Answers

<details><summary>Click to open (try first)</summary>

* Exercise 1: SD(X-bar_4) = 2/sqrt(4) = 1, exactly half of one exposure's SD 2 (sqrt(4) = 2); SD(X-bar_10)
  = 2/sqrt(10) = 0.6325; P(X-bar_10 >= 5) = 1 - Phi(1/0.6325) = 1 - Phi(1.5811) = 0.0569 (the table: z =
  1.58, 1 - 0.9429 = 0.0571); the data: 1.1184 and 0.7695 (the model's 1 and 0.6325). Stacking n
  exposures divides the noise by sqrt(n): a faint star stands out. The exact value is 0.0703: X-bar_10
  moves in steps of 0.1 photon and "X-bar >= 5" includes the step at 5, which the normal curve without a
  correction cuts in half.
* Exercise 2: SD(X-bar_5) = 0.010/sqrt(5) = 0.004472 mm; z = 0.008/0.004472 = 1.7889; one shaft: z = 0.8,
  P = 0.2119; the mean: P = 0.0368 (the table: z = 1.79, 0.0367); the data: the 18 means have SD 0.005088
  mm (the model's 0.004472) and 1 lies above 25.008. A shift of the process moves the mean of 5 shafts as
  much as one shaft, but the mean's spread is sqrt(5) times smaller: a shift shows sooner in a mean.
* Exercise 3: E[X] = 150 x 0.40 = 60, SD(X) = sqrt(150 x 0.40 x 0.60) = 6; with the correction z = (50.5 -
  60)/6 = -1.5833, P = 0.0567 (the table: z = -1.58, 0.0571); without it z = -1.6667, P = 0.0478 (the
  table: z = -1.67, 0.0475); exact 0.0555. The corrected value is closer: X <= 50 includes the whole bar
  of 50, which runs from 49.5 to 50.5. "50 or fewer" happens about once in 18 surveys: unusual, not rare.
* Exercise 4 (optional): normal 2 Phi(-2) = 0.0455; the days 0.0600, the weekly sums 0.0552. Sums of 5
  days are closer to normal (the CLT at work), but not normal: 5 is a small n for fat tails.
</details>
""")


# ================================================================================================
if __name__ == "__main__":
    NOTEBOOK.main()
