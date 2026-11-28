"""Build notebook 09, "Sums of random variables and error propagation", from the cells below.

    python plans/make_09.py              # write and execute (outputs are stored)
    python plans/make_09.py --no-run     # write only

Run from the notebooks folder. Session 10 (Week 5). Data: stock_and_market and pendulum_lab (generated for
the course, models stated), EUR/USD (FRED, real). The two funds, the observatories, the rod and the
stack of parts are made up and said so. Operator C's late stop (pendulum_lab) is stated, never asked for.
"""

from nbbuild import Builder, setup_code

NOTEBOOK = Builder("09_Sums_Error_Propagation.ipynb", __doc__)
md, code = NOTEBOOK.md, NOTEBOOK.code

md(r"""
# 09 - Sums of random variables and error propagation

**MATH 205 - Statistics.** Lecture plan: Session 10 (Week 5).

**References.** Ross 4.3 (jointly distributed random variables; 4.3.1 independent random variables),
4.5.1 (the expected value of a sum), 4.7 (covariance, the variance of a sum, Corr(X, Y)); Devore 5.1
(joint pmf, marginals), 5.2 (covariance and correlation), 5.5 (linear combinations). Error propagation is
a section of neither: M.L. Boas, *Mathematical Methods in the Physical Sciences*, 3rd ed., Section 15.10
(standard errors of a function of measured quantities, by partial derivatives), for the physicist's view;
Devore's supplementary exercises after 4.6 and 5.5 use the same first-order formula. Free companions:
OpenIntro Statistics, Section 3.4.4 (linear combinations); Grinstead and Snell, Chapter 6.

Data: `stock_and_market` (daily returns of a market index and two stocks, **generated for the course**,
model stated: not data of any real stock), `pendulum_lab` (generated, notebook 01), `eurusd_daily` (FRED,
real). The two funds and the numbers of Exercises 1, 3 and 4 are **made up**.

**What you will learn.**
1. A joint pmf, its marginals, and independence checked cell by cell.
2. E[X + Y] = E[X] + E[Y] always; Cov(X, Y) = E[XY] - E[X] E[Y]; Corr(X, Y); Var(aX + bY) = a^2 Var(X) +
   b^2 Var(Y) + 2ab Cov(X, Y).
3. Independent X and Y have Cov = 0; Cov = 0 does NOT make them independent.
4. Propagation of measurement errors: Var(h(X_1, ..., X_n)) is about the sum of (dh/dx_i)^2 sigma_i^2
   for independent, small errors; random errors shrink by averaging, systematic ones do not.

**Plan.** In class (Session 10, 10 minutes): run everything, Section 3 (the two funds with
`sl.joint_moments`) and slider 5.1. At home (about 55 minutes): the rest, and Exercises 1-4 (about 10
minutes each). Extra (optional), not needed for the exercises: Section 3.1 (iv), Section 4(b), slider
5.2 and Exercise 5 (about 25 minutes more).
""")

md(r"""
## 1. Theory in brief

* **Joint pmf** (Ross 4.3; Devore 5.1): p(x_i, y_j) = P{X = x_i, Y = y_j}, a table that adds to 1. Its
  row sums are the **marginal** pmf of X, p_X(x_i); its column sums the marginal of Y, p_Y(y_j).
* **Independent** X and Y: p(x, y) = p_X(x) p_Y(y) in **every** cell (Ross 4.3.1). One cell that differs
  is enough to say "not independent". (Not to be confused with "mutually exclusive" events, which cannot
  happen together: notebook 06.)
* **Sums:** E[X + Y] = E[X] + E[Y], always, independent or not (Ross 4.5.1). More generally E[aX + bY +
  c] = a E[X] + b E[Y] + c.
* **Covariance** Cov(X, Y) = E[(X - mu_X)(Y - mu_Y)] = **E[XY] - E[X] E[Y]**; **correlation** Corr(X, Y) =
  Cov(X, Y) / (SD(X) SD(Y)), between -1 and 1 (Ross 4.7; Devore 5.2 writes rho_X,Y).
* **Variance of a linear combination** (Ross 4.7; Devore 5.5): Var(aX + bY) = a^2 Var(X) + b^2 Var(Y) +
  **2ab Cov(X, Y)**; for many variables, the squares a_i^2 sigma_i^2 plus 2 a_i a_j Cov(X_i, X_j) for each
  pair. Independent: the covariances are 0 and **variances add** (SDs do not). The mean of n independent
  measurements with the same sigma has variance n sigma^2 / n^2 = sigma^2 / n.
* **Independent => Cov = 0; Cov = 0 does not => independent** (Section 4 shows a case).
* **Propagation of error** (Boas 15.10): a quantity h(x_1, ..., x_n) is computed from measurements, each
  with a small, independent, random error of SD sigma_i. Two ideas give its SD.
  * **The derivative with respect to one input** (a *partial derivative*, dh/dx_i): change ONE input a
    little, hold the others fixed, and see how fast h changes. Example: the pendulum's g = c L / T10^2
    (c = 400 pi^2 is a constant, T10 the time of 10 swings). With T10 held fixed, g is the number c / T10^2
    times L, a straight line in L: dg/dL = c / T10^2 = g / L. With L held fixed, g = c L T10^(-2), and the
    derivative of T10^(-2) is -2 T10^(-3) (the power rule: x^n has derivative n x^(n-1), here x = T10 and
    n = -2): dg/dT10 = -2 c L T10^(-3) = -2 g / T10.
  * **The straight-line (first-order) approximation:** near the measured values, an error e_i in x_i
    changes h by about (dh/dx_i) e_i, the slope times the step (h is replaced by its tangent line). So the
    error of h is about the sum of the (dh/dx_i) e_i, a linear combination of independent errors, and
    by the rule above **Var(h) is about the sum of (dh/dx_i)^2 sigma_i^2**. Each term says how much one
    measurement contributes (Section 3.1 works the numbers).
  * A **systematic** error (the same offset in every measurement) is not in this formula and does not
    shrink by averaging.
""")

code(setup_code(9))

md(r"""
## 2. The data first

Left: the daily returns of two stocks A and B on the same 500 days (`stock_and_market`, generated: both
follow the market). The cloud tilts upward: on days when A rises, B tends to rise. Right: the pendulum
laboratory of notebook 01; each operator timed 10 swings twice at each of 8 lengths, giving 24 pairs of
repeated timings. Plotted: the second timing against the first. No number is asked yet.
""")

code(r"""
stocks = sl.load("stock_and_market")
pend = sl.load("pendulum_lab", show=False)
T10 = "period of 10 swings [s]"
pairs = pend.groupby(["operator", "length [m]"], sort=False)[T10].agg(["first", "last"])

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
sl.scatter(axes[0], stocks["stock A return [%]"], stocks["stock B return [%]"])
axes[0].set_title("500 days: stock B against stock A")
axes[1].plot(pairs["first"], pairs["last"], "o", fillstyle="none")
axes[1].plot([9, 23], [9, 23], "--", color="black", linewidth=1)
axes[1].set_xlabel("first timing of 10 swings [s]")
axes[1].set_ylabel("second timing [s]")
axes[1].set_title(f"{len(pairs)} pairs of repeated timings")
plt.show()
""")

md(r"""
## 3. Worked example 1 (finance): two funds

The monthly returns [%] of two funds (made up): A takes -4, 2 or 8, B takes -2, 1 or 4, with the joint
pmf (rows A, columns B). A **portfolio** is a mix of the two funds: P = 0.5 A + 0.5 B puts half of the
money in each.

| p(a, b) | b = -2 | b = 1 | b = 4 | p_A |
|---|---|---|---|---|
| a = -4 | 0.10 | 0.05 | 0.05 | 0.20 |
| a = 2 | 0.05 | 0.30 | 0.15 | 0.50 |
| a = 8 | 0.05 | 0.10 | 0.15 | 0.30 |
| p_B | 0.20 | 0.45 | 0.35 | 1 |

**By hand.** Marginals A: 0.20, 0.50, 0.30; B: 0.20, 0.45, 0.35. E[A] = -0.8 + 1.0 + 2.4 = 2.6; E[A^2] =
3.2 + 2.0 + 19.2 = 24.4; Var(A) = 24.4 - 2.6^2 = 17.64; SD(A) = 4.2. E[B] = 1.45; E[B^2] = 6.85; Var(B) =
4.7475; SD(B) = 2.1789. E[AB] = sum of a b p(a, b) = 6.2; **Cov = 6.2 - 2.6 x 1.45 = 2.43; Corr = 2.43 /
(4.2 x 2.1789) = 0.2655**. Not independent: p(-4, -2) = 0.10 but p_A(-4) p_B(-2) = 0.20 x 0.20 = 0.04.

**The 50/50 portfolio** P = 0.5 A + 0.5 B. By the rules: E[P] = 0.5 x 2.6 + 0.5 x 1.45 = 2.025; Var(P) =
0.25 x 17.64 + 0.25 x 4.7475 + 2 x 0.25 x 2.43 = 6.811875; **SD = 2.6100**. Directly from the 9 cells, P
takes the values -3, -1.5, 0, 1.5, 3, 4.5, 6 with probabilities 0.10, 0.05, 0.10, 0.30, 0.20, 0.10, 0.15,
and gives the same mean and variance. With the covariance ignored, the SD would be 2.3658: too small.
""")

code(r"""
fund_a = [-4, 2, 8]                             # monthly return of fund A [%]
fund_b = [-2, 1, 4]                             # of fund B [%]
joint = [[0.10, 0.05, 0.05],
         [0.05, 0.30, 0.15],
         [0.05, 0.10, 0.15]]                    # rows A, columns B
funds = sl.joint_moments(joint, fund_a, fund_b)
print(f"Var(B) = {funds.var_y:.4f}, SD(B) = {np.sqrt(funds.var_y):.4f}; Cov = {funds.cov:.2f}, "
      f"Corr = {funds.corr:.4f}")
""")

code(r"""
WEIGHTS = [0.5, 0.5]
half = sl.combination(WEIGHTS, [funds.mean_x, funds.mean_y], [np.sqrt(funds.var_x), np.sqrt(funds.var_y)],
                      corr=funds.corr)
print(f"by the rules: E = {half.mean:.3f}, Var = {half.var:.6f}, SD = {half.sd:.4f}")

direct = {}                                     # the pmf of P = 0.5 A + 0.5 B, cell by cell
for i, a in enumerate(fund_a):
    for j, b in enumerate(fund_b):
        value = WEIGHTS[0] * a + WEIGHTS[1] * b
        direct[value] = direct.get(value, 0.0) + joint[i][j]
values_p = sorted(direct)
print("P takes", values_p, "with probabilities", [round(direct[v], 2) for v in values_p])
check_p = sl.expectation(values_p, [direct[v] for v in values_p], show=False)
print(f"directly: E = {check_p.mean:.3f}, Var = {check_p.var:.6f}")
without = sl.combination(WEIGHTS, [funds.mean_x, funds.mean_y], [np.sqrt(funds.var_x), np.sqrt(funds.var_y)],
                         show=False)
print(f"with the covariance ignored: SD = {without.sd:.4f}")
assert np.isclose(check_p.var, half.var)
""")

md(r"""
### 3.1 Worked example 2 (physics): g from the pendulum, with its error

**(i) The timing error, from the repeats.** Two timings by one operator at one length differ by D = T1 -
T2. If the two are independent with the same SD sigma, Var(D) = sigma^2 + sigma^2 = 2 sigma^2 (and a
constant delay of the operator cancels in D). The SD of the 24 differences, s_D, divided by sqrt(2) gives
the timing error: **0.1088 s** (the generator's value is 0.10 s: notebook 01).

**(ii) One trial.** Trial 13 (operator A, L = 1.10 m, 20.96 s for 10 swings): T = 2.096 s, g = 4 pi^2 L /
T^2 = **9.8848 m/s^2**.

**(iii) Propagation.** The length is read on a tape to sigma_L = 0.001 m (an assumption of the lab sheet:
the generated lengths are exact). With T10 = the time of 10 swings, g = 4 pi^2 L / (T10/10)^2, so (Section
1) dg/dL = g/L and dg/dT10 = -2 g/T10. The terms: (g/L) sigma_L = 9.8848/1.10 x 0.001 = 0.0090, and (2 g/T10)
sigma_T = 2 x 9.8848/20.96 x 0.1088 = 0.1026. **sigma_g = sqrt(0.0090^2 + 0.1026^2) = 0.1030 m/s^2**;
the length term is 0.0076 of the variance: the stopwatch dominates.

**(iv) Extra reading (optional; not needed for the exercises): two timings averaged.** A's two timings at 1.10
m (20.96 and 21.17; mean 21.065 s) give g = 9.7865; the mean of two independent timings has variance sigma^2/2
(Section 1, a linear combination), so sigma_g = 0.0720. (Session 17 returns to averages.)

`sl.propagate` prints the partial derivatives and the terms; `sl.propagate_mc` checks them by simulation.
""")

code(r"""
SWINGS = 10
LENGTH_SD = 0.001                               # m: the tape (an assumption of the lab sheet)
differences = pairs["first"] - pairs["last"]
timing_sd = differences.std() / np.sqrt(2)      # s_D / sqrt(2)
print(f"{len(differences)} differences: s_D = {differences.std():.4f} s; timing SD = s_D / sqrt(2) = "
      f"{timing_sd:.4f} s")
TRIAL = 13                                      # the trial worked by hand
trial = pend[pend["trial"] == TRIAL].iloc[0]
L, t10 = trial["length [m]"], trial[T10]
print(f"trial {TRIAL}: operator {trial['operator']}, L = {L:.2f} m, {t10:.2f} s for 10 swings")


def g_from(length, ten_swings):
    return 4 * np.pi ** 2 * length / (ten_swings / SWINGS) ** 2


print(f"g = 4 pi^2 L / T^2 = {g_from(L, t10):.4f} m/s^2")
g_error = sl.propagate(g_from, [L, t10], [LENGTH_SD, timing_sd], names=["L", "T10"])
terms = np.sqrt(g_error.terms)
print(f"terms: (g/L) sigma_L = {terms[0]:.4f}, (2g/T10) sigma_T = {terms[1]:.4f}; sigma_g = "
      f"{g_error.sd:.4f}; "
      f"length share {g_error.terms[0] / g_error.terms.sum():.4f}")
sl.propagate_mc(g_from, [L, t10], [LENGTH_SD, timing_sd], seed=SEED);
""")

code(r"""
a_110 = pend[(pend["operator"] == "A") & np.isclose(pend["length [m]"], L)][T10].to_numpy()
mean_two = a_110.mean()
two = sl.propagate(g_from, [L, mean_two], [LENGTH_SD, timing_sd / np.sqrt(2)], names=["L", "mean T10"],
                   show=False)
print(f"A at 1.10 m: {a_110.tolist()}, mean {mean_two:.3f} s; g = {two.value:.4f}, sigma_g = {two.sd:.4f}")
""")

md(r"""
## 4. The model and where it fails

**(a) Cov = 0 without independence.** X uniform on -1, 0, 1 and Y = X^2. Then E[X] = 0 and E[XY] = E[X^3]
= 0, so Cov(X, Y) = 0, although Y is a function of X: knowing X = 1 tells that Y = 1. The cell checks it
cell by cell. Covariance measures only a straight-line tendency.

**(b) Extra reading (optional; not needed for the exercises): a systematic error (operator C).** The
generator of `pendulum_lab` gives operator C a late stop of
0.12 s on every timing of 10 swings (stated in the catalog: `sl.source("pendulum_lab")`). At 1.10 m
(model T10 = 21.040 s) a time 0.12 s too long biases g by about -2 g x 0.12/21.040 = -0.112 m/s^2: the
size of one timing's random error, and **averaging does not remove it**. Do the data show it? On the
operator means of 16 timings each, C - A = 0.0475 s and C - B = 0.1006 s, while A - B = 0.0531 s,
although neither A nor B has a delay. The SD of a difference of two such means is sqrt(2 sigma^2 / 16) =
0.0385 s with the estimated sigma (0.0354 s with the generator's 0.10 s). In SDs of 0.0354 s, C - A is
about 1.3 and C - B about 2.8 (in SDs of 0.0385 s: about 1.2 and 2.6); and A - B, with no delay at
all, is already about 1.5 (the cell prints two decimals, from the unrounded values). So a real delay
can hide in chance; deciding needs more timings or a test (Session 22).
""")

code(r"""
square = sl.joint_moments([[0, 1 / 3], [1 / 3, 0], [0, 1 / 3]], [-1, 0, 1], [0, 1])

G_MODEL, DELAY_C, TIMING_SD_MODEL = 9.81, 0.12, 0.10        # the generator's values (catalog)
TIMINGS_PER_OPERATOR = 16
t10_model = SWINGS * 2 * np.pi * np.sqrt(L / G_MODEL)
print(f"model T10 at 1.10 m = {t10_model:.3f} s; bias of g from C's delay = "
      f"{-2 * G_MODEL * DELAY_C / t10_model:.3f} m/s^2")
means = pend.groupby("operator")[T10].mean()
print(f"A - B = {means['A'] - means['B']:.4f} s, C - A = {means['C'] - means['A']:.4f} s, "
      f"C - B = {means['C'] - means['B']:.4f} s")
sd_estimated = np.sqrt(2 * timing_sd ** 2 / TIMINGS_PER_OPERATOR)
sd_model = np.sqrt(2 * TIMING_SD_MODEL ** 2 / TIMINGS_PER_OPERATOR)
MODEL_LABEL = f"{TIMING_SD_MODEL:.2f} s"
print(f"SD of a difference of two means: {sd_estimated:.4f} s (estimated sigma), "
      f"{sd_model:.4f} s ({MODEL_LABEL})")
for sd_used, which in ((sd_model, MODEL_LABEL), (sd_estimated, "estimated sigma")):
    print(f"in SDs of {sd_used:.4f} s ({which}): C - A = {(means['C'] - means['A']) / sd_used:.2f}, C - B = "
          f"{(means['C'] - means['B']) / sd_used:.2f}, A - B = {(means['A'] - means['B']) / sd_used:.2f}")
""")

md(r"""
## 5. Sliders

### 5.1 The weight of fund A

Before you move it: which mix w A + (1 - w) B of the two funds has the smallest SD? Is that SD below both
funds' SDs?
""")

code(r"""
WEIGHT_RANGE = (0.0, 1.0, 0.01)
DEFAULT_WEIGHT = 0.5
sd_a, sd_b = np.sqrt(funds.var_x), np.sqrt(funds.var_y)


def portfolio_sd(w):
    return np.sqrt(w ** 2 * funds.var_x + (1 - w) ** 2 * funds.var_y + 2 * w * (1 - w) * funds.cov)


def show_weight(w=DEFAULT_WEIGHT):
    grid = np.linspace(0, 1, 201)
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.plot(grid, portfolio_sd(grid))
    ax.plot([w], [portfolio_sd(w)], "o", markersize=9)
    ax.axhline(sd_b, linestyle="--", color="C2", label=f"SD(B) = {sd_b:.4f}")
    ax.set_xlabel("weight w of fund A")
    ax.set_ylabel("SD of w A + (1 - w) B [%]")
    ax.set_title(f"w = {w:.2f}: SD = {portfolio_sd(w):.4f} (SD(A) = {sd_a:.1f})")
    ax.legend()
    plt.show()


show_weight()
""")

code(r"""
interact(show_weight, w=FloatSlider(value=DEFAULT_WEIGHT, min=WEIGHT_RANGE[0], max=WEIGHT_RANGE[1],
                                    step=WEIGHT_RANGE[2], description="w", continuous_update=False));
""")

md(r"""
*The static plot shows* w = 0.5: SD 2.6100. Move w toward 0. (Answer: w = 0.1322 gives the smallest SD,
2.1074, below SD(B) = 2.1789 and SD(A) = 4.2: mixing two funds that are not perfectly correlated lowers the
spread. The formula: w = (Var(B) - Cov) / (Var(A) + Var(B) - 2 Cov).)

### 5.2 Extra (optional): averaging n timings at 1.10 m

Before you move it: how many timings must be averaged to make the random part of g's error smaller than
0.03 m/s^2? Does averaging remove operator C's bias?
""")

code(r"""
N_RANGE = (1, 30, 1)
DEFAULT_N = 1
RANDOM_TARGET = 0.03                            # m/s^2
bias_c = -2 * G_MODEL * DELAY_C / t10_model


def show_timings(n=DEFAULT_N):
    counts = np.arange(N_RANGE[0], N_RANGE[1] + 1)
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.plot(counts, terms[1] / np.sqrt(counts), "o-", markersize=3,
            label=f"random part: {terms[1]:.4f} / sqrt(n)")
    ax.axhline(abs(bias_c), color="C3", label=f"size of C's bias: {abs(bias_c):.3f} (whatever n)")
    ax.axhline(RANDOM_TARGET, linestyle=":", color="black", label=f"target {RANDOM_TARGET}")
    ax.plot([n], [terms[1] / np.sqrt(n)], "s", markersize=9)
    ax.set_xlabel("n timings averaged")
    ax.set_ylabel("size of the error of g [m/s^2]")
    ax.set_title(f"n = {n}: random part {terms[1] / np.sqrt(n):.4f}; size of the bias {abs(bias_c):.3f}")
    ax.legend()
    plt.show()


show_timings()
""")

code(r"""
interact(show_timings, n=IntSlider(value=DEFAULT_N, min=N_RANGE[0], max=N_RANGE[1], step=N_RANGE[2],
                                   description="n", continuous_update=False));
""")

md(r"""
*The static plot shows* n = 1: the random part 0.1026 is about as large as C's bias 0.112. (Answer: 12
timings (11 give 0.0309, 12 give 0.0296); no: the bias -0.112 stays whatever n. The variance of a mean
of n independent timings is sigma^2/n by Section 1; Session 17 studies averages.)

## 6. Exercises

Each has four steps: (a) predict; (b) by hand, then check; (c) with code; (d) interpret. Each says how
many decimals are enough.

**Exercise 1 - Two observatories (astronomy).** Two observatories are 50 km apart. X = 1 if the first site
is clear tonight, else 0; Y the same for the second. The joint pmf (made up), rows X and columns Y, as in
the cell below:

| p(x, y) | y = 0 | y = 1 |
|---|---|---|
| x = 0 | 0.30 | 0.10 |
| x = 1 | 0.15 | 0.45 |

(a) Predict: is the weather at the two sites independent?
(b) By hand (four decimals are enough): E[X], E[Y], Cov(X, Y), Corr(X, Y); N = X + Y (the clear sites):
E[N] and Var(N); P(at least one clear). Then run the cell.
(c) With code: `sl.joint_moments(sites, [0, 1], [0, 1])` (printed once your answers are correct); and type
whether X and Y are independent: `my_independent = "yes"` or `"no"`.
(d) Interpret: what does a second site 50 km away buy, against a site whose weather is independent?
""")

code(r"""
sites = [[0.30, 0.10],                          # rows X = 0, 1; columns Y = 0, 1
         [0.15, 0.45]]
""")

code(r"""
my_mean_x = None                # E[X]
my_mean_y = None                # E[Y]
my_cov = None                   # Cov(X, Y)
my_corr = None                  # Corr(X, Y)
my_mean_n = None                # E[N], N = X + Y
my_var_n = None                 # Var(N)
my_at_least_one = None          # P(at least one site clear)
my_independent = None           # "yes" or "no", in quotes

_key = sl.joint_moments(sites, [0, 1], [0, 1], show=False)
checks = [sl.check("Exercise 1, E[X]", my_mean_x, _key.mean_x, atol=5e-5),
          sl.check("Exercise 1, E[Y]", my_mean_y, _key.mean_y, atol=5e-5),
          sl.check("Exercise 1, Cov", my_cov, _key.cov, atol=5e-5),
          sl.check("Exercise 1, Corr", my_corr, _key.corr, atol=5e-5),
          sl.check("Exercise 1, E[N]", my_mean_n, _key.mean_x + _key.mean_y, atol=5e-5),
          sl.check("Exercise 1, Var(N)", my_var_n, _key.var_x + _key.var_y + 2 * _key.cov, atol=5e-5),
          sl.check("Exercise 1, at least one", my_at_least_one, 1 - sites[0][0], atol=5e-5),
          sl.check_choice("Exercise 1, independent", my_independent, "yes" if _key.independent else "no",
                          ["yes", "no"])]
if sl.solved(checks):
    sl.joint_moments(sites, [0, 1], [0, 1])
    print(f"if independent: Var(N) = {_key.var_x + _key.var_y:.4f}, P(at least one) = "
          f"{1 - (1 - _key.mean_x) * (1 - _key.mean_y):.2f}")
""")

md(r"""
**Exercise 2 - Weekly returns as sums (finance, real data).** A week's log return is the sum of its 5
daily log returns. The cell below keeps the complete weeks (as notebook 08) and prints the SD of their
daily returns.
(a) Predict: is the SD of a week's return 5 times the daily SD?
(b) By hand (four decimals are enough): from the printed daily SD, the weekly SD if the 5 days were
independent with that SD. Then run the cell.
(c) With code: the weekly sums with `complete.groupby("week")["log return [%]"].sum()` and their SD
(`.std()`); and the correlation of each day's return with the next day's (the lag-1 correlation):
`np.corrcoef(r[:-1], r[1:])[0, 1]` with `r` the daily returns of all 2498 days (three decimals are
enough).
(d) Interpret: what does a correlation near 0 mean for the variance of a sum?
""")

code(r"""
fx = sl.load("eurusd_daily", show=False)
WEEK_DAYS = 5
iso = pd.to_datetime(fx["date"]).dt.isocalendar()
fx["week"] = (iso.year.astype(str) + "-" + iso.week.astype(str)).to_numpy()
complete = fx[fx.groupby("week")["week"].transform("size") == WEEK_DAYS]
r = fx["log return [%]"].to_numpy()             # all 2498 daily returns, in order
print(f"{complete['week'].nunique()} complete weeks; SD of their daily returns: "
      f"{complete['log return [%]'].std():.4f} %")
""")

code(r"""
my_weekly_model = None          # the weekly SD if the 5 days are independent
my_weekly_data = None           # the SD of the 417 weekly sums
my_lag1 = None                  # the lag-1 correlation of the daily returns

_model = np.sqrt(WEEK_DAYS) * complete["log return [%]"].std()
_data = complete.groupby("week")["log return [%]"].sum().std()
_lag1 = np.corrcoef(r[:-1], r[1:])[0, 1]
checks = [sl.check("Exercise 2, weekly SD (model)", my_weekly_model, _model, atol=1e-4),
          sl.check("Exercise 2, weekly SD (data)", my_weekly_data, _data, atol=5e-5),
          sl.check("Exercise 2, lag-1 correlation", my_lag1, _lag1, atol=5e-4)]
if sl.solved(checks):
    print(f"model {_model:.4f}, data {_data:.4f}, lag-1 correlation {_lag1:.3f}")
""")

md(r"""
**Exercise 3 - Stress in a rod (mechanical design).** A rod of diameter d = 10.00 mm (SD 0.05 mm, a
caliper) carries a force F = 12000 N (SD 150 N, a load cell); the measurements are independent (made up).
The stress is sigma = F / (pi d^2 / 4) = 4F/(pi d^2), in N/mm^2 = MPa.
(a) Predict: which measurement matters more, the force or the diameter?
(b) By hand: the stress (two decimals are enough). The **relative SD** of a quantity is its SD divided by
its value (the force: 150/12000 = 0.0125, that is 1.25 %). For a product of powers the relative SDs add
in squares: the relative terms are 150/12000 = 0.0125 (force) and 2 x 0.05/10 = 0.01 (diameter, squared
in the formula); the relative SD of the stress = sqrt(0.0125^2 + 0.01^2) (four decimals); the SD in MPa,
the relative SD times the stress (three decimals); the share of the variance due to the force (two
decimals). Then run the cell.
(c) With code: `sl.propagate(stress, [12000, 10.0], [150, 0.05])` and `sl.propagate_mc` (printed once your
answers are correct).
(d) Interpret: which instrument would you improve first?
""")

code(r"""
FORCE, FORCE_SD = 12000.0, 150.0                # N
DIAMETER, DIAMETER_SD = 10.00, 0.05             # mm
MC_SEED = SEED + 3                              # the simulation of this exercise: its own random numbers


def stress(force, diameter):
    return 4 * force / (np.pi * diameter ** 2)  # MPa
""")

code(r"""
my_stress = None                # the stress [MPa]
my_relative_sd = None           # the relative SD
my_stress_sd = None             # the SD [MPa]
my_force_share = None           # the share of the variance due to the force

_key = sl.propagate(stress, [FORCE, DIAMETER], [FORCE_SD, DIAMETER_SD], show=False)
checks = [sl.check("Exercise 3, stress", my_stress, _key.value, atol=5e-3),
          sl.check("Exercise 3, relative SD", my_relative_sd, _key.sd / _key.value, atol=5e-5),
          # the SD: atol accepts the four-decimal relative SD times the two-decimal stress
          sl.check("Exercise 3, SD", my_stress_sd, _key.sd, atol=2e-3),
          sl.check("Exercise 3, force share", my_force_share, _key.terms[0] / _key.terms.sum(), atol=5e-3)]
if sl.solved(checks):
    sl.propagate(stress, [FORCE, DIAMETER], [FORCE_SD, DIAMETER_SD])
    sl.propagate_mc(stress, [FORCE, DIAMETER], [FORCE_SD, DIAMETER_SD], seed=MC_SEED)
""")

md(r"""
**Exercise 4 - A tolerance stack (mechanical design).** Three parts of 40.00, 25.00 and 15.00 mm (SDs
0.03, 0.02, 0.02 mm) sit in a housing of 80.20 mm (SD 0.04 mm), all independent (made up). The gap is G =
H - (L1 + L2 + L3).
(a) Predict: do the SDs add?
(b) By hand (four decimals are enough): E[G], Var(G) and SD(G); then Chebyshev's bound (notebook 04) on
P(G <= 0): G <= 0 means G is at least 0.20 below its mean, so P(G <= 0) <= Var(G) / 0.20^2. Then run the
cell.
(c) With code: `sl.combination([1, -1, -1, -1], means, sds)` (printed once your answers are correct).
(d) Interpret: a "worst case" of 3 SDs per part (an engineer's safety rule) adds up to
3 x (0.04 + 0.03 + 0.02 + 0.02) = 0.33 > 0.20; the statistical SD is much smaller. Why do SDs add in
squares? (The normal model of Session 14 will sharpen the bound.)
""")

code(r"""
stack_means = [80.20, 40.00, 25.00, 15.00]      # housing, then the three parts [mm]
stack_sds = [0.04, 0.03, 0.02, 0.02]
STACK_WEIGHTS = [1, -1, -1, -1]                 # G = H - (L1 + L2 + L3)
""")

code(r"""
my_mean_gap = None              # E[G]
my_var_gap = None               # Var(G)
my_sd_gap = None                # SD(G)
my_bound = None                 # Chebyshev's bound on P(G <= 0)

_key = sl.combination(STACK_WEIGHTS, stack_means, stack_sds, show=False)
checks = [sl.check("Exercise 4, E[G]", my_mean_gap, _key.mean, atol=5e-5),
          sl.check("Exercise 4, Var(G)", my_var_gap, _key.var, atol=5e-5),
          sl.check("Exercise 4, SD(G)", my_sd_gap, _key.sd, atol=5e-5),
          # the bound: atol accepts the four-decimal SD(G), squared, over E[G]^2
          sl.check("Exercise 4, bound", my_bound, _key.var / _key.mean ** 2, atol=2e-4)]
if sl.solved(checks):
    sl.combination(STACK_WEIGHTS, stack_means, stack_sds)
""")

md(r"""
**Exercise 5 - Extra (optional): two stocks (finance, generated data).** The cell below prints the means,
the SDs and the covariance of the 500 daily returns of stocks A and B (Section 2).
(a) Predict: will a 50/50 portfolio of A and B be less risky (a smaller SD) than B alone?
(b) By hand (four decimals are enough; your value from the printed numbers is accepted): the SD of
0.5 A + 0.5 B by the formula of Section 1. Then run the cell.
(c) With code: `my_sd_formula = np.sqrt(0.25 * a.var() + 0.25 * b.var() + 0.5 * cov)`; the SD of the
column `0.5 * a + 0.5 * b` (`.std()`); and the weight of A with the smallest SD, (Var(B) - Cov) / (Var(A) +
Var(B) - 2 Cov), with the data's values: in Python, Var(A) is `a.var()`, Var(B) is `b.var()` and Cov is
`cov`.
(d) Interpret: why does the formula give the column's SD exactly? What does the generating model say
(its values are in the Answers)?
""")

code(r"""
a = stocks["stock A return [%]"]
b = stocks["stock B return [%]"]
cov = a.cov(b)                                  # the sample covariance (n - 1)
print(f"means {a.mean():.4f} and {b.mean():.4f} %; SDs {a.std():.4f} and {b.std():.4f} %; "
      f"Cov {cov:.4f}; Corr {a.corr(b):.4f}")
""")

code(r"""
my_sd_formula = None            # the 50/50 SD by the formula
my_sd_column = None             # the SD of the column 0.5 a + 0.5 b
my_best_weight = None           # the weight of A with the smallest SD

_half = 0.5 * a + 0.5 * b
_best = (b.var() - cov) / (a.var() + b.var() - 2 * cov)
checks = [sl.check("Exercise 5, formula", my_sd_formula, _half.std(), atol=2e-4),
          sl.check("Exercise 5, column", my_sd_column, _half.std(), atol=5e-5),
          sl.check("Exercise 5, best weight", my_best_weight, _best, atol=5e-5)]
if sl.solved(checks):
    best_sd = np.sqrt(_best ** 2 * a.var() + (1 - _best) ** 2 * b.var() + 2 * _best * (1 - _best) * cov)
    print(f"50/50: mean {_half.mean():.4f} %, SD {_half.std():.4f} %; best weight {_best:.4f}, "
          f"SD {best_sd:.4f} %")
""")

md(r"""
## Answers

<details><summary>Click to open (try first)</summary>

* Exercise 1: E[X] = 0.60, E[Y] = 0.55; Cov = 0.45 - 0.60 x 0.55 = 0.12; Corr = 0.12 / sqrt(0.24 x
  0.2475) = 0.4924; E[N] = 1.15; Var(N) = 0.24 + 0.2475 + 2 x 0.12 = 0.7275; P(at least one clear) = 1 -
  0.30 = 0.70. Not independent (p(1, 1) = 0.45, not 0.60 x 0.55 = 0.33). With an independent second site:
  Var(N) 0.4875 and P(at least one clear) 0.82. A site 50 km away often shares the weather: it buys less
  than an independent one.
* Exercise 2: sqrt(5) x 0.5009 = 1.1200 (accepted from 1.11999 to 1.12005); the data give 1.1150; the
  lag-1 correlation is 0.016. With correlations near 0 the variances of the days add (to within about
  1 %), and the SD grows like sqrt(5), not 5.
* Exercise 3: 152.79 MPa; relative SD 0.0160; SD 2.446 MPa (0.0160 x 152.79 is accepted); the force gives
  0.61 of the variance. Improve the load cell first.
* Exercise 4: E[G] = 0.20 mm; Var(G) = 0.0016 + 0.0009 + 0.0004 + 0.0004 = 0.0033; SD(G) = 0.0574 mm;
  P(G <= 0) is at most 0.0033/0.04 = 0.0825 (Chebyshev; 0.0574^2/0.04 is accepted). Independent errors
  rarely all go the same way: variances add, so the SD of a sum grows like a square root.
* Exercise 5 (optional; generated data): SD(A) 1.9232, SD(B) 1.3385, Cov 0.7055, Corr 0.2741; the
  50/50 SD is 1.3135 (yes, below B's 1.3385), its mean 0.0739 %; the best weight 0.2663, with SD 1.2258.
  The sample variance of a linear combination obeys the same rule with the sample covariance, exactly.
  The model: SD(A) 1.9209, SD(B) 1.3416, Cov 0.72, best weight 0.2667.
</details>
""")


# ================================================================================================
if __name__ == "__main__":
    NOTEBOOK.main()
