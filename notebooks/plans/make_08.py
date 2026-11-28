"""Build notebook 08, "Random variables, expectation, variance", from the cells below.

    python plans/make_08.py              # write and execute (outputs are stored)
    python plans/make_08.py --no-run     # write only

Run from the notebooks folder. Session 9 (Week 5). Data: EUR/USD (FRED, real); everything else is made up
and said so (a lottery, a star cluster, a warranty, clear nights, calls to a lifeboat station, a wind
turbine).
"""

from nbbuild import Builder, setup_code

NOTEBOOK = Builder("08_Random_Variables_Expectation.ipynb", __doc__)
md, code = NOTEBOOK.md, NOTEBOOK.code

md(r"""
# 08 - Random variables, expectation, variance

**MATH 205 - Statistics.** Lecture plan: Session 9 (Week 5).

**References.** Ross 4.1 (random variables), 4.2 (discrete and continuous: pmf, cdf, density), 4.4
(expectation), 4.5 (properties: E[g(X)], E[aX + b]), 4.6 (variance); Devore 3.1-3.3 (discrete: p(x),
F(x), E(X), V(X)), 4.1-4.2 (densities, E(X), V(X)). Free companions: OpenIntro Statistics, Section 3.4
(random variables); Grinstead and Snell, *Introduction to Probability*, Chapter 6. Data: `eurusd_daily`
(the EUR/USD exchange rate, Federal Reserve via FRED, real). The lottery, the star cluster and the
numbers of the exercises are **made up** for the course.

**What you will learn.**
1. A random variable attaches a number to each outcome. A discrete one has a pmf p(x) and a cdf F(x)
   that climbs in steps; a continuous one has a density f(x), and its cdf is an area.
2. E[X], E[g(X)], Var(X) = E[X^2] - (E[X])^2 and the SD, with units; E[aX + b] = a E[X] + b,
   Var(aX + b) = a^2 Var(X) and SD(aX + b) = |a| SD(X).
3. The expected value is the long-run average over many independent repetitions: a poor guide to one
   draw when the distribution is very skewed.

**Plan.** In class (Session 9, 10 minutes): run everything, Section 3 (the lottery table with
`sl.expectation`) and slider 5.1. At home (about 55 minutes): the rest, and Exercises 1-4 (about 10
minutes each). Exercise 5 is **Extra (optional)**, about 10 minutes more.
""")

md(r"""
## 1. Theory in brief

* A **random variable** X attaches a number to each outcome of an experiment (Ross 4.1). **Discrete**:
  it takes a list of values; its **pmf** is p(a) = P{X = a} (Devore: p(x)), the p(a) are >= 0 and add
  to 1. **Continuous**: it has a **density** f(x) >= 0 with total area 1, and P{a <= X <= b} is the area
  under f from a to b; for a continuous X, P(X = a) = 0.
* The **cdf** F(a) = P{X <= a} (both kinds). For any X, P(a < X <= b) = F(b) - F(a). A discrete cdf
  climbs in steps of p(x); a continuous one climbs smoothly, and f is its slope.
* **Expectation** (Ross 4.4): E[X] = sum of x p(x) (discrete), or the integral of x f(x) (continuous).
  It is in the units of X. Devore writes E(X) or mu.
* **E[g(X)]** = sum of g(x) p(x) (or the integral of g(x) f(x)): apply g to each value, then average with
  the same weights. In general E[g(X)] is not g(E[X]); it is when g is a straight line:
  **E[aX + b] = a E[X] + b** (Ross 4.5).
* **Variance** (Ross 4.6): Var(X) = E[(X - mu)^2] = **E[X^2] - (E[X])^2**, in units squared; the **SD**
  is its square root, SD(X), in the units of X. Devore writes V(X) and sigma. **Var(aX + b) = a^2
  Var(X)**: a shift b does not change the spread. Taking square roots, **SD(aX + b) = |a| SD(X)**: an SD
  is never negative, so SD(5 - 2X) = |-2| SD(X) = 2 SD(X).
* **Meaning:** E[X] is the long-run average of X over many independent repetitions (Session 17 makes
  this precise). One draw can be far from it.
""")

code(setup_code(8, "import math\nfrom scipy import integrate"))

md(r"""
## 2. The data first: up days in a week of EUR/USD

A trading week of EUR/USD has 5 days (when no holiday interrupts it). Let X = the number of days of the
week on which the euro rose against the dollar (a positive daily log return): X takes the values 0, 1,
..., 5. The cell keeps the **complete weeks** (5 trading days) of 2015-2024 and counts them by X. The
bars, divided by the number of weeks, are an **empirical pmf**; on the right, the **ecdf** (empirical cdf)
of all the daily returns: for each x, the share of the days with a return <= x. It is the cdf of the data,
and it climbs almost smoothly because a return can take almost any value. No number is asked yet.
""")

code(r"""
fx = sl.load("eurusd_daily")
WEEK_DAYS = 5                                   # trading days in a complete week
iso = pd.to_datetime(fx["date"]).dt.isocalendar()
fx["week"] = (iso.year.astype(str) + "-" + iso.week.astype(str)).to_numpy()
complete = fx[fx.groupby("week")["week"].transform("size") == WEEK_DAYS]
up_days = (complete["log return [%]"] > 0).groupby(complete["week"]).sum()   # X, one value per week
counts = up_days.value_counts().sort_index()
print(f"{len(up_days)} complete weeks; weeks with 0, 1, ..., 5 up days: {counts.tolist()}")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
axes[0].bar(counts.index, counts / len(up_days))
axes[0].set_xlabel("x = up days in the week")
axes[0].set_ylabel("share of the weeks")
axes[0].set_title("empirical pmf of X")
sl.ecdf(axes[1], fx["log return [%]"])
axes[1].set_title("ecdf of the daily returns")
plt.show()
""")

md(r"""
## 3. Worked example 1 (economics): a lottery ticket

A lottery draws 5 numbers of 40 (as notebook 05, Exercise 5). A ticket costs 2; it pays a prize for 3, 4
or 5 right numbers. The prizes are **made up**: 10, 500 and 400000. Let X = the prize of one ticket.

**By hand.** There are C(40, 5) = 658008 equally likely tickets. 3 right: C(5, 3) C(35, 2) = 10 x 595 =
5950 ways; 4 right: C(5, 4) C(35, 1) = 175; 5 right: 1. No prize: 658008 - 5950 - 175 - 1 = 651882
tickets. So:

| x | p(x) | F(x) | x p(x) | x^2 p(x) |
|---|---|---|---|---|
| 0 | 651882/658008 = 0.990690 | 0.990690 | 0 | 0 |
| 10 | 5950/658008 | 0.999733 | 0.0904 | 0.904 |
| 500 | 175/658008 | 0.999998 | 0.1330 | 66.49 |
| 400000 | 1/658008 | 1 | 0.60790 | 243158.0 |

E[X] = (5950 x 10 + 175 x 500 + 1 x 400000)/658008 = 547000/658008 = **0.83130** (the jackpot alone
contributes 0.60790). E[X^2] = 243225.53, Var(X) = E[X^2] - (E[X])^2 = 243224.84, **SD = 493.18**. The
net gain Y = X - 2: by the rule for aX + b, E[Y] = 0.83130 - 2 = **-1.16870** and SD(Y) = SD(X) = 493.18.
On average the lottery pays back 0.83130/2 = 0.41565 of the price.

`sl.expectation(values, probs)` prints the same table (more digits) and the moments; numpy checks them.
""")

code(r"""
BALLS, PICKED = 40, 5
PRICE = 2
PRIZES = {3: 10, 4: 500, 5: 400_000}           # right numbers -> prize (made up)
tickets = math.comb(BALLS, PICKED)
ways = {k: math.comb(PICKED, k) * math.comb(BALLS - PICKED, PICKED - k) for k in PRIZES}
no_prize = tickets - sum(ways.values())
values = [0] + list(PRIZES.values())
probs = [no_prize / tickets] + [ways[k] / tickets for k in PRIZES]
print(f"C(40, 5) = {tickets}; 3, 4, 5 right in {ways[3]}, {ways[4]}, {ways[5]} ways; no prize {no_prize}")
print(f"P(X = 0) = {no_prize}/{tickets} = {probs[0]:.6f}; F(0), F(10), F(500) = "
      + ", ".join(f"{F:.6f}" for F in np.cumsum(probs)[:3]))
lottery = sl.expectation(values, probs)
""")

code(r"""
total_prizes = sum(ways[k] * PRIZES[k] for k in PRIZES)
print(f"E[X] = {total_prizes}/{tickets} = {lottery.mean:.5f} (the jackpot alone: {PRIZES[5] / tickets:.5f})")
print(f"E[X^2] = {lottery.mean_square:.2f}; Var(X) = {lottery.var:.2f}; SD = {lottery.sd:.2f}")
print(f"net gain Y = X - {PRICE}: E[Y] = {lottery.mean - PRICE:.5f}, SD(Y) = {lottery.sd:.2f}")
print(f"pays back {lottery.mean / PRICE:.5f} of the price on average")
x, p = np.array(values, dtype=float), np.array(probs)
print("numpy check: E[X] =", round(float((x * p).sum()), 5), "| Var(X) =",
      round(float((x ** 2 * p).sum() - (x * p).sum() ** 2), 2))
assert np.isclose(lottery.mean, total_prizes / tickets)
""")

md(r"""
### 3.1 Worked example 2 (astronomy): distances in a star cluster

Stars spread evenly through a sphere of radius 1 (as notebook 02, Exercise 4): the share of the cluster
within radius r is the volume share r^3, so the distance R of a star from the centre has the cdf F(r) =
r^3 and the density f(r) = 3 r^2 on [0, 1].

**By hand.** P(0.5 < R <= 0.8) = F(0.8) - F(0.5) = 0.512 - 0.125 = 0.387. The median solves r^3 = 0.5:
0.5^(1/3) = **0.7937**. E[R] = integral of r 3 r^2 = 3/4 = 0.75; E[R^2] = integral of r^2 3 r^2 = 3/5 =
0.6; Var(R) = 0.6 - 0.75^2 = **0.0375**; SD **0.19365**. Most stars are far out: there is more volume there.

`sl.density_moments` prints the three integrals; `scipy.integrate.quad` checks them; a simulation (points
of the cube kept inside the ball, as notebook 02's quarter disc) shows the mean distance near 0.75.
""")

code(r"""
def star_density(r):
    return 3 * r ** 2


cluster = sl.density_moments(star_density, 0, 1, name="R")
print(f"P(0.5 < R <= 0.8) = 0.8^3 - 0.5^3 = {0.8 ** 3:.3f} - {0.5 ** 3:.3f} = {0.8 ** 3 - 0.5 ** 3:.3f}")
print(f"median 0.5^(1/3) = {0.5 ** (1 / 3):.4f}; E[R] = {cluster.mean:.2f}, "
      f"E[R^2] = {cluster.mean_square:.1f}, Var(R) = {cluster.var:.4f}, SD = {cluster.sd:.5f}")
print("quad:", round(integrate.quad(lambda r: r * star_density(r), 0, 1)[0], 6),
      round(integrate.quad(lambda r: r ** 2 * star_density(r), 0, 1)[0], 6))
POINTS = 100_000
cube = np.random.default_rng(SEED).uniform(-1, 1, size=(POINTS, 3))
distance = np.linalg.norm(cube, axis=1)
inside = distance[distance <= 1]
print(f"simulation: {inside.size} of {POINTS} points inside the ball; mean distance {inside.mean():.4f}")
assert np.isclose(cluster.var, 0.0375)
""")

md(r"""
## 4. The model and where it fails

**(a) One ticket is not the average.** The expected value is the average over MANY independent tickets.
For one ticket, the median net gain is -2 (it loses with probability 0.99069), and SD(Y) = 493.18 dwarfs
|E[Y]| = 1.17: the mean is pulled up by a jackpot that almost no buyer ever sees. "Expected" does not
mean "typical".

**(b) E[g(X)] is not g(E[X]).** For the cluster, R^3 is the share of the cluster's volume inside radius R,
and it is uniform on [0, 1]: E[R^3] = 0.5. But (E[R])^3 = 0.75^3 = 0.421875. Averaging and cubing do
not commute; only a straight line g(x) = a x + b does.
""")

code(r"""
print(f"P(Y = -2) = P(no prize) = {probs[0]:.5f}: the median net gain is {0 - PRICE}")
print(f"SD(Y) / |E[Y]| = {lottery.sd:.2f} / {abs(lottery.mean - PRICE):.2f}")
print(f"E[R^3] = integral of r^3 f(r) = {integrate.quad(lambda r: r ** 3 * star_density(r), 0, 1)[0]:.1f}; "
      f"(E[R])^3 = {cluster.mean ** 3:.6f}")
""")

md(r"""
## 5. Sliders

### 5.1 The jackpot

Before you move it: from which jackpot J is the expected net gain of a ticket positive? Would you then buy
one? (The other prizes stay 10 and 500.)
""")

code(r"""
JACKPOT_RANGE = (0, 2_000_000, 10_000)
DEFAULT_JACKPOT = PRIZES[5]
p_prize = np.array(probs)


def show_jackpot(jackpot=DEFAULT_JACKPOT):
    grid = np.linspace(JACKPOT_RANGE[0], JACKPOT_RANGE[1], 101)
    small = (ways[3] * PRIZES[3] + ways[4] * PRIZES[4]) / tickets      # the two small prizes
    prizes = np.array(values[:-1] + [jackpot], dtype=float)
    mean = float((prizes * p_prize).sum())
    sd = float(np.sqrt((prizes ** 2 * p_prize).sum() - mean ** 2))
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.plot(grid, small + grid / tickets - PRICE)
    ax.axhline(0, color="black", linewidth=1)
    ax.plot([jackpot], [mean - PRICE], "o", markersize=9)
    ax.set_xlabel("jackpot J")
    ax.set_ylabel("E[Y] = E[X] - 2")
    ax.set_title(f"J = {jackpot}: E[Y] = {mean - PRICE:.4f}, SD(Y) = {sd:.2f}")
    plt.show()


show_jackpot()
""")

code(r"""
interact(show_jackpot, jackpot=IntSlider(value=DEFAULT_JACKPOT, min=JACKPOT_RANGE[0], max=JACKPOT_RANGE[1],
                                         step=JACKPOT_RANGE[2], description="jackpot",
                                         continuous_update=False));
""")

md(r"""
*The static plot shows* J = 400000: E[Y] = -1.1687, SD(Y) = 493.18. Move J to the right: the line
crosses 0, and the SD keeps growing. (Answer: J > 1169016; even then a ticket loses 2 with probability
0.99069, and SD(Y) grows with J: a positive mean is no reason to expect a win.)

### 5.2 The area under the density

Before you move it: at which radius r are half of the cluster's stars inside?
""")

code(r"""
RADIUS_RANGE = (0.05, 1.0, 0.05)
DEFAULT_RADIUS = 0.5


def show_radius(r=DEFAULT_RADIUS):
    grid = np.linspace(0, 1, 201)
    part = np.linspace(0, r, 201)
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.plot(grid, star_density(grid))
    ax.fill_between(part, star_density(part), alpha=0.4, hatch="//")
    ax.set_xlabel("r (radius 1 = the edge of the cluster)")
    ax.set_ylabel("density f(r) = 3 r^2")
    ax.set_title(f"r = {r:.2f}: F(r) = r^3 = {r ** 3:.3f} of the stars are inside")
    plt.show()


show_radius()
""")

code(r"""
interact(show_radius, r=FloatSlider(value=DEFAULT_RADIUS, min=RADIUS_RANGE[0], max=RADIUS_RANGE[1],
                                    step=RADIUS_RANGE[2], description="r", continuous_update=False));
""")

md(r"""
*The static plot shows* r = 0.5: only 0.125 of the stars are inside. (Answer: 0.7937, not 0.5: P(R <=
0.5) = 0.125. The slider moves in steps of 0.05: between 0.75 (0.422) and 0.80 (0.512).)

## 6. Exercises

Each has four steps: (a) predict; (b) by hand, then check; (c) with code; (d) interpret. Each says how
many decimals are enough.

**Exercise 1 - Up days per week (finance, real data).** Use the counts printed in Section 2: of the 417
complete weeks, 21, 68, 136, 124, 55, 13 had 0, 1, ..., 5 up days.
(a) Predict: is E[X] above or below 2.5 (the value for a fair coin)?
(b) By hand (four decimals are enough): E[X] (the sum of x times the counts is 997), E[X^2] (the sum of
x^2 times the counts is 2933), Var(X) = E[X^2] - (E[X])^2 and the SD. Then run the cell.
(c) With code: `x` and `p` are defined in the cell below; `my_mean = (x * p).sum()` is one way;
`sl.expectation(x, p)` prints all of it (once your answers are correct).
(d) Interpret: what does E[X] mean for a trader's week? Why is it below 2.5 (notebook 06, Exercise 3)?
""")

code(r"""
x = counts.index.to_numpy()                     # 0, 1, ..., 5 up days
p = (counts / counts.sum()).to_numpy()          # the empirical pmf of Section 2
""")

code(r"""
my_mean = None                  # E[X]
my_mean_square = None           # E[X^2]
my_var = None                   # Var(X)
my_sd = None                    # SD(X)

_key = sl.expectation(x, p, show=False)
checks = [sl.check("Exercise 1, E[X]", my_mean, _key.mean, atol=5e-5),
          sl.check("Exercise 1, E[X^2]", my_mean_square, _key.mean_square, atol=5e-5),
          # Var(X): atol accepts E[X^2] - E[X]^2 typed from the four-decimal E[X^2] and E[X]
          sl.check("Exercise 1, Var(X)", my_var, _key.var, atol=2e-4),
          sl.check("Exercise 1, SD", my_sd, _key.sd, atol=1e-4)]
if sl.solved(checks):
    sl.expectation(x, p)
    print(f"the mean of the 417 counts: {up_days.mean():.4f}; their s^2 (n - 1): {up_days.var():.4f}")
""")

md(r"""
**Exercise 2 - An extended warranty (economics).** A shop sells a 3-year warranty on a washing machine
for 85. The repair cost C over the 3 years is 0, 150, 400 or 900 with probabilities 0.80, 0.12, 0.06,
0.02 (made up).
(a) Predict: is the mean repair cost per contract above the price 85?
(b) By hand (two decimals are enough): E[C] and SD(C); the shop's profit on one contract is 85 - C: its
mean and SD (use the rules for aX + b of Section 1). Then run the cell.
(c) With code: `sl.expectation(cost, prob_cost)` (printed once your answers are correct).
(d) Interpret: why does a seller of many contracts care about E[C], and one buyer about the 2 % chance
of 900?
""")

code(r"""
WARRANTY_PRICE = 85
cost = [0, 150, 400, 900]
prob_cost = [0.80, 0.12, 0.06, 0.02]
""")

code(r"""
my_mean_cost = None             # E[C]
my_sd_cost = None               # SD(C)
my_mean_profit = None           # E[85 - C]
my_sd_profit = None             # SD(85 - C)

_key = sl.expectation(cost, prob_cost, show=False)
checks = [sl.check("Exercise 2, E[C]", my_mean_cost, _key.mean, atol=5e-3),
          sl.check("Exercise 2, SD(C)", my_sd_cost, _key.sd, atol=5e-3),
          sl.check("Exercise 2, E[profit]", my_mean_profit, WARRANTY_PRICE - _key.mean, atol=5e-3),
          sl.check("Exercise 2, SD(profit)", my_sd_profit, _key.sd, atol=5e-3)]
if sl.solved(checks):
    sl.expectation(cost, prob_cost, name="C")
""")

md(r"""
**Exercise 3 - From a cdf to a pmf (astronomy).** An observatory plans runs of 4 nights. X = the number of
clear nights in a run has the cdf F(0), ..., F(4) = 0.04, 0.16, 0.43, 0.77, 1.00 (made up).
(a) Predict: are 2 or 3 clear nights more likely?
(b) By hand (exact values: type the number, such as 0.12, or the expression, such as 0.16 - 0.04): the
pmf p(0), ..., p(4) (the steps of F); P(X >= 2) = 1 - F(1); E[X]; the
median (the smallest x with F(x) >= 0.5); and P(1 < X <= 3) from F alone. Then run the cell.
(c) With code: `np.diff` of the cdf with a 0 in front gives the steps; `sl.expectation`.
(d) Interpret: why can P(1 < X <= 3) be read from F without the pmf?
""")

code(r"""
nights = np.arange(5)                           # 0, 1, ..., 4 clear nights
F_nights = np.array([0.04, 0.16, 0.43, 0.77, 1.00])
HALF = 0.5                                      # the median: the smallest x with F(x) >= 0.5
""")

code(r"""
my_pmf = None                   # the list p(0), ..., p(4), or np.diff(np.concatenate([[0], F_nights]))
my_two_or_more = None           # P(X >= 2)
my_mean_nights = None           # E[X]
my_median_nights = None         # the median
my_one_to_three = None          # P(1 < X <= 3)

_pmf = np.diff(np.concatenate([[0.0], F_nights]))
checks = [sl.check("Exercise 3, pmf", my_pmf, _pmf),
          sl.check("Exercise 3, P(X >= 2)", my_two_or_more, 1 - F_nights[1]),
          sl.check("Exercise 3, E[X]", my_mean_nights, (nights * _pmf).sum()),
          sl.check("Exercise 3, median", my_median_nights, nights[np.argmax(F_nights >= HALF)]),
          sl.check("Exercise 3, P(1 < X <= 3)", my_one_to_three, F_nights[3] - F_nights[1])]
if sl.solved(checks):
    sl.expectation(nights, _pmf)
""")

md(r"""
**Exercise 4 - Calls to a lifeboat station (search and rescue).** Calls come from points spread evenly
over a disc of radius 4 km around the station (made up). The distance R of a call has the density f(r) =
r/8 on [0, 4] (the area within r is the share (r/4)^2).
(a) Predict: is the mean distance 2 km, half the radius?
(b) By hand (four decimals are enough): P(R > 3) = 1 - (3/4)^2; E[R] = integral of r f(r); SD(R) (Var =
E[R^2] - (E[R])^2); the response time T = 2 + 1.5 R minutes: E[T] and SD(T). Then run the cell.
(c) With code: `sl.density_moments(call_density, 0, 4)`, with the density `call_density` of the cell
below (printed once your answers are correct).
(d) Interpret: why are most calls far out?
""")

code(r"""
DISC_RADIUS = 4.0                               # km
FAR = 3.0                                       # km: the calls beyond this distance
LAUNCH, MINUTES_PER_KM = 2.0, 1.5               # T = 2 + 1.5 R minutes


def call_density(r):
    return 2 * r / DISC_RADIUS ** 2             # = r / 8: the area within r is the share (r / 4)^2
""")

code(r"""
my_beyond_3 = None              # P(R > 3)
my_mean_r = None                # E[R]
my_sd_r = None                  # SD(R)
my_mean_t = None                # E[T]
my_sd_t = None                  # SD(T)

_key = sl.density_moments(call_density, 0, DISC_RADIUS, show=False)
checks = [sl.check("Exercise 4, P(R > 3)", my_beyond_3, 1 - (FAR / DISC_RADIUS) ** 2, atol=5e-5),
          sl.check("Exercise 4, E[R]", my_mean_r, _key.mean, atol=5e-5),
          sl.check("Exercise 4, SD(R)", my_sd_r, _key.sd, atol=5e-5),
          sl.check("Exercise 4, E[T]", my_mean_t, LAUNCH + MINUTES_PER_KM * _key.mean, atol=5e-5),
          # SD(T): atol accepts 1.5 x the four-decimal SD(R)
          sl.check("Exercise 4, SD(T)", my_sd_t, MINUTES_PER_KM * _key.sd, atol=1e-4)]
if sl.solved(checks):
    sl.density_moments(call_density, 0, DISC_RADIUS, name="R")
""")

md(r"""
**Exercise 5 - Extra (optional): wind power is not the power of the mean wind (mechanical design,
energy).** At a site the wind speed V is 4, 6, 8 or 10 m/s with probabilities 0.2, 0.4, 0.3, 0.1 (made
up). Below its rated speed (the maximum speed it is built for) a small turbine gives P = 0.25 V^3 kW.
(a) Predict: is E[P] the power at the mean wind, 0.25 (E[V])^3?
(b) By hand: E[V] (exact: type the number or the expression); 0.25 (E[V])^3 (three decimals are
enough); E[V^3] and E[P] = 0.25 E[V^3] (exact); the ratio E[P] / (0.25 (E[V])^3) (four decimals are
enough). Then run the cell.
(c) With code: `sl.expectation(v, prob_v, g=lambda v: 0.25 * v**3)` (printed once your answers are
correct).
(d) Interpret: what goes wrong when a wind farm is planned with the mean wind speed? Why (V^3 bends
upward)?
""")

code(r"""
POWER_COEFF = 0.25                              # kW per (m/s)^3
v = np.array([4, 6, 8, 10])                     # m/s
prob_v = np.array([0.2, 0.4, 0.3, 0.1])
""")

code(r"""
my_mean_v = None                # E[V]
my_power_at_mean = None         # 0.25 (E[V])^3
my_mean_v3 = None               # E[V^3]
my_mean_power = None            # E[P]
my_ratio = None                 # E[P] / (0.25 (E[V])^3)

_wind = sl.expectation(v, prob_v, show=False)
_cubed = sl.expectation(v, prob_v, g=lambda s: s ** 3, show=False)
checks = [sl.check("Exercise 5, E[V]", my_mean_v, _wind.mean, atol=5e-5),
          sl.check("Exercise 5, power at the mean wind", my_power_at_mean, POWER_COEFF * _wind.mean ** 3,
                   atol=5e-4),
          sl.check("Exercise 5, E[V^3]", my_mean_v3, _cubed.mean, atol=5e-5),
          sl.check("Exercise 5, E[P]", my_mean_power, POWER_COEFF * _cubed.mean, atol=5e-5),
          # the ratio: atol accepts E[P] divided by the three-decimal power at the mean wind
          sl.check("Exercise 5, ratio", my_ratio, _cubed.mean / _wind.mean ** 3, atol=1e-4)]
if sl.solved(checks):
    sl.expectation(v, prob_v, g=lambda s: POWER_COEFF * s ** 3, unit="kW", name="V")
""")

md(r"""
## Answers

<details><summary>Click to open (try first)</summary>

* Exercise 1: E[X] = 997/417 = 2.3909 (below 2.5); E[X^2] = 2933/417 = 7.0336; Var(X) = 1.3172; SD =
  1.1477. E[X] from the pmf of the data equals the mean of the 417 counts; Var(X) from that pmf equals the
  data variance with n in the denominator (1.3172), not s^2 with n - 1 (1.3204). On average the euro rose
  on about 2.4 days of 5: in the complete weeks of 2015-2024 it fell on more days (1074) than it rose
  (997); 14 days with a return of exactly 0 count as "not up". Of the gap 2.5 - 2.391 = 0.109, those
  days explain 7/417 = 0.017 (if up and down were equally likely, half of the 14 would have been up
  days), and the extra down days the rest, (1074 - 997)/2/417 = 0.092.
* Exercise 2: E[C] = 60 (below 85); E[C^2] = 28500, Var(C) = 24900, SD(C) = 157.80; the profit 85 - C
  has mean 25 and SD |-1| x 157.80 = 157.80. A seller of thousands of contracts earns about 25 per
  contract on average; one buyer pays 85 for nothing with probability 0.80, and in 2 % of the cases the
  contract saves a bill of 900.
* Exercise 3: the pmf is 0.04, 0.12, 0.27, 0.34, 0.23 (3 is more likely than 2); P(X >= 2) = 0.84; E[X] =
  2.60; the median is 3; P(1 < X <= 3) = F(3) - F(1) = 0.61 (exact). F(b) - F(a) adds the steps between
  a and b.
* Exercise 4: P(R > 3) = 0.4375; E[R] = 8/3 = 2.6667 km (not 2); SD(R) = 0.9428 km (Var = 8/9); E[T] = 6
  minutes, SD(T) = 1.5 x 0.9428 = 1.4142 minutes. There is more area far out: a ring at radius r has
  circumference 2 pi r.
* Exercise 5 (optional): E[V] = 6.6; 0.25 x 6.6^3 = 71.874 kW; E[V^3] = 352.8; E[P] = 88.2 kW; the ratio
  1.2271: the mean power is 23 % above the power of the mean wind. V^3 bends upward, so the strong winds add
  more than the weak ones take away: planning with the mean wind underestimates the energy.
</details>
""")


# ================================================================================================
if __name__ == "__main__":
    NOTEBOOK.main()
