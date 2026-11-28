"""Build notebook 02, "The calculus you need, checked numerically" (run-only), from the cells below.

    python plans/make_02.py              # write and execute (outputs are stored)
    python plans/make_02.py --no-run     # write only

Run from the notebooks folder. Session 2 (a toolkit session): the syllabus says that in Sessions 2-3
the notebooks only ask students to run cells and move sliders, so this notebook has NO answer cells:
the exercises are done on paper and checked by running a cell that prints the value.
"""

from nbbuild import Builder, setup_code

NOTEBOOK = Builder("02_Calculus_You_Need.ipynb", __doc__, run_only=True)
md, code = NOTEBOOK.md, NOTEBOOK.code

md(r"""
# 02 - The calculus you need, checked numerically

**MATH 205 - Statistics.** Lecture plan: Session 2. Run-only: you run cells and move sliders; nothing to type.

**References.** Statistics uses a little calculus over and over; this notebook shows each tool once,
checks it with the computer, and says where it returns. Ross 2.3.1-2.3.2 (sums: the sample mean and
variance), Ross 4.5 (the mean minimises the expected squared error), Ross 4.2 and Devore 4.1 (a density
integrates to 1), Ross 5.5 (the normal density). For the calculus itself: Boas, *Mathematical Methods in
the Physical Sciences*, 1.1 (geometric series), 1.13 (power series), 4.8 (maxima and minima), 5.2-5.4
(double integrals), 11.9 (the error function); or any calculus book (OpenStax *Calculus*, free).

**What you will learn.**
1. Read the sigma notation and check a sum with the computer.
2. See the derivative find the smallest sum of squares (the mean) and of distances (the median).
3. Recognise e^x and ln, the geometric and exponential series, and the integrals of densities
   (improper, Gaussian, one double integral) when they come back in the course.

**How to work.** Run everything first (the `>>` button). In each exercise: (a) predict on paper,
(b) compute by hand, then run the cell that prints the value, (c) run or move the slider, (d) write one
or two sentences of interpretation.

**Plan.** In class (Session 2, 10 minutes): run everything, Sections 3.1-3.2 and the slider 5.1. At home
(about 50 minutes): the rest, and Exercises 1-5 on paper.
""")

md(r"""
## 1. Theory in brief

* **Sums.** sum_{i=1}^{n} x_i = x_1 + x_2 + ... + x_n. The mean is x-bar = (1/n) sum x_i. Two facts used
  all term long: the deviations add to zero, sum (x_i - x-bar) = 0; and the **computing formula**
  sum (x_i - x-bar)^2 = sum x_i^2 - n x-bar^2 (Ross 2.3.2).
* **Minimum by the derivative.** S(c) = sum (x_i - c)^2 has S'(c) = -2 sum (x_i - c) = 0 at c = x-bar:
  the mean is the number closest to the data in squared distance. The sum of distances sum |x_i - c|
  is smallest at the median (for even n: anywhere between the two middle values).
* **e and ln.** e = lim (1 + 1/n)^n = 2.71828...; ln is the inverse of e^x, and e^(x + y) = e^x e^y;
  therefore ln(a b) = ln a + ln b:
  logarithms turn products into sums (log returns of a price add up).
* **Series.** Geometric: sum_{k>=0} r^k = 1/(1 - r) when |r| < 1 (and no limit otherwise).
  Exponential: sum_{k>=0} a^k / k! = e^a.
* **Densities.** A density f(t) >= 0 has total integral 1; P(a < T <= b) is the integral of f from a to
  b; the mean is the integral of t f(t). The Gaussian integral: the integral of e^(-z^2/2) over the
  whole line is sqrt(2 pi). The double integral of 1 (the uniform density on the unit square) over a
  region is the region's area, hence the probability that a uniform point lands in it.

You do not need to derive these facts: Section 3 checks each one with numbers.
""")

code(setup_code(2, "from scipy import integrate, optimize"))

md(r"""
## 2. The data first

Two numbers of a real series are used below: the EUR/USD exchange rate (US dollars for one euro, from
the Federal Reserve via FRED) on the first days of 2015. A picture first: the rate fell during that week.
""")

code(r"""
fx = sl.load("eurusd_daily")
week = fx[(fx["date"] >= "2015-01-02") & (fx["date"] <= "2015-01-09")]
fig, ax = plt.subplots(figsize=FIGURE_SIZE)
ax.plot(week["date"], week["rate [USD per EUR]"], "o-")
ax.set_xlabel("date (2015)")
ax.set_ylabel("rate [USD per EUR]")
ax.set_title("EUR/USD, 2 to 9 January 2015")
plt.show()
""")

md(r"""
## 3. Worked examples, step by step

### 3.1 Sums

By hand, for x = 2, 3, 4, 6, 10 (n = 5): sum x_i = 25, x-bar = 25/5 = 5; the deviations are -3, -2,
-1, 1, 5 and add to 0; their squares 9, 4, 1, 1, 25 add to **40**. The computing formula: sum x_i^2 =
4 + 9 + 16 + 36 + 100 = 165, and 165 - 5 x 5^2 = 165 - 125 = **40**, the same. The cell checks it.
""")

code(r"""
x = np.array([2, 3, 4, 6, 10])
n = x.size
print("sum x =", x.sum(), "| x-bar =", x.mean())
print("deviations:", x - x.mean(), "| their sum:", (x - x.mean()).sum())
print("sum of squared deviations:", ((x - x.mean()) ** 2).sum())
print("sum x^2 =", (x ** 2).sum(), "| sum x^2 - n x-bar^2 =", (x ** 2).sum() - n * x.mean() ** 2)
assert ((x - x.mean()) ** 2).sum() == (x ** 2).sum() - n * x.mean() ** 2
""")

md(r"""
### 3.2 A minimum found by the derivative

S(c) = sum (x_i - c)^2 = 40 + 5 (c - 5)^2 (expand the square around x-bar = 5): S(4) = S(6) = 45, and the
minimum is at c = 5, the mean. scipy's `optimize.minimize_scalar` searches numerically and agrees.
The sum of distances sum |x_i - c| is 11 at the median 4 and 12 at the mean 5: for distances, the
median wins.
""")

code(r"""
def S(c, data=x):
    # the sum of squared distances from c
    return ((data - c) ** 2).sum()


def D(c, data=x):
    # the sum of distances from c
    return np.abs(data - c).sum()


print("S(4) =", S(4), "| S(5) =", S(5), "| S(6) =", S(6))
print("minimum of S found by scipy at c =", round(optimize.minimize_scalar(S).x, 4))
print("sum |x - 4| =", D(4), "(the median) | sum |x - 5| =", D(5), "(the mean)")
""")

md(r"""
### 3.3 e, ln, and log returns (finance)

(1 + 1/n)^n is 2.59374 at n = 10, 2.70481 at 100, 2.71692 at 1000, approaching e = 2.71828. A rate of
5% a year compounded monthly gives (1 + 0.05/12)^12 = 1.051162; compounded continuously, e^0.05 =
1.051271.

The **log return** of a day is 100 ln(rate / rate of the day before), in per cent. Because
ln(a b) = ln a + ln b, the five log returns of 5-9 January 2015 add up to the log return of the whole
week: their sum is -1.5518 %, and 100 ln(1.1830 / 1.2015) = -1.5517 % (the 0.0001 is the rounding of the
stored returns to four decimals).
""")

code(r"""
for n_steps in (10, 100, 1000):
    print(f"(1 + 1/{n_steps})^{n_steps} = {(1 + 1 / n_steps) ** n_steps:.5f}")
print(f"e = {np.e:.5f}")
RATE = 0.05                     # 5% a year
MONTHS = 12
print(f"monthly: {(1 + RATE / MONTHS) ** MONTHS:.6f} | continuous: e^0.05 = {np.exp(RATE):.6f}")

five = fx[(fx["date"] >= "2015-01-05") & (fx["date"] <= "2015-01-09")]
first = fx.loc[fx["date"] == "2015-01-02", "rate [USD per EUR]"].iloc[0]
last = fx.loc[fx["date"] == "2015-01-09", "rate [USD per EUR]"].iloc[0]
print(f"sum of the 5 log returns: {five['log return [%]'].sum():.4f} %")
print(f"100 ln({last:.4f} / {first:.4f}) = {100 * np.log(last / first):.4f} %")
""")

md(r"""
### 3.4 Two series

Geometric, r = 0.5: 1 + 0.5 + 0.25 + ... + 0.5^9 = 1.998047, close to 1/(1 - 0.5) = 2. Exponential,
a = 3: sum of 3^k / k! for k = 0 ... 10 is 20.0797, close to e^3 = 20.0855.
""")

code(r"""
import math

R, TERMS = 0.5, 10
print(f"sum of 0.5^k, k = 0..9: {sum(R ** k for k in range(TERMS)):.6f} | 1/(1 - r) = {1 / (1 - R):g}")
A = 3
print(f"sum of 3^k/k!, k = 0..10: {sum(A ** k / math.factorial(k) for k in range(TERMS + 1)):.4f} "
      f"| e^3 = {np.exp(A):.4f}")
""")

md(r"""
### 3.5 Integrals of densities

**A lifetime (mechanical design).** A component fails at a random time T (hours) with the density
f(t) = lambda e^(-lambda t), t >= 0, lambda = 0.0005 per hour. Its integral is 1; P(T <= 1000 h) =
1 - e^(-0.5) = 0.39347; its mean, the integral of t f(t), is 1/lambda = 2000 h. `integrate.quad`
computes each integral numerically (the infinite upper limit is allowed: an improper integral).

**The Gaussian integral.** The integral of e^(-z^2/2) over the whole line is sqrt(2 pi) = 2.50663, so
e^(-z^2/2) / sqrt(2 pi) is a density: the standard normal (Session 13). Its area between -1 and 1 is
0.68269, between -2 and 2 0.95450, between -3 and 3 0.99730 (they return in Session 5).

**A double integral.** The quarter of the unit disc (x, y >= 0, x^2 + y^2 <= 1) inside the unit square
has area pi/4 = 0.785398 (`integrate.dblquad`): the probability that a point dropped uniformly on the
square lands in it, a preview of simulation (Session 3).
""")

code(r"""
LAMBDA = 0.0005                 # per hour
MISSION = 1000                  # hours


def f(t):
    return LAMBDA * np.exp(-LAMBDA * t)


print(f"integral of f from 0 to infinity: {integrate.quad(f, 0, np.inf)[0]:.6f}")
print(f"P(T <= 1000 h) = {integrate.quad(f, 0, MISSION)[0]:.5f} | 1 - e^(-0.5) = {1 - np.exp(-0.5):.5f}")
print(f"mean = {integrate.quad(lambda t: t * f(t), 0, np.inf)[0]:.1f} h")

gauss = integrate.quad(lambda z: np.exp(-z * z / 2), -np.inf, np.inf)[0]
print(f"Gaussian integral {gauss:.5f} | sqrt(2 pi) = {np.sqrt(2 * np.pi):.5f}")
for k in (1, 2, 3):
    area = integrate.quad(lambda z: np.exp(-z * z / 2), -k, k)[0] / np.sqrt(2 * np.pi)
    print(f"area of the standard normal between -{k} and {k}: {area:.5f}")
quarter = integrate.dblquad(lambda y, x_: 1.0, 0, 1, 0, lambda x_: np.sqrt(1 - x_ * x_))[0]
print(f"quarter disc: {quarter:.6f} | pi/4 = {np.pi / 4:.6f}")
""")

md(r"""
## 4. The model and where it fails

* **The geometric series needs |r| < 1.** At r = 1 every term is 1 and the partial sums grow without
  end; above 1 they grow faster. Close to 1 they converge, but slowly. The slider in 5.3 goes up to
  r = 1.2: watch the curve stop levelling off.
* **A numerical integral cut too early.** Integrating the standard normal only from -3 to 3 misses
  0.27 % of the area (1 - 0.99730): small, but exactly the part that matters for rare events (Session 5
  shows financial returns with more than four times that share beyond 3 standard deviations).
""")

code(r"""
missed = 1 - (2 * stats.norm.cdf(3) - 1)
print(f"area beyond -3 and 3: {sl.PERCENT * missed:.2f} %")
""")

md(r"""
## 5. Sliders

### 5.1 Where is each minimum?

Before you move it: as c goes from 2 to 10, where is S(c) smallest, and where is the sum of
distances smallest? Are they at the same place?
""")

code(r"""
C_RANGE = (2.0, 10.0, 0.25)                 # minimum, maximum, step
DEFAULT_C = 4.0
GRID = np.linspace(C_RANGE[0], C_RANGE[1], 200)


def show_minimum(c=DEFAULT_C, data=x):
    # S(c) and the sum of distances, with the chosen c marked
    fig, (left, right) = plt.subplots(1, 2, figsize=FIGURE_SIZE)
    left.plot(GRID, [S(g, data) for g in GRID])
    left.plot(c, S(c, data), "o")
    left.set_title(f"S({c:g}) = {S(c, data):g}")
    left.set_xlabel("c")
    right.plot(GRID, [D(g, data) for g in GRID])
    right.plot(c, D(c, data), "o")
    right.set_title(f"sum of distances at {c:g}: {D(c, data):g}")
    right.set_xlabel("c")
    plt.tight_layout()
    plt.show()


show_minimum()
""")

code(r"""
interact(show_minimum, c=FloatSlider(value=DEFAULT_C, min=C_RANGE[0], max=C_RANGE[1], step=C_RANGE[2],
                                     description="c", continuous_update=False));
""")

md(r"""
*The static plot shows* c = 4: S(4) = 45 on the left (the bottom of the parabola is at 5) and the sum
of distances 11 on the right, which is its smallest value (the median). (Answer: S is smallest at the
mean 5, the distances at the median 4: not the same place.)

### 5.2 Does (1 + 1/n)^n pass 3?
""")

code(r"""
N_RANGE = (1, 200, 1)
DEFAULT_N = 10


def show_e(n_steps=DEFAULT_N):
    steps = np.arange(1, N_RANGE[1] + 1)
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.plot(steps, (1 + 1 / steps) ** steps, "-")
    ax.plot(n_steps, (1 + 1 / n_steps) ** n_steps, "o")
    ax.axhline(np.e, linestyle="--", color="black", label="e")
    ax.set_xlabel("n")
    ax.set_ylabel("(1 + 1/n)^n")
    ax.set_title(f"n = {n_steps}: {(1 + 1 / n_steps) ** n_steps:.5f}")
    ax.legend()
    plt.show()


show_e()
""")

code(r"""
interact(show_e, n_steps=IntSlider(value=DEFAULT_N, min=N_RANGE[0], max=N_RANGE[1], step=N_RANGE[2],
                                   description="n", continuous_update=False));
""")

md(r"""
*The static plot shows* n = 10: 2.59374, below the dashed line of e. (Answer: no; it grows towards e =
2.71828 and never passes it.)

### 5.3 What happens at r = 1?
""")

code(r"""
R_RANGE = (0.1, 1.2, 0.05)
DEFAULT_R = 0.5
PARTIAL_TERMS = 100                         # enough to see the slow convergence near r = 1
SUM_AXIS_TOP = 40.0                         # the partial sums above this run off the top of the plot


def show_geometric(r=DEFAULT_R):
    k = np.arange(PARTIAL_TERMS)
    partial = np.cumsum(r ** k)
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.plot(k, partial, "o-", markersize=2, label="partial sums")
    if r < 1:
        ax.axhline(1 / (1 - r), linestyle="--", color="black", label=f"1/(1 - r) = {1 / (1 - r):.4g}")
    ax.set_ylim(0, SUM_AXIS_TOP)
    ax.set_xlabel("number of terms - 1")
    ax.set_ylabel("sum of r^k")
    ax.set_title(f"r = {r:.2f}: the sum of the first {PARTIAL_TERMS} terms is {partial[-1]:.4g}")
    ax.legend()
    plt.show()


show_geometric()
""")

code(r"""
interact(show_geometric, r=FloatSlider(value=DEFAULT_R, min=R_RANGE[0], max=R_RANGE[1], step=R_RANGE[2],
                                       description="r", continuous_update=False));
""")

md(r"""
*The static plot shows* r = 0.5: the partial sums level off at 2. (Answer: at r = 1 there is no dashed
limit: the partial sums grow by 1 each term, without end. Just below 1 the sums do converge, but slowly:
at r = 0.95 the 100 terms shown reach 19.88 of the limit 20, while 30 terms reach only 15.71.)

### 5.4 How wide for 99 %?
""")

code(r"""
A_RANGE = (0.1, 3.5, 0.05)
DEFAULT_A = 1.0
Z = np.linspace(-4, 4, 400)


def show_area(a=DEFAULT_A):
    area = 2 * stats.norm.cdf(a) - 1
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.plot(Z, stats.norm.pdf(Z))
    inside = Z[np.abs(Z) <= a]
    ax.fill_between(inside, stats.norm.pdf(inside), alpha=0.4)
    ax.set_title(f"area between -{a:.2f} and {a:.2f}: {area:.5f}")
    ax.set_xlabel("z")
    ax.set_ylabel("density")
    plt.show()


show_area()
""")

code(r"""
interact(show_area, a=FloatSlider(value=DEFAULT_A, min=A_RANGE[0], max=A_RANGE[1], step=A_RANGE[2],
                                  description="a", continuous_update=False));
""")

md(r"""
*The static plot shows* a = 1: the area 0.68269. (Answer: 0.99 is passed between a = 2.55 and 2.60;
Session 13 gives the exact value.)

## 6. Exercises

Each exercise has four steps: (a) predict, (b) by hand, (c) run a cell or move a slider, (d) interpret.

**Exercise 1 - Sums.** The data are y = 1, 4, 4, 7.
(a) Predict: what is the sum of the deviations y_i - y-bar? (b) By hand: the sum, the mean, the sum of
squared deviations, the sum of squares, and the computing formula (the sum of squares minus n times the
mean squared). Then run the cell. (c) Run it. (d) Why do the two ways of computing the sum of squared
deviations agree?
""")

code(r"""
y = np.array([1, 4, 4, 7])
print("sum:", y.sum(), "| mean:", y.mean(), "| sum of squared deviations:", ((y - y.mean()) ** 2).sum())
print("sum of squares:", (y ** 2).sum(),
      "| sum of squares - n mean^2:", (y ** 2).sum() - y.size * y.mean() ** 2)
""")

md(r"""
**Exercise 2 - A minimum.** For the same y, S(c) = sum (y_i - c)^2.
(a) Predict: where is S(c) smallest? (b) By hand: S(6) (hint: expand the square around the mean you
found in Exercise 1, as in Section 3.2), and the sum of distances sum |y_i - 4|. Then run the cell. (c) Move
c on the slider under it (the same pictures as 5.1,
for these y). (d) Here the median and the mean coincide: why?
""")

code(r"""
print("S(6) =", S(6, y), "| sum |y - 4| =", D(4, y), "| mean:", y.mean(), "| median:", np.median(y))
interact(lambda c: show_minimum(c, y),
         c=FloatSlider(value=DEFAULT_C, min=C_RANGE[0], max=C_RANGE[1], step=C_RANGE[2], description="c",
                       continuous_update=False));
""")

md(r"""
**Exercise 3 - A geometric series (quality).** An inspection pass finds a hidden flaw with probability
p = 0.3, independently of the other passes.
(a) Predict: is the flaw found within 5 passes more often than not? (b) By hand: P(found within 5) =
1 - 0.7^5. Then run the cell. (c) The cell adds the probabilities 0.7^(k-1) x 0.3 of "found at pass k"
for 200 terms: what do they add up to? (d) The mean number of passes is 1/p: what is it, and what does
it mean for an inspector? (Session 11 proves it.)
""")

code(r"""
P_FIND = 0.3
PASSES = 5
k = np.arange(1, 201)
found_at = (1 - P_FIND) ** (k - 1) * P_FIND
print(f"P(found within {PASSES}) = {1 - (1 - P_FIND) ** PASSES:.5f}")
print(f"sum of the 200 probabilities: {found_at.sum():.9f}")
print(f"mean number of passes: sum of k P(k) = {np.sum(k * found_at):.4f} | 1/p = {1 / P_FIND:.4f}")
""")

md(r"""
**Exercise 4 - A density (astronomy).** Stars spread evenly through a sphere of radius 1: the distance
R of a star from the centre has the density f(r) = 3 r^2 on 0 <= r <= 1.
(a) Predict: is P(R <= 0.5) about 1/2? (b) By hand: the integral of 3 r^2 from 0 to 0.5, and the mean,
the integral of r x 3 r^2 from 0 to 1 (an antiderivative of r^n is r^(n+1) / (n + 1): so the integral
of 3 r^2 from 0 to b is b^3). Then run the cell. (c) It uses `integrate.quad`. (d) Why does
"half the radius" hold only 1/8 of the stars?
""")

code(r"""
print(f"total: {integrate.quad(lambda r: 3 * r ** 2, 0, 1)[0]:.6f}")
print(f"P(R <= 0.5) = {integrate.quad(lambda r: 3 * r ** 2, 0, 0.5)[0]:.6f}")
print(f"mean distance: {integrate.quad(lambda r: 3 * r ** 3, 0, 1)[0]:.6f}")
""")

md(r"""
**Exercise 5 - A Gaussian area.** (a) Predict: is the area of the standard normal between -1.5 and 1.5
between 0.68 and 0.95? (b) Nothing by hand. (c) Set the slider of 5.4 to a = 1.50 and read
the area; the cell below prints it too. (d) Where will this number return? (The empirical rule,
Session 5.)
""")

code(r"""
print(f"area between -1.5 and 1.5: {2 * stats.norm.cdf(1.5) - 1:.5f}")
""")

md(r"""
## Answers

<details><summary>Click to open (try first)</summary>

* Exercise 1: sum 16; mean 4; sum of squared deviations 18; sum of squares 82; 82 - 4 x 4^2 = 18. They
  agree because sum (y_i - y-bar)^2 = sum y_i^2 - n y-bar^2 is an identity (expand the square).
* Exercise 2: smallest at c = 4 (the mean); S(c) = 18 + 4 (c - 4)^2, so S(6) = 34; sum |y_i - 4| = 6.
  The data are symmetric
  around 4, so the median is the mean.
* Exercise 3: 0.83193 (yes, more often than not); the probabilities add to 1; the mean is 1/0.3 =
  3.3333 passes.
* Exercise 4: P(R <= 0.5) = 0.125 = 1/8; the mean distance is 0.75; the total is 1. The inner half of
  the radius is a ball of 1/8 of the volume.
* Exercise 5: 0.86639, between 0.68 and 0.95.
</details>
""")


# ================================================================================================
if __name__ == "__main__":
    NOTEBOOK.main()
