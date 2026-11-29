"""Build notebook 17, "Correlation", from the cells below.

    python plans/make_17.py              # write and execute (outputs are stored)
    python plans/make_17.py --no-run     # write only

Run from the notebooks folder. Session 25 (Quiz 5 at the end): the sample correlation r, its test of rho = 0,
a stock's beta, correlation and causation. Data: stock_and_market (generated for the course, model stated),
us_unemployment_inflation and eurusd_daily (FRED, real). The pump and the steel bars are made up.
"""

from nbbuild import Builder, setup_code

NOTEBOOK = Builder("17_Correlation.ipynb", __doc__)
md, code = NOTEBOOK.md, NOTEBOOK.code

md(r"""
# 17 - Correlation

**MATH 205 - Statistics.** Lecture plan: Session 25, Week 13. Homework 10 due, Homework 11 posted; **Quiz 5**
at the end of the session.

**References.** Ross 2.6 (the sample correlation), 9.5 (r^2 = R^2); Devore 12.5 (the correlation and its
test). Free companion: OpenIntro Statistics, Section 8.1.

Data: `stock_and_market` (**generated for the course**, model stated: not returns of any real stock),
`us_unemployment_inflation` and `eurusd_daily` (FRED, real). The cooling pump of Section 3 and the steel bars
of Exercise 1 are **made up**.

**What you will learn.**
1. r = Sxy/sqrt(Sxx Syy) measures LINEAR association, between -1 and 1, without units; r^2 = R^2 of
   notebook 16.
2. The test of rho = 0: t = r sqrt(n - 2)/sqrt(1 - r^2) on n - 2 degrees of freedom (the slope's t of 16).
3. A stock's beta = r s_y/s_x is the slope of its returns on the market's.
4. Correlation is not causation: a lurking variable, a relation that changes with time, dependent pairs.

**Taught here before use.** "correlation coefficient", "linear association", "lurking variable", "beta of a
stock": Section 1; `sl.correlation`: Section 3; `sl.correlation_test`: Section 4; `pd.Series.shift`
(Exercise 4, one comment).

**Plan.** Session 25, in class (10 minutes): run everything, worked example 2 (Section 4, a stock's beta)
and slider 7.1; at home: the rest and Exercises 1-3, about 39 minutes (59 for the weakest student).
Exercise 4 is Extra (optional): E4 optional, 5 more (8 for the weakest).
""")

md(r"""
## 1. Theory in brief

* **The correlation coefficient** (Ross 2.6; Devore 12.5) of n pairs:
  **r = Sxy / sqrt(Sxx Syy)**, with Sxx, Syy, Sxy of notebook 16. It lies between -1 and 1 and has no
  unit; r > 0: y tends to grow with x; r = +-1: every point on a line. It measures **linear association**
  only (a curve can have r = 0, Section 6).
* **r and the line.** r^2 = R^2 of the least-squares line (Ross 9.5), and the slope is b1 = r s_y/s_x.
* **The test of rho = 0** (Devore 12.5), for independent pairs from a normal population with correlation
  rho: **t = r sqrt(n - 2) / sqrt(1 - r^2)** has the t distribution with n - 2 degrees of freedom when H0:
  rho = 0 holds; it is the same t as the slope's test of notebook 16. `sl.correlation_test(x, y)`, or
  `sl.correlation_test(n=..., r=...)`, or with the sums `n=, sxx=, syy=, sxy=`.
* **The beta of a stock** (finance): the slope of the stock's daily returns on the market's, beta = r
  s_stock/s_market. beta = 1.2: the stock moves on average 1.2 % when the market moves 1 %. Statistics of
  past or generated data, not advice.
* **Correlation is not causation.** A **lurking variable** (a third one) can drive both; a relation of one
  decade can vanish in the next; the test needs independent pairs (consecutive months are not).
""")

code(setup_code(17))

md(r"""
## 2. The data first: a stock against the market

`stock_and_market` (generated, the model in the catalog): 500 days of returns of a market index and of two
stocks. Stock A against the market:
""")

code(r"""
stocks = sl.load("stock_and_market")
MARKET, STOCK_A, STOCK_B = "market return [%]", "stock A return [%]", "stock B return [%]"
market = stocks[MARKET]
fig, ax = plt.subplots(figsize=FIGURE_SIZE)
ax.plot(market, stocks[STOCK_A], "o", markersize=3, fillstyle="none")
ax.set_xlabel(MARKET)
ax.set_ylabel(STOCK_A)
plt.show()
""")

md(r"""
## 3. Worked example 1 (mechanical design, made up): r by hand

A cooling pump at the five settings x = 1, 2, 3, 4, 5 of its speed control delivers y = 12, 19, 21, 25, 33
L/min. x-bar = 3, y-bar = 22; the deviations -2, -1, 0, 1, 2 and -10, -3, -1, 3, 11:
Sxx = **10**, Syy = 100 + 9 + 1 + 9 + 121 = **240**, Sxy = 20 + 3 + 0 + 3 + 22 = **48**;
r = 48/sqrt(10 x 240) = **0.9798**; r^2 = **0.96** = R^2 of the fitted line (notebook 16).
""")

code(r"""
SETTING = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
FLOW = np.array([12.0, 19.0, 21.0, 25.0, 33.0])              # L/min (made up)
r_pump = sl.correlation(SETTING, FLOW)
print(f"numpy corrcoef: {np.corrcoef(SETTING, FLOW)[0, 1]:.4f}; R^2 of the line: "
      f"{sl.fit_line(SETTING, FLOW, show=False).r2:.2f}")
assert np.isclose(r_pump ** 2, sl.fit_line(SETTING, FLOW, show=False).r2)
""")

md(r"""
## 4. Worked example 2 (finance, generated): a stock's beta

Stock A against the market, 500 days: r = **0.6393**; t = 0.6393 sqrt(498)/sqrt(1 - 0.6393^2) = **18.55** (p
below 0.0001): reject rho = 0. beta = r s_A/s_M = **1.2122** (the generator's 1.2, catalog), the slope of
notebook 16's line; r^2 = **0.4087**: the market explains about **41 %** of the variance of A's daily
returns. `sl.correlation_test` prints the steps; `scipy.stats.pearsonr` checks.
""")

code(r"""
test_a = sl.correlation_test(market, stocks[STOCK_A])
r_a = sl.correlation(market, stocks[STOCK_A], show=False)
beta_a = r_a * stocks[STOCK_A].std() / market.std()               # pandas .std(): divisor n - 1
print(f"t = {test_a.statistic:.2f}; beta = r s_A / s_M = {beta_a:.4f}; r^2 = {r_a ** 2:.4f} "
      f"(about {100 * r_a ** 2:.0f} %)")
print(f"slope of the line of A on the market: {sl.fit_line(market, stocks[STOCK_A], show=False).b1:.4f}; "
      f"scipy pearsonr r = {stats.pearsonr(market, stocks[STOCK_A]).statistic:.4f}")
""")

md(r"""
## 5. Worked example 3 (economics, real): the Phillips curve

US unemployment against inflation over 12 months, month by month (`us_unemployment_inflation`, FRED). In the
1960s (120 months) r = **-0.8072**: higher unemployment, lower inflation (the "Phillips curve"). In the 1970s
r = **0.1358** (p = **0.139**); over all 924 months from 1948 to 2024, r = **0.0508** (p = **0.1232**). A
relation of one decade is not a law: the economy changed (oil prices, expectations: named, not studied
here).
""")

code(r"""
us = sl.load("us_unemployment_inflation", show=False)
UNEMPLOYMENT, INFLATION = "unemployment rate [%]", "inflation over 12 months [%]"
year = us["month"].str[:4].astype(int)


def decade(first, last):
    return us[(year >= first) & (year <= last)]


def p_words(p):
    return f"below {sl.P_FLOOR}" if p < sl.P_FLOOR else f"= {p:.4f}"


DECADES = {"1960s": (1960, 1969), "1970s": (1970, 1979)}        # first and last year of each decade
for label, (first, last) in DECADES.items():
    part = decade(first, last)
    res = sl.correlation_test(part[UNEMPLOYMENT], part[INFLATION], show=False)
    r = sl.correlation(part[UNEMPLOYMENT], part[INFLATION], show=False)
    print(f"{label}: {len(part)} months, r = {r:.4f}, p {p_words(res.p_value)}")
res_all = sl.correlation_test(us[UNEMPLOYMENT], us[INFLATION], show=False)
print(f"all {len(us)} months: r = {sl.correlation(us[UNEMPLOYMENT], us[INFLATION], show=False):.4f}, "
      f"p {p_words(res_all.p_value)}")
fig, ax = plt.subplots(figsize=FIGURE_SIZE)
for label, (first, last) in DECADES.items():
    part = decade(first, last)
    ax.plot(part[UNEMPLOYMENT], part[INFLATION], "o", markersize=3, label=label)
ax.set_xlabel(UNEMPLOYMENT)
ax.set_ylabel(INFLATION)
ax.legend()
plt.show()
""")

md(r"""
## 6. The model and where it fails

**(a) r misses a curve.** y = x^2 at x = -2, -1, 0, 1, 2 gives r = 0 exactly, although y is a function of
x: r measures linear association only. Plot first.

**(b) Dependent pairs.** Consecutive months are not independent (a month's unemployment is close to the
last month's), so the p-values of Section 5 are too small: the test's condition fails (said, not computed).

**(c) Causation.** A third variable (the state of the economy, time itself) can drive both: a correlation
does not say which causes which, nor that either does.
""")

code(r"""
PARABOLA_X = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
print(f"y = x^2: r = {sl.correlation(PARABOLA_X, PARABOLA_X ** 2, show=False):.4f}")
""")

md(r"""
## 7. Sliders

### 7.1 How large must r be?

A simulated normal sample of n = 30 pairs with population correlation rho; the scatter, r and the p-value of
the test of rho = 0 in the title. Before you move it: about how large must r be (in size) to reject rho = 0 at
0.05 with 30 pairs? (One sample per rho: the slider brackets the answer; the answer under it gives the exact
value.)
""")

code(r"""
RHO_RANGE = (-0.9, 0.9, 0.05)
PAIRS = 30
START_RHO = RHO_RANGE[0]


def show_rho(rho=START_RHO):
    rng = np.random.default_rng(SEED)
    z1, z2 = rng.normal(size=(2, PAIRS))
    x, y = z1, rho * z1 + np.sqrt(1 - rho ** 2) * z2
    res = sl.correlation_test(x, y, show=False)
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.plot(x, y, "o", fillstyle="none")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"rho = {rho:.2f}: r = {sl.correlation(x, y, show=False):.3f}, p = {res.p_value:.4f}")
    plt.show()


show_rho()
""")

code(r"""
interact(show_rho, rho=FloatSlider(value=START_RHO, min=RHO_RANGE[0], max=RHO_RANGE[1], step=RHO_RANGE[2],
                                   description="rho", continuous_update=False));
""")

md(r"""
*The static plot shows* rho = -0.90. (Answer: |r| at least 0.361: t_(0.025, 28) = 2.048 turned into r =
t/sqrt(n - 2 + t^2) = 2.048/sqrt(28 + 2.048^2).)

### 7.2 The critical r against n

The smallest |r| that rejects rho = 0 at 0.05 (two-sided), r = t/sqrt(n - 2 + t^2), against the number of
pairs n; the chosen n is marked. Before you move it: from which n does r = 0.20 reject rho = 0? (Click the
slider, then use the arrow keys for single steps.)
""")

code(r"""
N_RANGE = (5, 300, 1)
N_AXIS = np.arange(N_RANGE[0], N_RANGE[1] + 1)


def critical_r(n):
    t = sl.critical("t", sl.DEFAULT_ALPHA / 2, df=n - 2)
    return t / np.sqrt(n - 2 + t ** 2)


def show_critical(n=N_RANGE[0]):
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.plot(N_AXIS, [critical_r(k) for k in N_AXIS])
    ax.plot([n], [critical_r(n)], "o", color="C3")
    ax.set_xlabel("pairs n")
    ax.set_ylabel("critical |r| at 0.05")
    ax.set_title(f"n = {n}: reject rho = 0 when |r| > {critical_r(n):.4f}")
    plt.show()


show_critical()
""")

code(r"""
interact(show_critical, n=IntSlider(value=N_RANGE[0], min=N_RANGE[0], max=N_RANGE[1], step=N_RANGE[2],
                                    description="pairs n", continuous_update=False));
""")

md(r"""
*The static plot shows* n = 5. (Answer: n = 97: the critical r is 0.1996 there, just below 0.20. With many
pairs a small r is "significant": significant is not strong.)

## 8. Exercises

Each has four steps: (a) predict; (b) by hand, then check; (c) with code; (d) interpret. Each says how many
decimals are enough. A decision is typed as a word in quotes: `"reject H0"` or `"do not reject H0"`. If a
cell says that a name is not defined (a `NameError`), the cells above have not run: run the whole notebook
first.

**Exercise 1 - Hardness and strength (mechanical design, made up).** Eight steel bars are tested for
hardness (HB) and tensile strength (MPa): Sxx = 1450, Syy = 30200, Sxy = 6120.
(a) Predict: are hardness and strength strongly related?
(b) By hand: r (four decimals); t with n - 2 degrees of freedom (three decimals); t_(0.025, 6) from the
table; the decision. Then run the cell.
(c) With code: `sl.correlation_test(n=8, sxx=1450, syy=30200, sxy=6120)` (printed once your answers are
correct).
(d) Interpret: why can a hardness test (cheap) stand in for a tensile test (costly) when r is near 1?
""")

code(r"""
BARS, SXX, SYY, SXY = 8, 1450.0, 30200.0, 6120.0
""")

code(r"""
my_r_bars = None                # r = Sxy / sqrt(Sxx Syy)
my_t_bars = None                # t = r sqrt(n - 2) / sqrt(1 - r^2)
my_decision_bars = None         # "reject H0" or "do not reject H0", in quotes

_res = sl.correlation_test(n=BARS, sxx=SXX, syy=SYY, sxy=SXY, show=False)
_r = SXY / np.sqrt(SXX * SYY)
checks = [sl.check("Exercise 1, r", my_r_bars, _r, atol=5e-5, mistakes=[(_r ** 2, sl.MISTAKE_R2_FOR_R)]),
          sl.check("Exercise 1, t", my_t_bars, _res.statistic, atol=5e-3,
                   mistakes=[(_r * np.sqrt(BARS) / np.sqrt(1 - _r ** 2), sl.MISTAKE_DF_N_MINUS_2),
                             (-_res.statistic, sl.MISTAKE_T_SIGN)]),
          sl.check_choice("Exercise 1, decision", my_decision_bars,
                          sl.DECISION_REJECT if _res.reject else sl.DECISION_KEEP, sl.DECISION_WORDS,
                          sl.DECISION_SYNONYMS)]
if sl.solved(checks):
    sl.correlation_test(n=BARS, sxx=SXX, syy=SYY, sxy=SXY)
""")

md(r"""
**Exercise 2 - Stock B (finance, generated data).** Stock B is "less tied to the market" than A.
(a) Predict: will its r and its beta both be smaller?
(b) From the cell below (its printed r and the two SDs): r (four decimals); beta = r s_B/s_M (four
decimals); t (two decimals). Then run the cell.
(c) With code: `sl.correlation_test(market, stocks[STOCK_B])` (printed once your answers are correct).
(d) Interpret your beta for an investor's daily swings, in one sentence.
""")

code(r"""
stock_b = stocks[STOCK_B]
print(f"s_M = {market.std():.4f} %, s_B = {stock_b.std():.4f} %  (pandas .std(): divisor n - 1)")
sl.correlation(market, stock_b);
""")

code(r"""
my_r_b = None                   # r of stock B and the market
my_t_b = None                   # t = r sqrt(n - 2) / sqrt(1 - r^2)
my_beta_b = None                # beta = r s_B / s_M

_r = sl.correlation(market, stock_b, show=False)
_res = sl.correlation_test(market, stock_b, show=False)
checks = [sl.check("Exercise 2, r", my_r_b, _r, atol=5e-5, mistakes=[(_r ** 2, sl.MISTAKE_R2_FOR_R)]),
          sl.check("Exercise 2, t", my_t_b, _res.statistic, atol=5e-3,
                   mistakes=[(_r * np.sqrt(len(stock_b)) / np.sqrt(1 - _r ** 2), sl.MISTAKE_DF_N_MINUS_2),
                             (-_res.statistic, sl.MISTAKE_T_SIGN)]),
          sl.check("Exercise 2, beta", my_beta_b, _r * stock_b.std() / market.std(), atol=5e-4)]
if sl.solved(checks):
    sl.correlation_test(market, stock_b)
    print(f"beta of B = {_r * stock_b.std() / market.std():.4f} (A: {beta_a:.4f})")
""")

md(r"""
**Exercise 3 - Unemployment and inflation, 1990-2009 (economics, real data).**
(a) Predict: will the 2000s show the 1960s' negative relation? And the 1990s?
(b) With one line each: r of the 2000s, `sl.correlation(two_thousands[UNEMPLOYMENT],
two_thousands[INFLATION])`, and r of the 1990s, the same with `nineties` (four decimals each). Then by hand:
t from the 2000s' r and n = 120 (two decimals); t_(0.025, 118) from `sl.critical`; the decision. Then run
the cell.
(c) With code: `sl.correlation_test` for the 120 months of 2000-2009 and of 1990-1999 (printed once your
answers are correct).
(d) Interpret your decision and your two r's next to the 1960s and 1970s of Section 5: is there a law of
economics here?
""")

code(r"""
nineties, two_thousands = decade(1990, 1999), decade(2000, 2009)
print(f"{len(nineties)} and {len(two_thousands)} months")
""")

code(r"""
my_r_2000s = None               # r of 2000-2009
my_t_2000s = None               # t from r and n = 120
my_decision_2000s = None        # the decision for 2000-2009, in quotes
my_r_1990s = None               # r of 1990-1999

_r = sl.correlation(two_thousands[UNEMPLOYMENT], two_thousands[INFLATION], show=False)
_res = sl.correlation_test(two_thousands[UNEMPLOYMENT], two_thousands[INFLATION], show=False)
checks = [sl.check("Exercise 3, r 2000s", my_r_2000s, _r, atol=5e-5,
                   mistakes=[(_r ** 2, sl.MISTAKE_R2_FOR_R)]),
          sl.check("Exercise 3, t 2000s", my_t_2000s, _res.statistic, atol=5e-3,
                   mistakes=[(_r * np.sqrt(len(two_thousands)) / np.sqrt(1 - _r ** 2),
                              sl.MISTAKE_DF_N_MINUS_2), (-_res.statistic, sl.MISTAKE_T_SIGN)]),
          sl.check_choice("Exercise 3, decision", my_decision_2000s,
                          sl.DECISION_REJECT if _res.reject else sl.DECISION_KEEP, sl.DECISION_WORDS,
                          sl.DECISION_SYNONYMS),
          sl.check("Exercise 3, r 1990s", my_r_1990s,
                   sl.correlation(nineties[UNEMPLOYMENT], nineties[INFLATION], show=False), atol=5e-5)]
if sl.solved(checks):
    sl.correlation_test(two_thousands[UNEMPLOYMENT], two_thousands[INFLATION])
    sl.correlation_test(nineties[UNEMPLOYMENT], nineties[INFLATION])
""")

md(r"""
**Exercise 4 - Extra (optional): does yesterday predict today? (finance, real data).** The EUR/USD daily
log returns of 2015-2024 (`eurusd_daily`).
(a) Predict: is today's return correlated with yesterday's?
(c) With code first: r of `returns[:-1]` (yesterday) and `returns[1:]` (today), the 2497 pairs of
consecutive days, `sl.correlation(returns[:-1], returns[1:])` (`pd.Series.shift` does the same on a column);
then `sl.correlation_test(returns[:-1], returns[1:])`.
(b) By hand: t from your r and the number of pairs (three decimals). Then run the cell.
(d) Interpret: why can a trader not use yesterday's sign (notebooks 14-15 found no edge either)?
""")

code(r"""
returns = sl.load("eurusd_daily", show=False)["log return [%]"].to_numpy()
""")

code(r"""
my_r_lag = None                 # r of yesterday's and today's returns
my_t_lag = None                 # t from r and the number of pairs
my_decision_lag = None          # the decision, in quotes

_res = sl.correlation_test(returns[:-1], returns[1:], show=False)
checks = [sl.check("Exercise 4, r", my_r_lag, sl.correlation(returns[:-1], returns[1:], show=False),
                   atol=5e-5),
          sl.check("Exercise 4, t", my_t_lag, _res.statistic, atol=5e-3,
                   mistakes=[(-_res.statistic, sl.MISTAKE_T_SIGN)]),
          sl.check_choice("Exercise 4, decision", my_decision_lag,
                          sl.DECISION_REJECT if _res.reject else sl.DECISION_KEEP, sl.DECISION_WORDS,
                          sl.DECISION_SYNONYMS)]
if sl.solved(checks):
    sl.correlation_test(returns[:-1], returns[1:])
""")

md(r"""
## Answers

<details><summary>Click to open (try first)</summary>

* Exercise 1: r = 6120/sqrt(1450 x 30200) = 0.9248; t = 0.9248 sqrt(6)/sqrt(1 - 0.9248^2) = 5.956;
  t_(0.025, 6) = 2.447; "reject H0". (r^2 = 0.8553 is not r; sqrt(8) in place of sqrt(6) gives 6.877.) A
  cheap measurement that follows the costly one closely can predict it (through the line of notebook 16).
* Exercise 2: r = 0.4262 (r^2 = 0.1816 is not r), t = 10.51, beta = 0.5624: both smaller than A's (0.6393 and
  1.2122). A beta below 1: on average the stock moves less than the market, in both directions.
* Exercise 3: the 2000s: r = -0.7045, t = -10.78 (t_(0.025, 118) = 1.980): "reject H0": a negative relation,
  as in the 1960s; the 1990s: r = 0.3986, positive. A relation that changes sign with the decade depends on
  things the two variables do not show (oil prices, expectations, policy): it is no law. (r^2 = 0.4964 is not
  r; sqrt(120) in place of sqrt(118) gives -10.88.) The months are not independent (Section 6(b)), so the
  test's condition fails and its p-value is too small; with |t| = 10.8 the negative relation of the 2000s is
  still clear, but the p-value of the t test is not valid.
* Exercise 4 (optional): r = 0.0161 over 2497 pairs, t = 0.803, "do not reject H0": yesterday's return says
  nothing about today's, as notebooks 14-15 found for the trading rule.
</details>
""")


# ================================================================================================
if __name__ == "__main__":
    NOTEBOOK.main()
