"""Build notebook 11, "Continuous distributions: uniform, exponential, normal; the CEP" (two parts), from the
cells below.

    python plans/make_11.py              # write and execute (outputs are stored)
    python plans/make_11.py --no-run     # write only

Run from the notebooks folder. One notebook, one week: Part 1 for Session 13 (uniform, exponential; gamma
and Weibull seen), Part 2 for Session 14 (the normal; the CEP seen). Data: component_lifetimes,
shaft_diameters, gnss_fixes (generated for the course, models stated); the USGS earthquakes of 2024 (only
the time column of the raw file) and EUR/USD (real). The stopwatch and the bore are made up and said so.
"""

from nbbuild import Builder, setup_code

NOTEBOOK = Builder("11_Continuous_Distributions_CEP.ipynb", __doc__)
md, code = NOTEBOOK.md, NOTEBOOK.code

md(r"""
# 11 - Continuous distributions: uniform, exponential, normal; the CEP

**MATH 205 - Statistics.** Lecture plan: Sessions 13 (Part 1) and 14 (Part 2), Week 7.

**References.** Part 1: Ross 5.4 (uniform), 5.6 (exponential; 5.6.1 the Poisson process), 5.7 (gamma,
seen), 14.5 (the Weibull in life testing, seen); Devore 4.1 (densities), 4.2, 4.4 (exponential and gamma),
4.5 (Weibull, seen). Part 2: Ross 5.5 (normal); Devore 4.3 (normal), 4.6 (normal probability plots); for
the CEP (seen): Devore 5.2 (the bivariate normal) and Ross 5.8.1 (the chi-square with 2 degrees of freedom
is an exponential). Free companions: OpenIntro Statistics, Section 4.1 (the normal); Grinstead and Snell,
Section 5.2.

Data: `component_lifetimes` (150 valves and 150 pumps, **generated for the course**, notebook 06),
`shaft_diameters` and `gnss_fixes` (**generated for the course**, models stated: not data of any real
shaft or receiver), `raw_usgs_earthquakes` (USGS, 2024, real; only its `time` column), `eurusd_daily`
(FRED, real). The stopwatch and the bore are **made up**.

**What you will learn.**
1. Uniform: density, cdf, mean (a + b)/2, variance (b - a)^2/12.
2. Exponential: P(T > t) = e^(-lambda t), mean and SD 1/lambda, median ln 2/lambda; memorylessness
   P(T > s + t | T > s) = P(T > t); the gaps between the events of a Poisson process. Seen: the gamma as a
   sum of exponentials, the Weibull for parts that wear out.
3. Normal: standardising, tables and software, percentiles, shares out of specification; the normal
   probability plot.
4. Seen: two independent normal errors with the same SD give a miss distance R with P(R <= r) = 1 -
   exp(-r^2 / (2 sigma^2)), hence the CEP = sigma sqrt(2 ln 2) and R95 = sigma sqrt(2 ln 20).

**Plan.** Session 13, in class (10 minutes): run everything, Section 3 (the valves) and slider 5.1; at
home (about 45 minutes): the rest of Part 1 and Exercises 1-3. Session 14, in class (10 minutes): Section
9 (the shafts) and slider 11.1; at home (about 45 minutes): Exercises 4 and 5 (about 25 minutes) and the
reading of the normal plot and of the CEP, Section 9.1 (about 20); Section 10 and Exercise 6 are Extra
(optional), about 15 minutes more.
""")

md(r"""
# Part 1 - Session 13: uniform and exponential

## 1. Theory in brief

* **Uniform** on [a, b] (Ross 5.4; Devore 4.1): f(x) = 1/(b - a); F(x) = (x - a)/(b - a); E = (a + b)/2,
  Var = (b - a)^2/12. `sl.uniform(a, b)`.
* **Exponential** with rate lambda (Ross 5.6; Devore 4.4): f(t) = lambda e^(-lambda t), t >= 0; **P(T > t)
  = e^(-lambda t)**; E = SD = 1/lambda; median ln 2/lambda. `sl.exponential(rate)` takes the RATE: a mean
  of 4000 h is `sl.exponential(1/4000)`.
* **Memoryless:** P(T > s + t | T > s) = P(T > s + t)/P(T > s) = e^(-lambda t) = P(T > t): a unit that has
  survived s hours is as good as new. Shown with the conditional probability (notebook 06), not assumed
  from a name.
* **The Poisson process** (Ross 5.6.1, starred): if events come at rate lambda independently (notebook
  10), the gaps between them are exponential with rate lambda.
* **Seen, not drilled:** the **gamma** with shape alpha and rate lambda (Ross 5.7; Devore 4.4 uses the
  scale 1/lambda) is the time to the alpha-th event: `sl.gamma(alpha, rate)`. The **Weibull** with shape k
  and scale c (Devore 4.5; Ross 14.5): P(T > t) = exp(-(t/c)^k); k = 1 is the exponential, k > 1 wears out.
  `sl.weibull(shape, scale)`.
* `sl.prob(dist, a, b)` = P(a < X <= b) = F(b) - F(a); for a continuous X the endpoints do not matter.
""")

code(setup_code(11))

md(r"""
## 2. The data first: valve and pump lifetimes

The lifetimes of 150 valves and 150 pumps of notebook 06 (`component_lifetimes`, generated), as
histograms with the same classes. No number yet.
""")

code(r"""
life = sl.load("component_lifetimes")
LIFE = "lifetime [h]"
valves = life.loc[life["component"] == "valve", LIFE]
pumps = life.loc[life["component"] == "pump", LIFE]
CLASSES = np.arange(0, 20_001, 1000)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
sl.histogram(axes[0], valves, bins=CLASSES)
axes[0].set_title(f"{len(valves)} valves")
sl.histogram(axes[1], pumps, bins=CLASSES)
axes[1].set_title(f"{len(pumps)} pumps")
plt.show()
""")

md(r"""
## 3. Worked example (mechanical design): valves

The generator's model for the valves is exponential with mean 4000 h (lambda = 1/4000 per hour; stated in
the catalog: `sl.source("component_lifetimes")`).

**By hand.** P(T <= 1000) = 1 - e^(-1000/4000) = 1 - e^(-0.25) = **0.2212** (data: 0.2333); P(T > 5000) =
e^(-1.25) = 0.2865; median 4000 ln 2 = **2772.6 h**; mean and SD 4000 h (data mean 4122.9).
**Memorylessness:** P(T > 3000 | T > 1000) = e^(-3000/4000)/e^(-1000/4000) = e^(-0.5) = **0.6065** =
P(T > 2000). In the data: 70 of the 115 valves alive at 1000 h are alive at 3000 h (0.6087), and 97 of
150 are alive at 2000 h (0.6467).

**Seen: the gamma.** If each failed valve is replaced at once, the time to the 3rd failure is the sum of
three exponentials, gamma(3, 1/4000): P(<= 8000 h) = 1 - e^(-2)(1 + 2 + 2^2/2) = 1 - 5 e^(-2) = 0.3233.
""")

code(r"""
VALVE_MEAN = 4000                                # h
VALVE_RATE = 1 / VALVE_MEAN                      # per hour
AGE, EXTRA = 1000, 2000                          # h: a unit aged 1000 h, and 2000 h more
LATE = 5000                                      # h
FAILURES, HORIZON = 3, 8000                      # seen: the 3rd failure by 8000 h
valve = sl.exponential(VALVE_RATE)
sl.prob(valve, b=AGE, name="T")
print(f"P(T <= {AGE}) = {valve.cdf(AGE):.4f} (data {np.mean(valves <= AGE):.4f}); "
      f"P(T > {LATE}) = {valve.sf(LATE):.4f}")
print(f"median = {valve.median():.1f} h; mean = SD = {valve.mean():.0f} h (data mean {valves.mean():.1f})")
memory = valve.sf(AGE + EXTRA) / valve.sf(AGE)
print(f"P(T > {AGE + EXTRA} | T > {AGE}) = {memory:.4f} = P(T > {EXTRA}) = {valve.sf(EXTRA):.4f}")
alive_age, alive_later = (valves > AGE).sum(), (valves > AGE + EXTRA).sum()
print(f"data: {alive_later} of the {alive_age} alive at {AGE} h are alive at {AGE + EXTRA} h "
      f"({alive_later / alive_age:.4f});"
      f" {(valves > EXTRA).sum()} of {len(valves)} at {EXTRA} h ({np.mean(valves > EXTRA):.4f})")
print(f"scipy: expon(scale={VALVE_MEAN}).sf({EXTRA}) = {stats.expon(scale=VALVE_MEAN).sf(EXTRA):.4f}")
third = sl.gamma(FAILURES, VALVE_RATE)
print(f"seen: P(3rd failure by {HORIZON} h) = {third.cdf(HORIZON):.4f}; "
      f"1 - 5 e^-2 = {1 - 5 * np.exp(-2):.4f}")
assert np.isclose(memory, valve.sf(EXTRA))
""")

md(r"""
## 4. The model and where it fails: pumps wear out

The pumps were generated as Weibull with shape 1.5 and scale 3000 h (catalog). For them P(T > 3000 | T >
1000) = 0.4459 but P(T > 2000) = 0.5802; the data give 59/124 = 0.4758 against 86/150 = 0.5733. A pump
that has run 1000 h is MORE likely to fail in the next 2000 h than a new one: the exponential's "no
memory" fails for parts that wear. So replacing a working valve early gains nothing (exponential), while
replacing old pumps can (shape > 1).
""")

code(r"""
PUMP_SHAPE, PUMP_SCALE = 1.5, 3000.0
pump = sl.weibull(PUMP_SHAPE, PUMP_SCALE)
print(f"Weibull: P(T > {AGE + EXTRA} | T > {AGE}) = {pump.sf(AGE + EXTRA) / pump.sf(AGE):.4f}; "
      f"P(T > {EXTRA}) = {pump.sf(EXTRA):.4f}")
p_alive_age, p_alive_later = (pumps > AGE).sum(), (pumps > AGE + EXTRA).sum()
print(f"data: {p_alive_later}/{p_alive_age} = {p_alive_later / p_alive_age:.4f} against "
      f"{(pumps > EXTRA).sum()}/{len(pumps)} = {np.mean(pumps > EXTRA):.4f}")
""")

md(r"""
## 5. Slider

### 5.1 The Weibull shape

Weibull lifetimes with scale 3000 h and shape k. Before you move it: for which shape are P(T > 3000 | T >
1000) and P(T > 2000) equal? What does k > 1 mean for an old pump?
""")

code(r"""
SHAPE_RANGE = (0.5, 3.0, 0.1)
DEFAULT_SHAPE = PUMP_SHAPE


def show_shape(k=DEFAULT_SHAPE):
    dist = sl.weibull(k, PUMP_SCALE)
    old, new = dist.sf(AGE + EXTRA) / dist.sf(AGE), dist.sf(EXTRA)
    grid = np.linspace(1, 9000, 300)
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.plot(grid, dist.sf(grid), label="a new pump: P(T > t)")
    ax.plot(grid, dist.sf(grid + AGE) / dist.sf(AGE), "--",
            label=f"a pump that has run {AGE} h: P(T > {AGE} + t | T > {AGE})")
    ax.axvline(EXTRA, color="black", linewidth=1)
    ax.set_xlabel("t [h]: hours more")
    ax.set_ylabel("survival")
    ax.set_title(f"shape {k:.1f}: P(T > {AGE + EXTRA} | T > {AGE}) = {old:.4f}, P(T > {EXTRA}) = {new:.4f}")
    ax.legend()
    plt.show()


show_shape()
""")

code(r"""
interact(show_shape, k=FloatSlider(value=DEFAULT_SHAPE, min=SHAPE_RANGE[0], max=SHAPE_RANGE[1],
                                   step=SHAPE_RANGE[2], description="shape k", continuous_update=False));
""")

md(r"""
*The static plot shows* shape 1.5 (the pumps): the dashed curve (an old pump) lies below the solid one (a
new pump). (Answer: k = 1, the exponential: no memory, the two curves coincide. k > 1: wear-out, an old
part is worse than a new one (at 1.5: 0.4459 against 0.5802); k < 1: early failures, a part that has
survived is better.)

## 6. Exercises of Part 1 (Session 13)

Each has four steps: (a) predict; (b) by hand, then check; (c) with code; (d) interpret. Each says how
many decimals are enough.

**Exercise 1 - Rounding a stopwatch (physics).** A digital stopwatch shows 0.01 s: the rounding error e is
uniform on [-0.005, 0.005] s.
(a) Predict: does the rounding matter beside the 0.10 s timing error of the pendulum (notebook 09)?
(b) By hand: the SD of e, 0.01/sqrt(12) (six decimals are enough); P(|e| > 0.004) (exact: type the number
or the expression); the share of
the timing variance 0.10^2 that the rounding adds, SD^2/0.10^2 (six decimals); the timing SD with the
rounding, sqrt(0.10^2 + SD^2) (five decimals). Then run the cell.
(c) With code: `sl.uniform(-0.005, 0.005)` and its `.std()`, `.cdf(...)` (printed once your answers are
correct).
(d) Interpret: why is rounding to 0.01 s harmless here?
""")

code(r"""
STEP = 0.01                                     # s, the stopwatch's last digit
TIMING_SD = 0.10                                # s, the timing error of notebook 09
LIMIT = 0.004
""")

code(r"""
my_sd_rounding = None           # SD of the rounding error
my_p_beyond = None              # P(|e| > 0.004)
my_rounding_share = None        # SD^2 / 0.10^2
my_timing_with_rounding = None  # sqrt(0.10^2 + SD^2)

_rounding = sl.uniform(-STEP / 2, STEP / 2)
checks = [sl.check("Exercise 1, SD", my_sd_rounding, _rounding.std(), atol=5e-7),
          sl.check("Exercise 1, P(|e| > 0.004)", my_p_beyond,
                   1 - sl.prob(_rounding, -LIMIT, LIMIT, show=False), atol=5e-7),
          sl.check("Exercise 1, share", my_rounding_share, _rounding.var() / TIMING_SD ** 2, atol=5e-7),
          sl.check("Exercise 1, timing SD", my_timing_with_rounding,
                   np.sqrt(TIMING_SD ** 2 + _rounding.var()), atol=5e-6)]
if sl.solved(checks):
    sl.prob(_rounding, -LIMIT, LIMIT, name="e")
""")

md(r"""
**Exercise 2 - Gaps between earthquakes (physics, real data).** The gaps between the 1507 earthquakes of
magnitude 5 or more of 2024 (notebook 10, Part 2): the cell below prints their mean.
(a) Predict: if the earthquakes came at a constant rate, independently (a Poisson process), what share of
the gaps would be under 1 hour?
(b) By hand, with the printed mean gap 5.83 h: P(gap < 1 h) = 1 - e^(-1/5.83), in Python
`1 - np.exp(-1 / 5.83)` (three decimals are enough); the model's median 5.83 ln 2 (two decimals). Then run
the cell.
(c) With code: the share of the 1506 gaps under 1 h, `(gaps < 1).mean()` (a share, between 0 and 1; three
decimals), and their median, `gaps.median()` (two decimals); their SD is printed once your answers are
correct.
(d) Interpret: why do the data have more short gaps (notebook 10, Part 2: aftershocks)?
""")

code(r"""
times = pd.to_datetime(sl.load("raw_usgs_earthquakes", show=False)["time"])    # in time order
gaps = times.diff().dt.total_seconds().dropna() / 3600                          # hours
print(f"{len(gaps)} gaps; mean gap {gaps.mean():.2f} h")
""")

code(r"""
my_p_short_model = None         # 1 - e^(-1/5.83)
my_median_model = None          # 5.83 ln 2
my_share_short_data = None      # the share of the gaps under 1 h (between 0 and 1)
my_median_data = None           # the median gap

gap_model = sl.exponential(1 / gaps.mean())
checks = [sl.check("Exercise 2, model P(gap < 1 h)", my_p_short_model, gap_model.cdf(1), atol=5e-4),
          sl.check("Exercise 2, model median", my_median_model, gap_model.median(), atol=5e-3),
          sl.check("Exercise 2, data share", my_share_short_data, (gaps < 1).mean(), atol=5e-4),
          sl.check("Exercise 2, data median", my_median_data, gaps.median(), atol=5e-3)]
if sl.solved(checks):
    print(f"gaps under 1 h: {(gaps < 1).sum()} of {len(gaps)} ({(gaps < 1).mean():.3f}); model "
          f"{gap_model.cdf(1):.3f}; SD of the gaps {gaps.std():.2f} h (an exponential's SD = its mean)")
""")

md(r"""
**Exercise 3 - Memory of valves and pumps (mechanical design, generated data).** The models of Sections 3
and 4: valves exponential with mean 4000 h, pumps Weibull with shape 1.5 and scale 3000 h. Sections 3-4
compared a unit aged 1000 h with a new one; here the unit is older.
(a) Predict: a unit has run 2000 h. Is its chance of 3000 h more the same as a new unit's chance of 3000 h,
for the valves? For the pumps?
(b) By hand (four decimals are enough): P(T > 5000 | T > 2000) and P(T > 3000) for the valve model; the
same two for the pump model (P(T > t) = exp(-(t/3000)^1.5)). Then run the cell.
(c) With code: `sl.exponential`, `sl.weibull` and `.sf`; type the component with no memory:
`my_memoryless = "valve"` or `"pump"`. The four shares from the data are printed once your answers are
correct.
(d) Interpret: which component would you replace preventively, and why?
""")

code(r"""
OLD_AGE, LATER = 2000, 3000                     # h: a unit aged 2000 h, and 3000 h more
""")

code(r"""
my_valve_old = None             # valve: P(T > 5000 | T > 2000)
my_valve_new = None             # valve: P(T > 3000)
my_pump_old = None              # pump: P(T > 5000 | T > 2000)
my_pump_new = None              # pump: P(T > 3000)
my_memoryless = None            # "valve" or "pump", in quotes

_old = {"valve": valve.sf(OLD_AGE + LATER) / valve.sf(OLD_AGE),
        "pump": pump.sf(OLD_AGE + LATER) / pump.sf(OLD_AGE)}
_new = {"valve": valve.sf(LATER), "pump": pump.sf(LATER)}
_no_memory = min(_old, key=lambda unit: abs(_old[unit] - _new[unit]))   # no memory: old as good as new
checks = [sl.check("Exercise 3, valve old", my_valve_old, _old["valve"], atol=5e-5),
          sl.check("Exercise 3, valve new", my_valve_new, _new["valve"], atol=5e-5),
          sl.check("Exercise 3, pump old", my_pump_old, _old["pump"], atol=5e-5),
          sl.check("Exercise 3, pump new", my_pump_new, _new["pump"], atol=5e-5),
          sl.check_choice("Exercise 3, memoryless", my_memoryless, _no_memory, list(_old))]
if sl.solved(checks):
    for name, units in (("valves", valves), ("pumps", pumps)):
        print(f"data, {name}: old {(units > OLD_AGE + LATER).sum() / (units > OLD_AGE).sum():.4f}, "
              f"new {np.mean(units > LATER):.4f}")
""")

md(r"""
---

# Part 2 - Session 14: the normal distribution; the CEP (seen)

## 7. Theory in brief

* **Normal** N(mu, sigma^2) (Ross 5.5; Devore 4.3): the bell-shaped density with mean mu and SD sigma.
  `sl.normal(mu, sigma)` takes the **standard deviation**, although paper writes N(mu, sigma^2).
* **Standardising:** Z = (X - mu)/sigma is N(0, 1); P(X <= x) = Phi((x - mu)/sigma), with Phi from a table
  (z rounded to two decimals) or from software. Phi(-z) = 1 - Phi(z). z_alpha is the upper-tail point:
  P(Z > z_alpha) = alpha (z_0.01 = 2.326, z_0.005 = 2.576).
* **Percentiles:** the 100p percentile of X is mu + z sigma with Phi(z) = p (`stats.norm.ppf(p)`).
* **Out of specification:** a part is out when X < LSL or X > USL; P(out) = Phi((LSL - mu)/sigma) + 1 -
  Phi((USL - mu)/sigma).
* **Normal probability plot** (Devore 4.6): the ordered data against z of (i - 0.5)/n; points near a
  straight line: the data are consistent with a normal model; bent ends: heavier or lighter tails.
* **Seen: the CEP.** Two independent errors X, Y, each N(0, sigma^2) (east and north). The miss distance R =
  sqrt(X^2 + Y^2) has P(R <= r) = 1 - exp(-r^2/(2 sigma^2)) (a double integral over a disc, as notebook
  02's quarter disc; for the curious: R^2/sigma^2 is then an exponential, Ross 5.8.1). So half the points
  lie within **CEP = sigma sqrt(2 ln 2) = 1.1774 sigma**, 95 %
  within **R95 = sigma sqrt(2 ln 20) = 2.4477 sigma**. `sl.cep(sigma)`, `sl.within_radius(r, sigma)`.
""")

md(r"""
## 8. The data first: shaft diameters

The diameters of the 90 shafts of subgroups 1-18 of `shaft_diameters` (generated: a turning process), with
the specification limits 24.975 and 25.025 mm drawn.
""")

code(r"""
shafts = sl.load("shaft_diameters")
TARGET, SPEC = 25.000, 0.025                    # mm: specification 25.000 +- 0.025
PROCESS_SD = 0.010                              # mm: the process model of the catalog
IN_CONTROL = 18                                 # subgroups 1-18 (the later ones are for notebook 20)
diameters = shafts.loc[shafts["subgroup"] <= IN_CONTROL, "diameter [mm]"]
fig, ax = plt.subplots(figsize=FIGURE_SIZE)
sl.histogram(ax, diameters, bins=np.arange(24.970, 25.0301, 0.005))
for limit in (TARGET - SPEC, TARGET + SPEC):
    ax.axvline(limit, color="C3", linestyle="--")
ax.set_title(f"{len(diameters)} shafts and the specification limits")
plt.show()
""")

md(r"""
## 9. Worked example (mechanical design): shafts

The process model (catalog): diameters N(25.000, 0.010^2) mm; specification 25.000 +- 0.025 mm.

**By hand.** z = 0.025/0.010 = 2.5 at both limits; P(out) = 2 Phi(-2.5) = **0.012419** (with the table:
Phi(2.50) = 0.9938, so 2 x 0.0062 = 0.0124). Expected out of 90: 90 x 0.012419 = 1.12 (the data: 0 out;
mean 25.0000, s 0.00989, from 24.977 to 25.020). The diameter exceeded by 1 % of the shafts: 25.000 +
z_0.01 x 0.010 = 25.000 + 2.326 x 0.010 = **25.0233 mm**.

`sl.normal(25.0, 0.010)` (the SD, not the variance); `sl.prob(...)` prints the z values as a table
look-up would; `sl.normal_plot` of the 90 values: points near the line, consistent with a normal model.
""")

code(r"""
process = sl.normal(TARGET, PROCESS_SD)
inside = sl.prob(process, TARGET - SPEC, TARGET + SPEC)
print(f"P(out) = 1 - {inside:.6f} = {1 - inside:.6f}; with the table 2 x (1 - 0.9938) = "
      f"{2 * (1 - 0.9938):.4f}")
print(f"expected out of {len(diameters)}: {len(diameters) * (1 - inside):.2f}; data: "
      f"{((diameters < TARGET - SPEC) | (diameters > TARGET + SPEC)).sum()} out")
print(f"data: mean {diameters.mean():.4f}, s {diameters.std():.5f}, from {diameters.min():.3f} to "
      f"{diameters.max():.3f}")
print(f"z_0.01 = {stats.norm.ppf(0.99):.3f}; 99th percentile = {process.ppf(0.99):.4f} mm")
fig, ax = plt.subplots(figsize=(4.6, 3.6))
sl.normal_plot(ax, diameters)
plt.show()
""")

md(r"""
### 9.1 The CEP, seen (navigation, generated data)

A GNSS (satellite navigation) receiver on a surveyed point (a point whose true position is known); each
**fix** is one position given by the receiver. Its east and north errors are independent N(0, 1.5^2) m
(receiver A of `gnss_fixes`). By Section 7, half its fixes lie within CEP = 1.1774 x 1.5 =
**1.766 m**, 95 % within R95 = 2.4477 x 1.5 = **3.672 m**; P(R <= 3 m) = 1 - e^(-9/4.5) = 1 - e^(-2) =
0.8647; and within 2DRMS = 2 sqrt(2) sigma (twice the root-mean-square distance) lie 1 - e^(-4) = 0.9817.
GNSS specifications quote exactly these numbers (CEP, R95, 2DRMS). The data (generated): 0.506 of A's 500
fixes within 1.766 m, 0.948 within 3.672 m; the SDs of the east and north errors 1.544 and 1.482.
""")

code(r"""
fixes = sl.load("gnss_fixes")
EAST, NORTH = "east error [m]", "north error [m]"
SIGMA_A = 1.5
RADIUS_SHOWN = 3.0                              # m
DRMS_SQUARED = 4                                # (2DRMS / sigma)^2 / 2: the share within 2DRMS is 1 - e^-4
rx_a = fixes[fixes["receiver"] == "A"]
miss_a = np.hypot(rx_a[EAST], rx_a[NORTH])
print(f"factors: CEP = {sl.cep(1, show=False):.4f} sigma, R95 = "
      f"{sl.cep(1, share=sl.R95_SHARE, show=False):.4f} sigma")
cep_a = sl.cep(SIGMA_A)
r95_a = sl.cep(SIGMA_A, share=sl.R95_SHARE, show=False)
sl.within_radius(RADIUS_SHOWN, SIGMA_A)
print(f"2DRMS share 1 - e^-4 = {1 - np.exp(-DRMS_SQUARED):.4f}")
print(f"data: within {cep_a:.3f} m: {np.mean(miss_a <= cep_a):.3f}; within {r95_a:.3f} m: "
      f"{np.mean(miss_a <= r95_a):.3f}; SDs {rx_a[EAST].std():.3f} and {rx_a[NORTH].std():.3f}")
fig, ax = plt.subplots(figsize=(4.4, 4.4))
ax.plot(rx_a[EAST], rx_a[NORTH], ".", alpha=0.5)
for radius, name in ((cep_a, "CEP"), (r95_a, "R95")):
    ax.add_patch(plt.Circle((0, 0), radius, fill=False, color="C3"))
    ax.text(0, radius, name, ha="center", va="bottom")
ax.set_aspect("equal")
ax.set_xlabel(EAST)
ax.set_ylabel(NORTH)
plt.show()
""")

md(r"""
## 10. The model and where it fails (Extra reading, optional; not needed for the exercises)

**(a) An ellipse with a bias.** Receiver B was generated with an east SD of 1.0 m, a north SD of 2.0 m and
a bias of 1 m north (catalog): its errors are neither circular nor centred (data: SDs 0.995 and 1.921, mean
north error 0.916). The circular formula with B's average per-axis SD, sqrt((0.995^2 + 1.921^2)/2) =
1.530, gives a CEP of 1.801 m, close to B's median miss distance 1.810 m, but an R95 of 3.744 m, where 95 %
of B's fixes need 4.269 m: one radius cannot describe a long ellipse, and the circular formula understates
its tail.

**(b) Independence in time.** The fixes of a real receiver are correlated in time (an error drifts
slowly), so 500 fixes taken in 500 seconds are not 500 independent ones; the generated fixes are.

**(c) Normal tails.** Real data can depart from the normal in the tails: Exercise 5 asks whether EUR/USD
does.
""")

code(r"""
rx_b = fixes[fixes["receiver"] == "B"]
miss_b = np.hypot(rx_b[EAST], rx_b[NORTH])
sd_b = np.sqrt((rx_b[EAST].var() + rx_b[NORTH].var()) / 2)
print(f"B: SDs {rx_b[EAST].std():.3f} and {rx_b[NORTH].std():.3f}; mean north {rx_b[NORTH].mean():.3f}; "
      f"average per-axis SD {sd_b:.3f}")
print(f"B: circular CEP {sl.cep(sd_b, show=False):.3f} m, median miss distance {np.median(miss_b):.3f} m")
print(f"B: circular R95 {sl.cep(sd_b, share=sl.R95_SHARE, show=False):.3f} m, 95th percentile of the miss "
      f"distances {sl.percentile(miss_b, sl.R95_SHARE):.3f} m")
""")

md(r"""
## 11. Sliders

### 11.1 A drifting process

The mean of the shaft process drifts by d mm (SD 0.010 mm, specification 25.000 +- 0.025). Before you move
it: how far can the mean drift before 5 % of the shafts are out of specification?
""")

code(r"""
DRIFT_RANGE = (0.0, 0.020, 0.0005)
DEFAULT_DRIFT = 0.0
DIAMETER_AXIS = (24.95, 25.07)                  # mm, the axis of the picture


def out_of_spec(drift):
    return 1 - sl.prob(sl.normal(TARGET + drift, PROCESS_SD), TARGET - SPEC, TARGET + SPEC, show=False)


def show_drift(d=DEFAULT_DRIFT):
    dist = sl.normal(TARGET + d, PROCESS_SD)
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    sl.pdf_plot(ax, dist, x_range=DIAMETER_AXIS)
    within = np.linspace(TARGET - SPEC, TARGET + SPEC, 200)
    ax.fill_between(within, dist.pdf(within), alpha=0.4, hatch="//", label="within the specification")
    ax.legend(loc="upper right")
    for limit in (TARGET - SPEC, TARGET + SPEC):
        ax.axvline(limit, color="C3", linestyle="--")
    ax.set_xlabel("diameter [mm]")
    ax.set_title(f"drift {d:.4f} mm: out of specification {out_of_spec(d):.4f}")
    plt.show()


show_drift()
""")

code(r"""
interact(show_drift, d=FloatSlider(value=DEFAULT_DRIFT, min=DRIFT_RANGE[0], max=DRIFT_RANGE[1],
                                   step=DRIFT_RANGE[2], description="drift d", readout_format=".4f",
                                   continuous_update=False));
""")

md(r"""
*The static plot shows* no drift: 0.0124 out. (Answer: 0.0085 mm (out of specification: 0.0124 at 0,
0.0241 at 0.005, 0.0670 at 0.010). A drift of less than one SD multiplies the waste by four: notebook 20
watches the mean with a control chart.)

### 11.2 The radius around receiver A (seen)

Before you move it: which radius holds half of receiver A's fixes? Which holds 95 %?
""")

code(r"""
RADIUS_RANGE = (0.2, 5.0, 0.05)
DEFAULT_RADIUS = 1.0


def show_circle(r=DEFAULT_RADIUS):
    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    ax.plot(rx_a[EAST], rx_a[NORTH], ".", alpha=0.4)
    ax.add_patch(plt.Circle((0, 0), r, fill=False, color="C3", linewidth=2))
    ax.set_xlim(-6, 6)
    ax.set_ylim(-6, 6)
    ax.set_aspect("equal")
    ax.set_xlabel(EAST)
    ax.set_ylabel(NORTH)
    ax.set_title(f"r = {r:.2f} m: inside {np.mean(miss_a <= r):.3f}; "
                 f"1 - exp(-r^2/{2 * SIGMA_A ** 2:g}) = {sl.within_radius(r, SIGMA_A, show=False):.3f}")
    plt.show()


show_circle()
""")

code(r"""
interact(show_circle, r=FloatSlider(value=DEFAULT_RADIUS, min=RADIUS_RANGE[0], max=RADIUS_RANGE[1],
                                    step=RADIUS_RANGE[2], description="r [m]", continuous_update=False));
""")

md(r"""
*The static plot shows* r = 1 m. (Answer: 1.766 m and 3.672 m (the data: 0.506 and 0.948 of the fixes);
the slider moves in steps of 0.05 m, so it shows the nearest radii.)

## 12. Exercises of Part 2 (Session 14)

Each has four steps: (a) predict; (b) by hand, then check; (c) with code; (d) interpret. Each says how
many decimals are enough. Exercise 6 is **Extra (optional)**.

**Exercise 4 - A bore off centre (mechanical design).** Bores are machined N(12.010, 0.006^2) mm; the
specification is 12.000 +- 0.020 mm (made up).
(a) Predict: are more or less than 5 % of the bores out of specification?
(b) By hand, with a table of Phi (Devore's Table A.3, which gives Phi(z) to four decimals for z with two
decimals) or with `stats.norm.cdf(z)`, which gives Phi(z): both z values (four decimals for the upper
one); P(out) (four decimals; the table's z = 1.67 is accepted); centred at 12.000 with the same SD: P(out)
(four decimals; the table's z = 3.33 and its four decimals are accepted); the SD needed for 0.1 % out when
centred (five decimals: z with Phi(z) = 0.9995 is 3.29). Then run the cell.
(c) With code: `sl.normal`, `sl.prob`, `stats.norm.cdf`, `stats.norm.ppf` (printed once your answers are
correct).
(d) Interpret: what does centring buy, against what a better machine buys?
""")

code(r"""
BORE_MEAN, BORE_SD = 12.010, 0.006              # mm
NOMINAL, TOLERANCE = 12.000, 0.020
OUT_TARGET = 0.001                              # 0.1 % out
TABLE_ATOL = 1e-4                               # P(out) centred: the four decimals of a table are accepted
""")

code(r"""
my_z_upper = None               # z of the upper limit
my_z_lower = None               # z of the lower limit
my_p_out = None                 # P(out)
my_p_out_centred = None         # P(out) when centred at 12.000
my_sd_needed = None             # the SD for 0.1 % out, centred

bore = sl.normal(BORE_MEAN, BORE_SD)
centred = sl.normal(NOMINAL, BORE_SD)
upper, lower = NOMINAL + TOLERANCE, NOMINAL - TOLERANCE
checks = [sl.check("Exercise 4, z upper", my_z_upper, (upper - BORE_MEAN) / BORE_SD, atol=5e-5),
          sl.check("Exercise 4, z lower", my_z_lower, (lower - BORE_MEAN) / BORE_SD, atol=5e-5),
          sl.check("Exercise 4, P(out)", my_p_out, 1 - sl.prob(bore, lower, upper, show=False), atol=5e-4),
          sl.check("Exercise 4, P(out) centred", my_p_out_centred,
                   1 - sl.prob(centred, lower, upper, show=False), atol=TABLE_ATOL),
          sl.check("Exercise 4, SD needed", my_sd_needed, TOLERANCE / stats.norm.ppf(1 - OUT_TARGET / 2),
                   atol=1e-5)]
if sl.solved(checks):
    sl.prob(bore, lower, upper)
    sl.prob(centred, lower, upper)
""")

md(r"""
**Exercise 5 - Normal tails of EUR/USD (finance, real data).** The 2498 daily log returns of notebooks 03-04;
the cell below prints their mean and SD.
(a) Predict: under a normal model, about how many of the 2498 days fall below the model's 0.5 % point?
(b) By hand (four decimals are enough; your value from the printed numbers is accepted): the normal 0.5 %
point mean + z s with z = -2.5758 (the point with 0.5 % below it). Then run the cell.
(c) With code: `sl.normal_plot` (drawn once your answers are correct); the data's 0.5th percentile by
Ross's rule,
`sl.percentile(r, 0.005)` (four decimals); and the number of days below the normal point,
`(r < r.mean() + stats.norm.ppf(0.005) * r.std(ddof=1)).sum()`.
(d) Interpret: the normal model's "1 day in 200" against the data.
""")

code(r"""
r = sl.load("eurusd_daily", show=False)["log return [%]"].to_numpy()
TAIL = 0.005
print(f"{len(r)} days: mean {r.mean():.4f} %, s {r.std(ddof=1):.4f} %")
""")

code(r"""
my_normal_point = None          # mean + z_0.005 s, with z = -2.5758
my_data_point = None            # the data's 0.5th percentile (Ross's rule)
my_days_below = None            # the days below the normal point

_point = r.mean() + stats.norm.ppf(TAIL) * r.std(ddof=1)
checks = [sl.check("Exercise 5, normal point", my_normal_point, _point, atol=2e-4),
          sl.check("Exercise 5, data point", my_data_point, sl.percentile(r, TAIL), atol=5e-5),
          sl.check("Exercise 5, days below", my_days_below, int((r < _point).sum()))]
if sl.solved(checks):
    print(f"days below {_point:.4f} %: {(r < _point).sum()} ({np.mean(r < _point):.4f}); "
          f"the normal model expects {TAIL * len(r):.2f}")
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    sl.normal_plot(ax, r)
    plt.show()
""")

md(r"""
**Exercise 6 - Extra (optional): GNSS accuracy (navigation; seen).** A cheaper receiver has independent
east and north errors with SD 2.5 m (made up).
(a) Predict: receiver A (SD 1.5 m) has a CEP of 1.766 m. Is this receiver's CEP 2.5/1.5 times A's, more,
or less?
(b) By hand (three decimals are enough): the CEP and R95 from the formulas of Section 7. Then run the cell.
(c) With code: `sl.cep(2.5)`; a simulation of 10000 fixes of this receiver, with the shares inside your
two radii (printed once your answers are correct).
(d) Interpret: why does a single CEP number hide receiver B's long ellipse (Section 10)?
""")

code(r"""
SIGMA_CHEAP = 2.5                               # m, per axis
SIMULATED_FIXES = 10_000
E6_SEED = SEED + 6                              # the simulation of this exercise: its own random numbers
""")

code(r"""
my_cep = None                   # sigma sqrt(2 ln 2), sigma = 2.5 m
my_r95 = None                   # sigma sqrt(2 ln 20)

checks = [sl.check("Exercise 6, CEP", my_cep, sl.cep(SIGMA_CHEAP, show=False), atol=5e-4),
          sl.check("Exercise 6, R95", my_r95, sl.cep(SIGMA_CHEAP, share=sl.R95_SHARE, show=False), atol=5e-4)]
if sl.solved(checks):
    sl.cep(SIGMA_CHEAP)
    east, north = np.random.default_rng(E6_SEED).normal(0, SIGMA_CHEAP, size=(2, SIMULATED_FIXES))
    miss = np.hypot(east, north)
    print(f"{SIMULATED_FIXES} simulated fixes: inside the CEP {np.mean(miss <= my_cep):.3f}, inside R95 "
          f"{np.mean(miss <= my_r95):.3f}")
    print(f"B: 95th percentile {sl.percentile(miss_b, sl.R95_SHARE):.3f} m against the circular R95 "
          f"{sl.cep(sd_b, share=sl.R95_SHARE, show=False):.3f} m")
""")

md(r"""
## Answers

<details><summary>Click to open (try first)</summary>

* Exercise 1: SD = 0.01/sqrt(12) = 0.002887 s; P(|e| > 0.004) = 0.002/0.01 = 0.2; the share of the
  timing variance 0.002887^2/0.10^2 = 0.000833; the timing SD becomes sqrt(0.10^2 + 0.002887^2) = 0.10004
  s. Variances add: a rounding error 35 times smaller than the timing error changes the total by 0.04 %.
* Exercise 2: P(gap < 1 h) = 1 - e^(-1/5.83) = 0.158 (5.83 and the unrounded 5.8274 are both accepted);
  the data have 347 gaps under 1 h, a share 0.230; the model's median 5.83 ln 2 = 4.04 h, the data's 3.89
  h; the SD of the gaps 6.38 h, more than their mean (an exponential would have SD = mean). Aftershocks
  come soon after a large earthquake: more short gaps, and the events are not independent.
* Exercise 3: valve e^(-3000/4000) = 0.4724 in both cases (no memory); pump exp(-(5/3)^1.5) /
  exp(-(2/3)^1.5) = 0.2004 against exp(-1) = 0.3679 (a pump that has run 2000 h is worse than a new one);
  `"valve"`. Data: valves 44/97 = 0.4536 and 70/150 = 0.4667, pumps 25/86 = 0.2907 and 59/150 = 0.3933.
  Replace pumps preventively; a working valve is as good as new.
* Exercise 4: z = 1.6667 and -5.0; P(out) = 0.0478 (table z = 1.67: 0.0475; both accepted), about 4.8 %,
  less than 5 %; centred: z = 0.020/0.006 = 3.33, 2 Phi(-3.33) = 0.00087, 0.0009 to four decimals (with
  the unrounded z = 3.3333: 0.00086; Devore's Table A.3 gives Phi(-3.33) = 0.0004, so 0.0008;
  `stats.norm.cdf(-3.33)` gives 0.00043, so 0.00087: all accepted); for
  0.1 % out when centred, sigma = 0.020/3.29 = 0.00608 mm. Centring alone cuts the waste by a factor of
  about 55 at no cost; a better machine is needed only for a much smaller share.
* Exercise 5: -0.0063 + (-2.5758)(0.4971) = -1.2866 % (-1.2867 from the printed values is accepted); the
  data's 0.5th percentile -1.5003 %; 30 days (0.0120) fall below the normal point, where the normal model
  expects 12.49: the left tail of the returns is heavier than the normal's (the normal plot bends at its
  ends).
* Exercise 6 (optional): CEP = 1.1774 x 2.5 = 2.944 m, exactly 2.5/1.5 times A's 1.766 m (the radii
  grow in proportion to sigma); R95 = 2.4477 x 2.5 = 6.119 m. Receiver B: 95 % of its fixes need 4.269 m,
  against 3.744 m from the circular formula: a long ellipse puts more fixes far out along its long axis
  than a circle of the same average spread.
</details>
""")


# ================================================================================================
if __name__ == "__main__":
    NOTEBOOK.main()
