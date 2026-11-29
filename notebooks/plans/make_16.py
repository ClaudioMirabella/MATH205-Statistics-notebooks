"""Build notebook 16, "Simple linear regression" (two parts), from the cells below.

    python plans/make_16.py              # write and execute (outputs are stored)
    python plans/make_16.py --no-run     # write only

Run from the notebooks folder. One notebook, one week: Part 1 for Session 23 (the least-squares line, R^2,
the line of x on y), Part 2 for Session 24 (inference on the slope, the mean response and one new reading,
residual plots, a log-log line). Data: hubble_1929 (Hubble's Table 1, real), michelson_1879 (real),
planets_nasa (real) and spring_calibration (generated for the course, model stated). The five galaxies and
the tool wear are made up and said so.
"""

from nbbuild import Builder, setup_code

NOTEBOOK = Builder("16_Simple_Linear_Regression.ipynb", __doc__)
md, code = NOTEBOOK.md, NOTEBOOK.code

md(r"""
# 16 - Simple linear regression

**MATH 205 - Statistics.** Lecture plan: Sessions 23 (Part 1) and 24 (Part 2), Week 12. Homework 9 due and
Homework 10 posted in Session 23.

**References.** Part 1: Ross 9.1-9.3; Devore 12.1-12.2. Part 2: Ross 9.4-9.7 (9.4 inference on the slope,
the mean response and a new reading; 9.6 residuals; 9.7 transforming to linearity); Devore 12.3-12.4,
13.1-13.2. Free companion: OpenIntro Statistics, Chapter 8.

Data: `hubble_1929` (E. Hubble's Table 1 of 1929, real, transcribed for the course from the article),
`michelson_1879` (real), `planets_nasa` (real) and `spring_calibration` (**generated for the course**, its
model stated: not data of any real spring). The five galaxies of Section 3 and the tool of Exercise 1 are
**made up**.

**What you will learn.**
1. The least-squares line y-hat = b0 + b1 x: b1 = Sxy/Sxx, b0 = y-bar - b1 x-bar; it passes through
   (x-bar, y-bar) and its residuals add to 0.
2. R^2 = 1 - SSE/Syy, the share of the variation of y explained by the line; s = sqrt(SSE/(n - 2)).
3. The model Y = beta_0 + beta_1 x + e: the t test and the interval for the slope; the interval for the
   mean response and the wider interval for one new reading.
4. Residual plots show what R^2 hides; logarithms can straighten a power law.
5. The line of y on x is not the line of x on y; predicting outside the data is a guess.

**Taught here before use.** "explanatory and response variable", "least squares", "fitted value",
"residual", "R^2", "leverage": Section 1; `sl.fit_line`, `sl.scatter(ax, x, y, fit=line)`: Section 3;
"standard error of the slope", "mean response", "prediction interval", "transformation": Section 8;
`sl.regression_table`, `sl.predict`, `sl.residual_plots`, `np.log10`: Sections 10-12; `sl.critical("t",
0.025, df=18)` as in notebook 14.

**Plan.** Session 23, in class (10 minutes): run everything, worked example 1 (Section 3, five galaxies by
hand, then `sl.fit_line`) and slider 6.1; at home: the rest of Part 1 and Exercises 1-3, about 39 minutes
(59 for the weakest student). Session 24, in class (10 minutes): worked example 3 (Section 10, the spring's
regression table) and slider 14.1; at home: the rest of Part 2 and Exercises 4-6, about 40 minutes (60 for
the weakest).
""")

md(r"""
# Part 1 - Session 23: the least-squares line

## 1. Theory in brief

* **Two variables.** The **explanatory variable** x (set or measured first: a distance, a load) and the
  **response** y (what we want to predict). A scatter plot first, always.
* **The line.** For a line y = b0 + b1 x, the **fitted value** of point i is y-hat_i = b0 + b1 x_i and its
  **residual** is e_i = y_i - y-hat_i (positive: the point is above the line). **Least squares** chooses b0
  and b1 that make SSE = sum e_i^2 smallest (Ross 9.2; Devore 12.2):

  Sxx = sum (x - x-bar)^2, Sxy = sum (x - x-bar)(y - y-bar), Syy = sum (y - y-bar)^2;
  **b1 = Sxy / Sxx**, **b0 = y-bar - b1 x-bar**.

  The line passes through (x-bar, y-bar); the residuals add to 0. b1 has the unit of y per unit of x.
* **How good is it?** **R^2 = 1 - SSE/Syy**: the share of the variation of y (Syy) that the line
  explains. R^2 = 1: every point on the line; R^2 = 0: the line explains nothing. R^2 does NOT say that a
  straight line is the right model (Section 13). The scatter about the line: **s = sqrt(SSE/(n - 2))**
  (n - 2: two numbers, b0 and b1, were estimated).
* **R^2 without the residuals.** SSE = Syy - b1 Sxy, so **R^2 = Sxy^2/(Sxx Syy)**: three sums are enough
  (both routes give the same R^2).
* **Leverage.** A point far from x-bar pulls the slope much more than a point near x-bar (slider 6.2).
* **Notation.** The course writes b0, b1 for the estimates of the model's beta_0, beta_1 (Devore writes
  beta_0-hat, beta_1-hat; Ross writes alpha, beta for the model and A, B for the estimators).
  `sl.fit_line(x, y)` prints every step; `sl.scatter(ax, x, y, fit=line)` draws the line.
""")

code(setup_code(16))

md(r"""
## 2. The data first: Hubble's nebulae (1929)

In 1929 Edwin Hubble published the distances of 24 nebulae (galaxies), estimated from their brightest
stars, with their velocities measured from the shift of their spectra (positive: moving away). The
distances are in megaparsecs, Mpc: 1 Mpc = 10^6 parsecs, and 1 parsec is about 3.26 light-years. The table
was transcribed for the course from the article (Proceedings of the National Academy of Sciences 15,
Table 1; `sl.source("hubble_1929")`). Look before any number: do the farther galaxies move away faster?
""")

code(r"""
hubble = sl.load("hubble_1929")
DISTANCE, VELOCITY = "distance [Mpc]", "velocity [km/s]"
fig, ax = plt.subplots(figsize=FIGURE_SIZE)
ax.plot(hubble[DISTANCE], hubble[VELOCITY], "o", fillstyle="none")
ax.axhline(0, color="black", linewidth=1)
ax.set_xlabel(DISTANCE + "  (1 Mpc = 10^6 parsecs)")
ax.set_ylabel(VELOCITY)
ax.set_title("Hubble 1929: 24 nebulae")
plt.show()
""")

md(r"""
## 3. Worked example 1 (astronomy, made up): five galaxies by hand

Distances x = 2, 4, 6, 8, 10 Mpc; recession velocities y = 140, 290, 400, 560, 660 km/s.

**By hand.** x-bar = 6, y-bar = 410. The deviations x - x-bar = -4, -2, 0, 2, 4 and y - y-bar = -270,
-120, -10, 150, 250:
* Sxx = 16 + 4 + 0 + 4 + 16 = **40**; Sxy = 1080 + 240 + 0 + 300 + 1000 = **2620**; Syy = **172400**;
* b1 = 2620/40 = **65.5 km/s per Mpc**; b0 = 410 - 65.5 x 6 = **17 km/s**;
* fitted values 148, 279, 410, 541, 672; residuals **-8, 11, -10, 19, -12** (they add to 0);
* SSE = 64 + 121 + 100 + 361 + 144 = **790**; R^2 = 1 - 790/172400 = **0.9954**; s = sqrt(790/3) =
  **16.23 km/s**.

`sl.fit_line` prints the same steps; numpy's `polyfit` and scipy's `linregress` check.
""")

code(r"""
GALAXY_X = np.array([2.0, 4.0, 6.0, 8.0, 10.0])          # Mpc (made up)
GALAXY_V = np.array([140.0, 290.0, 400.0, 560.0, 660.0])  # km/s (made up)
galaxies = sl.fit_line(GALAXY_X, GALAXY_V, x_unit="Mpc", y_unit="km/s")
slope, intercept = np.polyfit(GALAXY_X, GALAXY_V, 1)
check = stats.linregress(GALAXY_X, GALAXY_V)
print(f"numpy polyfit: b1 = {slope:.4f}, b0 = {intercept:.4f}; scipy linregress: R^2 = "
      f"{check.rvalue ** 2:.4f}")
assert np.isclose(galaxies.b1, slope) and np.isclose(galaxies.b0, intercept)
fig, ax = plt.subplots(figsize=FIGURE_SIZE)
sl.scatter(ax, GALAXY_X, GALAXY_V, fit=galaxies, x_unit="Mpc", y_unit="km/s")
plt.show()
""")

md(r"""
## 4. Worked example 2 (astronomy, real): Hubble's law in 1929

The same function on Hubble's 24 nebulae. The slope is his estimate of the expansion rate: the velocity
gained per megaparsec of distance, in km/s per Mpc. Compare it, in words, with the made-up universe of
Section 3 (65.5 km/s per Mpc): Hubble's galaxies seemed to recede about seven times faster per Mpc, and
they scatter much more about the line (R^2 well below 1: his distances and velocities were rough).
""")

code(r"""
hubble_line = sl.fit_line(hubble[DISTANCE], hubble[VELOCITY])
fig, ax = plt.subplots(figsize=FIGURE_SIZE)
sl.scatter(ax, hubble[DISTANCE], hubble[VELOCITY], fit=hubble_line)
ax.set_title(f"Hubble 1929: slope {hubble_line.b1:.0f} km/s per Mpc")
plt.show()
""")

md(r"""
## 5. The model and where it fails

**(a) The line of x on y is another line.** For the five galaxies, the least-squares line of distance ON
velocity has slope Sxy/Syy = 2620/172400 = **0.015197 Mpc per km/s**; turned around it gives 1/0.015197 =
**65.80 km/s per Mpc**, not 65.5. The two lines agree only when R^2 = 1: exactly, 65.5/R^2 = 65.5/0.9954 =
65.80. To predict y from x, use the line of y on x.

**(b) A systematic error the line cannot see.** Hubble's distances were later found far too small (the
calibration of his distance indicators). Two modern measurements of the slope give **67.4** (the Planck
satellite, 2018) and **73.0** km/s per Mpc (the SH0ES team, 2022): his slope printed above is several times
too large. A regression measures the scatter about the line, not a bias of every x (as Michelson's speeds in
notebook 14). Hubble himself fitted another model, with three more terms for the motion of the Sun (his
printed solution: K = 465 km/s per 10^6 parsecs); the course's straight line gives a value near it.
""")

code(r"""
x_on_y = galaxies.sxy / galaxies.syy
print(f"x on y: slope {x_on_y:.6f} Mpc per km/s; turned around 1 / {x_on_y:.6f} = {1 / x_on_y:.2f} "
      "km/s per Mpc")
print(f"b1 / R^2 = {galaxies.b1} / {galaxies.r2:.4f} = {galaxies.b1 / galaxies.r2:.2f}  (the exact identity)")
assert np.isclose(1 / x_on_y, galaxies.b1 / galaxies.r2)
""")

md(r"""
## 6. Sliders

### 6.1 The slope that makes SSE smallest

A line through (x-bar, y-bar) of the five galaxies with slope b; the residuals are drawn as vertical
segments and SSE is in the title. Before you move it: which slope makes SSE smallest? How large is SSE at
b = 60?
""")

code(r"""
SLOPE_RANGE = (40.0, 90.0, 0.5)               # km/s per Mpc
START_SLOPE = SLOPE_RANGE[0]


def show_sse(b=START_SLOPE):
    line_y = galaxies.ybar + b * (GALAXY_X - galaxies.xbar)
    sse = float(((GALAXY_V - line_y) ** 2).sum())
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.plot(GALAXY_X, GALAXY_V, "o", fillstyle="none")
    ax.plot(GALAXY_X, line_y, "--")
    ax.vlines(GALAXY_X, line_y, GALAXY_V, color="C3")
    ax.set_xlabel("distance [Mpc]")
    ax.set_ylabel("velocity [km/s]")
    ax.set_title(f"slope b = {b:.1f}: SSE = {sse:.0f}")
    plt.show()


show_sse()
""")

code(r"""
interact(show_sse, b=FloatSlider(value=START_SLOPE, min=SLOPE_RANGE[0], max=SLOPE_RANGE[1],
                                 step=SLOPE_RANGE[2], description="slope b", continuous_update=False));
""")

md(r"""
*The static plot shows* b = 40. (Answer: b = 65.5, the least-squares slope, SSE 790; at 60, SSE = 2000:
SSE(b) = Syy - 2 b Sxy + b^2 Sxx = 172400 - 314400 + 144000.)

### 6.2 Leverage: move one galaxy

The velocity of one galaxy (galaxy 3, at x = 6 = x-bar, or galaxy 5, at x = 10) is raised by 0 to 200 km/s;
the fitted line is drawn again. Before you move it: which galaxy changes the slope, the middle one or the
last? By how much per 100 km/s?
""")

code(r"""
MOVE_RANGE = (0.0, 200.0, 10.0)               # km/s added to one galaxy's velocity
GALAXY_RANGE = (3, 5, 2)                      # galaxy 3 (the middle) or galaxy 5 (the last)


def show_move(galaxy=GALAXY_RANGE[0], added=MOVE_RANGE[0]):
    moved = GALAXY_V.copy()
    moved[galaxy - 1] += added
    fit = sl.fit_line(GALAXY_X, moved, show=False)
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.plot(GALAXY_X, moved, "o", fillstyle="none")
    ax.plot(GALAXY_X, galaxies.b0 + galaxies.b1 * GALAXY_X, ":", label="the line of Section 3")
    ax.plot(GALAXY_X, fit.b0 + fit.b1 * GALAXY_X, "--", label=f"b1 = {fit.b1:.1f}, b0 = {fit.b0:.1f}")
    ax.set_xlabel("distance [Mpc]")
    ax.set_ylabel("velocity [km/s]")
    ax.set_title(f"galaxy {galaxy} raised by {added:.0f} km/s")
    ax.legend()
    plt.show()


show_move()
""")

code(r"""
interact(show_move, galaxy=IntSlider(value=GALAXY_RANGE[0], min=GALAXY_RANGE[0], max=GALAXY_RANGE[1],
                                     step=GALAXY_RANGE[2], description="galaxy", continuous_update=False),
         added=FloatSlider(value=MOVE_RANGE[0], min=MOVE_RANGE[0], max=MOVE_RANGE[1], step=MOVE_RANGE[2],
                           description="km/s added", continuous_update=False));
""")

md(r"""
*The static plot shows* galaxy 3 not moved. (Answer: only galaxy 5 changes the slope: +10 km/s per Mpc for
each 100 km/s, since its x is 4 Mpc from x-bar: 100 x 4/40; galaxy 3, at x = x-bar, changes the intercept
only (slope change 0). A point far from x-bar has a large **leverage**.)

## 7. Exercises of Part 1 (Session 23)

Each has four steps: (a) predict; (b) by hand, then check; (c) with code; (d) interpret. Each says how
many decimals are enough. A word answer is typed in quotes: `"yes"` or `"no"`. If a cell says that a name
is not defined (a `NameError`), the cells above have not run: run the whole notebook first.

**Exercise 1 - Tool wear (mechanical design, made up).** A cutting tool's flank wear (the width of the worn
band on its cutting edge) is measured after 5, 10, 15, 20, 25 minutes of cutting: 0.121, 0.168, 0.249,
0.288, 0.374 mm.
(a) Predict: will the wear after 22 minutes be above 0.30 mm?
(b) By hand (the cell below prints the deviations): Sxx, Sxy; b1 (in mm per minute, six decimals); b0 (four
decimals); Syy (six decimals) and R^2 (four decimals; 1 - SSE/Syy or Sxy^2/(Sxx Syy), Section 1); the
predicted wear at 22 minutes (four decimals). Then run the cell.
(c) With code: `sl.fit_line(minutes, wear)` and `sl.scatter` with the line (printed once your answers are
correct).
(d) Interpret: why is predicting the wear at 60 minutes from this line a guess (extrapolation)?
""")

code(r"""
minutes = np.array([5.0, 10.0, 15.0, 20.0, 25.0])
wear = np.array([0.121, 0.168, 0.249, 0.288, 0.374])                 # mm (made up)
AT_MINUTES = 22.0
print("x - x-bar:", minutes - minutes.mean())
print("y - y-bar:", np.round(wear - wear.mean(), 4))
""")

code(r"""
my_b1_wear = None               # b1 = Sxy / Sxx, mm per minute
my_b0_wear = None               # b0 = y-bar - b1 x-bar, mm
my_r2_wear = None               # R^2 = 1 - SSE / Syy
my_wear_22 = None               # b0 + b1 x 22, mm

_fit = sl.fit_line(minutes, wear, show=False)
checks = [sl.check("Exercise 1, b1", my_b1_wear, _fit.b1, atol=5e-6,
                   mistakes=[(_fit.sxy / _fit.syy, sl.MISTAKE_X_ON_Y)]),
          sl.check("Exercise 1, b0", my_b0_wear, _fit.b0, atol=5e-5),
          sl.check("Exercise 1, R^2", my_r2_wear, _fit.r2, atol=5e-5,
                   mistakes=[(np.sqrt(_fit.r2), sl.MISTAKE_R_FOR_R2)]),
          sl.check("Exercise 1, wear at 22 min", my_wear_22, _fit.b0 + _fit.b1 * AT_MINUTES, atol=5e-5)]
if sl.solved(checks):
    sl.fit_line(minutes, wear, x_unit="min", y_unit="mm")
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    sl.scatter(ax, minutes, wear, fit=_fit, x_unit="min", y_unit="mm")
    plt.show()
""")

md(r"""
**Exercise 2 - Michelson and the temperature (physics, real data).** Michelson recorded the air temperature
(58 to 90 degF) with each of his 100 speeds of light.
(a) Predict: do warmer days give higher speeds, and does the temperature explain much?
(b) By hand, from the Sxx, Sxy and Syy that the cell below prints: b1 (km/s per degF, three decimals) and R^2
(four decimals). Then run the cell.
(c) With code: `sl.fit_line(temperature, speed)` and the scatter with the line (printed once your answers
are correct).
(d) Interpret: what share of the variation of the speeds does the temperature explain, in one sentence?
""")

code(r"""
michelson = sl.load("michelson_1879", show=False)
temperature, speed = michelson["temperature [degF]"], michelson["speed [km/s]"]
dt, dv = temperature - temperature.mean(), speed - speed.mean()
print(f"n = {len(speed)}: Sxx = {(dt ** 2).sum():.2f}, Sxy = {(dt * dv).sum():.1f}, "
      f"Syy = {(dv ** 2).sum():.1f}")
""")

code(r"""
my_b1_temperature = None        # b1 = Sxy / Sxx, km/s per degF
my_r2_temperature = None        # R^2 = Sxy^2 / (Sxx Syy) = 1 - SSE / Syy

_fit = sl.fit_line(temperature, speed, show=False)
checks = [sl.check("Exercise 2, b1", my_b1_temperature, _fit.b1, atol=5e-4,
                   mistakes=[(_fit.sxy / _fit.syy, sl.MISTAKE_X_ON_Y)]),
          sl.check("Exercise 2, R^2", my_r2_temperature, _fit.r2, atol=5e-5,
                   mistakes=[(np.sqrt(_fit.r2), sl.MISTAKE_R_FOR_R2)])]
if sl.solved(checks):
    michelson_line = sl.fit_line(temperature, speed)
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    sl.scatter(ax, temperature, speed, fit=michelson_line)
    plt.show()
""")

md(r"""
**Exercise 3 - A straight line for the planets? (astronomy, real data).** The eight planets' orbital periods
against their distances from the Sun (Pluto is left out: its `type` is "dwarf planet").
(a) Predict: will a straight line fit, with R^2 near 1?
(c) With code first: `sl.fit_line(distance, period)` (cell below): R^2 (four decimals).
(b) Read the printed residuals, in order of distance: how many are positive? Their signs make a pattern.
(d) Interpret: is a high R^2 proof that the straight line is right? Type `"yes"` or `"no"`.
""")

code(r"""
planets = sl.load("planets_nasa", show=False)
eight = planets[planets["type"] == "planet"]
distance, period = eight["distance from the Sun [10^6 km]"], eight["orbital period [d]"]
YES_NO = ("yes", "no")
planet_line = sl.fit_line(distance, period)
""")

code(r"""
my_r2_planets = None            # R^2 of the straight line (four decimals)
my_positive = None              # how many residuals are positive
my_proof = None                 # "yes" or "no", in quotes

_positive = int((planet_line.residuals > 0).sum())
_proof = YES_NO[1] if 0 < _positive < planet_line.n else YES_NO[0]
checks = [sl.check("Exercise 3, R^2", my_r2_planets, planet_line.r2, atol=5e-5),
          sl.check("Exercise 3, positive residuals", my_positive, _positive),
          sl.check_choice("Exercise 3, proof", my_proof, _proof, YES_NO)]
if sl.solved(checks):
    print("signs in order of distance:", " ".join("+" if e > 0 else "-" for e in planet_line.residuals))
""")

md(r"""
---

# Part 2 - Session 24: inference, prediction, residuals

## 8. Theory in brief

* **The model** (Ross 9.3; Devore 12.1): Y = beta_0 + beta_1 x + e, the errors e independent, normal, mean 0,
  the same SD sigma at every x. b0, b1 estimate beta_0, beta_1; s = sqrt(SSE/(n - 2)) estimates sigma.
* **The slope** (Ross 9.4; Devore 12.3): the **standard error of the slope** SE(b1) = s/sqrt(Sxx); t = (b1 -
  beta_1,0)/SE(b1) has the t distribution with **n - 2** degrees of freedom when H0: beta_1 = beta_1,0 holds
  (beta_1,0: the slope that H0 states); the interval b1 +- t_(alpha/2, n - 2) SE(b1). The usual H0 is beta_1 =
  0 (no linear relation). `sl.regression_table(line)` prints the table of b0 and b1 (estimate, SE, t, p,
  interval); its F line is the square of the slope's t (Session 27).
* **At a new x0** (Ross 9.4.3-9.4.4; Devore 12.4): the fitted value y-hat = b0 + b1 x0;
  * the **mean response** (the line's height at x0): y-hat +- t s sqrt(1/n + (x0 - x-bar)^2/Sxx);
  * **one new reading** (the **prediction interval**): y-hat +- t s sqrt(1 + 1/n + (x0 - x-bar)^2/Sxx),
    wider, because a new reading also varies by s about the line.
  Both are narrowest at x0 = x-bar. `sl.predict(line, x0, kind="mean")` or `kind="new"`.
* **Residual plots** (Ross 9.6; Devore 13.1): residuals against x and against the fitted values should be a
  band without pattern; a curve says the straight line is the wrong model, a growing spread says sigma is
  not constant. `sl.residual_plots(line)`.
* **A transformation** (Ross 9.7; Devore 13.2): a power law y = c x^p is a straight line in logarithms:
  log10 y = log10 c + p log10 x.
""")

md(r"""
## 9. The data first: a spring calibrated with known loads

`spring_calibration` (**generated for the course**, its model stated in the catalog): ten loads from 0.5 to
5.0 N, each hung twice; the extension of the spring read on a ruler to 0.1 mm.
""")

code(r"""
spring = sl.load("spring_calibration")
LOAD, EXTENSION = "load [N]", "extension [mm]"
fig, ax = plt.subplots(figsize=FIGURE_SIZE)
ax.plot(spring[LOAD], spring[EXTENSION], "o", fillstyle="none")
ax.set_xlabel(LOAD)
ax.set_ylabel(EXTENSION)
plt.show()
""")

md(r"""
## 10. Worked example 3 (physics, generated): Hooke's law and the regression table

`sl.regression_table` on the spring: b1 = **4.7836 mm per N**; SE(b1) = s/sqrt(Sxx) = **0.04622**; t =
b1/SE(b1) = **103.5** on 18 degrees of freedom: the slope is clearly not 0. With t_(0.025, 18) = **2.101**
(table) the 95 % interval for beta_1 is **[4.6865, 4.8807]** mm per N. The intercept b0 = **1.570 mm** (SE
**0.1434**; interval **[1.2687, 1.8713]**) is the pointer's zero offset (its reading at zero load). s =
**0.2969 mm**, R^2 = **0.9983**.
The spring's stiffness is k = 1/b1 = **0.2090 N per mm = 209.05 N/m** (the generator's 208.33 N/m). The
table's F line is "the square of t for one slope (Session 27)".
""")

code(r"""
MM_PER_M = 1000.0
spring_line = sl.fit_line(spring[LOAD], spring[EXTENSION], show=False)
table = sl.regression_table(spring_line)
b1, se_b1 = table.rows.loc["b1", "estimate"], table.rows.loc["b1", "SE"]
print(f"b0 = {spring_line.b0:.3f} mm; k = 1 / b1 = {1 / b1:.4f} N per mm = {MM_PER_M / b1:.2f} N/m")
check = stats.linregress(spring[LOAD], spring[EXTENSION])
assert np.isclose(se_b1, check.stderr) and np.isclose(table.f, (b1 / se_b1) ** 2)
""")

md(r"""
## 11. Worked example 4 (physics, generated): the mean extension and one new reading at 3.2 N

Fitted value at 3.2 N: **16.878 mm**. The 95 % interval for the MEAN extension at 3.2 N is **[16.731,
17.024]** mm; the 95 % prediction interval for ONE new reading is **[16.237, 17.518]** mm, wider because a
new reading also varies by s. `sl.predict` prints both formulas.
""")

code(r"""
AT_LOAD = 3.2                                  # N
mean_32 = sl.predict(spring_line, AT_LOAD, kind="mean")
new_32 = sl.predict(spring_line, AT_LOAD, kind="new", show=False)
print(f"fitted {mean_32.estimate:.3f} mm; mean [{mean_32.lower:.3f}, {mean_32.upper:.3f}]; "
      f"new [{new_32.lower:.3f}, {new_32.upper:.3f}] mm")
""")

md(r"""
## 12. Worked example 5 (astronomy, real): Kepler's third law by a log-log line

For the eight planets, log10(period) against log10(distance): slope **1.4978**, intercept **-0.6951**, R^2
**0.9999985**: the period grows as the distance to the power 3/2 (Kepler's third law: T^2 proportional to
a^3). `sl.residual_plots` on the straight line of Exercise 3 and on the log-log line: the curved pattern
disappears.
""")

code(r"""
kepler = sl.fit_line(np.log10(distance), np.log10(period), show=False)
print(f"log-log: slope {kepler.b1:.4f}, intercept {kepler.b0:.4f}, R^2 {kepler.r2:.7f}")
fig, axes = plt.subplots(2, 3, figsize=(11, 6))
sl.residual_plots(planet_line, axes[0])
sl.residual_plots(kepler, axes[1])
axes[0][0].set_title("straight line: a curve")
axes[1][0].set_title("log-log line: no pattern")
fig.tight_layout()
plt.show()
""")

md(r"""
## 13. The model and where it fails

**(a) A pattern in the residuals.** In order of distance, the residuals of the straight line for the
planets follow the pattern of signs you read in Exercise 3: a curve that the line misses. Worked example 5
is the cure.

**(b) Hooke's law holds only in the elastic range.** The spring was loaded up to 5.0 N. A prediction at 20
N is outside the data and outside the law: no data there, by design (`sl.predict` warns).
""")

code(r"""
OUTSIDE_LOAD = 20.0                            # N: four times the largest load of the data
sl.predict(spring_line, OUTSIDE_LOAD, kind="new");
""")

md(r"""
## 14. Sliders

### 14.1 The two bands around the spring's line

The load x0 moves from 0 to 6 N; the 95 % bands for the mean response and for one new reading are drawn
around the line, with their half-widths at x0 and t s in the title. Before you move it: where are the bands
narrowest? Can the half-width of the prediction band ever be below t s?
""")

code(r"""
LOAD_RANGE = (0.0, 6.0, 0.05)                  # N
GRID = np.linspace(LOAD_RANGE[0], LOAD_RANGE[1], 121)
T_SPRING = sl.critical("t", (1 - sl.DEFAULT_CONFIDENCE) / 2, df=spring_line.n - 2)


def half_widths(x0):
    lead = 1 / spring_line.n + (x0 - spring_line.xbar) ** 2 / spring_line.sxx
    return T_SPRING * spring_line.s * np.sqrt(lead), T_SPRING * spring_line.s * np.sqrt(1 + lead)


def show_bands(x0=LOAD_RANGE[0]):
    fitted = spring_line.b0 + spring_line.b1 * GRID
    mean_half, new_half = half_widths(GRID)
    at_mean, at_new = half_widths(x0)
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.plot(spring[LOAD], spring[EXTENSION], "o", fillstyle="none")
    ax.plot(GRID, fitted, "-", color="black")
    ax.fill_between(GRID, fitted - new_half, fitted + new_half, alpha=0.2, label="one new reading")
    ax.fill_between(GRID, fitted - mean_half, fitted + mean_half, alpha=0.5, label="mean response")
    ax.axvline(x0, color="C3", linestyle="--")
    ax.set_xlabel(LOAD)
    ax.set_ylabel(EXTENSION)
    ax.set_title(f"x0 = {x0:.2f} N: half-widths {at_mean:.4f} (mean) and {at_new:.4f} (new) mm; "
                 f"t s = {T_SPRING * spring_line.s:.4f}")
    ax.legend(loc="upper left")
    plt.show()


show_bands()
""")

code(r"""
interact(show_bands, x0=FloatSlider(value=LOAD_RANGE[0], min=LOAD_RANGE[0], max=LOAD_RANGE[1],
                                    step=LOAD_RANGE[2], description="x0 [N]", continuous_update=False));
""")

md(r"""
*The static plot shows* x0 = 0. (Answer: narrowest at x0 = x-bar = 2.75 N, half-widths 0.1395 and 0.6391 mm;
no: the prediction half-width is at least t s sqrt(1 + 1/n) = 0.6391 mm, more than t s = 0.6237 mm.)

### 14.2 Which power straightens the planets?

A straight-line fit of T^q (the period to a power q) against the distance a, for the eight planets; R^2
in the title. Before you move it: which power makes the line straightest?
""")

code(r"""
POWER_RANGE = (0.40, 1.20, 0.01)


def show_power(q=POWER_RANGE[0]):
    powered = period.to_numpy() ** q
    fit = sl.fit_line(distance, powered, show=False)
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    sl.scatter(ax, distance, powered, fit=fit)
    ax.set_ylabel(f"period^{q:.2f}")
    ax.set_title(f"q = {q:.2f}: R^2 = {fit.r2:.5f}")
    plt.show()


show_power()
""")

code(r"""
interact(show_power, q=FloatSlider(value=POWER_RANGE[0], min=POWER_RANGE[0], max=POWER_RANGE[1],
                                   step=POWER_RANGE[2], description="power q", continuous_update=False));
""")

md(r"""
*The static plot shows* q = 0.40. (Answer: about q = 2/3, the power of Kepler's law, T^(2/3) proportional to
a: the slider's best step is 0.67 (R^2 0.99999 in the title; 0.99998 at q = 2/3 exactly; the best value of a
fine grid is 0.672); at q = 1, R^2 is that of Exercise 3.)

## 15. Exercises of Part 2 (Session 24)

Each has four steps, as in Part 1. A decision is typed as a word in quotes: `"reject H0"` or `"do not reject
H0"`. An interval is typed as two numbers in brackets: `(lower, upper)`. If a cell says that a name is not
defined (a `NameError`), the cells above have not run: run the whole notebook first.

**Exercise 4 - Is the spring as stiff as the maker says? (physics, generated data).** The maker's nominal
rate (the rate the maker states) is 5.0 mm per N (k = 200 N/m).
(a) Predict: from the slope's interval of Section 10, is 5.0 plausible?
(b) By hand: H0: beta_1 = 5.0, H1: beta_1 is not 5.0. t = (b1 - 5.0)/SE(b1) with the table's printed b1
and SE (three decimals); t_(0.025, 18) from the table; the decision. Then the interval for the stiffness
k = 1000/beta_1 in N/m, from the two ends of the slope's interval (two decimals; the larger slope gives the
smaller k). Then run the cell.
(c) With code: the t by one line, `(b1 - NOMINAL) / se_b1` (the names of Section 10).
(d) Interpret your decision and the interval for k for a scale built on 5.0 mm per N.
""")

code(r"""
NOMINAL = 5.0                                   # mm per N: the maker's nominal rate (k = 200 N/m)
Z95 = sl.critical("z", (1 - sl.DEFAULT_CONFIDENCE) / 2)
""")

code(r"""
my_t_nominal = None             # t = (b1 - 5.0) / SE(b1)
my_decision_nominal = None      # "reject H0" or "do not reject H0", in quotes
my_k_interval = None            # (lower, upper) in N/m

_t = (b1 - NOMINAL) / se_b1
_reject = abs(_t) > T_SPRING
_k = (MM_PER_M / table.rows.loc["b1", "upper"], MM_PER_M / table.rows.loc["b1", "lower"])
_k_z = (MM_PER_M / (b1 + Z95 * se_b1), MM_PER_M / (b1 - Z95 * se_b1))
checks = [sl.check("Exercise 4, t", my_t_nominal, _t, atol=5e-3,
                   mistakes=[(b1 / se_b1, sl.MISTAKE_SLOPE_ZERO), (-_t, sl.MISTAKE_T_SIGN)]),
          sl.check_choice("Exercise 4, decision", my_decision_nominal,
                          sl.DECISION_REJECT if _reject else sl.DECISION_KEEP, sl.DECISION_WORDS,
                          sl.DECISION_SYNONYMS),
          sl.check_interval("Exercise 4, k", my_k_interval, _k, atol=0.01,
                            mistakes=[(_k_z, sl.MISTAKE_Z_FOR_T_LINE)], say_rounded=True)]
if sl.solved(checks):
    print(f"t = ({b1:.4f} - {NOMINAL}) / {se_b1:.5f} = {_t:.3f}; |t| > {T_SPRING:.3f}")
    print(f"k from {_k[0]:.2f} to {_k[1]:.2f} N/m (the maker's 200 N/m is outside)")
""")

md(r"""
**Exercise 5 - Is Michelson's temperature slope significant? (physics, real data).** Exercise 2 found a
small R^2.
(a) Predict: will the t test of the slope still reject beta_1 = 0?
(c) With code first: `sl.regression_table(michelson_fit)` (cell below).
(b) From the printed table: t = b1/SE(b1) (three decimals); the two-sided p-value (four decimals); the
decision at 0.05. Then run the cell.
(d) Interpret your decision together with the R^2 of Exercise 2: "significant" against "important".
""")

code(r"""
michelson_fit = sl.fit_line(temperature, speed, show=False)
michelson_table = sl.regression_table(michelson_fit)
""")

code(r"""
my_t_temperature = None         # t of the slope, H0: beta_1 = 0
my_p_temperature = None         # two-sided p-value
my_decision_temperature = None  # the decision, in quotes

_row = michelson_table.rows.loc["b1"]
checks = [sl.check("Exercise 5, t", my_t_temperature, _row["t"], atol=5e-4,
                   mistakes=[(-_row["t"], sl.MISTAKE_T_SIGN)]),
          sl.check("Exercise 5, p-value", my_p_temperature, _row["p-value"], atol=5e-5,
                   mistakes=[(_row["p-value"] / 2, sl.MISTAKE_ONE_TAIL)]),
          sl.check_choice("Exercise 5, decision", my_decision_temperature,
                          sl.DECISION_REJECT if _row["p-value"] <= sl.DEFAULT_ALPHA else sl.DECISION_KEEP,
                          sl.DECISION_WORDS, sl.DECISION_SYNONYMS)]
if sl.solved(checks):
    print(f"t = {_row['t']:.3f}, p = {_row['p-value']:.4f}, R^2 = {michelson_fit.r2:.4f}")
""")

md(r"""
**Exercise 6 - Calibrating a small load (physics, generated data).** A technician hangs an unknown small load
and wants the extension the spring gives at 1.2 N.
(a) Predict: will the interval for ONE new reading at 1.2 N be wider than that for the mean extension?
(b) By hand, with the printed b0, b1, x-bar = 2.75 N, Sxx = 41.25 and s of Section 10, n = 20 readings and
t_(0.025, 18) = 2.101: the fitted value at 1.2 N (three decimals); the 95 % interval for the mean extension;
the 95 % prediction interval for one new reading (three decimals each). Then run the cell.
(c) With code: `sl.predict(spring_line, 1.2, kind="mean")` and `kind="new"` (printed once your answers are
correct).
(d) Interpret: which interval does a technician who reads ONE new extension use?
""")

code(r"""
SMALL_LOAD = 1.2                                # N
""")

code(r"""
my_fitted_small = None          # b0 + b1 x 1.2, mm
my_mean_interval = None         # (lower, upper): the mean extension at 1.2 N
my_new_interval = None          # (lower, upper): one new reading at 1.2 N

_mean = sl.predict(spring_line, SMALL_LOAD, kind="mean", show=False)
_new = sl.predict(spring_line, SMALL_LOAD, kind="new", show=False)
checks = [sl.check("Exercise 6, fitted value", my_fitted_small, _mean.estimate, atol=5e-4),
          sl.check_interval("Exercise 6, mean", my_mean_interval, (_mean.lower, _mean.upper), atol=2e-3,
                            mistakes=[((_new.lower, _new.upper), sl.MISTAKE_NEW_FOR_MEAN)], say_rounded=True),
          sl.check_interval("Exercise 6, new reading", my_new_interval, (_new.lower, _new.upper), atol=2e-3,
                            mistakes=[((_mean.lower, _mean.upper), sl.MISTAKE_MEAN_FOR_NEW)],
                            say_rounded=True)]
if sl.solved(checks):
    sl.predict(spring_line, SMALL_LOAD, kind="mean")
    sl.predict(spring_line, SMALL_LOAD, kind="new")
""")

md(r"""
## Answers

<details><summary>Click to open (try first)</summary>

* Exercise 1: x-bar = 15, Sxx = 250, Sxy = 3.13; b1 = 0.01252 mm per minute; b0 = 0.2400 - 0.01252 x 15 =
  0.0522 mm; Syy = 0.039686 and R^2 = 3.13^2/(250 x 0.039686) = 0.9874 (with Syy rounded to 0.0397 it drifts
  to 0.9871: keep Syy's six decimals); the wear at 22 minutes 0.0522 + 0.01252 x 22 = 0.3276 mm, above 0.30
  mm. (Sxy/Syy = 78.87 is the slope of minutes ON wear, the other line; r = 0.9937 is not R^2.) At 60 minutes
  the line is outside the data: a worn tool can wear faster, and the line knows nothing about it.
* Exercise 2: b1 = 2.419 km/s per degF; R^2 = 0.0702: warmer days gave slightly higher speeds, but the
  temperature explains only about 7 % of the variation of the speeds. (Sxy/Syy = 0.0290 is the slope of the
  other line; r = 0.2649 is not R^2.)
* Exercise 3: R^2 = 0.9773 (with Pluto it would be 0.9771); in order of distance the residuals have
  the signs + + + + - - - +: 5 positive, a curve, not random scatter. "no": a high R^2 does not prove that the
  straight line is right (Section 12 straightens it with logarithms).
* Exercise 4: t = (4.7836 - 5.0)/0.04622 = -4.681 (from the printed values: -4.682, accepted); |t| > 2.101:
  "reject H0": the spring is stiffer than nominal. k from 1000/4.8807 = 204.89 to 1000/4.6865 = 213.38 N/m
  (z = 1.96 in place of t would give a too narrow interval).
  A scale built on 5.0 mm per N reads every load about 4 % too low.
* Exercise 5: t = 2.720 on 98 degrees of freedom; p = 0.0077; "reject H0": the slope is not zero
  (significant), but R^2 = 0.0702: the temperature explains little of the scatter (not important). With many
  data a small effect is significant. The temperature may also stand for the day of the run (a lurking
  variable: the runs were made on different days, which notebook 19 compares), so the slope does not show a
  cause.
* Exercise 6: fitted 1.570 + 4.7836 x 1.2 = 7.3104 mm; mean [7.105, 7.516] mm; one new reading [6.654,
  7.967] mm, much wider (the "1 +" under the root). The technician who reads ONE extension uses the
  prediction interval.
</details>
""")


# ================================================================================================
if __name__ == "__main__":
    NOTEBOOK.main()
