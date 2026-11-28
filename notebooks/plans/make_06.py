"""Build notebook 06, "Conditional probability, independence, reliability", from the cells below.

    python plans/make_06.py              # write and execute (outputs are stored)
    python plans/make_06.py --no-run     # write only

Run from the notebooks folder. Session 7 (Quiz 1 at its end). Data: US unemployment and inflation,
EUR/USD returns (real), and component_lifetimes (generated for the course, its model stated).
"""

from nbbuild import Builder, setup_code

NOTEBOOK = Builder("06_Conditional_Probability_Reliability.ipynb", __doc__)
md, code = NOTEBOOK.md, NOTEBOOK.code

md(r"""
# 06 - Conditional probability, independence, reliability

**MATH 205 - Statistics.** Lecture plan: Session 7 (Quiz 1 at the end of the session).

**References.** Ross 3.6 (conditional probability), 3.7 (its first part: the law of total probability),
3.8 (independent events, systems of components in series and in parallel); Devore 2.4 (conditional
probability, the multiplication rule, total probability) and 2.5 (independence, series-parallel
systems). Free companion: OpenIntro Statistics, Section 3.2. Data: US unemployment and inflation
1948-2024 and EUR/USD returns 2015-2024 (FRED); `component_lifetimes`, 150 pumps and 150 valves,
**generated for the course** with a stated model (not measurements of real pumps).

**What you will learn.**
1. Conditional probability from a two-way table and from the definition.
2. The multiplication rule (draws without replacement) and the law of total probability.
3. Independence, tested by P(EF) = P(E) P(F).
4. The reliability of series, parallel and mixed systems of independent components, and what a common
   cause does to it.

**Plan.** In class (Session 7, 10 minutes, before Quiz 1): run everything, Section 4 (the pump station)
and the slider 6.1. At home (about 55 minutes): the rest, and Exercises 1-5.
""")

md(r"""
## 1. Theory in brief

* **Conditional probability** (Ross 3.6): P(E | F) = P(EF) / P(F), for P(F) > 0: the share of the
  outcomes of F in which E also happens. From a table of counts: divide the count of the cell by the
  total of its row (or column).
* **Multiplication rule:** P(EF) = P(F) P(E | F). Drawing without replacement: P(first good and second
  good) = P(first good) P(second good | first good).
* **Total probability** (Ross 3.7): if no two of F_1, ..., F_n can happen together (they are **mutually
  exclusive**) and one of them must happen (together they make up S), P(E) = sum P(F_i) P(E | F_i); with two
  cases, P(E) = P(F) P(E | F) + P(F^c) P(E | F^c).
* **Independence** (Ross 3.8): E and F are independent when P(EF) = P(E) P(F), that is P(E | F) = P(E)
  (when P(F) > 0): knowing F does not change the chance of E. For shares of data "equal" is never exact;
  how close is close enough is a test (Session 26). **Not the same as mutually exclusive:** two events of
  positive probability that cannot happen together (P(EF) = 0) are never independent: knowing that one
  happened tells you that the other did not.
* **Reliability** (Ross 3.8; Devore 2.5): R = P(the component or system works for the mission time).
  Independent components: **series** (all must work) R = p_1 p_2 ... p_n, for example three of 0.95:
  0.95^3 = 0.857375; **parallel** (one is enough) R = 1 - (1 - p_1) ... (1 - p_n). A mixed system is
  computed block by block, from the inside out.
""")

code(setup_code(6, "import itertools\nfrom fractions import Fraction"))

md(r"""
## 2. The data first

US unemployment and 12-month inflation, month by month from 1948 to 2024: the two lines move in very
different ways in different decades.
""")

code(r"""
macro = sl.load("us_unemployment_inflation")
unemployment = macro["unemployment rate [%]"]
inflation = macro["inflation over 12 months [%]"]
years = macro["month"].str[:4].astype(int) + (macro["month"].str[5:7].astype(int) - 1) / 12
fig, ax = plt.subplots(figsize=FIGURE_SIZE)
ax.plot(years, unemployment, label="unemployment rate [%]")
ax.plot(years, inflation, label="inflation over 12 months [%]")
ax.axhline(5, color="C0", linestyle=":", linewidth=1)
ax.axhline(4, color="C1", linestyle=":", linewidth=1)
ax.set_xlabel("year")
ax.set_ylabel("[%]")
ax.legend(loc="upper left")
plt.show()
""")

md(r"""
## 3. Worked example 1: a two-way table of real data (economics)

Call L = "unemployment below 5 %" and H = "inflation above 4 %". Of the 924 months, 333 are L months,
278 are H months, and 86 are both. By hand: P(H) = 278/924 = 0.3009; P(H | L) = 86/333 = 0.2583; P(H |
L^c) = (278 - 86)/(924 - 333) = 192/591 = 0.3249. High inflation was clearly **less** frequent in the
months of low unemployment (a gap of 0.07): in these data H and L do not look independent. A test
(Session 26) makes "clearly" precise; it will also have to remember that consecutive months are not
independent trials. `pd.crosstab` counts the four cells and `sl.conditional_table` divides each row by
its total.
""")

code(r"""
low = (unemployment < 5).rename("unemployment below 5 %")
high = (inflation > 4).rename("inflation above 4 %")
counts = pd.crosstab(low, high)
print(counts)
given_low = sl.conditional_table(counts)
print(f"P(H) = {high.mean():.4f}; P(H | L) = {given_low.loc[True, True]:.4f}; "
      f"P(H | L^c) = {given_low.loc[False, True]:.4f}")
""")

md(r"""
**Exact independence: two dice.** E = "the first die is even", F = "the sum is even", G = "the sum is at
least 10". By listing the 36 outcomes: P(E) = 1/2, P(F) = 1/2, P(EF) = 9/36 = 1/4 = P(E) P(F):
independent. But P(EG) = 4/36 = 1/9, while P(E) P(G) = 1/2 x 1/6 = 1/12: dependent; indeed P(G | E) =
2/9 is more than P(G) = 1/6 (the high sums need high, mostly even, faces).
""")

code(r"""
S = set(itertools.product(range(1, 7), repeat=2))


def P(event):
    return Fraction(len(event), len(S))


E = {o for o in S if o[0] % 2 == 0}
F = {o for o in S if (o[0] + o[1]) % 2 == 0}
G = {o for o in S if o[0] + o[1] >= 10}
print("P(E) =", P(E), "| P(F) =", P(F), "| P(EF) =", P(E & F), "| P(G) =", P(G), "| P(EG) =", P(E & G),
      "| P(E) P(G) =", P(E) * P(G), "| P(G | E) =", P(E & G) / P(E))
print("E and F")
sl.independence(float(P(E)), float(P(F)), float(P(E & F)))
print("E and G")
sl.independence(float(P(E)), float(P(G)), float(P(E & G)), labels=("E", "G"));
""")

md(r"""
## 4. Worked example 2: a pump station (mechanical design)

A pump station works if its valve V works **and** at least one of its two pumps P1, P2 works: V in
series with (P1 parallel P2). The mission lasts 1000 hours. From the life test of `component_lifetimes`
(generated: pumps Weibull with shape 1.5 and scale 3000 h, valves exponential with mean 4000 h; Session
13 explains these models): **124 of 150 pumps and 115 of 150 valves lasted beyond 1000 h**, shares
0.8267 and 0.7667. The generating model's values are R_P = exp(-(1000/3000)^1.5) = 0.8249 and R_V =
exp(-1000/4000) = 0.7788.

By hand, from the inside out: the two pumps in parallel, 1 - (1 - 0.8249)^2 = 0.9694; the station,
0.7788 x 0.9694 = **0.7549**. With the data's shares instead: 0.7667 x (1 - (1 - 0.8267)^2) = 0.7436.
""")

code(r"""
life = sl.load("component_lifetimes")
MISSION_H = 1000.0
beyond = life[life["lifetime [h]"] > MISSION_H].groupby("component").size()
share = beyond / life.groupby("component").size()
print("units beyond 1000 h", beyond.to_dict(), "| shares", share.round(4).to_dict())
CLASSES = 40
edges = np.linspace(0, life["lifetime [h]"].max(), CLASSES + 1)      # the same classes for both
fig, ax = plt.subplots(figsize=FIGURE_SIZE)
for kind, group in life.groupby("component"):
    ax.hist(group["lifetime [h]"], bins=edges, alpha=0.5, label=kind)
ax.axvline(MISSION_H, color="black", linestyle="--", label="mission 1000 h")
ax.set_xlabel("lifetime [h]")
ax.set_ylabel("count")
ax.legend()
plt.show()
""")

code(r"""
PUMP_SHAPE, PUMP_SCALE_H, VALVE_MEAN_H = 1.5, 3000.0, 4000.0      # the generating model
R_P = np.exp(-(MISSION_H / PUMP_SCALE_H) ** PUMP_SHAPE)
R_V = np.exp(-MISSION_H / VALVE_MEAN_H)
STATION = ("series", "V", ("parallel", "P1", "P2"))
model = {"V": R_V, "P1": R_P, "P2": R_P}
print(f"model: R_P = {R_P:.4f}, R_V = {R_V:.4f}")
station = sl.system_reliability(STATION, model)
data = {"V": share["valve"], "P1": share["pump"], "P2": share["pump"]}
print(f"from the data's shares: {sl.system_reliability(STATION, data, show=False):.4f}")
assert round(station, 4) == 0.7549
""")

md(r"""
**Two checks.** `sl.reliability_by_enumeration` lists the 8 states of the three components (1 works,
0 failed) and adds the probabilities of the states in which the station works: the same number, with no
formula. Then a simulation: `sl.simulate_components` draws 100000 missions and `sl.system_works` says
whether the station worked in each.
""")

code(r"""
sl.reliability_by_enumeration(STATION, model, show=True)
MISSIONS = 100_000
states = sl.simulate_components(model, MISSIONS, seed=SEED)
sl.relative_frequency(sl.system_works(STATION, states), exact=station, label="the station works");
""")

md(r"""
## 5. The model and where it fails: a common cause

The formula for the pumps assumes that they fail **independently**. Suppose both hang on one power
supply, which fails during a mission with probability q = 0.05 and then stops both. A common supply makes
them fail together: P(both fail) = q + (1 - q)(1 - R_P)^2 = 0.0791, while two independent pumps of the
same reliability (each now works with probability 0.95 x 0.8249 = 0.7837) would both fail with
probability (1 - 0.7837)^2 = 0.0468. The cure is to model the common cause as its own block in series:
the supply, then the pair. The block formula then gives (1 - 0.05) x 0.9694 = 0.9209 for the pair and
0.7172 for the station (instead of 0.7549); of the drop, 0.7549 to 0.7424 is the weaker pumps, and 0.7424
to 0.7172 is their dependence. A simulation must include the shock in the same way: a simulation of
independent pumps misses it exactly as the formula does. The cell adds the shock to the simulated
states.
""")

code(r"""
COMMON_CAUSE = 0.05
shock = np.random.default_rng(SEED + 1).random(MISSIONS) < COMMON_CAUSE
shocked = states.copy()
shocked["P1"] = states["P1"] & ~shock
shocked["P2"] = states["P2"] & ~shock
pair = 1 - (1 - R_P) ** 2
weaker = (1 - COMMON_CAUSE) * R_P                   # one pump, the supply included
both_fail = COMMON_CAUSE + (1 - COMMON_CAUSE) * (1 - R_P) ** 2
print(f"P(both pumps fail): with the common supply {both_fail:.4f}; "
      f"two independent pumps of {weaker:.4f}: {(1 - weaker) ** 2:.4f}")
print(f"pair: {pair:.4f} -> {(1 - COMMON_CAUSE) * pair:.4f}; station: {R_V * pair:.4f} -> "
      f"{R_V * (1 - COMMON_CAUSE) * pair:.4f} (independent pumps of {weaker:.4f}: "
      f"{R_V * (1 - (1 - weaker) ** 2):.4f})")
sl.relative_frequency(sl.system_works(STATION, shocked), exact=R_V * (1 - COMMON_CAUSE) * pair,
                      label="the station works, with the common cause");
""")

md(r"""
## 6. Sliders

### 6.1 More pumps in parallel

Before you move it: can more pumps in parallel lift the station above the valve's own 0.7788?
""")

code(r"""
PUMPS_RANGE = (1, 5, 1)
DEFAULT_PUMPS = 2


def show_pumps(k=DEFAULT_PUMPS):
    ks = np.arange(PUMPS_RANGE[0], PUMPS_RANGE[1] + 1)
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.plot(ks, R_V * (1 - (1 - R_P) ** ks), "o-", label="station: V and (k pumps in parallel)")
    ax.plot(k, R_V * (1 - (1 - R_P) ** k), "s", markersize=10)
    ax.axhline(R_V, linestyle="--", color="black", label=f"the valve alone {R_V:.4f}")
    ax.set_xlabel("pumps in parallel k")
    ax.set_ylabel("reliability")
    ax.set_title(f"k = {k}: {R_V * (1 - (1 - R_P) ** k):.4f}")
    ax.legend(loc="lower right")
    plt.show()


show_pumps()
""")

code(r"""
interact(show_pumps, k=IntSlider(value=DEFAULT_PUMPS, min=PUMPS_RANGE[0], max=PUMPS_RANGE[1],
                                 step=PUMPS_RANGE[2], description="pumps", continuous_update=False));
""")

md(r"""
*The static plot shows* k = 2: 0.7549. For k = 1 to 5 the station gives 0.6425, 0.7549, 0.7746, 0.7781,
0.7787. (Answer: no; a series system is never better than its weakest block, here the valve.)

### 6.2 The common cause

Before you move it: how large a q undoes the second pump (the station no better than with one pump)?
""")

code(r"""
Q_RANGE = (0.0, 0.2, 0.01)
Q_GRID = np.linspace(Q_RANGE[0], Q_RANGE[1], 100)


def show_common(q=COMMON_CAUSE):
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.plot(Q_GRID, R_V * (1 - Q_GRID) * pair, label="two pumps, one supply")
    ax.axhline(R_V * R_P, linestyle="--", color="black", label=f"one pump: {R_V * R_P:.4f}")
    ax.plot(q, R_V * (1 - q) * pair, "s")
    ax.set_xlabel("q, probability that the supply fails")
    ax.set_ylabel("station reliability")
    ax.set_title(f"q = {q:.2f}: {R_V * (1 - q) * pair:.4f}")
    ax.legend()
    plt.show()


show_common()
""")

code(r"""
interact(show_common, q=FloatSlider(value=COMMON_CAUSE, min=Q_RANGE[0], max=Q_RANGE[1], step=Q_RANGE[2],
                                    description="q", continuous_update=False));
""")

md(r"""
*The static plot shows* q = 0.05: 0.7172. (Answer: where the curve meets the dashed line, a little below
q = 0.15: then the second pump buys nothing.)

## 7. Exercises

Each has four steps: (a) predict; (b) by hand, then check; (c) with code; (d) interpret.

**Exercise 1 - Observatory nights (astronomy; made-up counts).** Over 400 nights the forecast said
"clear" on 240 nights, of which 204 were usable, and "not clear" on 160, of which 48 were usable.
(a) Does a clear forecast more than double the chance of a usable night, compared with a "not clear"
forecast? (b) By hand: P(U), P(U | clear), P(U | not clear), P(clear | U); are U and "clear" independent
("yes" or "no")? (c) Once your answers are correct, the cell prints `sl.conditional_table` of the counts.
(d) What is the forecast worth?
""")

code(r"""
nights = pd.DataFrame([[204, 36], [48, 112]], index=["clear", "not clear"], columns=["usable", "not usable"])
""")

code(r"""
my_p_usable = None              # P(U)
my_usable_if_clear = None       # P(U | clear)
my_usable_if_not = None         # P(U | not clear)
my_clear_if_usable = None       # P(clear | U)
my_independent = None           # "yes" or "no"

total = nights.to_numpy().sum()
by_forecast = sl.conditional_table(nights, show=False)
by_usable = sl.conditional_table(nights, given="columns", show=False)
p_usable = nights["usable"].sum() / total
same = np.isclose(by_forecast.loc["clear", "usable"], p_usable)
checks = [sl.check("Exercise 1, P(U)", my_p_usable, p_usable),
          sl.check("Exercise 1, P(U | clear)", my_usable_if_clear, by_forecast.loc["clear", "usable"]),
          sl.check("Exercise 1, P(U | not clear)", my_usable_if_not, by_forecast.loc["not clear", "usable"]),
          sl.check("Exercise 1, P(clear | U)", my_clear_if_usable, by_usable.loc["clear", "usable"]),
          sl.check_choice("Exercise 1, independent", my_independent, "yes" if same else "no", ["yes", "no"])]
if sl.solved(checks):
    sl.conditional_table(nights)
""")

md(r"""
**Exercise 2 - Draws without replacement (mechanical design).** A tray holds 12 bearings, 3 of them out
of tolerance; 2 are taken at random, one after the other. (a) Are both good more often than not?
(b) By hand (multiplication rule): P(both good), P(exactly one bad), P(both bad); and P(the second is
good) by total probability, conditioning on the first. Type fractions such as 3 / 4. (c) Once you have
answered, the cell checks them by simulation with `sl.draw_without_replacement`. (d) Why is the second
draw's chance still 9/12?
""")

code(r"""
TRAY, BAD, TAKEN = 12, 3, 2                 # bearings in the tray; out of tolerance; taken
""")

code(r"""
my_both_good = None
my_one_bad = None
my_both_bad = None
my_second_good = None

GOOD = TRAY - BAD
DRAWS = 100_000                 # simulated trays
checks = [sl.check("Exercise 2, both good", my_both_good, GOOD / TRAY * (GOOD - 1) / (TRAY - 1)),
          sl.check("Exercise 2, one bad", my_one_bad, 2 * BAD / TRAY * GOOD / (TRAY - 1)),
          sl.check("Exercise 2, both bad", my_both_bad, BAD / TRAY * (BAD - 1) / (TRAY - 1)),
          sl.check("Exercise 2, second good", my_second_good,
                   sl.total_probability([GOOD / TRAY, BAD / TRAY],
                                        [(GOOD - 1) / (TRAY - 1), GOOD / (TRAY - 1)], show=False))]
if sl.solved(checks):
    taken = sl.draw_without_replacement(TRAY, TAKEN, DRAWS, seed=SEED + 2)   # bearings 0, 1, 2 are bad
    bad_count = (taken < BAD).sum(axis=1)
    sl.relative_frequency(bad_count == 0, label="both good")
    sl.relative_frequency(taken[:, 1] >= BAD, label="the second is good")
""")

md(r"""
**Exercise 3 - Are up days independent? (finance, EUR/USD).** An "up day" has a positive log return.
(a) Does an up day make the next day more likely to be up? (b) Nothing by hand. (c) With code: the cell
makes `up` (True on up days) and the 2497 pairs (`before`, `after`) of consecutive days; type P(up) =
`up.mean()`, P(up | up the day before) = `after[before].mean()`, and P(up | not up the day before: down
or unchanged) = `after[~before].mean()`. Here `after[before]` keeps the days whose day before was up, and
`~` means "not": `~before` is True on the days whose day before was not up. (d) Close to independence
(as for a random walk); what "close" means is a test of Session 26.
""")

code(r"""
fx = sl.load("eurusd_daily")
up = (fx["log return [%]"] > 0).to_numpy()
before, after = up[:-1], up[1:]
print(f"{up.size} days, {before.size} pairs of consecutive days")
""")

code(r"""
my_p_up = None                  # up.mean()
my_up_after_up = None           # after[before].mean()
my_up_after_not_up = None       # after[~before].mean()

sl.check("Exercise 3, P(up)", my_p_up, np.mean(up))
sl.check("Exercise 3, P(up | up)", my_up_after_up, np.sum(before & after) / np.sum(before))
sl.check("Exercise 3, P(up | not up)", my_up_after_not_up, np.sum(~before & after) / np.sum(~before));
""")

md(r"""
**Exercise 4 - A mixed system.** Component A (reliability 0.98) is in series with a block of B and C in
parallel (0.85 each) and with D (0.97). (a) Is the system above 0.9? (b) By hand: the parallel block and
the system. (c) The cell runs `sl.system_reliability`, `sl.reliability_by_enumeration` (16 states) and a
simulation, once your answers are correct. (d) Which upgrade helps most: A to 0.99, D to 0.99, or both B and
C to 0.95? Type "A", "D" or "B and C".
""")

code(r"""
MIXED = ("series", "A", ("parallel", "B", "C"), "D")
mixed = {"A": 0.98, "B": 0.85, "C": 0.85, "D": 0.97}
UPGRADE, UPGRADE_BC = 0.99, 0.95
""")

code(r"""
my_block = None                 # B parallel C
my_system = None
my_best_upgrade = None          # "A", "D" or "B and C"

base = sl.system_reliability(MIXED, mixed, show=False)
upgrades = {"A": {**mixed, "A": UPGRADE}, "D": {**mixed, "D": UPGRADE},
            "B and C": {**mixed, "B": UPGRADE_BC, "C": UPGRADE_BC}}
gains = {name: sl.system_reliability(MIXED, p, show=False) for name, p in upgrades.items()}
checks = [sl.check("Exercise 4, block", my_block,
                   sl.parallel_reliability([mixed["B"], mixed["C"]], show=False)),
          sl.check("Exercise 4, system", my_system, base),
          sl.check_choice("Exercise 4, upgrade", my_best_upgrade, max(gains, key=gains.get), list(gains))]
if sl.solved(checks):
    sl.system_reliability(MIXED, mixed)
    sl.reliability_by_enumeration(MIXED, mixed, show=True)
    sl.relative_frequency(sl.system_works(MIXED, sl.simulate_components(mixed, MISSIONS, seed=SEED + 4)),
                          exact=base, label="the system works")
    for name, value in gains.items():
        print(f"upgrade {name}: {value:.5f}")
""")

md(r"""
**Exercise 5 - Three pumps from the data.** Three pumps in parallel, each with the reliability of
Section 4. (a) Above 0.99? (b) By hand: 1 - (1 - R)^3 with the model's R_P = 0.8249 (type the
expression with 0.8249, or with the name: `1 - (1 - R_P) ** 3`). (c) The same with the data's share of
pumps beyond 1000 h (type `1 - (1 - share["pump"]) ** 3`). (d) The data's share is an
estimate from 150 pumps: how would its uncertainty carry into the system? (Seen here; Session 18.)
""")

code(r"""
my_three_model = None           # with R_P = 0.8249, or 1 - (1 - R_P) ** 3
my_three_data = None            # 1 - (1 - share["pump"]) ** 3

THREE = 3
# R_P given to 4 decimals moves 1 - (1 - R)^3 by at most 3 (1 - R)^2 x 0.00005 = 0.0000046
ROUNDED_R_ATOL = 1e-5
sl.check("Exercise 5, model", my_three_model, sl.parallel_reliability(R_P, n=THREE, show=False),
         atol=ROUNDED_R_ATOL)
sl.check("Exercise 5, data", my_three_data, sl.parallel_reliability(share["pump"], n=THREE, show=False));
""")

md(r"""
## Answers

<details><summary>Click to open (try first)</summary>

* Exercise 1: P(U) = 252/400 = 0.63; P(U | clear) = 204/240 = 0.85; P(U | not clear) = 48/160 = 0.30
  (so yes, more than double); P(clear | U) = 204/252 = 0.80952. Not independent: P(U | clear) is not
  P(U). The forecast is worth planning by.
* Exercise 2: both good 9/12 x 8/11 = 6/11 = 0.54545; exactly one bad 2 x 3/12 x 9/11 = 9/22 = 0.40909;
  both bad 3/12 x 2/11 = 1/22; second good 9/12 x 8/11 + 3/12 x 9/11 = 3/4. Before the first is seen,
  the second bearing is any of the 12 with equal chance.
* Exercise 3: P(up) = 0.4844; P(up | up before) = 0.4934; P(up | not up before) = 0.4763: close.
* Exercise 4: block 1 - 0.15^2 = 0.9775; system 0.98 x 0.9775 x 0.97 = 0.92921; A to 0.99: 0.93869;
  D to 0.99: 0.94837; B and C to 0.95: 0.94822. D helps most (by a hair over B and C).
* Exercise 5: model 0.99463 (0.99463 also with R_P rounded to 0.8249); data 0.99479 (both above 0.99).
</details>
""")


# ================================================================================================
if __name__ == "__main__":
    NOTEBOOK.main()
