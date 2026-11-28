"""Build notebook 05, "Probability by simulation: events, Venn, counting" (two parts), from the cells below.

    python plans/make_05.py              # write and execute (outputs are stored)
    python plans/make_05.py --no-run     # write only

Run from the notebooks folder. One notebook, two sessions: Part 1 (Session 3, a toolkit session:
run-only, no answer cells, as the syllabus says) and Part 2 (from Session 6, counting: the first answer
cells of the probability unit). The site lists 05 in Week 2 and again in Week 3 as "(Part 2: counting)".
"""

from nbbuild import Builder, setup_code

NOTEBOOK = Builder("05_Probability_by_Simulation.ipynb", __doc__)
md, code = NOTEBOOK.md, NOTEBOOK.code

md(r"""
# 05 - Probability by simulation: events, Venn, counting

**MATH 205 - Statistics.** Lecture plan: Sessions 3 (Part 1, run only) and 6 (Part 2, counting).

**References.** Part 1: Ross 3.1-3.4 (sample space and events, Venn diagrams and the algebra of events,
the axioms); Devore 2.1-2.2. Part 2: Ross 3.5 (sample spaces having equally likely outcomes); Devore
2.3 (counting techniques). Free companions: OpenIntro Statistics, Chapter 3; Grinstead and Snell,
*Introduction to Probability*, Chapters 1 and 3. No data file: dice, a machining cell, a night at the
observatory, a lot of parts, all simulated or counted here.

**What you will learn.** Part 1: (1) a sample space and events as Python sets; union, intersection,
complement; (2) the axioms and P(E u F) = P(E) + P(F) - P(EF); (3) the relative frequency of an event
settles near its probability as the number of trials grows. Part 2: (4) the multiplication rule,
permutations and combinations (`math.perm`, `math.comb`, `math.factorial`); (5) a probability by
counting equally likely outcomes, checked by simulation.

**Two weeks, two parts.** In Week 2 (Session 3) do **Part 1 only**: run the cells and move the sliders;
predictions and hand work on paper. Part 2 starts at the line "Stop here in Week 2"; in Week 3 (Session
6) you type your first answers.

**Plan.** In class: Session 3 (10 minutes), run everything, the dice of Section 3 and the slider of
Section 5; Session 6 (10 minutes), Exercise 4. At home: Part 1 about 30 minutes (Week 2), Part 2 about
45 minutes (Week 3).
""")

md(r"""
# Part 1 - Session 3 (run only)

## 1. Theory in brief

* **Sample space** S: the set of all outcomes of an experiment; an **event** is a set of outcomes. Two
  dice: S has 6 x 6 = 36 outcomes (first die, second die).
* **Algebra of events** (Ross 3.3), written in plain ASCII as in the decks: the union E u F ("E or F",
  in Python `E | F`), the intersection EF ("E and F", also written E n F; in Python `E & F`), the
  complement E^c ("not E", in Python `S - E`). Devore writes A u B, A n B and A'.
* **Axioms** (Ross 3.4): 0 <= P(E) <= 1, P(S) = 1, and P of a union of **mutually exclusive** events (no
  two of them can happen together) is the sum of their probabilities. (Mutually exclusive is not the
  same as independent: notebook 06.) Consequences: P(E^c) = 1 - P(E), and the **addition rule**
  P(E u F) = P(E) + P(F) - P(EF) (EF would otherwise be counted twice).
* **Equally likely outcomes:** P(E) = (number of outcomes in E) / (number in S).
* **Relative frequency:** repeat the experiment n times; the share of trials in which E happens settles
  near P(E) as n grows. Its typical distance from P(E) is sqrt(P(E)(1 - P(E))/n) (seen here; proved in
  Sessions 11 and 17).
""")

code(setup_code(5, "import math\nimport itertools\nfrom fractions import Fraction"))

md(r"""
## 2. The data first: 36 outcomes

There is no data file: the "data" are the 36 outcomes of two dice. A picture first: each dot is one
outcome (first die, second die); the dots with sum at least 10 and the doubles are marked.
""")

code(r"""
FACES = range(1, 7)
S = set(itertools.product(FACES, repeat=2))         # the sample space: 36 pairs
E = {o for o in S if o[0] + o[1] >= 10}             # sum at least 10
F = {o for o in S if o[0] == o[1]}                  # doubles

MARKERS = {"both": ("s", "C2"), "E": ("o", "C0"), "F": ("^", "C1"), "neither": (".", "black")}
fig, ax = plt.subplots(figsize=(4.2, 4.2))
for o in sorted(S):
    kind = "both" if o in E and o in F else ("E" if o in E else ("F" if o in F else "neither"))
    marker, colour = MARKERS[kind]
    ax.plot(*o, marker, color=colour, markersize=9)
ax.set_xlabel("first die")
ax.set_ylabel("second die")
ax.set_title("o: sum >= 10   ^: doubles   square: both")
plt.show()
""")

md(r"""
## 3. Worked example: two dice, by listing

By hand: E = "sum at least 10" holds for (4,6), (5,5), (6,4), (5,6), (6,5), (6,6): 6 outcomes, P(E) =
6/36. F = "doubles": 6 outcomes, P(F) = 6/36. Both (EF): (5,5) and (6,6), P(EF) = 2/36. The addition
rule: P(E u F) = 6/36 + 6/36 - 2/36 = 10/36 = 0.27778. The complement: P(E^c) = 30/36. The cell lists
the sets and counts; `Fraction` keeps the exact fractions.
""")

code(r"""
def P(event):
    # equally likely outcomes: count and divide
    return Fraction(len(event), len(S))


print("E =", sorted(E))
print("F =", sorted(F))
def count(event):
    # the probability as (outcomes in the event)/36, before the fraction is reduced
    return f"{len(event)}/{len(S)}"


print("P(E) =", count(E), "| P(F) =", count(F), "| P(EF) =", count(E & F))
print("P(E u F) =", count(E | F), "=", P(E | F), "=", round(float(P(E | F)), 5),
      "| P(E) + P(F) - P(EF) =", P(E) + P(F) - P(E & F))
print("P(E^c) =", count(S - E), "=", P(S - E))
assert P(E | F) == P(E) + P(F) - P(E & F)
""")

md(r"""
**Then by simulation.** 100000 throws of two dice (a fixed seed, so the stored output stays the same);
`sl.relative_frequency` counts the throws in which each event happened and compares with the exact
probability. The shares land near 6/36, 6/36 and 10/36, within the typical distance.
""")

code(r"""
THROWS = 100_000
rng = np.random.default_rng(SEED)
dice = rng.integers(1, 7, size=(THROWS, 2))          # one row per throw
total = dice.sum(axis=1)
hit_E = total >= 10
hit_F = dice[:, 0] == dice[:, 1]
sl.relative_frequency(hit_E, exact=float(P(E)), label="E (sum >= 10)")
sl.relative_frequency(hit_F, exact=float(P(F)), label="F (doubles)")
sl.relative_frequency(hit_E | hit_F, exact=float(P(E | F)), label="E u F");
""")

md(r"""
### 3.1 A Venn diagram (quality, a machining cell)

A shaft made by a machining cell can have a diameter defect D (probability 0.12), a surface defect U
(0.07), or both (0.04). (S is already the sample space.) By the addition rule: P(D u U) = 0.12 + 0.07 -
0.04 = 0.15 (some defect); neither: 1 - 0.15 = 0.85; D only: 0.12 - 0.04 = 0.08; U only: 0.07 - 0.04 =
0.03; exactly one: 0.08 + 0.03 = 0.11. `sl.venn2` writes the four regions in the diagram; `sl.two_way` gives
the same numbers as a
2 x 2 table with its margins.
""")

code(r"""
P_D, P_U, P_DU = 0.12, 0.07, 0.04
fig, ax = plt.subplots(figsize=(5.0, 3.2))
sl.venn2(ax, P_D, P_U, P_DU, labels=("D: diameter", "U: surface"))
plt.show()
table = sl.two_way(P_D, P_U, P_DU, labels=("D", "U"))
print(f"some defect P(D u U) = {P_D + P_U - P_DU:.2f}; exactly one = {P_D + P_U - 2 * P_DU:.2f}")
""")

md(r"""
## 4. The model and where it fails

"Equally likely" needs a fair mechanism. Give the six of the first die the weight w against 1 for the
other faces (a loaded die): the outcomes are no longer equally likely, and the count 6/36 for "sum at
least 10" is no longer the probability. Counting still works if each outcome is weighted by its
probability: P(sum >= 10) = (1 + w) / (2 (5 + w)) (w = 1: 1/6; w = 5: 0.30), and a simulation with the
same weights agrees. Both rest on a model of the die, its weights; to know the weights of a real die,
one must throw it many times. (A second failure, drawing with or without replacement, comes in Part 2.)
""")

code(r"""
WEIGHT_RANGE = (1.0, 5.0, 0.5)              # weight of the six against 1 for the other faces
DEFAULT_WEIGHT = 1.0                        # a fair die
LOADED_THROWS = 100_000


def show_loaded(weight=DEFAULT_WEIGHT):
    # the first die loaded: P(six) = weight / (5 + weight); the second die fair
    p_first = np.array([1, 1, 1, 1, 1, weight]) / (5 + weight)
    weighted = (1 + weight) / (2 * (5 + weight))          # counting with each outcome weighted
    rng_loaded = np.random.default_rng(SEED)
    first = rng_loaded.choice(np.arange(1, 7), size=LOADED_THROWS, p=p_first)
    second = rng_loaded.integers(1, 7, size=LOADED_THROWS)
    share = np.mean(first + second >= 10)
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.bar(["counting (fair dice)", "weighted counting", "simulated loaded die"],
           [float(P(E)), weighted, share])
    ax.set_ylim(0, 0.4)
    ax.set_ylabel("P(sum >= 10)")
    ax.set_title(f"weight {weight:g}: P(six) = {p_first[-1]:.3f}; weighted {weighted:.4f}; "
                 f"simulated {share:.4f}")
    plt.show()


show_loaded()
""")

code(r"""
interact(show_loaded, weight=FloatSlider(value=DEFAULT_WEIGHT, min=WEIGHT_RANGE[0], max=WEIGHT_RANGE[1],
                                         step=WEIGHT_RANGE[2], description="weight",
                                         continuous_update=False));
""")

md(r"""
*The static plot shows* a fair die (weight 1): the three bars agree, near 6/36. Move the weight: the
bar of fair counting stays; the weighted count and the simulation grow together (w = 5: 0.30).

## 5. Slider: how far is the share from the probability?

Before you move it: in n throws of one die, how far from 1/6 is the share of sixes at n = 100? at
n = 10^4? The slider runs through one fixed sequence of 10^6 throws; the band is 1/6 +- the typical
distance sqrt(p(1 - p)/n): 0.0373 at n = 100, 0.003727 at n = 10^4, 0.000373 at n = 10^6.
""")

code(r"""
MAX_THROWS = 1_000_000
LOG_N_RANGE = (1.0, 6.0, 0.5)               # n = 10^1 ... 10^6
P_SIX = 1 / 6
sixes = np.random.default_rng(SEED + 1).integers(1, 7, size=MAX_THROWS) == 6


def show_frequency(log10_n=2.0):
    n = int(round(10 ** log10_n))
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    sl.frequency_plot(ax, sixes[:n], exact=P_SIX, label="six")
    k = np.arange(1, n + 1)
    band = np.sqrt(P_SIX * (1 - P_SIX) / k)
    ax.fill_between(k, P_SIX - band, P_SIX + band, alpha=0.2, label="1/6 +- typical distance")
    typical = np.sqrt(P_SIX * (1 - P_SIX) / n)
    ax.set_title(f"n = {n}: share {sixes[:n].mean():.4f}, typical distance {typical:.4g}")
    ax.legend(loc="upper right")
    plt.show()


show_frequency()
""")

code(r"""
interact(show_frequency, log10_n=FloatSlider(value=2.0, min=LOG_N_RANGE[0], max=LOG_N_RANGE[1],
                                             step=LOG_N_RANGE[2], description="log10 n",
                                             continuous_update=False));
""")

md(r"""
*The static plot shows* the first 100 throws: the running share wanders widely at first and is still
a few hundredths from 1/6 at n = 100. Move to log10 n = 4 and 6: the band and the wandering shrink.

## 6. Exercises of Part 1 (run only)

Each has four steps: (a) predict, (b) by hand, (c) run a cell or move a slider, (d) interpret.

**Exercise 1 - Dice events.** (a) Predict: is "sum >= 10 or doubles" above 1/4? (b) By listing: P(E),
P(F), P(EF), P(E u F), P(E^c); then run the cell. (c) Look again at the shares printed by the simulation
cell of Section 3: is each within its typical distance of the exact value? (d) Why do we subtract
P(EF)?
""")

code(r"""
print("P(E), P(F), P(EF), P(E u F), P(E^c):", count(E), count(F), count(E & F), count(E | F), count(S - E))
""")

md(r"""
**Exercise 2 - A night at the observatory (astronomy).** A night is lost to clouds C with probability
0.35, the dome is closed by wind W with probability 0.15, and both happen with probability 0.10.
(a) Predict: is the night lost (C or W) more often than not? (b) By hand: P(lost) = P(C u W),
P(clear and calm), P(wind only), P(exactly one of the two). Then run the cell (it draws the Venn
diagram and the table). (c) Run it. (d) Which of these numbers does the observatory schedule by?
""")

code(r"""
P_C, P_W, P_CW = 0.35, 0.15, 0.10
fig, ax = plt.subplots(figsize=(5.0, 3.2))
sl.venn2(ax, P_C, P_W, P_CW, labels=("C: clouds", "W: wind"))
plt.show()
sl.two_way(P_C, P_W, P_CW, labels=("C", "W"));
""")

md(r"""
**Exercise 3 - Frequency and probability.** (a) Predict: in 100 throws, will the share of sixes be
within 0.01 of 1/6? (b) The typical distance sqrt(p(1 - p)/n) at n = 100 and n = 10^4: compute it, then
run the cell. (c) Move the slider of Section 5 to log10 n = 2 and 4. (d) Write the law of large
numbers in one sentence, in your own words.
""")

code(r"""
DECIMALS = {100: 4, 10_000: 6}             # n: decimals printed
for n, decimals in DECIMALS.items():
    print(f"n = {n}: typical distance {np.sqrt(P_SIX * (1 - P_SIX) / n):.{decimals}f}")
""")

md(r"""
---

**Stop here in Week 2.** Part 2 is for Week 3 (Session 6): it uses the counting rules of that session.

---

# Part 2 - From Session 6: counting

## 7. Theory in brief

* **Multiplication rule:** an experiment in r stages with n_1, n_2, ..., n_r possibilities has
  n_1 n_2 ... n_r outcomes (Ross 3.5; Devore 2.3).
* **Permutations:** ordered arrangements of k of n distinct items: P(n, k) = n (n - 1) ... (n - k + 1)
  = n! / (n - k)!; in Python `math.perm(n, k)`; n! is `math.factorial(n)`.
* **Combinations:** unordered choices of k of n: C(n, k) = n! / (k! (n - k)!) = P(n, k) / k!; in
  Python `math.comb(n, k)`.
* **Probability by counting:** when all outcomes are equally likely, P(E) = (outcomes in E) /
  (all outcomes); the outcomes may be counted ordered or unordered, as long as numerator and denominator
  are counted the same way.

## 8. Worked example: acceptance sampling

A lot of 20 parts holds 3 defective ones; the inspector draws 4 without replacement and accepts the lot
if none of the 4 is defective. By hand: there are C(20, 4) = 4845 equally likely samples. No defective:
choose all 4 from the 17 good parts, C(17, 4) = 2380, so P(no defective) = 2380/4845 = 0.49123.
Exactly one: 3 ways to choose the defective and C(17, 3) for the rest, 3 x 680 = 2040, P = 2040/4845 =
0.42105. At least one: 1 - 0.49123 = 0.50877. Counted in order instead: 20 x 19 x 18 x 17 = 116280 =
4! x 4845 ordered samples, and the probabilities are the same.
""")

code(r"""
LOT, DEFECTIVE, DRAWN = 20, 3, 4
samples = math.comb(LOT, DRAWN)
none = math.comb(LOT - DEFECTIVE, DRAWN)
one = DEFECTIVE * math.comb(LOT - DEFECTIVE, DRAWN - 1)
print(f"C(20, 4) = {samples}; C(17, 4) = {none}; 3 C(17, 3) = {one}")
print(f"P(no defective) = {none}/{samples} = {none / samples:.5f}")
print(f"P(exactly one) = {one}/{samples} = {one / samples:.5f}")
print(f"P(at least one) = {1 - none / samples:.5f}")
print(f"ordered: 20 x 19 x 18 x 17 = {math.perm(LOT, DRAWN)} = 4! x {samples} = "
      f"{math.factorial(DRAWN) * samples}")
""")

md(r"""
**Check by simulation and by scipy.** `sl.draw_without_replacement(20, 4, reps)` draws 4 of the parts
0, 1, ..., 19 in each of `reps` repetitions; parts 0, 1, 2 are the defective ones. The share of samples
with no defective lands near 0.49123. scipy's hypergeometric distribution (Session 12) gives the exact
value.
""")

code(r"""
REPS = 100_000
draws = sl.draw_without_replacement(LOT, DRAWN, REPS, seed=SEED)
defectives_in_sample = (draws < DEFECTIVE).sum(axis=1)
sl.relative_frequency(defectives_in_sample == 0, exact=none / samples, label="no defective")
print(f"scipy hypergeom: P(0) = {stats.hypergeom(LOT, DEFECTIVE, DRAWN).pmf(0):.5f}")
""")

md(r"""
**The model and where it fails: with or without replacement.** If each part were put back before the
next draw, the four draws would be independent and P(no defective) = (17/20)^4, a different number: the
counting must follow the way the sample is really taken.
""")

code(r"""
print(f"with replacement: (17/20)^4 = {((LOT - DEFECTIVE) / LOT) ** DRAWN:.5f}; "
      f"without: {none / samples:.5f}")
""")

md(r"""
## 9. Slider: when is acceptance less likely than not?

Before you move it: how many defective parts d in the lot of 20 make acceptance (no defective among
the 4 drawn) less likely than not?
""")

code(r"""
D_RANGE = (0, 10, 1)


DEFAULT_D = 2


def show_acceptance(d=DEFAULT_D):
    values = np.arange(D_RANGE[0], D_RANGE[1] + 1)
    accept = [math.comb(LOT - v, DRAWN) / samples for v in values]
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.bar(values, accept, color=["C1" if v == d else "C0" for v in values])
    ax.axhline(0.5, linestyle="--", color="black")
    ax.set_xlabel("defective parts d in the lot of 20")
    ax.set_ylabel("P(accept) = C(20 - d, 4) / C(20, 4)")
    ax.set_title(f"d = {d}: C({LOT - d}, 4) / 4845 = {math.comb(LOT - d, DRAWN)}/{samples} = "
                 f"{math.comb(LOT - d, DRAWN) / samples:.5f}")
    plt.show()


show_acceptance()
""")

code(r"""
interact(show_acceptance, d=IntSlider(value=DEFAULT_D, min=D_RANGE[0], max=D_RANGE[1], step=D_RANGE[2],
                                      description="d", continuous_update=False));
""")

md(r"""
*The static plot shows* d = 2: P(accept) = C(18, 4)/4845 = 3060/4845 = 0.63158, above the dashed line
of one half. (Answer: d = 3, where it drops to 0.49123.)

## 10. Exercises of Part 2 (type your answers)

Each has four steps: (a) predict; (b) by hand, then check; (c) with code; (d) interpret.
""")

md(r"""
**Exercise 4 - Password strength (cyber security).** A password has 8 characters, each one of 62
(26 lower-case letters, 26 capitals, 10 digits); an attacker tries 10^10 passwords a second.
(a) Predict: to try all of them, hours or years? And with 12 characters?
(b) By hand, then check: the number of 8-character passwords, 62^8 (in Python `62 ** 8`), by the
multiplication rule, and the hours to try them all (type the expressions, not rounded numbers).
(c) With code: P(62, 8), the number of 8-character passwords with no character repeated, is
`math.perm(62, 8)`; type it, and the share of all passwords it represents.
(d) Interpret: what length would you ask for? The cell prints the years for 12 characters.
""")

code(r"""
GUESSES_PER_SECOND = 1e10
SECONDS_PER_HOUR = 3600
SECONDS_PER_YEAR = 3600 * 24 * 365.25
ALPHABET, LENGTH, LONG = 62, 8, 12          # characters to choose from; a password's length; a long one
""")

code(r"""
my_passwords = None             # the number of 8-character passwords
my_hours = None                 # hours to try them all at 10^10 a second
my_no_repeat = None             # math.perm(62, 8)
my_share_no_repeat = None       # the share of all 8-character passwords without a repeated character

sl.check("Exercise 4, passwords", my_passwords, ALPHABET ** LENGTH)
sl.check("Exercise 4, hours", my_hours, ALPHABET ** LENGTH / GUESSES_PER_SECOND / SECONDS_PER_HOUR)
sl.check("Exercise 4, no repeat", my_no_repeat, math.perm(ALPHABET, LENGTH))
sl.check("Exercise 4, share", my_share_no_repeat, math.perm(ALPHABET, LENGTH) / ALPHABET ** LENGTH)
print(f"12 characters: {ALPHABET ** LONG / GUESSES_PER_SECOND / SECONDS_PER_YEAR:.0f} years")
""")

md(r"""
**Exercise 5 - A lottery, 5 numbers of 40 (economics).** A ticket picks 5 different numbers of
1-40; the draw picks 5 of the 40 at random.
(a) Predict: is P(exactly 3 right) above 1 %?
(b) By hand, then check: C(40, 5), and P(exactly 3) = C(5, 3) C(35, 2) / C(40, 5).
(c) With code: `math.comb`; once your answers are correct, the cell checks by simulation with
`sl.draw_without_replacement`.
(d) Interpret: the jackpot odds (printed) against the price of a ticket.
""")

code(r"""
BALLS, PICKED, RIGHT = 40, 5, 3             # numbers in the draw; numbers picked; numbers right
""")

code(r"""
my_tickets = None               # C(40, 5)
my_three_right = None           # P(exactly 3 right)

exact_three = (math.comb(PICKED, RIGHT) * math.comb(BALLS - PICKED, PICKED - RIGHT)
               / math.comb(BALLS, PICKED))
checks = [sl.check("Exercise 5, tickets", my_tickets, math.comb(BALLS, PICKED)),
          sl.check("Exercise 5, exactly 3", my_three_right, exact_three)]
if sl.solved(checks):
    lottery = sl.draw_without_replacement(BALLS, PICKED, REPS, seed=SEED + 5)
    sl.relative_frequency((lottery < PICKED).sum(axis=1) == RIGHT, exact=exact_three,
                          label="exactly 3 right")
    print(f"jackpot: 1 / C(40, 5) = {1 / math.comb(BALLS, PICKED):.4e}")
""")

md(r"""
**Exercise 6 - Test schedules (mechanical design).** Of 7 prototypes, 4 are tested, one a day, in
order.
(a) Predict: more or fewer than 1000 possible schedules?
(b) By hand, then check: P(7, 4); and the probability that prototypes A and B are both among the 4
tested, C(5, 2) / C(7, 4) (choose the 2 others from the remaining 5).
(c) With code: once your answers are correct, the cell lists all ordered schedules with
`itertools.permutations` and counts those with both A and B; and simulates 10^5 random choices of 4.
(d) Interpret: ordered and unordered counting give the same probability: why?
""")

code(r"""
PROTOTYPES, TESTED = 7, 4                   # prototypes; tested
""")

code(r"""
my_schedules = None             # P(7, 4)
my_both_tested = None           # P(A and B are both tested)

PAIR = 2                        # A and B
checks = [sl.check("Exercise 6, schedules", my_schedules, math.perm(PROTOTYPES, TESTED)),
          sl.check("Exercise 6, A and B", my_both_tested,
                   math.comb(PROTOTYPES - PAIR, TESTED - PAIR) / math.comb(PROTOTYPES, TESTED))]
if sl.solved(checks):
    schedules = list(itertools.permutations("ABCDEFG", TESTED))
    with_both = [s for s in schedules if "A" in s and "B" in s]
    print(f"listed: {len(with_both)} of {len(schedules)} schedules test both A and B")
    A, B = 0, 1                 # prototypes A and B are the items 0 and 1 of the draw
    chosen = sl.draw_without_replacement(PROTOTYPES, TESTED, REPS, seed=SEED + 6)
    sl.relative_frequency(((chosen == A) | (chosen == B)).sum(axis=1) == PAIR,
                          exact=len(with_both) / len(schedules), label="A and B tested")
""")

md(r"""
## Answers

<details><summary>Click to open (try first)</summary>

* Exercise 1: P(E) = 6/36, P(F) = 6/36, P(EF) = 2/36, P(E u F) = 10/36 = 0.27778 (above 1/4),
  P(E^c) = 30/36. The shares of Section 3 are within their typical distances. EF is inside both E and
  F: adding P(E) and P(F) counts it twice.
* Exercise 2: P(lost) = 0.40 (less often than not); clear and calm 0.60; wind only 0.05; exactly one
  0.30. The observatory plans with P(clear and calm) = 0.60.
* Exercise 3: 0.0373 at n = 100 (so within 0.01 is not typical), 0.003727 at n = 10^4 (typically yes).
* Exercise 4: 62^8 = 218340105584896; 21834 s = 6.07 hours; 12 characters: 10223 years;
  P(62, 8) = 136325893334400, a share 0.62437.
* Exercise 5: C(40, 5) = 658008; P(exactly 3) = 10 x 595 / 658008 = 5950/658008 = 0.0090424 (below
  1 %); jackpot 1.5197 x 10^-6.
* Exercise 6: P(7, 4) = 840 (fewer than 1000); P(A and B tested) = 10/35 = 2/7 = 0.28571 (listing:
  240 of 840). Each unordered choice corresponds to the same number (4!) of ordered schedules, so the
  ratio is the same.
</details>
""")


# ================================================================================================
if __name__ == "__main__":
    NOTEBOOK.main()
