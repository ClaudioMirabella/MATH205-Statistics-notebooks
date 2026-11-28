"""Build notebook 10, "Discrete distributions: binomial, geometric, negative binomial, Poisson,
hypergeometric" (two parts), from the cells below.

    python plans/make_10.py              # write and execute (outputs are stored)
    python plans/make_10.py --no-run     # write only

Run from the notebooks folder. One notebook, one week: Part 1 for Session 11 (Bernoulli trials), Part 2 for
Session 12 (Poisson and hypergeometric). Data: EUR/USD (FRED), Rutherford and Geiger (1910), Clarke (1946),
the USGS earthquakes of 2024 (only the time column of the raw file), photon_counts (generated). The
satellite link, the drones, the specimens and the lot of bearings are made up and said so.
"""

from nbbuild import Builder, setup_code

NOTEBOOK = Builder("10_Discrete_Distributions.ipynb", __doc__)
md, code = NOTEBOOK.md, NOTEBOOK.code

md(r"""
# 10 - Discrete distributions: binomial, geometric, negative binomial, Poisson, hypergeometric

**MATH 205 - Statistics.** Lecture plan: Sessions 11 (Part 1) and 12 (Part 2), Week 6.

**References.** Part 1: Ross 5.1 (Bernoulli and binomial random variables; the geometric and the negative
binomial appear in Ross in the problems of Chapter 5); Devore 3.4 (the binomial), 3.5 (the geometric and
the negative binomial). Part 2: Ross 5.2 (Poisson), 5.3 (hypergeometric); Devore 3.5 (hypergeometric),
3.6 (Poisson, the Poisson process). Free companions: OpenIntro Statistics, Sections 4.2-4.5; Grinstead and
Snell, Chapter 5.

Data: `eurusd_daily` (FRED, real); `rutherford_geiger_1910` (alpha particles counted by Rutherford and
Geiger, 1910, real, transcribed from the original article); `raw_usgs_earthquakes` (USGS, 2024, real; only
its `time` column is used here); `clarke_v1_1946` (Clarke's counts of 1946, real); `photon_counts`
(**generated for the course**, rates stated). The satellite link, the drones, the specimens and the lot of
bearings are **made up**.

**What you will learn.**
1. Bernoulli trials and the three distributions they give: the binomial (successes in n trials), the
   geometric (the trial of the first success) and the negative binomial (the trial of the r-th success),
   with pmf, mean and variance, and P(T_r <= n) = P(Bin(n, p) >= r).
2. "At least one success in n attempts" = 1 - (1 - p)^n, and the attempts needed for a target.
3. The Poisson: the limit of Bin(n, lambda/n), and the counts of events at a constant rate; checking a
   Poisson model by observed against expected counts and by the variance against the mean.
4. The hypergeometric for draws without replacement (acceptance sampling) and its binomial approximation.

**Plan.** Session 11, in class (10 minutes): run everything, Section 3 (the satellite link) and slider
5.1; at home (about 45 minutes): the rest of Part 1 and Exercises 1-3. Session 12, in class (10 minutes):
Section 9 (Rutherford and Geiger) and slider 11.1; at home (about 45 minutes): the rest of Part 2 and
Exercises 4-6.
""")

md(r"""
# Part 1 - Session 11: Bernoulli trials

## 1. Theory in brief

* **Bernoulli trials:** independent trials, each a success with the same probability p (q = 1 - p). One
  trial: X = 1 or 0, E = p, Var = p q (Ross 5.1).
* **Binomial** (Ross 5.1; Devore 3.4, Bin(n, p)): X = the successes in n trials. P(X = k) = C(n, k) p^k
  q^(n - k), k = 0, ..., n; E[X] = n p, Var(X) = n p q.
* **Geometric:** N = the **trial** of the first success, 1, 2, 3, ...: P(N = k) = q^(k - 1) p, E[N] =
  1/p, Var(N) = q/p^2. (Devore 3.5 also uses the number of FAILURES before the first success, N - 1; this
  course counts trials, as `sl.geometric` does.)
* **Negative binomial:** T_r = the **trial** of the r-th success, r, r + 1, ...: P(T_r = k) = C(k - 1, r -
  1) p^r q^(k - r), E = r/p, Var = r q/p^2 (the course and `sl.negative_binomial` count trials; Devore 3.5
  counts the failures, T_r - r).
* **Duality:** the r-th success comes by trial n exactly when n trials hold at least r successes:
  P(T_r <= n) = P(Bin(n, p) >= r).
* **At least one** success in n trials: 1 - q^n. The **attempts needed** for a target t: the smallest n
  with 1 - q^n >= t, n >= ln(1 - t)/ln q (`sl.attempts_needed` checks the rounding exactly).
* `sl.prob(dist, a, b)` = P(a < X <= b) = F(b) - F(a): for a discrete X, "<= b" includes b.
""")

code(setup_code(10, "import math"))

md(r"""
## 2. The data first: up days per week, again

The weeks of EUR/USD of notebook 08: X = the up days in a complete week. The counts of weeks with 0, ...,
5 up days, as bars. Exercise 2 asks whether X looks binomial.
""")

code(r"""
fx = sl.load("eurusd_daily", show=False)
WEEK_DAYS = 5
iso = pd.to_datetime(fx["date"]).dt.isocalendar()
fx["week"] = (iso.year.astype(str) + "-" + iso.week.astype(str)).to_numpy()
complete = fx[fx.groupby("week")["week"].transform("size") == WEEK_DAYS]
up_days = (complete["log return [%]"] > 0).groupby(complete["week"]).sum()
week_counts = up_days.value_counts().sort_index()
print(f"{len(up_days)} complete weeks; weeks with 0, ..., 5 up days: {week_counts.tolist()}")
fig, ax = plt.subplots(figsize=FIGURE_SIZE)
ax.bar(week_counts.index, week_counts)
ax.set_xlabel("up days in the week")
ax.set_ylabel("weeks")
plt.show()
""")

md(r"""
## 3. Worked example (telecommunications): a satellite link

A small satellite sends a data packet to a ground station during a pass. Each attempt is received with
probability p = 0.35, independently of the others; a pass allows 6 attempts (made-up numbers).

**By hand.** P(at least one received in 6) = 1 - 0.65^6 = 1 - 0.075419 = **0.92458**. The attempt of the
first success N is geometric: E[N] = 1/0.35 = 2.8571, P(N = 3) = 0.65^2 x 0.35 = 0.147875. **Attempts for
99 %:** n >= ln(0.01)/ln(0.65) = 10.69, so 11 (10 give 0.98654, 11 give 0.99125).

If all 6 copies are sent without waiting for an acknowledgement, the copies received X ~ Bin(6, 0.35):
P(X = 0, 1, 2, 3) = 0.075419, 0.243661, 0.328005, 0.235491; E[X] = 6 x 0.35 = 2.1, Var(X) = 6 x 0.35 x 0.65
= 1.365, SD 1.1683. Three packets need T = the trial of the 3rd success (negative binomial): E[T] = 3/0.35
= 8.5714, Var(T) = 3 x 0.65/0.35^2 = 15.918; three packets in one pass: P(T <= 6) = P(X >= 3) =
**0.352915**.
""")

code(r"""
P_LINK, ATTEMPTS, TARGET, PACKETS = 0.35, 6, 0.99, 3
sl.p_at_least_one(P_LINK, ATTEMPTS)
print(f"P(at least one of 6) = {1 - (1 - P_LINK) ** ATTEMPTS:.5f}")
first = sl.geometric(P_LINK)
print(f"geometric: E[N] = {first.mean():.4f}; P(N = 3) = {first.pmf(3):.6f}")
needed = sl.attempts_needed(P_LINK, TARGET)
print(f"10 attempts give {1 - (1 - P_LINK) ** 10:.5f}, 11 give {1 - (1 - P_LINK) ** 11:.5f}")
""")

code(r"""
copies = sl.binomial(ATTEMPTS, P_LINK)
print("P(X = 0, 1, 2, 3) =", ", ".join(f"{copies.pmf(k):.6f}" for k in range(4)))
print(f"E[X] = {copies.mean():.1f}, Var(X) = {copies.var():.3f}, SD = {copies.std():.4f}")
packets = sl.negative_binomial(PACKETS, P_LINK)
print(f"negative binomial: E[T] = {packets.mean():.4f}, Var(T) = {packets.var():.3f}")
three = sl.prob(packets, b=ATTEMPTS, name="T")
print(f"P(T <= 6) = {three:.6f};  P(X >= 3) = {copies.sf(PACKETS - 1):.6f}")
print(f"scipy check: binom.pmf(2) = {stats.binom(ATTEMPTS, P_LINK).pmf(2):.6f}; "
      f"nbinom (failures) P(F <= 3) = {stats.nbinom(PACKETS, P_LINK).cdf(ATTEMPTS - PACKETS):.6f}")
assert np.isclose(three, copies.sf(PACKETS - 1))
""")

md(r"""
## 4. The model and where it fails: a rain fade

The binomial needs **independent** attempts with the **same** p. Suppose that 20 % of the passes are under
a rain fade that lasts the whole pass, with p = 0.05 then, and that the other passes have p = 0.425 (so
that the average p is still 0.2 x 0.05 + 0.8 x 0.425 = 0.35). By total probability (notebook 06),
P(at least one of 6) = 0.2 (1 - 0.95^6) + 0.8 (1 - 0.575^6) = **0.82407**, not 0.92458: the failures
cluster in the faded passes, and the binomial's independence assumption overstates the link.
""")

code(r"""
FADE_SHARE, FADE_P = 0.2, 0.05
clear_p = (P_LINK - FADE_SHARE * FADE_P) / (1 - FADE_SHARE)
fade = sl.total_probability([FADE_SHARE, 1 - FADE_SHARE],
                            [sl.p_at_least_one(FADE_P, ATTEMPTS, show=False),
                             sl.p_at_least_one(clear_p, ATTEMPTS, show=False)], labels=["fade", "clear"])
print(f"p in a clear pass = {clear_p:.3f}; P(at least one of 6) = {fade:.5f}")
""")

md(r"""
## 5. Sliders

### 5.1 The binomial pmf

Before you move them: for which p is the pmf of Bin(n, p) symmetric? Where does the probability pile up
when p is small?
""")

code(r"""
N_RANGE = (1, 20, 1)
P_RANGE = (0.05, 0.50, 0.05)
DEFAULT_N, DEFAULT_P = 6, P_LINK


def show_binomial(n=DEFAULT_N, p=DEFAULT_P):
    dist = sl.binomial(n, p)
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    sl.pmf_plot(ax, dist, range(n + 1))
    ax.set_xlim(-0.5, N_RANGE[1] + 0.5)
    ax.set_title(f"Bin({n}, {p:.2f}): mean {dist.mean():.2f}, SD {dist.std():.3f}")
    plt.show()


show_binomial()
""")

code(r"""
interact(show_binomial,
         n=IntSlider(value=DEFAULT_N, min=N_RANGE[0], max=N_RANGE[1], step=N_RANGE[2], description="n",
                     continuous_update=False),
         p=FloatSlider(value=DEFAULT_P, min=P_RANGE[0], max=P_RANGE[1], step=P_RANGE[2], description="p",
                       continuous_update=False));
""")

md(r"""
*The static plot shows* Bin(6, 0.35): the peak at 2. (Answer: symmetric at p = 0.5. The range stops
there: for p > 0.5 the picture is the mirror image of 1 - p. For small p the probability piles up near
0.)

### 5.2 Attempts and the probability of at least one success

Before you move it: how many attempts at p = 0.35 give at least 99 %?
""")

code(r"""
TRIES_RANGE = (1, 20, 1)
DEFAULT_TRIES = ATTEMPTS


def show_attempts(n=DEFAULT_TRIES):
    tries = np.arange(TRIES_RANGE[0], TRIES_RANGE[1] + 1)
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.plot(tries, 1 - (1 - P_LINK) ** tries, "o-", markersize=4)
    ax.axhline(TARGET, linestyle="--", color="black")
    ax.plot([n], [1 - (1 - P_LINK) ** n], "s", markersize=10)
    ax.set_xlabel("attempts n")
    ax.set_ylabel("P(at least one received)")
    ax.set_title(f"n = {n}: 1 - {1 - P_LINK:.2f}^{n} = {1 - (1 - P_LINK) ** n:.5f}")
    plt.show()


show_attempts()
""")

code(r"""
interact(show_attempts, n=IntSlider(value=DEFAULT_TRIES, min=TRIES_RANGE[0], max=TRIES_RANGE[1],
                                    step=TRIES_RANGE[2], description="n", continuous_update=False));
""")

md(r"""
*The static plot shows* n = 6: 0.92458. (Answer: 11 attempts; 10 give 0.98654, just below the line.)

## 6. Exercises of Part 1 (Session 11)

Each has four steps: (a) predict; (b) by hand, then check; (c) with code; (d) interpret. Each says how
many decimals are enough.

**Exercise 1 - Rescue-drone deliveries (search and rescue).** A drone delivers a medical kit to a mountain
hut; each attempt succeeds with p = 0.7, independently (made up).
(a) Predict: are 3 attempts enough for 99 %?
(b) By hand (four decimals are enough): P(at least one success in 3); P(the first success on attempt 2);
E[N], the expected attempt of the first success; the attempts needed for 0.999, a whole number
(compare 0.3^5 and 0.3^6 with 0.001). Then run the cell.
(c) With code: `sl.p_at_least_one`, `sl.attempts_needed`, `sl.geometric(0.7).mean()` (printed once your
answers are correct).
(d) Interpret: which assumption does bad weather break, and in which direction does it move the answer?
""")

code(r"""
P_DRONE, DRONE_TRIES, DRONE_TARGET = 0.7, 3, 0.999
""")

code(r"""
my_drone_at_least_one = None    # P(at least one success in 3)
my_first_on_second = None       # P(first success on attempt 2)
my_mean_attempt = None          # E[N]
my_attempts_999 = None          # the attempts needed for 0.999

checks = [sl.check("Exercise 1, at least one in 3", my_drone_at_least_one,
                   sl.p_at_least_one(P_DRONE, DRONE_TRIES, show=False), atol=5e-5),
          sl.check("Exercise 1, first on attempt 2", my_first_on_second, sl.geometric(P_DRONE).pmf(2),
                   atol=5e-5),
          sl.check("Exercise 1, E[N]", my_mean_attempt, sl.geometric(P_DRONE).mean(), atol=5e-5),
          sl.check("Exercise 1, attempts for 0.999", my_attempts_999,
                   sl.attempts_needed(P_DRONE, DRONE_TARGET, show=False), round_up=True)]
if sl.solved(checks):
    sl.p_at_least_one(P_DRONE, DRONE_TRIES)
    sl.attempts_needed(P_DRONE, DRONE_TARGET)
    print(f"0.3^5 = {0.3 ** 5:.5f}, 0.3^6 = {0.3 ** 6:.6f}")
""")

md(r"""
**Exercise 2 - Are up days binomial? (finance, real data).** If the 5 days of a week were independent,
each up with the same probability p, X (the up days of a week) would be Bin(5, p).
(a) Predict: would 13 weeks with 5 up days (Section 2) be surprising?
(b) By hand (four decimals are enough; five for p-hat): p-hat = the share of up days = 997/2085 (997 up
days in 417 x 5 days, notebook 08); the model's P(X = 5) = p-hat^5; the model's Var(X) = 5 p q, to compare
with the data's 1.3172 (notebook 08). Then run the cell.
(c) With code: the expected numbers of weeks 417 P(X = k) with `sl.expected_counts`, and the bars of
observed and expected (printed once your answers are correct).
(d) Interpret: close or not? What would a formal test add (Session 26)?
""")

code(r"""
WEEKS = len(up_days)
DAYS = WEEKS * WEEK_DAYS
up_total = int((week_counts.index * week_counts).sum())         # 997 up days
""")

code(r"""
my_p_hat = None                 # 997 / 2085
my_p_five = None                # the model's P(X = 5)
my_var_model = None             # 5 p q

_model = sl.binomial(WEEK_DAYS, up_total / DAYS)
checks = [sl.check("Exercise 2, p-hat", my_p_hat, up_total / DAYS, atol=5e-6),
          sl.check("Exercise 2, P(X = 5)", my_p_five, _model.pmf(WEEK_DAYS), atol=5e-5),
          sl.check("Exercise 2, model Var", my_var_model, _model.var(), atol=5e-5)]
if sl.solved(checks):
    table = sl.expected_counts(week_counts.index, week_counts, _model)
    print("expected weeks:", ", ".join(f"{v:.1f}" for v in table["expected"]))
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.bar(week_counts.index - 0.2, week_counts, width=0.4, label="observed")
    ax.bar(week_counts.index + 0.2, table["expected"], width=0.4, label="Bin(5, p-hat)")
    ax.set_xlabel("up days in the week")
    ax.set_ylabel("weeks")
    ax.legend()
    plt.show()
""")

md(r"""
**Exercise 3 - Fatigue specimens (mechanical design).** A test bench needs 4 specimens that pass; each
specimen passes with p = 0.6, independently (made up). T = the specimen (trial) on which the 4th pass
comes.
(a) Predict: more or fewer than 6 specimens on average?
(b) By hand (four decimals are enough; five for the probabilities): E[T] = r/p; P(T = 6) = C(5, 3) 0.6^4
0.4^2; P(T <= 6) by the duality, P(Bin(6, 0.6) >= 4); the SD of T. Then run the cell.
(c) With code: `sl.negative_binomial(4, 0.6)` and `sl.prob(..., b=6)` (printed once your answers are
correct).
(d) Interpret: how many specimens should the lab order for a 90 % chance of finishing? (The cell prints
P(T <= n) for a few n once your answers are correct.)
""")

code(r"""
PASSES_NEEDED, P_PASS, SPECIMENS = 4, 0.6, 6
""")

code(r"""
my_mean_specimens = None        # E[T]
my_p_exactly_six = None         # P(T = 6)
my_p_within_six = None          # P(T <= 6)
my_sd_specimens = None          # SD of T

_bench = sl.negative_binomial(PASSES_NEEDED, P_PASS)
checks = [sl.check("Exercise 3, E[T]", my_mean_specimens, _bench.mean(), atol=5e-5),
          sl.check("Exercise 3, P(T = 6)", my_p_exactly_six, _bench.pmf(SPECIMENS), atol=5e-6),
          sl.check("Exercise 3, P(T <= 6)", my_p_within_six, _bench.cdf(SPECIMENS), atol=5e-6),
          sl.check("Exercise 3, SD", my_sd_specimens, _bench.std(), atol=5e-5)]
if sl.solved(checks):
    sl.prob(_bench, b=SPECIMENS, name="T")
    print("P(T <= n) for n = 6, ..., 10:", ", ".join(f"{_bench.cdf(n):.4f}" for n in range(6, 11)))
""")

md(r"""
---

# Part 2 - Session 12: counts of rare events; draws without replacement

## 7. Theory in brief

* **Poisson** (Ross 5.2; Devore 3.6 writes mu): P(X = k) = e^(-lambda) lambda^k / k!, k = 0, 1, 2, ...;
  **E[X] = Var(X) = lambda**.
* **The limit of the binomial:** many trials n, each with a small p = lambda/n: Bin(n, lambda/n) tends to
  Poisson(lambda) (slider 11.1). So the counts of rare events among many independent chances (atoms that
  decay, photons that arrive, faults in a long cable) are approximately Poisson.
* **The Poisson process** (Devore 3.6): events at a constant rate, independently of each other; the count
  in an interval of length t is Poisson with mean (rate x t).
* **Checking a Poisson model:** compare the observed counts with the expected ones, n P(X = k)
  (`sl.expected_counts`), and the variance of the counts with their mean (equal for a Poisson). A formal
  test comes in Session 26.
* **Hypergeometric** (Ross 5.3; Devore 3.5): a sample of n drawn **without replacement** from a
  population of N items (here N is the size of the population, a lot of parts, not a count of trials),
  m of them special (defective, say); X = the special items in the sample. P(X =
  k) = C(m, k) C(N - m, n - k) / C(N, n), E[X] = n m / N (`sl.hypergeometric(N, m, n)`, with Devore's
  letters; Ross writes N acceptable and M defective). When the sample is a small part of the population,
  it is close to Bin(n, m/N).
""")

md(r"""
## 8. The data first: alpha particles, 1910

Rutherford and Geiger counted the alpha particles from a radioactive source in 2608 intervals of 7.5 s
each (an eighth of a minute; *Phil. Mag.* 20 (1910), Table I, p. 701). The bars: the number of intervals
with 0, 1, ..., 14 particles.
""")

code(r"""
rg = sl.load("rutherford_geiger_1910")
k_rg = rg["particles per interval"].to_numpy()
intervals = rg["intervals"].to_numpy()
fig, ax = plt.subplots(figsize=FIGURE_SIZE)
ax.bar(k_rg, intervals)
ax.set_xlabel("alpha particles in an interval of 7.5 s")
ax.set_ylabel("intervals")
plt.show()
""")

md(r"""
## 9. Worked example (physics): radioactive decay counts

**By hand.** In all, 10097 particles in 2608 intervals: lambda-hat = 10097/2608 = **3.8715** per interval.
The variance of the 2608 counts is 3.6962, close to the mean (for a Poisson, E = Var = lambda). The
expected intervals 2608 P(X = k) for k = 0, ..., 5 are 54.3, 210.3, 407.1, 525.3, 508.4, 393.7 (observed
57, 203, 383, 525, 532, 408); P(X = 0) = e^-3.8715 = 0.02083; 10 or more particles: expected 17.12,
observed 16. Compared with its expected count, the largest gap is at 8 particles: 45 observed, 68.0
expected (in counts the gaps at 2 and 4 particles, about 24 each, are a little larger, but out of about
400 and 500 expected). Is the whole table more than chance? Session 26 answers with a test; done on these
classes (0, ..., 9 and "10 or more") it gives a chi-square of 12.87 on 9 degrees of freedom, p = 0.17
(the class of 8 particles alone gives 7.8 of the 12.87): gaps of this size are not more than chance would
give. **Why Poisson:** a huge number of atoms, each decaying in 7.5 s with a tiny probability, and
independently: Bin(n, lambda/n) with n huge is very close to Poisson(lambda) (slider 11.1).
""")

code(r"""
total_intervals = intervals.sum()
lam_rg = (k_rg * intervals).sum() / total_intervals
var_rg = ((k_rg - lam_rg) ** 2 * intervals).sum() / (total_intervals - 1)
print(f"{(k_rg * intervals).sum()} particles in {total_intervals} intervals: lambda-hat = {lam_rg:.4f}; "
      f"variance of the counts = {var_rg:.4f}")
decay = sl.poisson(lam_rg)
print(f"P(X = 0) = {decay.pmf(0):.5f}")
POOL_RG = 10
rg_table = sl.expected_counts(k_rg, intervals, decay, pool_from=POOL_RG)
print("expected for 0..5:", ", ".join(f"{v:.1f}" for v in rg_table["expected"].iloc[:6]),
      f"| 10 or more: {rg_table['expected'].iloc[-1]:.2f}")
# each class's part of the chi-square, (observed - expected)^2 / expected: a gap compared with its
# expected count
part = (rg_table["observed"] - rg_table["expected"]) ** 2 / rg_table["expected"]
largest_gap = part.idxmax()                     # the class with the largest gap for its expected count
print(f"{largest_gap} particles: observed {rg_table.loc[largest_gap, 'observed']:.0f}, expected "
      f"{rg_table.loc[largest_gap, 'expected']:.1f}; its part of the chi-square {part[largest_gap]:.1f}")
chi_square = part.sum()
FITTED = 1                                      # lambda was estimated from the data
df_rg = len(rg_table) - 1 - FITTED
print(f"seen (Session 26): chi-square {chi_square:.2f} on {df_rg} degrees of freedom, "
      f"p = {stats.chi2.sf(chi_square, df_rg):.2f}")
""")

code(r"""
fig, ax = plt.subplots(figsize=FIGURE_SIZE)
labels = list(rg_table.index)
ax.bar(np.arange(len(labels)) - 0.2, rg_table["observed"], width=0.4, label="observed (1910)")
ax.bar(np.arange(len(labels)) + 0.2, rg_table["expected"], width=0.4, label=f"Poisson({lam_rg:.4f})")
ax.set_xticks(np.arange(len(labels)), labels, rotation=45)
ax.set_ylabel("intervals")
ax.legend()
plt.show()
""")

md(r"""
## 10. The model and where it fails (physics, real data): earthquakes per day

The 1507 earthquakes of magnitude 5 or more of 2024 (USGS; the cell reads only the `time` column of the
raw file), counted per day over the 366 days: mean 4.1175 per day, but variance 8.657. A Poisson(4.1175)
expects 5.96 days with no event (observed 9) and 3.59 days with 10 or more (observed 12; the largest day
had 27). Aftershocks make events cluster in time, so the counts per day are not those of independent
events at a constant rate: the variance is about twice the mean.
""")

code(r"""
times = pd.to_datetime(sl.load("raw_usgs_earthquakes", show=False)["time"])    # UTC
days = pd.date_range("2024-01-01", "2024-12-31", freq="D", tz=times.dt.tz)
per_day = times.dt.floor("D").value_counts().reindex(days, fill_value=0)
mean_day = per_day.mean()
quake_model = sl.poisson(mean_day)
print(f"{len(times)} events in {len(per_day)} days: mean {mean_day:.4f} per day, variance "
      f"{per_day.var():.3f}")
print(f"days with 0: expected {len(days) * quake_model.pmf(0):.2f}, observed {(per_day == 0).sum()}")
print(f"days with 10 or more: expected {len(days) * quake_model.sf(9):.2f}, observed "
      f"{(per_day >= 10).sum()}; "
      f"largest day {per_day.max()}")
""")

md(r"""
## 11. Sliders

### 11.1 From the binomial to the Poisson

Before you move it: from which n is the largest difference between the pmfs of Bin(n, 3.8715/n) and
Poisson(3.8715) below 0.005? (Click the slider, then use the arrow keys for single steps.)
""")

code(r"""
LIMIT_RANGE = (10, 1000, 1)
DEFAULT_LIMIT_N = 10
SUPPORT = np.arange(60)                         # the values compared (the rest is negligible)


def show_limit(n=DEFAULT_LIMIT_N):
    binom = sl.binomial(n, lam_rg / n)
    gap = np.abs(binom.pmf(SUPPORT) - decay.pmf(SUPPORT)).max()
    shown = np.arange(16)
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.vlines(shown - 0.1, 0, binom.pmf(shown), label=f"Bin({n}, {lam_rg:.4f}/{n})")
    ax.vlines(shown + 0.1, 0, decay.pmf(shown), color="C1", label=f"Poisson({lam_rg:.4f})")
    ax.set_xlabel("x")
    ax.set_ylabel("P(X = x)")
    ax.set_title(f"n = {n}: largest difference {gap:.4f}")
    ax.legend()
    plt.show()


show_limit()
""")

code(r"""
interact(show_limit, n=IntSlider(value=DEFAULT_LIMIT_N, min=LIMIT_RANGE[0], max=LIMIT_RANGE[1],
                                 step=LIMIT_RANGE[2], description="n", continuous_update=False));
""")

md(r"""
*The static plot shows* n = 10: the largest difference is 0.0550. (Answer: n = 81 (from there on it stays
below 0.005).)

### 11.2 Acceptance sampling: the operating characteristic

The **operating characteristic** of an inspection plan is the probability of accepting the lot, drawn as a
function of the number of defectives in it. A lot of 50 parts holds m defective ones; the inspector draws 8
without replacement and accepts the lot if none is defective. Before you move it: how many defectives make
acceptance less likely than not?
""")

code(r"""
LOT, SAMPLE = 50, 8
DEFECTIVE_RANGE = (0, 15, 1)
DEFAULT_DEFECTIVE = 1


def show_oc(m=DEFAULT_DEFECTIVE):
    values = np.arange(DEFECTIVE_RANGE[0], DEFECTIVE_RANGE[1] + 1)
    accept = [sl.hypergeometric(LOT, v, SAMPLE).pmf(0) for v in values]
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.plot(values, accept, "o-")
    ax.axhline(0.5, linestyle="--", color="black")
    ax.plot([m], [sl.hypergeometric(LOT, m, SAMPLE).pmf(0)], "s", markersize=10)
    ax.set_xlabel(f"defectives m in the lot of {LOT}")
    ax.set_ylabel("P(accept) = P(X = 0)")
    ax.set_title(f"m = {m}: P(accept) = {sl.hypergeometric(LOT, m, SAMPLE).pmf(0):.4f}")
    plt.show()


show_oc()
""")

code(r"""
interact(show_oc, m=IntSlider(value=DEFAULT_DEFECTIVE, min=DEFECTIVE_RANGE[0], max=DEFECTIVE_RANGE[1],
                              step=DEFECTIVE_RANGE[2], description="m", continuous_update=False));
""")

md(r"""
*The static plot shows* m = 1: P(accept) = 0.84. (Answer: m = 4, with P(accept) = 0.486; m = 3 gives
0.5857.)

## 12. Exercises of Part 2 (Session 12)

Each has four steps: (a) predict; (b) by hand, then check; (c) with code; (d) interpret. Each says how
many decimals are enough.

**Exercise 4 - Clarke's squares (history of statistics, real data).** In 1946 R.D. Clarke, an actuary,
tested a question of the Second World War: did the flying bombs that fell on London cluster in particular
places, or fall as if at random? He divided 144 km^2 of south London into 576 squares of 0.25 km^2 and
counted the impacts in each: 229, 211, 93, 35, 7 squares had 0, 1, 2, 3, 4 hits and 1 square had 5 or
more (7, from the total of 537 hits). If the hits fell independently and evenly, the counts per square
would be approximately Poisson.
(a) Predict: were the hits clustered?
(b) By hand: the mean hits per square, 537/576 (four decimals are enough); P(0) for a Poisson with that
mean (four decimals; e^-0.9323, in Python `np.exp(-0.9323)`, is accepted); the expected squares with no
hit, 576 P(0) (two decimals; 576 times your four-decimal P(0) is accepted). Then run the cell.
(c) With code: `sl.expected_counts(hits, squares, sl.poisson(537 / 576), pool_from=5)` (printed once your
answers are correct).
(d) Interpret: what does agreement with the Poisson say (no sign of aiming at particular squares), and what
can it not say?
""")

code(r"""
clarke = sl.load("clarke_v1_1946")
hits = np.arange(len(clarke))                   # 0, 1, 2, 3, 4 and 5 for "5 or more"
squares = clarke["squares"].to_numpy()
# The one square of "5 or more" had 7 hits: for the mean do not use hits * squares, use 537 / 576.
TOP_HITS = 7                                    # hits in the square of "5 or more"
POOL_CLARKE = 5                                 # the class "5 or more"
P0_DECIMALS_ATOL = 5e-5                         # P(0) typed with four decimals is good to 0.00005
""")

code(r"""
my_mean_hits = None             # hits per square
my_p_no_hit = None              # P(0) for a Poisson with that mean
my_expected_empty = None        # 576 P(0)

_mean = ((hits[:-1] * squares[:-1]).sum() + TOP_HITS * squares[-1]) / squares.sum()
checks = [sl.check("Exercise 4, mean", my_mean_hits, _mean, atol=5e-5),
          sl.check("Exercise 4, P(0)", my_p_no_hit, sl.poisson(_mean).pmf(0), atol=1e-4),
          # 576 x (P(0) to four decimals) is accepted: 576 x 0.00005 = 0.0288, plus 0.005 for two decimals
          sl.check("Exercise 4, expected empty squares", my_expected_empty, squares.sum() * np.exp(-_mean),
                   atol=squares.sum() * P0_DECIMALS_ATOL + 5e-3)]
if sl.solved(checks):
    clarke_table = sl.expected_counts(hits, squares, sl.poisson(_mean), pool_from=POOL_CLARKE)
    print("expected:", ", ".join(f"{v:.2f}" for v in clarke_table["expected"]))
""")

md(r"""
**Exercise 5 - Photon counts (astronomy, generated data).** An exposure is one picture taken by the
telescope's camera; a 1-s exposure of empty sky collects on average 4 photons; with a faint star in the
aperture (the opening of the telescope), 10 (6 from the star). The rule "a star is detected
when an exposure has 10 or more photons" is tried.
(a) Predict: is "10 or more photons" a good detection rule?
(b) With the cdf, P(N >= 10) = 1 - P(N <= 9) = 1 - F(9): for lambda = 4 (a false detection on empty sky;
five decimals are enough) and for lambda = 10 (the star is detected; four decimals). Then run the cell.
(c) With code: `sl.poisson(4).sf(9)` is P(N >= 10) (sf(9) = P(N > 9)); the 200 + 200 exposures of
`photon_counts`: the means, and the sky exposures with 10 or more (printed once your answers are
correct).
(d) Interpret: the trade between false detections and missed stars (notebook 07). A 5-s exposure has a sky
mean of 20: how would the rule change?
""")

code(r"""
SKY, STAR_AND_SKY, THRESHOLD = 4.0, 10.0, 10
photons = sl.load("photon_counts", show=False)
""")

code(r"""
my_false_detection = None       # P(N >= 10) for lambda = 4
my_detection = None             # P(N >= 10) for lambda = 10

checks = [sl.check("Exercise 5, false detection", my_false_detection, sl.poisson(SKY).sf(THRESHOLD - 1),
                   atol=5e-6),
          sl.check("Exercise 5, detection", my_detection, sl.poisson(STAR_AND_SKY).sf(THRESHOLD - 1),
                   atol=5e-5)]
if sl.solved(checks):
    by_target = photons.groupby("target")["counts [photons]"]
    sky_counts = photons.loc[photons["target"] == "sky", "counts [photons]"]
    means = by_target.mean()
    print(f"means: sky {means['sky']:.3f}, star + sky {means['star']:.3f}, star alone "
          f"{means['star'] - means['sky']:.3f}; sky variance {sky_counts.var():.4f}")
    print(f"sky exposures with {THRESHOLD} or more photons: {(sky_counts >= THRESHOLD).sum()} of "
          f"{len(sky_counts)}")
""")

md(r"""
**Exercise 6 - Acceptance sampling (quality).** A lot of 80 bearings holds 6 defective ones; 12 are drawn
without replacement, and the lot is accepted if none of them is defective (made up).
(a) Predict: is the lot more likely accepted or rejected?
(b) By hand (four decimals are enough): P(X = 0) = C(74, 12)/C(80, 12); the binomial approximation (1 -
6/80)^12; P(X <= 1); E[X] = n m/N. Then run the cell.
(c) With code: `sl.hypergeometric(80, 6, 12)` and `math.comb` (printed once your answers are correct).
(d) Interpret: why is the binomial close here, and when is it not (a sample that is a large part of the
lot)?
""")

code(r"""
LOT_BEARINGS, DEFECTIVE_BEARINGS, DRAWN = 80, 6, 12
""")

code(r"""
my_p_accept = None              # P(X = 0)
my_binomial_approx = None       # (1 - 6/80)^12
my_at_most_one = None           # P(X <= 1)
my_mean_defective = None        # E[X]

_lot = sl.hypergeometric(LOT_BEARINGS, DEFECTIVE_BEARINGS, DRAWN)
checks = [sl.check("Exercise 6, P(X = 0)", my_p_accept, _lot.pmf(0), atol=5e-5),
          sl.check("Exercise 6, binomial", my_binomial_approx,
                   (1 - DEFECTIVE_BEARINGS / LOT_BEARINGS) ** DRAWN, atol=5e-5),
          sl.check("Exercise 6, P(X <= 1)", my_at_most_one, _lot.cdf(1), atol=5e-5),
          sl.check("Exercise 6, E[X]", my_mean_defective, _lot.mean(), atol=5e-5)]
if sl.solved(checks):
    good_ways = math.comb(LOT_BEARINGS - DEFECTIVE_BEARINGS, DRAWN)
    all_ways = math.comb(LOT_BEARINGS, DRAWN)
    print(f"math.comb: {good_ways} / {all_ways} = {good_ways / all_ways:.4f}")
    sl.prob(_lot, b=1)
""")

md(r"""
## Answers

<details><summary>Click to open (try first)</summary>

* Exercise 1: P(at least one in 3) = 1 - 0.3^3 = 0.973 (not 99 %); P(first on attempt 2) = 0.3 x 0.7 =
  0.21; E[N] = 1/0.7 = 1.4286; for 0.999: 6 attempts (0.3^5 = 0.00243 > 0.001 >= 0.3^6 = 0.000729).
  Bad weather breaks "the same p, independently": failures come together, so the true probability of at
  least one success is lower than 1 - 0.3^n (as the rain fade of Section 4).
* Exercise 2: p-hat = 997/2085 = 0.47818; the model's P(X = 5) = 0.0250 (417 x 0.0250 = 10.4 weeks
  expected, 13 observed: not surprising, because a count of about 10 varies by chance by about its square
  root, sqrt(10.4) = 3.2, and 13 - 10.4 = 2.6 is less); the model's Var 5 p q = 1.2476 against the data's
  1.3172.
  Expected weeks 16.1, 73.9, 135.5, 124.2, 56.9, 10.4 against 21, 68, 136, 124, 55, 13: close, with a
  little more spread in the data. A test (Session 26) says whether such differences are larger than
  chance would give.
* Exercise 3: E[T] = 4/0.6 = 6.6667 (more than 6); P(T = 6) = 10 x 0.6^4 x 0.4^2 = 0.20736; P(T <= 6) =
  P(Bin(6, 0.6) >= 4) = 0.54432; SD = sqrt(4 x 0.4)/0.6 = 2.1082. For 90 %: order 9 specimens (P(T <= 8) =
  0.8263, P(T <= 9) = 0.9006).
* Exercise 4: the mean 537/576 = 0.9323 hits per square; P(0) = e^-0.9323 = 0.3937; 576 P(0) = 226.74
  (576 x 0.3937 = 226.77 is accepted).
  Expected 226.74, 211.39, 98.54, 30.62, 7.14, 1.57 against 229, 211, 93, 35, 7, 1: a close agreement,
  as Clarke found (no sign that the bombs were aimed at particular squares at this scale). It cannot say
  anything about patterns larger than a square, or rule out clustering that a test with these numbers
  is too weak to see.
* Exercise 5: P(N >= 10 | 4) = 0.00813 (about 1 false detection in 123 empty exposures); P(N >= 10 | 10) =
  0.5421 (the star is missed almost half the time). Data (generated): sky mean 4.055, star + sky 9.975,
  star alone 5.920, sky variance 3.9115 (close to the mean, as for a Poisson); 1 of the 200 sky exposures
  had 10 or more. With 5-s exposures the sky mean is 20 and the star adds 30: a threshold between them
  separates the two far better: the means grow with the exposure time faster than the spread (the SD of
  a Poisson count is the square root of its mean).
* Exercise 6: P(X = 0) = C(74, 12)/C(80, 12) = 0.3642 (more likely rejected); the binomial approximation
  0.3924; P(X <= 1) = 0.7805; E[X] = 12 x 6/80 = 0.9. The sample is 15 % of the lot: each draw changes
  the share of defectives a little, so the binomial is close but not exact; with a sample that is a large
  part of the lot (say 40 of 80) the two differ a lot.
</details>
""")


# ================================================================================================
if __name__ == "__main__":
    NOTEBOOK.main()
