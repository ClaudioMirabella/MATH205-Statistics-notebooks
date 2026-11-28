"""Build notebook 07, "Bayes' theorem: detection and diagnosis", from the cells below.

    python plans/make_07.py              # write and execute (outputs are stored)
    python plans/make_07.py --no-run     # write only

Run from the notebooks folder. Session 8. The worked example is a search-and-rescue radar looking for a
life raft at sea, calibrated on sensor_trials (generated for the course, its model stated; not data of
any real radar). Exercises: quality, medicine, astronomy, finance.
"""

from nbbuild import Builder, setup_code

NOTEBOOK = Builder("07_Bayes_Detection_Diagnosis.ipynb", __doc__)
md, code = NOTEBOOK.md, NOTEBOOK.code

md(r"""
# 07 - Bayes' theorem: detection and diagnosis

**MATH 205 - Statistics.** Lecture plan: Session 8.

**References.** Ross 3.7 (Bayes' formula); Devore 2.4 (Bayes' theorem). Free companions: OpenIntro
Statistics, Section 3.2 (Bayes' theorem); Grinstead and Snell, *Introduction to Probability*, Section
4.1. Data: `sensor_trials`, 1000 calibration passes of a search radar over a test area at sea, with a
life raft present in 500 of them, **generated for the course** with a stated model (textbook-level, not
data of any real radar).

**What you will learn.**
1. Bayes' theorem as a table: prior x likelihood -> posterior.
2. Base rates: a good test or sensor looking for something rare gives mostly false alarms.
3. Natural frequencies: the same computation with 10000 cases.
4. Updating again after each new piece of evidence, and the assumption that this needs (independent
   looks, given the truth).

**Plan.** In class (Session 8, 10 minutes): run everything, Section 3 (the radar's table) and the
slider 5.1. At home (about 55 minutes): the rest, and Exercises 1-5. Section 4 is reading for home: it
is not needed for the exercises.
""")

md(r"""
## 1. Theory in brief

* **Bayes' theorem** (Ross 3.7): if no two of F_1, ..., F_n can happen together (they are mutually
  exclusive) and one of them must happen (together they make up S), and E is observed, then P(F_j | E) =
  P(F_j) P(E | F_j) / sum_i P(F_i) P(E | F_i). The denominator is P(E),
  by total probability (notebook 06). As a table: **prior** P(F_j), **likelihood** P(E | F_j), their
  **product**, and the **posterior** = product / (sum of the products).
* **A detector** (a sensor, a medical test, a fraud screen): the probability of detection Pd = P(alarm |
  present) (in medicine the *sensitivity*); the probability of a false alarm Pfa = P(alarm | absent) =
  1 - *specificity*. What a user wants is the other way round: P(present | alarm) (the *positive
  predictive value*), and it depends on the **prior** (the base rate).
* **Odds form:** for a hypothesis H (here H: the raft is there), posterior odds = prior odds x
  likelihood ratio, with odds = P / (1 - P), back to a probability P = odds / (1 + odds), and the
  likelihood ratio Pd / Pfa. Two looks that are **independent given the truth** multiply the odds by the
  ratio twice.
""")

code(setup_code(7))

md(r"""
## 2. The data first

The radar returns a signal, measured in standard deviations of the sea noise. In the 1000 calibration
passes the raft was present in 500. A picture first: the two histograms of the signal, and the alarm
rule "signal > 1.5".
""")

code(r"""
trials = sl.load("sensor_trials")
signal = trials["signal [noise sd]"]
present = trials["raft present"] == 1
THRESHOLD = 1.5                         # noise sd: the alarm rule of the radar
SEPARATION = 2.5                        # noise sd: the mean signal of the raft in the generating model
fig, ax = plt.subplots(figsize=FIGURE_SIZE)
bins = np.linspace(signal.min(), signal.max(), 40)
ax.hist(signal[~present], bins=bins, alpha=0.5, label="no raft")
ax.hist(signal[present], bins=bins, alpha=0.5, label="raft present")
ax.axvline(THRESHOLD, color="black", linestyle="--", label="threshold 1.5")
ax.set_xlabel("signal [noise sd]")
ax.set_ylabel("passes")
ax.legend()
plt.show()
""")

md(r"""
## 3. Worked example: a search-and-rescue radar, step by step

**Pd and Pfa from the data.** Count the alarms in each group (`pd.crosstab`) and divide by the group
size (`sl.conditional_table`): **417 alarms in the 500 passes with the raft, Pd = 0.834; 34 alarms in the
500 empty passes, Pfa = 0.068**. The generating model (signal = noise + 2.5 when the raft is there) gives
Pd = P(Z > 1.5 - 2.5) = 0.8413 and Pfa = P(Z > 1.5) = 0.0668.
""")

code(r"""
alarm = (signal > THRESHOLD).rename("alarm")
table = pd.crosstab(present.rename("raft present"), alarm)
print(table)
rates = sl.conditional_table(table)
pd_data, pfa_data = rates.loc[True, True], rates.loc[False, True]
PD, PFA = stats.norm.sf(THRESHOLD - SEPARATION), stats.norm.sf(THRESHOLD)
print(f"data: Pd = {pd_data:.3f}, Pfa = {pfa_data:.3f}; model: Pd = {PD:.4f}, Pfa = {PFA:.4f}")
""")

md(r"""
**The search.** In a real search, 2 % of the radar cells (patches of sea) hold the raft. An alarm comes
from a cell: how likely is the raft there? By Bayes, with the model's rates:

P(raft | alarm) = 0.02 x 0.8413 / (0.02 x 0.8413 + 0.98 x 0.0668) = **0.2045**.

Four alarms in five are false: the raft is rare, and the many empty cells produce more false alarms
than the few raft cells produce detections. With the data's rates instead: 0.2002.

**Natural frequencies.** Of 10000 cells: 200 hold the raft and 168.3 of them alarm; of the 9800 empty
cells, 654.7 alarm. So 168.3 of 823 alarms are the raft. `sl.bayes` prints the table, and
`sl.diagnostic_test` the 10000 cells.
""")

code(r"""
PRIOR = 0.02
search = sl.bayes([PRIOR, 1 - PRIOR], [PD, PFA], labels=["raft", "no raft"])
posterior = search.table.loc["raft", "posterior"]
data_post = sl.bayes([PRIOR, 1 - PRIOR], [pd_data, pfa_data], show=False).table.iloc[0, 3]
print(f"P(raft | alarm) = {posterior:.4f} (model rates); {data_post:.4f} (data rates)")
cells = sl.diagnostic_test(PRIOR, PD, 1 - PFA, labels=("raft", "alarm"))
print(f"one decimal: {cells.table.loc['raft', 'alarm']:.1f} detected, "
      f"{cells.table.loc['no raft', 'alarm']:.1f} false alarms")
assert round(posterior, 4) == 0.2045
""")

md(r"""
**A second look.** The ship turns and looks at the same cell again; it alarms again. If the two looks
are independent given the truth, the odds are multiplied twice by the likelihood ratio Pd / Pfa =
0.8413 / 0.0668 = 12.59: the posterior after two alarms is **0.7640** (`sl.bayes_update`, one pair per
look).
""")

code(r"""
two_looks = sl.bayes_update(PRIOR, [(PD, PFA), (PD, PFA)])
print(f"likelihood ratio {PD / PFA:.2f}; after two alarms {two_looks[-1]:.4f}")
""")

md(r"""
## 4. The model and where it fails: looks that are not independent

(Reading for home; not needed for the exercises.) Multiplying the odds look after look assumes the looks are
**independent given the truth**. At sea they
are not: 6 % of the empty cells hold sea clutter (a breaking wave, floating debris) that alarms on 90 %
of looks, while a clean empty cell alarms on 1 %. One look's Pfa is still 0.06 x 0.9 + 0.94 x 0.01 =
0.0634; but **two** false alarms in a row happen with probability 0.06 x 0.9^2 + 0.94 x 0.01^2 =
0.048694, not 0.0634^2 = 0.00402: clutter alarms again and again. With Pd = 0.84 per look (new numbers
for this model: Pd 0.84, Pfa 0.0634, not those of Section 3), the posterior after two alarms is
**0.2282**, not the 0.7818 of the independence formula. A simulation of the cells
shows it.
""")

code(r"""
CLUTTER, ALARM_CLUTTER, ALARM_CLEAN, PD_LOOK = 0.06, 0.9, 0.01, 0.84
pfa_one = CLUTTER * ALARM_CLUTTER + (1 - CLUTTER) * ALARM_CLEAN
both_false = CLUTTER * ALARM_CLUTTER ** 2 + (1 - CLUTTER) * ALARM_CLEAN ** 2
print(f"one look Pfa {pfa_one:.4f}; two false alarms {both_false:.6f} (independence: {pfa_one ** 2:.5f})")
honest = sl.bayes([PRIOR, 1 - PRIOR], [PD_LOOK ** 2, both_false], labels=["raft", "no raft"], show=False)
naive = sl.bayes_update(PRIOR, [(PD_LOOK, pfa_one)] * 2, show=False)[-1]
print(f"posterior after two alarms: {honest.table.loc['raft', 'posterior']:.4f}; "
      f"the independence formula says {naive:.4f}")

CELLS = 1_000_000
rng = np.random.default_rng(SEED)
raft = rng.random(CELLS) < PRIOR
clutter = ~raft & (rng.random(CELLS) < CLUTTER)
p_alarm = np.where(raft, PD_LOOK, np.where(clutter, ALARM_CLUTTER, ALARM_CLEAN))
two_alarms = (rng.random(CELLS) < p_alarm) & (rng.random(CELLS) < p_alarm)
print(f"simulated cells with two alarms: {two_alarms.sum()}; share with the raft "
      f"{raft[two_alarms].mean():.4f}")
""")

md(r"""
## 5. Sliders

### 5.1 The prior

Before you move it: from which prior (share of cells with the raft) is an alarm more likely the raft
than not?
""")

code(r"""
LOG_PRIOR_RANGE = (-3.0, np.log10(0.5), 0.05)       # the prior from 0.001 to 0.5, on a log scale
PRIOR_GRID = np.logspace(LOG_PRIOR_RANGE[0], LOG_PRIOR_RANGE[1], 200)
LOG_PRIOR = np.log10(PRIOR)


def show_prior(log10_prior=LOG_PRIOR):
    prior = 10 ** log10_prior
    post = prior * PD / (prior * PD + (1 - prior) * PFA)
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.semilogx(PRIOR_GRID, PRIOR_GRID * PD / (PRIOR_GRID * PD + (1 - PRIOR_GRID) * PFA))
    ax.plot(prior, post, "o")
    ax.axhline(0.5, linestyle="--", color="black")
    ax.set_xlabel("prior P(raft)")
    ax.set_ylabel("P(raft | alarm)")
    ax.set_title(f"prior {prior:.4f}: P(raft | alarm) = {post:.4f}")
    plt.show()


show_prior()
""")

code(r"""
interact(show_prior, log10_prior=FloatSlider(value=LOG_PRIOR, min=LOG_PRIOR_RANGE[0],
                                             max=LOG_PRIOR_RANGE[1], step=LOG_PRIOR_RANGE[2],
                                             description="log10 prior", continuous_update=False));
""")

md(r"""
*The static plot shows* the prior 0.02: 0.2045. (Answer: from the prior Pfa / (Pd + Pfa) = 0.0736 on,
the posterior passes one half.)

### 5.2 The threshold

Before you move it: what does a higher threshold buy, and what does it cost? The slider works on the
calibration data: Pd and Pfa are counted at each threshold, and the posterior uses the prior 0.02.
""")

code(r"""
T_RANGE = (0.0, 4.0, 0.1)


def show_threshold(threshold=THRESHOLD):
    alarms = signal > threshold
    pd_t, pfa_t = alarms[present].mean(), alarms[~present].mean()
    post = PRIOR * pd_t / (PRIOR * pd_t + (1 - PRIOR) * pfa_t) if pd_t + pfa_t > 0 else float("nan")
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.bar(["Pd", "Pfa", "P(raft | alarm)"], [pd_t, pfa_t, post], color=["C0", "C1", "C2"])
    ax.set_ylim(0, 1)
    ax.set_title(f"threshold {threshold:.1f}: Pd {pd_t:.3f}, Pfa {pfa_t:.3f}, posterior {post:.4f}"
                 + ("\n(no false alarm in the 500 empty passes: a counted Pfa of 0, not a true 0)"
                    if pfa_t == 0 else ""))
    plt.show()


show_threshold()
""")

code(r"""
interact(show_threshold, threshold=FloatSlider(value=THRESHOLD, min=T_RANGE[0], max=T_RANGE[1],
                                               step=T_RANGE[2], description="threshold",
                                               continuous_update=False));
""")

md(r"""
*The static plot shows* the threshold 1.5: Pd 0.834, Pfa 0.068, posterior 0.2002. (Answer: a higher
threshold buys fewer false alarms and a more trustworthy alarm, and costs missed rafts: Pd falls.
Above about 2.9 the 500 empty passes give no false alarm at all, so the counted Pfa is 0 and the
posterior shows 1: that is the limit of 500 calibration passes, not certainty; the model's Pfa at 3.0 is
0.0013.)

## 6. Exercises

Each has four steps: (a) predict; (b) by hand, then check; (c) with code; (d) interpret.

**Exercise 1 - Which supplier? (quality).** Suppliers A, B, C deliver 45 %, 35 % and 20 % of the bolts
of a plant; their defect rates are 2 %, 4 % and 5 %. A bolt is found defective. (a) Is it most likely
from A? (b) By hand: P(defective) by total probability, and the three posteriors (A, B, C, as a list).
(c) Once your answers are correct, the cell prints `sl.bayes`. (d) Why is the largest supplier not the most
likely source? Type the most likely supplier: "A", "B" or "C".
""")

code(r"""
SHARES, DEFECT_RATES = [0.45, 0.35, 0.20], [0.02, 0.04, 0.05]      # A, B, C
""")

code(r"""
my_p_defective = None
my_posteriors = None            # a list of three: A, B, C
my_source = None                # "A", "B" or "C"

suppliers = sl.bayes(SHARES, DEFECT_RATES, labels=["A", "B", "C"], show=False)
checks = [sl.check("Exercise 1, P(defective)", my_p_defective, suppliers.evidence),
          sl.check("Exercise 1, posteriors", my_posteriors, suppliers.table["posterior"].iloc[:3]),
          sl.check_choice("Exercise 1, source", my_source, suppliers.table["posterior"].iloc[:3].idxmax(),
                          ["A", "B", "C"])]
if sl.solved(checks):
    sl.bayes(SHARES, DEFECT_RATES, labels=["A", "B", "C"])
""")

md(r"""
**Exercise 2 - A diagnostic test (medicine).** A condition has prevalence 4 %; a test has sensitivity
0.92 and specificity 0.95. (a) Is a positive result more likely true than false? (b) By hand: P(+),
the positive predictive value P(condition | +), the negative predictive value P(no condition | -); and
the table of 10000 people. (c) Once your answers are correct, the cell prints `sl.diagnostic_test`.
(d) What do a positive and a negative result mean to the patient?
""")

code(r"""
PREVALENCE, SENSITIVITY, SPECIFICITY = 0.04, 0.92, 0.95
""")

code(r"""
my_p_positive = None
my_ppv = None
my_npv = None

test = sl.diagnostic_test(PREVALENCE, SENSITIVITY, SPECIFICITY, show=False)
checks = [sl.check("Exercise 2, P(+)", my_p_positive, test.p_positive),
          sl.check("Exercise 2, PPV", my_ppv, test.ppv),
          sl.check("Exercise 2, NPV", my_npv, test.npv)]
if sl.solved(checks):
    sl.diagnostic_test(PREVALENCE, SENSITIVITY, SPECIFICITY, labels=("condition", "positive"))
""")

md(r"""
**Exercise 3 - A higher threshold (search and rescue, the data).** The radar raises its threshold to 2.0
and the search area is smaller: the prior is 0.05. (a) Is the posterior after an alarm above 1/2?
(b) By hand, with the model's rates at 2.0, Pd = 0.6915 and Pfa = 0.0228: the posterior. (c) With code:
Pd and Pfa counted in the data at 2.0: copy the code in the comments of `my_pd_2` and `my_pfa_2`; then
the posterior, where you may use the names `my_pd_2` and `my_pfa_2` in your formula. (d) The trade: fewer
false alarms, more missed rafts.
""")

code(r"""
THRESHOLD_2, PRIOR_2 = 2.0, 0.05
alarms_2 = signal > THRESHOLD_2             # True on the passes that alarm at 2.0
""")

code(r"""
my_posterior_model = None       # with Pd = 0.6915 and Pfa = 0.0228
my_pd_2 = None                  # alarms_2[present].mean()
my_pfa_2 = None                 # alarms_2[~present].mean()
my_posterior_data = None        # with the data's Pd and Pfa

pd_2, pfa_2 = stats.norm.sf(THRESHOLD_2 - SEPARATION), stats.norm.sf(THRESHOLD_2)
ROUNDED_RATES_ATOL = 1e-3       # Pd and Pfa are given to 4 decimals: the posterior is good to about 0.001
model_post = PRIOR_2 * pd_2 / (PRIOR_2 * pd_2 + (1 - PRIOR_2) * pfa_2)
sl.check("Exercise 3, model", my_posterior_model, model_post, atol=ROUNDED_RATES_ATOL)
sl.check("Exercise 3, Pd", my_pd_2, alarms_2[present].mean())
sl.check("Exercise 3, Pfa", my_pfa_2, alarms_2[~present].mean())
data_rates = [alarms_2[present].mean(), alarms_2[~present].mean()]
sl.check("Exercise 3, data", my_posterior_data,
         sl.bayes([PRIOR_2, 1 - PRIOR_2], data_rates, show=False).table.iloc[0, 3]);
""")

md(r"""
**Exercise 4 - Updating again and again (astronomy).** A transit candidate (a dip in a star's light) is a
planet with probability 0.10. A follow-up observation passes 90 % of real planets and 20 % of false
candidates. (a) After two passed follow-ups, is it more likely a planet? (b) By hand, in odds: each pass
multiplies the odds by 0.9 / 0.2 = 4.5; the posterior after one and after two passes (type the
probabilities, not the odds: P = odds / (1 + odds)). (c) With code: `sl.bayes_update`, and the number of
passes needed to exceed 0.95. (d) What assumption makes "x 4.5 each time" right?
""")

code(r"""
PRIOR_PLANET, PASS_PLANET, PASS_FALSE = 0.10, 0.90, 0.20
TARGET = 0.95
MAX_PASSES = 10
""")

code(r"""
my_after_one = None
my_after_two = None
my_passes = None                # passes needed to exceed 0.95

steps = sl.bayes_update(PRIOR_PLANET, [(PASS_PLANET, PASS_FALSE)] * MAX_PASSES, show=False)
assert steps[-1] > TARGET       # MAX_PASSES is enough: the first pass above TARGET is among them
sl.check("Exercise 4, one pass", my_after_one, steps[0])
sl.check("Exercise 4, two passes", my_after_two, steps[1])
sl.check("Exercise 4, passes", my_passes, int(np.argmax(steps > TARGET)) + 1);
""")

md(r"""
**Exercise 5 - The base rate (finance).** A fraud screen flags 95 % of fraudulent trades and 1 % of honest
ones; 1 trade in 2000 is fraudulent. (a) Predict P(fraud | flag). (b) Nothing by hand (or try it with
10000 trades). (c) Type `sl.diagnostic_test(1 / 2000, 0.95, 0.99).ppv`. (d) Why are most flags honest
trades?
""")

code(r"""
my_fraud_if_flag = None         # sl.diagnostic_test(1 / 2000, 0.95, 0.99).ppv

FRAUD_RATE, FLAG_FRAUD, FLAG_HONEST = 1 / 2000, 0.95, 0.01
sl.check("Exercise 5", my_fraud_if_flag,
         sl.diagnostic_test(FRAUD_RATE, FLAG_FRAUD, 1 - FLAG_HONEST, show=False).ppv);
""")

md(r"""
## Answers

<details><summary>Click to open (try first)</summary>

* Exercise 1: P(defective) = 0.009 + 0.014 + 0.010 = 0.033; posteriors A 0.27273, B 0.42424, C 0.30303:
  most likely B. A delivers most bolts but makes few defective ones; B's higher rate outweighs it.
* Exercise 2: P(+) = 0.0848; PPV = 0.43396 (a positive is more likely false than true); NPV = 0.99650.
  Per 10000 people: 368 true and 480 false positives. A positive calls for a second test; a negative
  is reassuring.
* Exercise 3: model 0.6153 (above 1/2; with the rates rounded to four decimals, 0.6148: the check accepts
  both); data Pd 0.682, Pfa 0.022, posterior 0.6200. Fewer false alarms
  make an alarm more trustworthy, but more rafts are missed.
* Exercise 4: after one pass 1/3; after two 0.69231; 4 passes give 0.97852 > 0.95. The follow-ups must be
  independent given the truth (planet or not).
* Exercise 5: P(fraud | flag) = 0.045368: fewer than 1 flag in 20 is a fraud, because honest trades are
  about 2000 times more numerous (1999 honest trades for each fraudulent one).
</details>
""")


# ================================================================================================
if __name__ == "__main__":
    NOTEBOOK.main()
