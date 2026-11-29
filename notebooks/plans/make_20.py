"""Build notebook 20, "Control charts and process capability" (two parts), from the cells below.

    python plans/make_20.py              # write and execute (outputs are stored)
    python plans/make_20.py --no-run     # write only

Run from the notebooks folder. Two parts in two weeks: Part 1 for Session 28 (X-bar and R charts, Phase I and
II, the average run length; the s chart and a run rule seen), Part 2 for Session 29 (p, np and c charts;
capability Cp and Cpk). Data: shaft_diameters, attribute_qc_welds and attribute_qc_panels (generated for the
course, models stated). The bearing bores and the plastic film are made up.
"""

from nbbuild import SHAFT_PROCESS_LINE, SHAFT_SHIFT_LINE, Builder, setup_code

NOTEBOOK = Builder("20_Control_Charts_Capability.ipynb", __doc__)
md, code = NOTEBOOK.md, NOTEBOOK.code

md(r"""
# 20 - Control charts and process capability

**MATH 205 - Statistics.** Lecture plan: Sessions 28 (Part 1, Week 14; **Quiz 6** at the end) and 29 (Part 2,
Week 15; Homework 12 due).

**References.** Part 1: Ross 13.1-13.3 (Table 13.1 of c(n)); Devore 16.1-16.3. Part 2: Ross 13.4-13.5;
Devore 16.1 (Cp and Cpk in its exercises), 16.4; the NIST/SEMATECH e-Handbook of Statistical Methods,
Section 6.1.6 (process capability), the course's free companion for capability.

Data: `shaft_diameters`, `attribute_qc_welds` and `attribute_qc_panels` (all **generated for the course**,
their models stated: not data of any real lathe, weld or panel). The bearing bores of Exercises 1 and 6 and
the plastic film of Exercise 5 are **made up**.

**What you will learn.**
1. A control chart plots a statistic of each subgroup in time order against limits center +- 3 SD of that
   statistic: a point outside is a signal of a special cause (notebook 15's test, repeated at every subgroup
   with alpha = 0.0027).
2. Phase I: limits from data of a process in control (x-double-bar, r-bar, sigma-hat = r-bar/d2); Phase II:
   new subgroups against those limits.
3. The average run length ARL = 1/P(signal).
4. The p chart (share defective, binomial) and the c chart (defects per unit, Poisson); a negative LCL is
   replaced by 0.
5. Capability: Cp = (USL - LSL)/(6 sigma) compares the tolerance with the spread; Cpk also sees the
   centring; a capable process must first be in control.

**Taught here before use.** "special cause, common cause", "in control", "subgroup", "Phase I and II",
"control limits", "run length": Section 1; the constants d2, d3, c4 (Devore's b_n, c_n, a_n; Ross's c(n)),
`sl.control_constants(5)`, `sl.xbar_r_chart`: Section 3; `sl.average_run_length`: Section 4;
`sl.run_rules`, `sl.xbar_s_chart` (seen): Section 5; "fraction defective", "nonconformities", "specification
limits", "capability": Section 9; `sl.p_chart`, `sl.np_chart` (seen), `sl.c_chart`, `sl.capability`: Sections
11-13.

**Plan.** Session 28, in class (10 minutes): run everything, worked example 1 (Section 3, the shafts' X-bar
and R charts) and slider 7.1; at home: the rest of Part 1 and Exercises 1-3, 39 minutes (58 for the
weakest). Section 5 is seen (read it; nothing to type). Session 29, in class (10 minutes): worked example 3
(Section 11, the welds' p chart) and slider 15.1; at home: the rest of Part 2 and Exercises 4-6, 37 minutes
(56 for the weakest).
""")

md(r"""
# Part 1 - Session 28: charts for measurements

## 1. Theory in brief

* **Two kinds of variation** (Ross 13.1; Devore 16.1). **Common causes**: the many small causes always
  present (a process **in control** varies only by them). A **special cause** (a worn tool, a new batch of
  material) shifts the process; a chart is there to signal it. "In control" means "no signal", not "perfect".
* **The chart.** Every hour a **subgroup** of n items is measured; its mean x-bar is plotted in time order
  against **control limits** center +- 3 SD(X-bar) = mu +- 3 sigma/sqrt(n). A point outside is a signal. In
  control, a point falls outside with probability 2 Phi(-3) = 0.0027: a test of notebook 15 at every subgroup,
  with alpha = 0.0027.
* **Phase I and Phase II.** Phase I: limits computed from subgroups of a process in control: x-double-bar,
  the mean of the subgroup means; r-bar, the mean of the subgroup ranges (R = largest - smallest);
  **sigma-hat = r-bar/d2**. Phase II: later subgroups checked against those limits.
  * X-bar chart: **x-double-bar +- 3 sigma-hat/sqrt(n)**;
  * R chart: **r-bar +- 3 d3 r-bar/d2**, a negative LCL replaced by 0 (a range is never negative).
  Devore writes the same limits with A2, D3, D4 (shortcuts, not needed here).
* **The constants** for normal data: **d2** = E[R]/sigma, **d3** = SD(R)/sigma, **c4** = E[S]/sigma. The
  course writes d2, d3, c4 (the names of the e-Handbook and of most printed tables); Devore names them b_n,
  c_n, a_n, Ross c(n) for c4. `sl.control_constants(n)` computes them (by numerical integration and the
  gamma function) and prints four decimals; the course's table prints three (d2 = 2.326 for n = 5).
* **Run length.** The number of subgroups until a signal. **ARL = 1/P(signal)**: in control 1/0.0027 = 370.4.
  After a shift delta of the mean, with k = delta sqrt(n)/sigma, P(signal) = Phi(-3 + k) + Phi(-3 - k) (both
  tails).
""")

code(setup_code(20))

md(r"""
## 2. The data first: the shafts in time order

The 25 subgroups of 5 shafts of notebooks 12-15 (`shaft_diameters`, generated; the catalog states the shift
of the mean): their means in time order, with the target 25.000 mm. No limits yet.
""")

code(r"""
shafts = sl.load("shaft_diameters", show=False)
DIAMETER = "diameter [mm]"
""" + SHAFT_PROCESS_LINE + "\n" + SHAFT_SHIFT_LINE + r"""
subgroups = shafts.groupby("subgroup")[DIAMETER]
means = subgroups.mean()
fig, ax = plt.subplots(figsize=FIGURE_SIZE)
ax.plot(means.index, means, "o-", markersize=4)
ax.axhline(TARGET, color="black", linewidth=1, label="target")
ax.set_xlabel("subgroup")
ax.set_ylabel("subgroup mean [mm]")
ax.legend()
plt.show()
""")

md(r"""
## 3. Worked example 1 (manufacturing quality): X-bar and R charts, Phase I and II

**Phase I: subgroups 1-18.** x-double-bar = **24.99997** mm, r-bar = **0.023056** mm; d2 = **2.326** for n = 5
(table); sigma-hat = r-bar/d2 = **0.009912** mm; the limits x-double-bar +- 3 sigma-hat/sqrt(5) = +-
**0.013298**: UCL = **25.01327**, LCL = **24.98667** mm. R chart: d3 = **0.864**, UCL = r-bar + 3 d3
r-bar/d2 = **0.04875** mm, LCL 0 (the formula gives a negative value: replaced by 0).

**Phase II: subgroups 19-25.** Subgroups 21 (**25.0170**) and 22 (**25.0136**) are above the UCL; subgroup 19
(**25.0132**) is just inside; no range is beyond its limit. `sl.xbar_r_chart(subgroups, phase1=18)` draws
both charts and lists the signals (it uses the exact d2 = 2.3259; seen: with Devore's printed b_5 = 2.325 the
UCL is the same to 0.00001 mm).
""")

code(r"""
IN_CONTROL = 18                                 # subgroups 1-18: Phase I (catalog: the shift starts at 19)
SIZE = 5
TABLE_D2, TABLE_D3, DEVORE_B5 = 2.326, 0.864, 2.325     # n = 5: the course's table; Devore prints 2.325
K_SIGMA = sl.SPC_SIGMA_LIMITS                   # the 3 of the 3-sigma limits
sl.control_constants(SIZE)
chart = sl.xbar_r_chart(subgroups, phase1=IN_CONTROL)
plt.show()
ranges = subgroups.max() - subgroups.min()
xbb, rbar = means.iloc[:IN_CONTROL].mean(), ranges.iloc[:IN_CONTROL].mean()
half = K_SIGMA * rbar / (TABLE_D2 * np.sqrt(SIZE))
print(f"by hand with the table's d2 = {TABLE_D2}: sigma-hat = {rbar / TABLE_D2:.6f}, +- {half:.6f}: "
      f"UCL {xbb + half:.5f}, LCL {xbb - half:.5f}; with Devore's {DEVORE_B5}: UCL "
      f"{xbb + K_SIGMA * rbar / (DEVORE_B5 * np.sqrt(SIZE)):.5f}")
print(f"means of subgroups 19, 21, 22: {means[19]:.4f}, {means[21]:.4f}, {means[22]:.4f} mm")
""")

md(r"""
## 4. Worked example 2 (theory): false alarms and the average run length

In control, a point falls outside the 3-sigma limits with probability 2 Phi(-3) = **0.0027**: ARL =
1/0.0027 = **370.4** subgroups between false alarms. After the shift of 0.012 mm (sigma 0.010 mm, n = 5), k =
0.012 sqrt(5)/0.010 = 2.683 and a subgroup mean signals with probability Phi(-3 + 2.683) + Phi(-3 - 2.683) =
**0.3757**: ARL = **2.66** subgroups.
""")

code(r"""
sl.average_run_length(0.0, sigma=PROCESS_SD, n=SIZE)
arl_shift = sl.average_run_length(SHIFT, sigma=PROCESS_SD, n=SIZE)
print(f"after the shift: ARL = {arl_shift:.2f} subgroups")
""")

md(r"""
## 5. Seen: a run rule and the s chart (read only)

**A run rule** (Devore 16.2, supplementary rule): "eight successive points on the same side of the center
line" is a signal too. Subgroups 18 to 25 are all above x-double-bar: a signal at subgroup **25**
(`sl.run_rules`).

**The s chart** (Ross 13.3; Devore 16.3): the subgroup SDs in place of the ranges: s-bar = **0.009130** mm, c4
= **0.9400**; the X-bar limits from s-bar: UCL = x-double-bar + 3 s-bar/(c4 sqrt(5)) = **25.01300** mm; the s
chart's UCL s-bar + 3 s-bar sqrt(1 - c4^2)/c4 = **0.01907** mm. With these slightly narrower X-bar limits
subgroup 19 (**25.0132**) also signals: two estimates of sigma, two charts, the same process.
""")

code(r"""
print("run rule (8 on one side) signals at subgroup(s):", sl.run_rules(means, chart.center))
s_chart = sl.xbar_s_chart(subgroups, phase1=IN_CONTROL)
plt.show()
sbar = subgroups.std().iloc[:IN_CONTROL].mean()
C4_SHOWN = round(sl.control_constants(SIZE, show=False).c4, sl.CONSTANT_DECIMALS)       # 0.9400
print(f"s-bar = {sbar:.6f} mm; with c4 = {C4_SHOWN:.4f}: UCL "
      f"{xbb + K_SIGMA * sbar / (C4_SHOWN * np.sqrt(SIZE)):.5f} mm")
""")

md(r"""
## 6. The model and where it fails: limits from data that are not in control

Limits computed from ALL 25 subgroups, the shifted ones included: center **25.00326** mm, UCL **25.01567**
mm: above the UCL subgroup 22 no longer signals, only 21 does. And the moved center raises the LCL to
**24.99084** mm, so subgroup 13, made by the process in control, now falls below it: a false signal made by
the wrong limits. Phase I data must come from a process in control: the shift moved the center up by
**0.0033** mm, which hides subgroup 22 and makes subgroup 13 a false signal (the moved center alone does it:
with Phase I's half-width the LCL would be **24.98996** mm, still above 13's 24.9892 mm). Here the limits are
even slightly NARROWER, +- **0.012413** mm against +- **0.013299** mm from Phase I: a shift of the mean does
not change the ranges. (Section 3's text has +- 0.013298 from the table's d2 = 2.326; the code of both
sections uses the exact d2 = 2.3259, hence the last digit.)
""")

code(r"""
all_25 = sl.xbar_r_chart(subgroups, show=False)
print(f"limits from all 25: center {all_25.center:.5f}, LCL {all_25.lcl:.5f}, UCL {all_25.ucl:.5f} mm; "
      f"signals {all_25.signals} (subgroup 13: {means[13]:.4f} mm)")
half_25, half_phase1 = all_25.ucl - all_25.center, chart.ucl - chart.center
print(f"the center moved by {all_25.center - chart.center:.4f} mm; half-widths +- {half_25:.6f} (all 25) and "
      f"+- {half_phase1:.6f} (Phase I); the moved center with Phase I's half-width: LCL "
      f"{all_25.center - half_phase1:.5f} mm")
""")

md(r"""
## 7. Sliders

### 7.1 How fast is a shift caught?

The X-bar chart's limits (target 25.000 mm, sigma 0.010 mm, n = 5) and the distribution of X-bar after a shift
of the mean; the ARL in the title. Before you move it: for which shift is the ARL 2 (a signal every second
subgroup on average)?
""")

code(r"""
SHIFT_RANGE = (0.0, 0.030, 0.0005)            # mm
LIMIT_HALF = K_SIGMA * PROCESS_SD / np.sqrt(SIZE)
X_AXIS = np.linspace(TARGET - 0.03, TARGET + 0.05, 400)


def show_shift(shift=SHIFT_RANGE[0]):
    se = PROCESS_SD / np.sqrt(SIZE)
    arl = sl.average_run_length(shift, sigma=PROCESS_SD, n=SIZE, show=False)
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.plot(X_AXIS, stats.norm.pdf(X_AXIS, TARGET, se), ":", label="in control")
    ax.plot(X_AXIS, stats.norm.pdf(X_AXIS, TARGET + shift, se), label="after the shift")
    for limit in (TARGET - LIMIT_HALF, TARGET + LIMIT_HALF):
        ax.axvline(limit, color="black", linestyle="--")
    ax.set_xlabel("subgroup mean [mm]")
    ax.set_ylabel("density")
    ax.set_title(f"shift {shift:.4f} mm: ARL = {arl:.2f} subgroups")
    ax.legend()
    plt.show()


show_shift()
""")

code(r"""
interact(show_shift, shift=FloatSlider(value=SHIFT_RANGE[0], min=SHIFT_RANGE[0], max=SHIFT_RANGE[1],
                                       step=SHIFT_RANGE[2], readout_format=".4f", description="shift [mm]",
                                       continuous_update=False));
""")

md(r"""
*The static plot shows* no shift (ARL 370.4). (Answer: 0.013416 mm = 3 sigma/sqrt(5): the shifted mean sits on
the UCL, half of the subgroup means fall above it (P = 0.5).)

### 7.2 Larger subgroups

The ARL after the shift of 0.012 mm against the subgroup size n. Before you move it: from which n is the ARL
at most 2?
""")

code(r"""
SIZE_RANGE = (2, 10, 1)
SIZES = np.arange(SIZE_RANGE[0], SIZE_RANGE[1] + 1)


def show_size(n=SIZE_RANGE[0]):
    arls = [sl.average_run_length(SHIFT, sigma=PROCESS_SD, n=int(k), show=False) for k in SIZES]
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.plot(SIZES, arls, "o-")
    ax.plot([n], [sl.average_run_length(SHIFT, sigma=PROCESS_SD, n=n, show=False)], "o", color="C3",
            markersize=10)
    ax.set_xlabel("subgroup size n")
    ax.set_ylabel("ARL after a shift of 0.012 mm")
    ax.set_title(f"n = {n}: ARL = {sl.average_run_length(SHIFT, sigma=PROCESS_SD, n=n, show=False):.3f}")
    plt.show()


show_size()
""")

code(r"""
interact(show_size, n=IntSlider(value=SIZE_RANGE[0], min=SIZE_RANGE[0], max=SIZE_RANGE[1], step=SIZE_RANGE[2],
                                description="n", continuous_update=False));
""")

md(r"""
*The static plot shows* n = 2. (Answer: n = 7, ARL 1.756; at n = 6 it is 2.102.)

## 8. Exercises of Part 1 (Session 28)

Each has four steps: (a) predict; (b) by hand, then check; (c) with code; (d) interpret. Each says how many
decimals are enough. If a cell says that a name is not defined (a `NameError`), the cells above have not run:
run the whole notebook first.

**Exercise 1 - Bearing bores (mechanical design, made up).** Bores are measured in subgroups of 4; Phase I
gives x-double-bar = 32.0150 mm and r-bar = 0.0180 mm.
(a) Predict: will the limits be about +- 0.01 mm?
(b) By hand: sigma-hat = r-bar/d2 with d2 for n = 4 from the course's table (`sl.control_constants(4)` prints
it; keep sigma-hat to six decimals); the UCL and the LCL of the X-bar chart (five decimals). Then run the
cell.
(c) With code: `d2 = sl.control_constants(BORE_SIZE, show=False).d2`, then
`BORE_XBB + 3 * (BORE_RBAR / d2) / np.sqrt(BORE_SIZE)` and the same with a minus sign.
(d) Interpret: what does a point above the UCL ask the operator to do?
""")

code(r"""
BORE_SIZE, BORE_XBB, BORE_RBAR = 4, 32.0150, 0.0180       # mm (made up)
""")

code(r"""
my_ucl_bores = None             # x-double-bar + 3 sigma-hat / sqrt(n)
my_lcl_bores = None             # x-double-bar - 3 sigma-hat / sqrt(n)

_sigma = BORE_RBAR / sl.control_constants(BORE_SIZE, show=False).d2
_half = K_SIGMA * _sigma / np.sqrt(BORE_SIZE)
checks = [sl.check("Exercise 1, UCL", my_ucl_bores, BORE_XBB + _half, atol=2e-5,
                   mistakes=[(BORE_XBB + K_SIGMA * BORE_RBAR / np.sqrt(BORE_SIZE),
                              sl.MISTAKE_RANGE_FOR_SIGMA),
                             (BORE_XBB + K_SIGMA * _sigma, sl.MISTAKE_SD_FOR_SE)]),
          sl.check("Exercise 1, LCL", my_lcl_bores, BORE_XBB - _half, atol=2e-5,
                   mistakes=[(BORE_XBB - K_SIGMA * BORE_RBAR / np.sqrt(BORE_SIZE),
                              sl.MISTAKE_RANGE_FOR_SIGMA),
                             (BORE_XBB - K_SIGMA * _sigma, sl.MISTAKE_SD_FOR_SE)])]
if sl.solved(checks):
    print(f"sigma-hat = {_sigma:.6f} mm; limits {BORE_XBB:.4f} +- {_half:.5f}: [{BORE_XBB - _half:.5f}, "
          f"{BORE_XBB + _half:.5f}] mm")
""")

md(r"""
**Exercise 2 - How fast is the shift caught? (manufacturing quality, generated data).** Worked example 1's
X-bar and R charts (Section 3); the shift of the mean started at subgroup 19.
(a) Predict: will the chart signal at once?
(b) Read the X-bar chart of Section 3 and its printed list of signals: how many subgroups did the chart need,
from the start of the shift, to give its first signal (the run length: count subgroup 19 as the first and
the signalling subgroup as the last)? How many of the seven shifted subgroups, 19 to 25, are inside the
X-bar limits (missed)? Then run the cell.
(c) With code: `chart.signals` (the result of Section 3) and `IN_CONTROL`, the last subgroup of Phase I.
(d) Interpret: compare your run length with the ARL after the shift of Section 4.
""")

code(r"""
my_run_length = None            # subgroups from the start of the shift to the first signal
my_missed = None                # shifted subgroups inside the X-bar limits

_shifted = range(IN_CONTROL + 1, len(means) + 1)
_missed = sum(1 for g in _shifted if g not in chart.signals)
_missed_s = sum(1 for g in _shifted if g not in s_chart.signals)
checks = [sl.check("Exercise 2, run length", my_run_length, chart.signals[0] - IN_CONTROL,
                   mistakes=[(s_chart.signals[0] - IN_CONTROL, sl.MISTAKE_OTHER_CHART)]),
          sl.check("Exercise 2, missed", my_missed, _missed, mistakes=[(_missed_s, sl.MISTAKE_OTHER_CHART)])]
if sl.solved(checks):
    print(f"signals {chart.signals}: the first after {chart.signals[0] - IN_CONTROL} shifted subgroups, "
          f"{_missed} of {len(_shifted)} missed; the ARL after the shift is {arl_shift:.2f} subgroups")
""")

md(r"""
**Exercise 3 - A smaller shift (manufacturing quality).** The mean moves by 0.008 mm (sigma 0.010 mm, n = 5).
(a) Predict: will a signal come within 5 subgroups on average?
(b) By hand: z = -3 + 0.008 sqrt(5)/0.010; P(signal) = Phi(z) (the far tail Phi(-3 - k) is negligible
here: say why); ARL = 1/P (P four decimals, ARL two decimals; the normal table is accepted). Then run the
cell.
(c) With code: `sl.average_run_length(0.008, sigma=0.010, n=5)` (printed once your answers are correct).
(d) Interpret: why do small shifts need larger subgroups or run rules?
""")

code(r"""
SMALL_SHIFT = 0.008                             # mm
""")

code(r"""
my_p_small = None               # P(signal) after the shift of 0.008 mm
my_arl_small = None             # ARL = 1 / P

_arl = sl.average_run_length(SMALL_SHIFT, sigma=PROCESS_SD, n=SIZE, show=False)
checks = [sl.check("Exercise 3, P(signal)", my_p_small, 1 / _arl, atol=5e-4,
                   mistakes=[(1 - 1 / _arl, sl.MISTAKE_COMPLEMENT)]),
          sl.check("Exercise 3, ARL", my_arl_small, _arl, atol=0.02,
                   mistakes=[(1 / _arl, sl.MISTAKE_ARL),
                             (sl.average_run_length(SMALL_SHIFT, sigma=PROCESS_SD, n=1, show=False),
                              sl.MISTAKE_SD_FOR_SE)])]
if sl.solved(checks):
    sl.average_run_length(SMALL_SHIFT, sigma=PROCESS_SD, n=SIZE)
""")

md(r"""
---

# Part 2 - Session 29: charts for counts; capability

## 9. Theory in brief

* **Attribute data.** Items are only classified (defective or not): the **fraction defective** p of a sample
  of n is a binomial share; or the defects (**nonconformities**) on a unit are counted: a Poisson count.
* **The p chart** (Ross 13.4; Devore 16.4): p-bar = total defective/total inspected; limits **p-bar +- 3
  sqrt(p-bar (1 - p-bar)/n)**; the **np chart** is the same in counts. **The c chart** (Ross 13.5; Devore
  16.4): c-bar = mean count per unit; limits **c-bar +- 3 sqrt(c-bar)** (a Poisson count has SD sqrt(mean)). A
  negative LCL is replaced by 0.
* **A point beyond the limits** is removed from Phase I only when its special cause is found; the limits are
  then computed again (Exercise 4).
* **Capability** (Devore 16.1, its exercises; the e-Handbook): the customer's **specification limits** LSL and
  USL, against the process (mean mu, SD sigma):
  **Cp = (USL - LSL)/(6 sigma)** (the tolerance against the spread; it ignores the centring);
  **Cpk = min(USL - mu, mu - LSL)/(3 sigma)** (the distance to the NEARER limit). A common target is Cpk at
  least 1.33. The share out of specification, Phi((LSL - mu)/sigma) + Phi((mu - USL)/sigma), holds only for a
  process IN CONTROL with NORMAL measurements. `sl.capability(mean=..., sd=..., lsl=..., usl=...)`.
""")

md(r"""
## 10. The data first: defective welds per day

`attribute_qc_welds` (**generated**, the model in the catalog): 250 welds inspected on each of 20 days, the
defective ones counted. Bars in time order; no limits yet.
""")

code(r"""
welds = sl.load("attribute_qc_welds")
fig, ax = plt.subplots(figsize=FIGURE_SIZE)
ax.bar(welds["day"], welds["defective"], edgecolor="black")
ax.set_xlabel("day")
ax.set_ylabel("defective welds (of 250)")
plt.show()
""")

md(r"""
## 11. Worked example 3 (manufacturing quality): the p chart

**226** defective of **5000**: p-bar = **0.0452**; limits p-bar +- 3 sqrt(p-bar (1 - p-bar)/250): LCL =
**0.0058**, UCL = **0.0846** (**21.15** welds of 250). Day 14 (**34** defective, **0.136**) is above: a
special cause (the generator's new batch of welding wire, catalog). Once its cause is found, the day is
removed and the limits are computed again from the other 19 days (Exercise 4). `sl.np_chart` (seen) gives
the same chart in counts.
""")

code(r"""
WELDS_PER_DAY = 250
p_result = sl.p_chart(welds["defective"], n=WELDS_PER_DAY)
plt.show()
print(f"{welds['defective'].sum()} defective of {welds['defective'].size * WELDS_PER_DAY}; "
      f"LCL {p_result.lcl:.4f}, UCL {p_result.ucl:.4f} ({p_result.ucl * WELDS_PER_DAY:.2f} welds of 250)")
sl.np_chart(welds["defective"], n=WELDS_PER_DAY, show=False)
plt.close("all")
""")

md(r"""
## 12. Worked example 4 (manufacturing quality): the c chart

`attribute_qc_panels` (**generated**): **77** scratches on **32** painted panels: c-bar = **2.406**; UCL =
c-bar + 3 sqrt(c-bar) = **7.060**; the LCL is negative (**-2.247**): 0. No panel is beyond the limits (the
most is 7, on one panel).
""")

code(r"""
panels = sl.load("attribute_qc_panels", show=False)
c_result = sl.c_chart(panels["scratches"])
plt.show()
print(f"{panels['scratches'].sum()} scratches; c-bar {c_result.center:.3f}, UCL {c_result.ucl:.3f}, "
      f"most on one panel: {panels['scratches'].max()}")
""")

md(r"""
## 13. Worked example 5 (mechanical design): capability of the shafts

Specification **25.000 +- 0.040 mm**. In control (Phase I, sigma-hat = 0.009912 mm, mean 24.99997 mm): Cp =
0.080/(6 x 0.009912) = **1.345** and Cpk = **1.344** (centred). With the generator's values (sigma 0.010 mm):
Cp = **1.333**; about **63** shafts per million out of specification. After the shift of 0.012 mm Cp is still
1.333 but Cpk = (25.040 - 25.012)/(3 x 0.010) = **0.933** and about **2555** per million are out.
""")

code(r"""
SPEC_HALF = 0.040                               # mm: specification 25.000 +- 0.040 mm
LSL, USL = TARGET - SPEC_HALF, TARGET + SPEC_HALF
PER_MILLION = 1e6
sigma_hat = chart.r_center / sl.control_constants(SIZE, show=False).d2
phase1 = sl.capability(mean=chart.center, sd=sigma_hat, lsl=LSL, usl=USL)
model = sl.capability(mean=TARGET, sd=PROCESS_SD, lsl=LSL, usl=USL, show=False)
shifted = sl.capability(mean=TARGET + SHIFT, sd=PROCESS_SD, lsl=LSL, usl=USL, show=False)
print(f"Phase I: Cp {phase1.cp:.3f}, Cpk {phase1.cpk:.3f}; the generator: Cp {model.cp:.3f}, "
      f"{model.share_out * PER_MILLION:.0f} per million; after the shift: Cp {shifted.cp:.3f}, Cpk "
      f"{shifted.cpk:.3f}, {shifted.share_out * PER_MILLION:.0f} per million")
""")

md(r"""
## 14. The model and where it fails: capability of a process out of control, or not normal

Cp and Cpk predict the share out of specification only for a process in control with normal measurements.
Computed on all 25 subgroups (the shift included), as below, they describe no real process: the shafts came
from two processes, before and after the shift. For a skewed characteristic (notebook 11's lifetimes) the
normal tail is wrong. And Cp ignores the centring (worked example 5).
""")

code(r"""
mixed = sl.capability(shafts[DIAMETER], lsl=LSL, usl=USL)
""")

md(r"""
## 15. Sliders

### 15.1 Off centre

The process mean is offset from 25.000 by 0 to 0.030 mm (sigma 0.010 mm, specification +- 0.040 mm); Cp and
Cpk in the title. Before you move it: at which offset does Cpk fall to 1? Does Cp change?
""")

code(r"""
OFFSET_RANGE = (0.0, 0.030, 0.001)             # mm
DIAMETER_AXIS = np.linspace(TARGET - 0.06, TARGET + 0.07, 400)


def show_offset(offset=OFFSET_RANGE[1]):
    result = sl.capability(mean=TARGET + offset, sd=PROCESS_SD, lsl=LSL, usl=USL, show=False)
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.plot(DIAMETER_AXIS, stats.norm.pdf(DIAMETER_AXIS, TARGET + offset, PROCESS_SD))
    for limit in (LSL, USL):
        ax.axvline(limit, color="C3", linestyle="--")
    ax.set_xlabel("diameter [mm]")
    ax.set_ylabel("density")
    ax.set_title(f"offset {offset:.3f} mm: Cp = {result.cp:.3f}, Cpk = {result.cpk:.3f}")
    plt.show()


show_offset()
""")

code(r"""
interact(show_offset, offset=FloatSlider(value=OFFSET_RANGE[1], min=OFFSET_RANGE[0], max=OFFSET_RANGE[1],
                                         step=OFFSET_RANGE[2], readout_format=".3f",
                                         description="offset [mm]", continuous_update=False));
""")

md(r"""
*The static plot shows* an offset of 0.030 mm. (Answer: Cpk = 1 at the offset 0.010 mm: (0.040 - 0.010)/(3 x
0.010) = 1; Cp stays 1.333 whatever the offset.)

### 15.2 When can a good day signal?

The p chart's LCL against the welds inspected per day n, with p-bar = 0.0452. Before you move it: from which n
is the LCL above 0, so that an unusually GOOD day can signal? (Click the slider, then use the arrow keys for
single steps.)
""")

code(r"""
N_WELDS_RANGE = (50, 500, 1)
PBAR = p_result.center
N_WELDS = np.arange(N_WELDS_RANGE[0], N_WELDS_RANGE[1] + 1)


def show_lcl(n=N_WELDS_RANGE[0]):
    raw = PBAR - K_SIGMA * np.sqrt(PBAR * (1 - PBAR) / N_WELDS)
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.plot(N_WELDS, raw, label="p-bar - 3 sqrt(p-bar (1 - p-bar) / n)")
    ax.axhline(0, color="black", linewidth=1)
    at_n = PBAR - K_SIGMA * np.sqrt(PBAR * (1 - PBAR) / n)
    ax.plot([n], [at_n], "o", color="C3")
    ax.set_xlabel("welds inspected per day n")
    ax.set_ylabel("LCL before the cut at 0")
    ax.set_title(f"n = {n}: the formula gives {at_n:.4f}")
    ax.legend()
    plt.show()


show_lcl()
""")

code(r"""
interact(show_lcl, n=IntSlider(value=N_WELDS_RANGE[0], min=N_WELDS_RANGE[0], max=N_WELDS_RANGE[1],
                               step=N_WELDS_RANGE[2], description="n", continuous_update=False));
""")

md(r"""
*The static plot shows* n = 50. (Answer: n = 191: from there p-bar - 3 sqrt(p-bar (1 - p-bar)/n) is above 0.)

## 16. Exercises of Part 2 (Session 29)

Each has four steps, as in Part 1. A word answer is typed in quotes: `"yes"` or `"no"`. If a cell says that a
name is not defined (a `NameError`), the cells above have not run: run the whole notebook first.

**Exercise 4 - The welds (manufacturing quality, generated data).** Worked example 3's p chart.
(a) Predict: will the revised limits, without day 14, be narrower?
(b) By hand: the revised p-bar (192 defective on the other 19 days of 250 welds) and the revised limits, the
UCL and the LCL (four decimals each). Then run the cell.
(c) With code: `sl.p_chart` before and after removing day 14 (printed once your answers are correct).
(d) Interpret: why is a point removed only when its cause is found?
""")

code(r"""
SPECIAL_DAY = 14
other_days = welds.loc[welds["day"] != SPECIAL_DAY, "defective"]
""")

code(r"""
my_revised_ucl = None           # the UCL without day 14
my_revised_lcl = None           # the LCL without day 14

_revised = sl.p_chart(other_days, n=WELDS_PER_DAY, show=False)
checks = [sl.check("Exercise 4, revised UCL", my_revised_ucl, _revised.ucl, atol=5e-5),
          sl.check("Exercise 4, revised LCL", my_revised_lcl, _revised.lcl, atol=1e-4)]
if sl.solved(checks):
    sl.p_chart(other_days.to_numpy(), n=WELDS_PER_DAY)
    plt.show()
""")

md(r"""
**Exercise 5 - Flaws in plastic film (manufacturing quality, made up).** 40 rolls of film held 168 flaws in
all; one roll has 11.
(a) Predict: is that roll out of control?
(b) By hand: c-bar; the UCL (three decimals) and the LCL (cut at 0); is the roll with 11 above the UCL? Type
`"yes"` or `"no"`. Then run the cell.
(c) With code: the limits by one line each (`sl.c_chart` needs the 40 counts, which are not given).
(d) Interpret: why is a c chart's lower limit often 0?
""")

code(r"""
ROLLS, FLAWS, WORST_ROLL = 40, 168, 11
YES_NO = ("yes", "no")
""")

code(r"""
my_ucl_film = None              # c-bar + 3 sqrt(c-bar)
my_film_signal = None           # "yes" or "no", in quotes

_cbar = FLAWS / ROLLS
_ucl = _cbar + K_SIGMA * np.sqrt(_cbar)
checks = [sl.check("Exercise 5, UCL", my_ucl_film, _ucl, atol=2e-3,
                   mistakes=[(_cbar + K_SIGMA * _cbar, sl.MISTAKE_C_CHART)]),
          sl.check_choice("Exercise 5, signal", my_film_signal, YES_NO[0] if WORST_ROLL > _ucl else YES_NO[1],
                          YES_NO)]
if sl.solved(checks):
    print(f"c-bar = {_cbar}; UCL = {_ucl:.3f}; LCL = {_cbar - K_SIGMA * np.sqrt(_cbar):.3f}, cut at 0")
""")

md(r"""
**Exercise 6 - Capable bearings? (mechanical design, made up).** Exercise 1's bores have the specification
32.000 to 32.040 mm.
(a) Predict: is the process capable (Cpk at least 1.33)?
(b) By hand: Cp and Cpk (four decimals) with Exercise 1's sigma-hat and x-double-bar. Then run the cell.
(c) With code: `sl.capability(mean=32.0150, sd=bore_sigma, lsl=32.000, usl=32.040)`, with `bore_sigma` the
bores' sigma-hat of the cell below (printed once your answers are correct).
(d) Interpret: what must change first, the spread or the centring?
""")

code(r"""
BORE_LSL, BORE_USL = 32.000, 32.040            # mm
# the bores' sigma-hat (Section 13's sigma_hat is the shafts', another process)
bore_sigma = BORE_RBAR / sl.control_constants(BORE_SIZE, show=False).d2
""")

code(r"""
my_cp_bores = None              # (USL - LSL) / (6 sigma-hat)
my_cpk_bores = None             # min(USL - mean, mean - LSL) / (3 sigma-hat)

_sigma = BORE_RBAR / sl.control_constants(BORE_SIZE, show=False).d2
_cap = sl.capability(mean=BORE_XBB, sd=_sigma, lsl=BORE_LSL, usl=BORE_USL, show=False)
checks = [sl.check("Exercise 6, Cp", my_cp_bores, _cap.cp, atol=5e-4,
                   mistakes=[((BORE_USL - BORE_LSL) / (6 * BORE_RBAR), sl.MISTAKE_RANGE_FOR_SIGMA)]),
          sl.check("Exercise 6, Cpk", my_cpk_bores, _cap.cpk, atol=5e-4,
                   mistakes=[(_cap.cp, sl.MISTAKE_CP_FOR_CPK)])]
if sl.solved(checks):
    sl.capability(mean=BORE_XBB, sd=_sigma, lsl=BORE_LSL, usl=BORE_USL)
""")

md(r"""
## Answers

<details><summary>Click to open (try first)</summary>

* Exercise 1: d2 = 2.059 for n = 4 (computed 2.0588); sigma-hat = 0.0180/2.059 = 0.008742 mm (0.0087 is
  rounded too far for limits of five decimals); the limits
  32.0150 +- 3 x 0.008742/2 = 32.0150 +- 0.01311: UCL 32.02811, LCL 32.00189 mm (about +- 0.013 mm). (r-bar
  used as sigma gives 32.042; sqrt(n) forgotten gives 32.04123.) A point above the UCL asks the operator to
  look for a special cause; adjusting at every point would add variation.
* Exercise 2: the first signal at subgroup 21, the third shifted subgroup: a run length of 3 (19, 20, 21);
  5 of the 7 shifted subgroups are inside the limits (only 21 and 22 signal; no range signals: the shift
  moved the mean, not the spread). The ARL after the shift is 2.66 subgroups: a run length of 3 is typical,
  and a shifted subgroup is missed with probability 1 - 0.3757 = 0.62. (The s-based chart of Section 5 also
  signals at 19: a run length of 1 and 4 missed, another chart.)
* Exercise 3: k = 0.008 sqrt(5)/0.010 = 1.789; z = -1.211; P(signal) = Phi(-1.211) = 0.1129 (Phi(-3 - k) =
  Phi(-4.789) is below 0.000001; the table at z = -1.21 gives 0.1131, accepted); ARL = 1/0.1129 = 8.856
  subgroups (the table route 8.842, accepted): not within 5. (1 - P = 0.8871 is the other side; 0.1129 is P,
  not the ARL; with sigma in place of
  sigma/sqrt(n) the ARL is 71.55.) A small shift moves the mean by a small part of the limits' width: larger
  subgroups narrow the limits; run rules see a series of points on one side.
* Exercise 4: day 14 was the only day beyond the limits (Section 11); revised p-bar = 192/4750 = 0.0404;
  revised UCL = 0.0404 + 3 sqrt(0.0404 x 0.9596/250) = 0.0778 and LCL = 0.0404 - 0.0374 = 0.0030 (0.0031 with
  the unrounded p-bar; both accepted): narrower limits than 0.0058 to 0.0846. Removing a point without a cause
  hides the process's real variation and gives limits that are too narrow.
* Exercise 5: c-bar = 168/40 = 4.2; UCL = 4.2 + 3 sqrt(4.2) = 10.348 (sqrt(4.2) rounded to 2.049: 10.347,
  accepted); LCL = 4.2 - 6.148, negative: 0; 11 > 10.348: "yes", a signal. (3 c-bar in place of 3 sqrt(c-bar)
  gives 16.8.) With a small c-bar, c-bar - 3 sqrt(c-bar) is negative whenever c-bar < 9.
* Exercise 6: Cp = 0.040/(6 x 0.008742) = 0.7626 (with the computed d2 = 2.0588: 0.7625, accepted); Cpk =
  min(0.025, 0.015)/(3 x 0.008742) = 0.5719 (the same with either d2): not capable. (r-bar as sigma gives
  Cp = 0.3704; Cp is not Cpk.) Even centred (Cpk = Cp = 0.7626) it would not be capable: the spread must
  shrink first; centring then gains the rest.
</details>
""")


# ================================================================================================
if __name__ == "__main__":
    NOTEBOOK.main()
