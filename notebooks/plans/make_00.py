"""Build notebook 00, "Start here: how to use these notebooks" (first version, Block 0), from the cells below.

    python plans/make_00.py              # write and execute (outputs are stored)
    python plans/make_00.py --no-run     # write only

Run from the notebooks folder. The guide (five steps, how to type mathematics, what the red messages
mean, words) is not written here: it is the text of statlib (GUIDE_START, GUIDE_TYPING, GUIDE_ERRORS,
GUIDE_HOW, GUIDE_WORDS), which is also printed by sl.guide() and shown on the home page of the site,
so the three places always say the same thing. The table of the notebooks is written here: add a row
when a notebook is added (the infrastructure plan of the course, Section 5.3).
"""

import sys

from nbbuild import NOTEBOOKS, STATLIB_IMPORT, Builder

sys.path.insert(0, str(NOTEBOOKS))
import statlib as sl  # noqa: E402

NOTEBOOK = Builder("00_Index.ipynb", __doc__)
md, code = NOTEBOOK.md, NOTEBOOK.code


def table(header, rows):
    """A Markdown table; a cell written between backquotes is shown as code."""
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def as_code(text):
    return "`" + text + "`" if text else ""


def python_cell(text):
    """ "np.sqrt(2)   or   x": code, words, code (the convention of the guide's second column)."""
    return " ".join(
        as_code(piece) if number % 2 == 0 else piece for number, piece in enumerate(text.split("   "))
    )


steps = "\n".join(
    f"{number}. **{step}.** {text}" for number, (step, text) in enumerate(sl.GUIDE_START, start=1)
)
typing = table(
    ("On paper", "In Python", "The usual mistake"),
    [(paper, python_cell(python), mistake) for paper, python, mistake in sl.GUIDE_TYPING],
)
errors = table(
    ("The last line of the red message", "What it means", "What to do"),
    [(python_cell(message), meaning, remedy) for message, meaning, remedy in sl.GUIDE_ERRORS],
)
words = table(
    ("Word", "Meaning"),
    [
        ("`" + word + "`" if word[0] in "#" else "**" + word + "**", meaning)
        for word, meaning in sl.GUIDE_WORDS
    ],
)
how = "\n".join(
    f"* **... {question}?** {answer[:1].upper() + answer[1:]}" for question, answer in sl.GUIDE_HOW
)


# ================================================================================================
md(r"""
# 00 - Start here: how to use these notebooks

**MATH 205 - Statistics.** Lecture plan: Read this first (ten minutes; nothing to install, no Python needed).

You do not need to know Python to use the notebooks of this course. You need **five steps**, which
are on this page, and ten minutes to try them here. Everything else is explained where it is used:
in Sessions 2 and 3 the notebooks only ask you to run cells and move sliders; writing your own code
starts in Session 4, with notebook 01.

This guide is always at hand: in any notebook, type `sl.guide()` in a code cell and run it.
""")

md(
    "## 1. Five steps\n\n"
    + steps
    + r"""

You cannot break anything: the notebooks run only inside your browser, and the original can always
be opened again.
"""
)

code(r"""
# --- Setup ---------------------------------------------------------------------
# statlib.py lives next to the notebooks: the tested helper functions of the course
# (here: check, which compares your answer with the expected one, guide and datasets).
import sys
import pathlib
sys.path.insert(0, str(pathlib.Path.cwd()))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.stats as stats                                # noqa: F401  (not used in every notebook)
from ipywidgets import FloatSlider, IntSlider, interact    # noqa: F401

""" + STATLIB_IMPORT + r"""

SEED = 20500                    # the start of the random numbers of this notebook
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3,
                     "font.size": 11, "legend.fontsize": 9})
print("numpy", np.__version__, "| pandas", pd.__version__)
""")

md(r"""
## 2. Try it now (two minutes)

The grey box above is the first code cell of every notebook: it loads the tools. Run it (step 2 or
step 3). When it has finished, it prints one line with two version numbers.

**An answer.** In the next cell, type `4` in place of `None` and press Shift+Enter. Then try a wrong
answer, to see what happens.
""")

code(r"""
my_first_answer = None          # type 4 in place of the first None, then press Shift+Enter

sl.check("Practice", my_first_answer, 2 + 2);
""")

md(r"""
**A slider.** Run the next cell and move the slider (with the mouse, or click it and use the arrow
keys). A picture with a slider works only after its cell has run. Before you move it: when you toss
more coins, does the share of heads move closer to one half, or not?
""")

code(r"""
FIGURE_SIZE = (7.0, 3.0)
TOSSES_RANGE = (10, 2000, 10)               # minimum, maximum, step
DEFAULT_TOSSES = 100
FAIR = 0.5


def plot_share_of_heads(tosses=DEFAULT_TOSSES):
    # the running share of heads in a fair coin tossed many times (the same tosses for every position)
    rng = np.random.default_rng(SEED)
    heads = rng.random(tosses) < FAIR
    share = np.cumsum(heads) / np.arange(1, tosses + 1)
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.plot(np.arange(1, tosses + 1), share, "-", linewidth=1.5, label="share of heads so far")
    ax.axhline(FAIR, linestyle="--", color="black", label="one half")
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("number of tosses")
    ax.set_ylabel("share of heads")
    ax.legend()
    plt.show()


interact(plot_share_of_heads,
         tosses=IntSlider(value=DEFAULT_TOSSES, min=TOSSES_RANGE[0], max=TOSSES_RANGE[1],
                          step=TOSSES_RANGE[2], description="tosses", continuous_update=False));
""")

md(r"""
**A mistake, on purpose.** Click in the empty grey box below, type `print(sqrt(16))` and run it. A
red message appears. Next to the red box (just above it or just below it) there is a line that starts
with *Hint (MATH 205)*: it is written for this course and says what to do. Correct the line as the
hint says, and run it again.
""")

code("")

md(r"""
**Data.** The course uses real data (a physics experiment of 1879, exchange rates, the planets) and
data made for the course with a stated model. Run the next cell: it lists them. `sl.load("name")`
reads one, and prints its columns with their **units** and where it comes from.
""")

code(r"""
sl.datasets()
""")

md(r"""
**Done?** You know the mechanics. Go back to the home page and open the notebook of your session.
The rest of this page is for looking things up.
""")

md("## 3. How to type mathematics\n\n" + typing + "\n\n" + sl.GUIDE_TYPING_RULE)

md(
    "## 4. When you see red\n\nA red box is an error message, not a disaster. Read its **last line**, "
    "and the line "
    "that starts with *Hint (MATH 205)* just above or below the box, when there is one.\n\n"
    + errors
    + r"""

Still stuck? Copy the last line of the message and bring it to class or to office hours.
"""
)

md("## 5. How do I ...\n\n" + how)

md("## 6. Words\n\n" + words)

md(r"""
## 7. Good to know

* **Your copy.** Once you have run or changed a notebook, your browser keeps **your** version and shows
  it again next time, on this computer only. It is lost if you clear the browser data or use a private
  window: download what you want to keep (*File > Download*).
* **Every exercise has four steps**: predict (no computer); by hand, then check; fill in; explore.
  Final answers are at the end of each notebook, closed: try first. Full solutions come after the session.
* **The data.** Every data file has its source, its licence and the changes the course made in
  `data/SOURCES.md`; `sl.source("name")` prints them. The course books (Ross, Devore) are cited by
  chapter and section; their data and exercises are not on this site.
* **Privacy.** No login, no cookies, no trackers: your code and your answers never leave your computer.
* **On your own laptop** (optional, for the data projects): the file `environment-student.yml` of the
  course repository installs the same tools; the notebooks you download run there unchanged.
""")

md(r"""
## 8. The notebooks

The numbers are those of the files; the order of the course is the one of the home page, by week.
The notebooks are added block by block before their weeks.

| # | Notebook | Sessions | Data |
|---|---|---|---|
| 00 | Start here (this page) | - | - |
| 01 | [First steps with data: reading and curating a raw file](01_First_Steps_with_Data.ipynb) | 1 (demo), 4; the data projects | pendulum laboratory (generated), EUR/USD raw file |
| 02 | [The calculus you need, checked numerically](02_Calculus_You_Need.ipynb) (run only) | 2 | EUR/USD (two rows) |
| 03 | [Center and spread](03_Center_and_Spread.ipynb) | 4 | Michelson 1879, EUR/USD, US unemployment |
| 04 | [Pictures, outliers, scatter](04_Pictures_Outliers_Scatter.ipynb) | 5 | Newcomb 1882, Michelson, EUR/USD, planets, US unemployment and inflation |
| 05 | [Probability by simulation: events, Venn, counting](05_Probability_by_Simulation.ipynb) (Part 1 run only) | 3 (Part 1), 6 (Part 2) | dice and draws, simulated |
| 06 | [Conditional probability, independence, reliability](06_Conditional_Probability_Reliability.ipynb) | 7 | US unemployment and inflation, EUR/USD, component lifetimes (generated) |
| 07 | [Bayes' theorem: detection and diagnosis](07_Bayes_Detection_Diagnosis.ipynb) | 8 | search radar trials (generated) |
| 08 | [Random variables, expectation, variance](08_Random_Variables_Expectation.ipynb) | 9 | EUR/USD; a lottery and a star cluster (made up) |
| 09 | [Sums of random variables and error propagation](09_Sums_Error_Propagation.ipynb) | 10 | two stocks (generated), pendulum laboratory (generated), EUR/USD |
| 10 | [Discrete distributions: binomial, geometric, negative binomial, Poisson, hypergeometric](10_Discrete_Distributions.ipynb) (two parts) | 11 (Part 1), 12 (Part 2) | EUR/USD, Rutherford and Geiger 1910, USGS earthquakes 2024, Clarke 1946, photon counts (generated) |
| 11 | [Continuous distributions: uniform, exponential, normal; the CEP](11_Continuous_Distributions_CEP.ipynb) (two parts) | 13 (Part 1), 14 (Part 2) | component lifetimes, shaft diameters and GNSS fixes (generated), USGS earthquakes 2024, EUR/USD |
| 12 | [Sampling distributions and the central limit theorem](12_Sampling_Distributions_CLT.ipynb) | 17 | photon counts, GNSS fixes, component lifetimes and shaft diameters (generated), EUR/USD |
| 13 | [Point estimation: bias, MSE, moments, maximum likelihood](13_Estimation.ipynb) | 18 | muon decay times and shaft diameters (generated), Rutherford and Geiger 1910, Newcomb 1882 |
| 14 | [Confidence intervals](14_Confidence_Intervals.ipynb) (two parts) | 19 (Part 1), 20 (Part 2) | shaft diameters, GNSS fixes and component lifetimes (generated), Michelson 1879, EUR/USD |
| 15 | [Hypothesis tests, p-values, power](15_Hypothesis_Tests_Power.ipynb) (two parts) | 21 (Part 1), 22 (Part 2) | search radar trials, shaft diameters, photon counts, GNSS fixes and pendulum laboratory (generated), EUR/USD |
| 16 | [Simple linear regression](16_Simple_Linear_Regression.ipynb) (two parts) | 23 (Part 1), 24 (Part 2) | Hubble 1929, Michelson 1879, planets, spring calibration (generated) |
| 17 | [Correlation](17_Correlation.ipynb) | 25 | two stocks (generated), US unemployment and inflation, EUR/USD |
| 18 | [Chi-square tests: goodness of fit and independence](18_Chi_Square_Tests.ipynb) | 26 | Rutherford and Geiger 1910, USGS earthquakes 2024, photon counts and defects by shift (generated), EUR/USD |
| 19 | [One-way analysis of variance](19_One_Way_ANOVA.ipynb) | 27 | Michelson 1879, machining processes (generated), EUR/USD |
| 20 | [Control charts and process capability](20_Control_Charts_Capability.ipynb) (two parts) | 28 (Part 1), 29 (Part 2) | shaft diameters, welds and painted panels (generated) |
| 21 | [Simulation and the bootstrap; choosing the method](21_Simulation_Bootstrap_Synthesis.ipynb) | 30 (at home; the mock final in class) | Newcomb 1882, component lifetimes and muon decay times (generated) |
""")

md(r"""
## 9. For later: conventions of the notebooks

* **Notation** is the one of the decks and of Ross: x-bar, s, s^2 with n - 1, mu_0, alpha,
  z_(alpha/2), t_(alpha/2, n-1). Where Devore writes it differently, the notebook says so.
* **Quartiles and percentiles** follow Ross's rule (Ross 2.3.3): with n values, the 100p percentile is
  the value in position ceil(n p) when n p is not whole, and the average of positions n p and n p + 1
  when it is. Software (numpy, Excel) and Devore's "fourths" (Devore 1.4) may differ slightly.
* **The trimmed mean** follows Devore 1.3 (Ross does not define one): when n alpha is not whole, it
  interpolates between the trimmed means that remove floor(n alpha) and one more value at each end.
* **Normal probability plots** put the ordered data against z of (i - 0.5)/n.
* **Two-sample t**: Welch's version (unequal variances) by default; the pooled one on request.
* **Probabilities and confidence levels** are shares between 0 and 1: 0.95, never 95.
* **Checks.** `sl.check` compares a number, `sl.check_interval` an interval, `sl.check_choice` a word
  such as "reject H0" (a word answer is always typed in quotes); all answer *correct* or *not yet* and
  never show the answer. Answers read from a
  printed table are checked to the number of decimals the exercise states.

## 10. For later: the books behind the notebooks

| Book | Used for |
|---|---|
| S.M. Ross, *Introduction to Probability and Statistics for Engineers and Scientists*, 5th ed. (Academic Press, 2014) | the main reference: every notebook cites its chapter and section |
| J.L. Devore, *Probability and Statistics for Engineering and the Sciences* (the syllabus text) | the same topics, other examples and exercises |
| D. Diez, M. Cetinkaya-Rundel, C. Barr, *OpenIntro Statistics* (free, CC BY-SA) | a free companion |
| NIST/SEMATECH *e-Handbook of Statistical Methods* (free, nist.gov) | measurement, process control |
| C.M. Grinstead and J.L. Snell, *Introduction to Probability* (free, GNU FDL) | probability |
""")


# ================================================================================================
if __name__ == "__main__":
    NOTEBOOK.main()
