"""Every numbered notebook runs from top to bottom without errors (local only, as in MATH 331).

Each notebook is executed in a fresh kernel, as a student would with "Run All Cells": as it is, with right
answers, with wrong answers, and with the slider functions at the ends of their sliders. Skipped where the
notebook tools are not installed (the site's build environment tests the library and the data only).

Run from the notebooks folder:  python -m pytest tests/test_notebooks_run.py
The exercise table below grows with the notebooks (the infrastructure plan of the course, Section 5.3).
"""

import copy
import json
import pathlib
import re

import pytest

nbformat = pytest.importorskip("nbformat")
nbclient = pytest.importorskip("nbclient")
for _module in ("ipykernel", "matplotlib", "scipy", "pandas", "ipywidgets"):
    pytest.importorskip(_module)

NOTEBOOKS = pathlib.Path(__file__).resolve().parent.parent
PATTERN = "[0-9][0-9]*_*.ipynb"  # the same allow-list as the student site
TIMEOUT_SECONDS = 600
PATHS = sorted(NOTEBOOKS.glob(PATTERN))

# For each notebook: answers (placeholder -> right answer), the lines then printed, the lines printed
# untouched, wrong answers and their line, and the slider functions called at the ends of their sliders.
EXERCISES = {
    "00_Index.ipynb": {
        "answers": {"my_first_answer = None": "my_first_answer = 4"},
        "solved": ["Practice: correct"],
        "unsolved": ["Practice: no answer yet"],
        "wrong": {"my_first_answer = None": "my_first_answer = 5"},
        "wrong_lines": ["Practice: not yet"],
        "sliders": ["plot_share_of_heads(10)", "plot_share_of_heads(2000)"],
    },
    "01_First_Steps_with_Data.ipynb": {
        "answers": {
            "my_power = None": "my_power = 2 ** 3",
            "my_mean_two = None": "my_mean_two = (9.00 + 9.05) / 2",
            "my_one_swing = None": "my_one_swing = (9.00 + 9.05) / 2 / 10",
            "my_model = None": "my_model = 2 * np.pi * np.sqrt(0.2 / 9.81)",
            "my_means = None": 'my_means = df.groupby("operator")[period].mean()',
            "my_c_minus_a = None": "my_c_minus_a = 16.6069 - 16.5594",
            "my_c_minus_b = None": "my_c_minus_b = 16.6069 - 16.5063",
            "my_rows = None": "my_rows = 46",
            "my_curated_mean = None": "my_curated_mean = curated[period].mean()",
            "my_days = None": "my_days = len(fx)",
            "my_empty_days = None": "my_empty_days = 111",
        },
        "solved": ["Exercise 1: correct", "Exercise 2, mean: correct", "Exercise 2, one swing: correct",
                   "Exercise 2, model: correct", "Exercise 3, means: correct", "Exercise 3, C - A: correct",
                   "Exercise 3, C - B: correct", "Exercise 4, rows: correct", "Exercise 4, mean: correct",
                   "Exercise 5, days: correct", "Exercise 5, empty: correct"],
        "unsolved": ["Exercise 1: no answer yet", "Exercise 3, C - B: no answer yet",
                     "Exercise 5, empty: no answer yet"],
        "wrong": {
            "my_power = None": "my_power = 2 ^ 3",
            "my_means = None": "my_means = [16.5594, 16.5063, 16.6069]",
            "my_model = None": "my_model = 2 * np.pi * np.sqrt(0.2 * 9.81)",
            "my_rows = None": "my_rows = 48",
        },
        "wrong_lines": ["Exercise 1: not yet (your value 1, try again)", "Exercise 2, model: not yet",
                        "Exercise 3, means: not yet (your values are the right ones rounded",
                        "Exercise 4, rows: not yet"],
        "sliders": ["show_model(0.1)", "show_model(2.0)"],
    },
    "02_Calculus_You_Need.ipynb": {  # run-only: no answer cells; the values its check cells print
        "answers": {},
        "solved": ["S(6) = 34 | sum |y - 4| = 6", "P(found within 5) = 0.83193", "P(R <= 0.5) = 0.125000",
                   "area between -1.5 and 1.5: 0.86639"],
        "unsolved": ["sum: 16 | mean: 4.0 | sum of squared deviations: 18.0"],
        "wrong": {},
        "wrong_lines": [],
        "sliders": ["show_minimum(2.0)", "show_minimum(10.0)", "show_minimum(2.0, y)", "show_e(1)",
                    "show_e(200)", "show_geometric(0.1)", "show_geometric(1.2)", "show_area(0.1)",
                    "show_area(3.5)"],
    },
    "03_Center_and_Spread.ipynb": {
        "answers": {
            "my_mean_21 = None": "my_mean_21 = 299791",
            "my_median_21 = None": "my_median_21 = 299785",
            "my_modes_21 = None": "my_modes_21 = [299810, 299760]",  # any order (math review 03-4)
            "my_trimmed_21 = None": "my_trimmed_21 = 299785",
            "my_mean_27 = None": "my_mean_27 = 299700 + 560 / 6",
            "my_variance_27 = None": "my_variance_27 = (54400 - 6 * (560 / 6) ** 2) / 5",
            "my_s_27 = None": "my_s_27 = np.sqrt((54400 - 6 * (560 / 6) ** 2) / 5)",
            "my_range_27 = None": "my_range_27 = 50",
            "my_s_numpy = None": "my_s_numpy = np.std(june27, ddof=1)",
            "my_q1 = None": "my_q1 = -0.8106",
            "my_median = None": "my_median = (-0.4489 - 0.0762) / 2",
            "my_q3 = None": "my_q3 = 0.1509",
            "my_iqr = None": "my_iqr = 0.1509 + 0.8106",
            "my_quartiles = None": "my_quartiles = sl.quartiles(first10)",
            "my_s_by_year = None": 'my_s_by_year = fx.groupby(year)["log return [%]"].std()',
            "my_calmest_year = None": "my_calmest_year = 2019",
            "my_mean_u = None": "my_mean_u = 5.683",
            "my_median_u = None": "my_median_u = 5.5",
        },
        "solved": ["Exercise 1, mean: correct", "Exercise 1, modes: correct",
                   "Exercise 1, trimmed mean: correct",
                   "Exercise 2, s^2: correct", "Exercise 2, numpy: correct", "Exercise 3, median: correct",
                   "Exercise 3, sl.quartiles: correct", "Exercise 4, s by year: correct",
                   "Exercise 4, calmest year: correct", "Exercise 5, mean: correct",
                   "Exercise 5, median: correct"],
        "unsolved": ["Exercise 1, mean: no answer yet", "Exercise 5, median: no answer yet"],
        "wrong": {
            "my_mean_21 = None": "my_mean_21 = 299785",
            "my_q1 = None": "my_q1 = np.percentile(first10, 25)",
            "my_variance_27 = None": "my_variance_27 = 426.67",
            "my_s_27 = None": "my_s_27 = np.std(june27)",
            "my_calmest_year = None": "my_calmest_year = 2015",
        },
        # 426.67 is the right value rounded: "keep more digits", not "try again"
        "wrong_lines": ["Exercise 1, mean: not yet (your value 299785, try again)",
                        "Exercise 2, s^2: not yet (your value 426.67 is the right one rounded",
                        "Exercise 2, s: not yet", "Exercise 4, calmest year: not yet",
                        "Exercise 3, Q1: not yet"],
        "sliders": ["show_trimmed(0.0)", "show_trimmed(40.0)", "show_extra(299000.0)",
                    "show_extra(301000.0)"],
    },
    "04_Pictures_Outliers_Scatter.ipynb": {
        "answers": {
            "my_counts = None": "my_counts = [1, 5, 5, 3, 4, 2]",
            "my_q1_2016 = None": "my_q1_2016 = -0.7675",
            "my_median_2016 = None": "my_median_2016 = 0.2718",
            "my_q3_2016 = None": "my_q3_2016 = 0.7679",
            "my_iqr_2016 = None": "my_iqr_2016 = 0.7679 + 0.7675",
            "my_fence_2016 = None": "my_fence_2016 = -0.7675 - 1.5 * (0.7679 + 0.7675)",
            "my_outlier_2016 = None": 'my_outlier_2016 = "no"',
            "my_bound = None": "my_bound = 1 - 1 / 2.5 ** 2",
            "my_share = None": "my_share = sl.chebyshev(returns, 2.5).share",
            "my_slope_two = None": "my_slope_two = np.log10(4331.0 / 365.2) / np.log10(778.5 / 149.6)",
            "my_slope_all = None": "my_slope_all = np.polyfit(np.log10(a), np.log10(T), 1)[0]",
            "my_r = None": "my_r = np.corrcoef(x, y)[0, 1]",
            "my_r_sixties = None": ('my_r_sixties = np.corrcoef(sixties["unemployment rate [%]"], '
                                    'sixties["inflation over 12 months [%]"])[0, 1]'),
        },
        "solved": ["Exercise 1: correct", "Exercise 2, Q1: correct", "Exercise 2, fence: correct",
                   "Exercise 2, outlier: correct", "Exercise 3, bound: correct", "Exercise 3, share: correct",
                   "Exercise 4, two planets: correct", "Exercise 4, all bodies: correct",
                   "Exercise 5, all months: correct", "Exercise 5, 1961-1969: correct"],
        "unsolved": ["Exercise 1: no answer yet", "Exercise 2, outlier: no answer yet",
                     "Exercise 5, 1961-1969: no answer yet", "the printout of this cell appears once"],
        "wrong": {
            "my_counts = None": "my_counts = [1, 5, 5, 3, 4]",
            "my_outlier_2016 = None": 'my_outlier_2016 = True',
            "my_bound = None": "my_bound = 84",
        },
        "wrong_lines": ["Exercise 1: not yet (6 value(s) expected, got 5)",
                        "Exercise 2, outlier: not yet (the answer is a word, typed in quotes",
                        "Exercise 3, bound: not yet (your value looks like a percentage"],
        "sliders": ["show_bins(3)", "show_bins(150)", "show_fence(1.0)", "show_fence(4.0)",
                    "show_chebyshev(1.0)", "show_chebyshev(5.0)"],
    },
    "05_Probability_by_Simulation.ipynb": {  # Part 1 is run-only: the answers are those of Part 2
        "answers": {
            "my_passwords = None": "my_passwords = 62 ** 8",
            "my_hours = None": "my_hours = 62 ** 8 / 10 ** 10 / 3600",
            "my_no_repeat = None": "my_no_repeat = math.perm(62, 8)",
            "my_share_no_repeat = None": "my_share_no_repeat = math.perm(62, 8) / 62 ** 8",
            "my_tickets = None": "my_tickets = math.comb(40, 5)",
            "my_three_right = None": "my_three_right = math.comb(5, 3) * math.comb(35, 2) / math.comb(40, 5)",
            "my_schedules = None": "my_schedules = math.perm(7, 4)",
            "my_both_tested = None": "my_both_tested = 2 / 7",
        },
        "solved": ["Exercise 4, passwords: correct", "Exercise 4, hours: correct",
                   "Exercise 4, no repeat: correct", "Exercise 4, share: correct",
                   "Exercise 5, tickets: correct",
                   "Exercise 5, exactly 3: correct", "Exercise 6, schedules: correct",
                   "Exercise 6, A and B: correct",
                   "P(E), P(F), P(EF), P(E u F), P(E^c): 6/36 6/36 2/36 10/36 30/36"],
        "unsolved": ["Exercise 4, passwords: no answer yet", "Exercise 6, A and B: no answer yet"],
        "wrong": {
            "my_passwords = None": "my_passwords = 62 * 8",
            "my_hours = None": "my_hours = 6.07",
            "my_share_no_repeat = None": "my_share_no_repeat = 62.437",
            "my_schedules = None": "my_schedules = math.comb(7, 4)",
        },
        "wrong_lines": ["Exercise 4, passwords: not yet",
                        "Exercise 4, hours: not yet (your value 6.07 is the right one rounded",
                        "Exercise 6, schedules: not yet",
                        "Exercise 4, share: not yet (your value looks like a percentage"],
        "sliders": ["show_loaded(1.0)", "show_loaded(5.0)", "show_frequency(1.0)", "show_frequency(6.0)",
                    "show_acceptance(0)", "show_acceptance(10)"],
    },
    "06_Conditional_Probability_Reliability.ipynb": {
        "answers": {
            "my_p_usable = None": "my_p_usable = 252 / 400",
            "my_usable_if_clear = None": "my_usable_if_clear = 204 / 240",
            "my_usable_if_not = None": "my_usable_if_not = 48 / 160",
            "my_clear_if_usable = None": "my_clear_if_usable = 204 / 252",
            "my_independent = None": 'my_independent = "no"',
            "my_both_good = None": "my_both_good = 9 / 12 * 8 / 11",
            "my_one_bad = None": "my_one_bad = 2 * 3 / 12 * 9 / 11",
            "my_both_bad = None": "my_both_bad = 3 / 12 * 2 / 11",
            "my_second_good = None": "my_second_good = 3 / 4",
            "my_p_up = None": "my_p_up = up.mean()",
            "my_up_after_up = None": "my_up_after_up = after[before].mean()",
            "my_up_after_not_up = None": "my_up_after_not_up = after[~before].mean()",
            "my_block = None": "my_block = 1 - 0.15 ** 2",
            "my_system = None": "my_system = 0.98 * (1 - 0.15 ** 2) * 0.97",
            "my_best_upgrade = None": 'my_best_upgrade = "D"',
            "my_three_model = None": "my_three_model = 1 - (1 - 0.8249) ** 3",  # R_P as printed (06-1)
            "my_three_data = None": 'my_three_data = 1 - (1 - share["pump"]) ** 3',
        },
        "solved": ["Exercise 1, P(U): correct", "Exercise 1, P(clear | U): correct",
                   "Exercise 1, independent: correct", "Exercise 2, both good: correct",
                   "Exercise 2, second good: correct", "Exercise 3, P(up | up): correct",
                   "Exercise 3, P(up | not up): correct", "Exercise 4, system: correct",
                   "Exercise 4, upgrade: correct", "Exercise 5, model: correct", "Exercise 5, data: correct"],
        "unsolved": ["Exercise 1, P(U): no answer yet", "Exercise 5, data: no answer yet",
                     "the printout of this cell appears once"],
        "wrong": {
            "my_independent = None": 'my_independent = "yes"',
            "my_both_good = None": "my_both_good = 9 / 12 * 9 / 12",
            "my_best_upgrade = None": 'my_best_upgrade = "B and C"',
            "my_p_up = None": "my_p_up = 0.5",
        },
        "wrong_lines": ["Exercise 1, independent: not yet", "Exercise 2, both good: not yet",
                        "Exercise 4, upgrade: not yet", "Exercise 3, P(up): not yet"],
        "sliders": ["show_pumps(1)", "show_pumps(5)", "show_common(0.0)", "show_common(0.2)"],
    },
    "07_Bayes_Detection_Diagnosis.ipynb": {
        "answers": {
            "my_p_defective = None": "my_p_defective = 0.45 * 0.02 + 0.35 * 0.04 + 0.20 * 0.05",
            "my_posteriors = None": "my_posteriors = [0.009 / 0.033, 0.014 / 0.033, 0.010 / 0.033]",
            "my_source = None": 'my_source = "B"',
            "my_p_positive = None": "my_p_positive = 0.04 * 0.92 + 0.96 * 0.05",
            "my_ppv = None": "my_ppv = 0.0368 / 0.0848",
            "my_npv = None": "my_npv = 0.96 * 0.95 / (1 - 0.0848)",
            "my_posterior_model = None": ("my_posterior_model = 0.05 * 0.6915 / "
                                          "(0.05 * 0.6915 + 0.95 * 0.0228)"),
            "my_pd_2 = None": "my_pd_2 = alarms_2[present].mean()",
            "my_pfa_2 = None": "my_pfa_2 = alarms_2[~present].mean()",
            "my_posterior_data = None": ("my_posterior_data = 0.05 * my_pd_2 / "
                                         "(0.05 * my_pd_2 + 0.95 * my_pfa_2)"),
            "my_after_one = None": "my_after_one = 1 / 3",
            "my_after_two = None": "my_after_two = (1 / 9 * 4.5 ** 2) / (1 + 1 / 9 * 4.5 ** 2)",
            "my_passes = None": "my_passes = 4",
            "my_fraud_if_flag = None": "my_fraud_if_flag = sl.diagnostic_test(1 / 2000, 0.95, 0.99).ppv",
        },
        "solved": ["Exercise 1, P(defective): correct", "Exercise 1, posteriors: correct",
                   "Exercise 1, source: correct", "Exercise 2, P(+): correct", "Exercise 2, PPV: correct",
                   "Exercise 2, NPV: correct", "Exercise 3, model: correct", "Exercise 3, Pd: correct",
                   "Exercise 3, Pfa: correct", "Exercise 3, data: correct", "Exercise 4, one pass: correct",
                   "Exercise 4, two passes: correct", "Exercise 4, passes: correct", "Exercise 5: correct"],
        "unsolved": ["Exercise 1, source: no answer yet", "Exercise 5: no answer yet"],
        "wrong": {
            "my_source = None": 'my_source = "A"',
            "my_ppv = None": "my_ppv = 0.92",
            "my_npv = None": "my_npv = 99.65",
            "my_posteriors = None": "my_posteriors = [0.2727, 0.4242, 0.3030]",
            "my_passes = None": "my_passes = 3",
        },
        "wrong_lines": ["Exercise 1, source: not yet", "Exercise 2, PPV: not yet",
                        "Exercise 4, passes: not yet",
                        "Exercise 2, NPV: not yet (your value looks like a percentage",
                        "Exercise 1, posteriors: not yet (your values are the right ones rounded"],
        "sliders": ["show_prior(-3.0)", "show_prior(LOG_PRIOR_RANGE[1])", "show_threshold(0.0)",
                    "show_threshold(4.0)"],
    },
    "08_Random_Variables_Expectation.ipynb": {
        "answers": {
            "my_mean = None": "my_mean = 997 / 417",
            "my_mean_square = None": "my_mean_square = 2933 / 417",
            "my_var = None": "my_var = 7.0336 - 2.3909 ** 2",          # from the rounded values (atol 2e-4)
            "my_sd = None": "my_sd = 1.1477",
            "my_mean_cost = None": "my_mean_cost = 60",
            "my_sd_cost = None": "my_sd_cost = 157.80",
            "my_mean_profit = None": "my_mean_profit = 85 - 60",
            "my_sd_profit = None": "my_sd_profit = 157.8",
            "my_pmf = None": "my_pmf = [0.04, 0.12, 0.27, 0.34, 0.23]",
            "my_two_or_more = None": "my_two_or_more = 1 - 0.16",
            "my_mean_nights = None": "my_mean_nights = 2.6",
            "my_median_nights = None": "my_median_nights = 3",
            "my_one_to_three = None": "my_one_to_three = 0.77 - 0.16",
            "my_beyond_3 = None": "my_beyond_3 = 1 - (3 / 4) ** 2",
            "my_mean_r = None": "my_mean_r = 8 / 3",
            "my_sd_r = None": "my_sd_r = 0.9428",
            "my_mean_t = None": "my_mean_t = 2 + 1.5 * 8 / 3",
            "my_sd_t = None": "my_sd_t = 1.5 * 0.9428",
            "my_mean_v = None": "my_mean_v = 6.6",
            "my_power_at_mean = None": "my_power_at_mean = 0.25 * 6.6 ** 3",
            "my_mean_v3 = None": "my_mean_v3 = 352.8",
            "my_mean_power = None": "my_mean_power = 0.25 * 352.8",
            "my_ratio = None": "my_ratio = 88.2 / 71.874",
        },
        "solved": ["Exercise 1, E[X]: correct", "Exercise 1, Var(X): correct", "Exercise 2, SD(C): correct",
                   "Exercise 3, pmf: correct", "Exercise 3, median: correct", "Exercise 4, SD(T): correct",
                   "Exercise 5, ratio: correct", "E[g(V)] = sum of g(x) p(x) = 88.2 kW"],
        "unsolved": ["Exercise 1, E[X]: no answer yet", "Exercise 5, ratio: no answer yet",
                     "417 complete weeks; weeks with 0, 1, ..., 5 up days: [21, 68, 136, 124, 55, 13]"],
        "wrong": {
            "my_mean = None": "my_mean = 2.39",
            "my_var = None": "my_var = 1.3204",
            "my_sd_profit = None": "my_sd_profit = -157.8",          # SD(aX + b) with a, not |a| (B12)
            "my_median_nights = None": "my_median_nights = 2.6",
            "my_mean_r = None": "my_mean_r = 2",
            "my_mean_power = None": "my_mean_power = 71.874",
        },
        "wrong_lines": ["Exercise 1, E[X]: not yet (your value 2.39 is the right one rounded",
                        "Exercise 1, Var(X): not yet (your value 1.3204, try again)",
                        "Exercise 2, SD(profit): not yet (your value has the right size but the wrong sign",
                        "Exercise 3, median: not yet",
                        "Exercise 4, E[R]: not yet", "Exercise 5, E[P]: not yet"],
        "sliders": ["show_jackpot(JACKPOT_RANGE[0])", "show_jackpot(JACKPOT_RANGE[1])",
                    "show_radius(RADIUS_RANGE[0])", "show_radius(RADIUS_RANGE[1])"],
    },
    "09_Sums_Error_Propagation.ipynb": {
        "answers": {
            "my_mean_x = None": "my_mean_x = 0.60",
            "my_mean_y = None": "my_mean_y = 0.55",
            "my_cov = None": "my_cov = 0.45 - 0.60 * 0.55",
            "my_corr = None": "my_corr = 0.12 / np.sqrt(0.24 * 0.2475)",
            "my_mean_n = None": "my_mean_n = 1.15",
            "my_var_n = None": "my_var_n = 0.24 + 0.2475 + 2 * 0.12",
            "my_at_least_one = None": "my_at_least_one = 1 - 0.30",
            "my_independent = None": 'my_independent = "no"',
            "my_weekly_model = None": "my_weekly_model = np.sqrt(5) * 0.5009",      # the printed SD
            "my_weekly_data = None": ('my_weekly_data = '
                                      'complete.groupby("week")["log return [%]"].sum().std()'),
            "my_lag1 = None": "my_lag1 = 0.016",
            "my_stress = None": "my_stress = 152.79",
            "my_relative_sd = None": "my_relative_sd = np.sqrt(0.0125 ** 2 + 0.01 ** 2)",
            "my_stress_sd = None": "my_stress_sd = 0.0160 * 152.79",
            "my_force_share = None": "my_force_share = 0.61",
            "my_mean_gap = None": "my_mean_gap = 80.20 - (40.00 + 25.00 + 15.00)",
            "my_var_gap = None": "my_var_gap = 0.04 ** 2 + 0.03 ** 2 + 0.02 ** 2 + 0.02 ** 2",
            "my_sd_gap = None": "my_sd_gap = 0.0574",
            "my_bound = None": "my_bound = 0.0574 ** 2 / 0.20 ** 2",
            "my_sd_formula = None": ("my_sd_formula = "
                                     "np.sqrt(0.25 * 1.9232 ** 2 + 0.25 * 1.3385 ** 2 + 0.5 * 0.7055)"),
            "my_sd_column = None": "my_sd_column = (0.5 * a + 0.5 * b).std()",
            "my_best_weight = None": "my_best_weight = (b.var() - cov) / (a.var() + b.var() - 2 * cov)",
        },
        "solved": ["Exercise 1, independent: correct", "Exercise 2, weekly SD (model): correct",
                   "Exercise 3, SD: correct", "Exercise 4, bound: correct", "Exercise 5, formula: correct",
                   "if independent: Var(N) = 0.4875, P(at least one) = 0.82",
                   "model 1.1200, data 1.1150, lag-1 correlation 0.016",
                   "50/50: mean 0.0739 %, SD 1.3135 %; best weight 0.2663, SD 1.2258 %"],
        "unsolved": ["Exercise 1, independent: no answer yet", "Exercise 5, best weight: no answer yet",
                     "SD of a difference of two means: 0.0385 s"],
        "wrong": {
            "my_independent = None": "my_independent = True",
            "my_mean_y = None": "my_mean_y = 0.60",                 # E[X] for E[Y]: not "rounded" (B2)
            "my_weekly_model = None": "my_weekly_model = 5 * 0.5009",
            "my_weekly_data = None": ('my_weekly_data = '
                                      'complete.groupby("week")["log return [%]"].sum()'),   # a column (B5)
            "my_lag1 = None": "my_lag1 = 1.6",
            "my_relative_sd = None": "my_relative_sd = 0.0125 + 0.01",
            "my_sd_gap = None": "my_sd_gap = 0.04 + 0.03 + 0.02 + 0.02",
            "my_best_weight = None": "my_best_weight = 0.5",
        },
        "wrong_lines": ["Exercise 1, independent: not yet (the answer is a word, typed in quotes",
                        "Exercise 2, weekly SD (model): not yet",
                        "Exercise 2, lag-1 correlation: not yet (your value looks like a percentage",
                        "Exercise 1, E[Y]: not yet (your value 0.6, try again)",
                        "Exercise 2, weekly SD (data): not yet (you typed a whole column (417 numbers)",
                        "Exercise 3, relative SD: not yet", "Exercise 4, SD(G): not yet",
                        "Exercise 5, best weight: not yet"],
        "sliders": ["show_weight(WEIGHT_RANGE[0])", "show_weight(WEIGHT_RANGE[1])",
                    "show_timings(N_RANGE[0])", "show_timings(N_RANGE[1])"],
    },
    "10_Discrete_Distributions.ipynb": {
        "answers": {
            "my_drone_at_least_one = None": "my_drone_at_least_one = 1 - 0.3 ** 3",
            "my_first_on_second = None": "my_first_on_second = 0.3 * 0.7",
            "my_mean_attempt = None": "my_mean_attempt = 1 / 0.7",
            "my_attempts_999 = None": "my_attempts_999 = 6",
            "my_p_hat = None": "my_p_hat = 997 / 2085",
            "my_p_five = None": "my_p_five = 0.0250",
            "my_var_model = None": "my_var_model = 5 * 0.47818 * (1 - 0.47818)",
            "my_mean_specimens = None": "my_mean_specimens = 4 / 0.6",
            "my_p_exactly_six = None": "my_p_exactly_six = math.comb(5, 3) * 0.6 ** 4 * 0.4 ** 2",
            "my_p_within_six = None": "my_p_within_six = 0.54432",
            "my_sd_specimens = None": "my_sd_specimens = np.sqrt(4 * 0.4) / 0.6",
            "my_mean_hits = None": "my_mean_hits = 537 / 576",
            "my_p_no_hit = None": "my_p_no_hit = np.exp(-0.9323)",
            "my_expected_empty = None": "my_expected_empty = 576 * 0.3937",   # from the 4-decimal P(0) (M1)
            "my_false_detection = None": "my_false_detection = sl.poisson(4).sf(9)",
            "my_detection = None": "my_detection = 0.5421",
            "my_p_accept = None": "my_p_accept = math.comb(74, 12) / math.comb(80, 12)",
            "my_binomial_approx = None": "my_binomial_approx = (1 - 6 / 80) ** 12",
            "my_at_most_one = None": "my_at_most_one = 0.7805",
            "my_mean_defective = None": "my_mean_defective = 12 * 6 / 80",
        },
        "solved": ["Exercise 1, attempts for 0.999: correct", "Exercise 2, model Var: correct",
                   "Exercise 3, P(T <= 6): correct", "Exercise 4, P(0): correct", "Exercise 5, detection: "
                                                                                  "correct",
                   "Exercise 6, E[X]: correct",
                   "expected weeks: 16.1, 73.9, 135.5, 124.2, 56.9, 10.4",
                   "P(T <= n) for n = 6, ..., 10: 0.5443, 0.7102, 0.8263, 0.9006",
                   "expected: 226.74, 211.39, 98.54, 30.62, 7.14, 1.57",
                   "means: sky 4.055, star + sky 9.975, star alone 5.920; sky variance 3.9115",
                   "sky exposures with 10 or more photons: 1 of 200"],
        "unsolved": ["Exercise 1, at least one in 3: no answer yet", "Exercise 6, E[X]: no answer yet",
                     "1507 events in 366 days: mean 4.1175 per day, variance 8.657"],
        "wrong": {
            "my_attempts_999 = None": "my_attempts_999 = np.log(0.001) / np.log(0.3)",     # 5.74 (B23)
            "my_mean_attempt = None": "my_mean_attempt = 0.3 / 0.7",
            "my_mean_specimens = None": "my_mean_specimens = 4 * 0.4 / 0.6",
            "my_p_no_hit = None": "my_p_no_hit = 39.37",
            "my_false_detection = None": "my_false_detection = sl.poisson(4).sf(10)",
            "my_binomial_approx = None": "my_binomial_approx = 0.3642",
        },
        "wrong_lines": ["Exercise 1, attempts for 0.999: not yet (the answer is a whole number",
                        "Exercise 1, E[N]: not yet",
                        "Exercise 3, E[T]: not yet",
                        "Exercise 4, P(0): not yet (your value looks like a percentage",
                        "Exercise 5, false detection: not yet", "Exercise 6, binomial: not yet"],
        "sliders": ["show_binomial(N_RANGE[0], P_RANGE[0])", "show_binomial(N_RANGE[1], P_RANGE[1])",
                    "show_attempts(TRIES_RANGE[0])", "show_attempts(TRIES_RANGE[1])",
                    "show_limit(LIMIT_RANGE[0])", "show_limit(LIMIT_RANGE[1])",
                    "show_oc(DEFECTIVE_RANGE[0])", "show_oc(DEFECTIVE_RANGE[1])"],
    },
    "11_Continuous_Distributions_CEP.ipynb": {
        "answers": {
            "my_sd_rounding = None": "my_sd_rounding = 0.01 / np.sqrt(12)",
            "my_p_beyond = None": "my_p_beyond = 0.002 / 0.01",
            "my_rounding_share = None": "my_rounding_share = 0.000833",
            "my_timing_with_rounding = None": "my_timing_with_rounding = 0.10004",
            "my_p_short_model = None": "my_p_short_model = 1 - np.exp(-1 / 5.83)",
            "my_median_model = None": "my_median_model = 5.83 * np.log(2)",
            "my_share_short_data = None": "my_share_short_data = (gaps < 1).mean()",
            "my_median_data = None": "my_median_data = gaps.median()",
            "my_valve_old = None": "my_valve_old = np.exp(-0.75)",
            "my_valve_new = None": "my_valve_new = np.exp(-3000 / 4000)",
            "my_pump_old = None": "my_pump_old = 0.2004",
            "my_pump_new = None": "my_pump_new = np.exp(-(3000 / 3000) ** 1.5)",
            "my_memoryless = None": 'my_memoryless = "valve"',
            "my_z_upper = None": "my_z_upper = (12.020 - 12.010) / 0.006",
            "my_z_lower = None": "my_z_lower = -5.0",
            "my_p_out = None": "my_p_out = 1 - 0.9525",                       # the table, z = 1.67
            "my_p_out_centred = None": "my_p_out_centred = 2 * (1 - 0.9996)",  # Table A.3, z = 3.33 (B3)
            "my_sd_needed = None": "my_sd_needed = 0.020 / 3.29",
            "my_normal_point = None": "my_normal_point = -0.0063 - 2.5758 * 0.4971",
            "my_data_point = None": "my_data_point = sl.percentile(r, 0.005)",
            "my_days_below = None": "my_days_below = 30",
            "my_cep = None": "my_cep = 2.5 * np.sqrt(2 * np.log(2))",
            "my_r95 = None": "my_r95 = 6.119",
        },
        "solved": ["Exercise 1, timing SD: correct", "Exercise 2, data median: correct",
                   "Exercise 3, memoryless: correct", "Exercise 4, P(out): correct",
                   "Exercise 4, P(out) centred: correct", "Exercise 5, normal point: correct",
                   "Exercise 6, R95: correct",
                   "gaps under 1 h: 347 of 1506 (0.230); model 0.158; SD of the gaps 6.38 h",
                   "data, valves: old 0.4536, new 0.4667", "data, pumps: old 0.2907, new 0.3933",
                   "the normal model expects 12.49",
                   "B: 95th percentile 4.269 m against the circular R95 3.744 m",
                   "10000 simulated fixes: inside the CEP"],
        "unsolved": ["Exercise 1, SD: no answer yet", "Exercise 6, R95: no answer yet",
                     "B: circular R95 3.744 m, 95th percentile of the miss distances 4.269 m"],
        "wrong": {
            "my_p_beyond = None": "my_p_beyond = 0.8",
            "my_share_short_data = None": "my_share_short_data = 23.0",
            "my_memoryless = None": 'my_memoryless = "pump"',
            "my_z_lower = None": "my_z_lower = 5.0",
            # the variance given as the SD (B2): P(out) = 0.0, not "the right one rounded"
            "my_p_out_centred = None": ("my_p_out_centred = 1 - sl.prob(sl.normal(12.000, 0.006 ** 2), "
                                        "11.980, 12.020, show=False)"),
            "my_sd_needed = None": "my_sd_needed = 0.020 / 3.0",
            "my_days_below = None": "my_days_below = 12.49",
            "my_r95 = None": "my_r95 = 2 * 2.5",
        },
        "wrong_lines": ["Exercise 1, P(|e| > 0.004): not yet",
                        "Exercise 2, data share: not yet (your value looks like a percentage",
                        "Exercise 3, memoryless: not yet, try again",
                        "Exercise 4, z lower: not yet (your value has the right size but the wrong sign",
                        "Exercise 4, P(out) centred: not yet (your value 0, try again)",
                        "Exercise 4, SD needed: not yet", "Exercise 5, days below: not yet",
                        "Exercise 6, R95: not yet"],
        "sliders": ["show_shape(SHAPE_RANGE[0])", "show_shape(SHAPE_RANGE[1])", "show_drift(DRIFT_RANGE[0])",
                    "show_drift(DRIFT_RANGE[1])", "show_circle(RADIUS_RANGE[0])",
                    "show_circle(RADIUS_RANGE[1])"],
    },
    # Block 3 (plan of notebooks 12-15, Section 7): right answers include the rounded and table routes
    # the plan accepts; wrong answers include the typical mistakes its tolerances refuse
    "12_Sampling_Distributions_CLT.ipynb": {
        "answers": {
            "my_sd_four = None": "my_sd_four = 2 / np.sqrt(4)",
            "my_sd_ten = None": "my_sd_ten = 2 / np.sqrt(10)",
            "my_p_clt = None": "my_p_clt = 1 - 0.9429",                     # the table, z = 1.58
            "my_sd_four_data = None": "my_sd_four_data = means_of_four.std(ddof=1)",
            "my_sd_ten_data = None": "my_sd_ten_data = means_of_ten.std(ddof=1)",
            "my_sd_mean = None": "my_sd_mean = 0.010 / np.sqrt(5)",
            "my_z_mean = None": "my_z_mean = 0.008 / 0.004472",          # the six-decimal SD
            "my_p_one = None": "my_p_one = 1 - 0.7881",                     # the table, z = 0.80
            "my_p_mean = None": "my_p_mean = 1 - 0.9633",                   # the table, z = 1.79
            "my_sd_means_data = None": "my_sd_means_data = subgroup_means.std(ddof=1)",
            "my_count_above = None": "my_count_above = (subgroup_means > LIMIT).sum()",
            "my_mean_x = None": "my_mean_x = 150 * 0.40",
            "my_sd_x = None": "my_sd_x = np.sqrt(150 * 0.40 * 0.60)",
            "my_p_with = None": "my_p_with = 0.0571",                       # the table, z = -1.58
            "my_p_without = None": "my_p_without = 0.0475",                 # the table, z = -1.67
            "my_p_exact = None": "my_p_exact = sl.binomial(150, 0.40).cdf(50)",
            "my_normal_share = None": "my_normal_share = 2 * stats.norm.cdf(-2)",
            "my_daily_share = None": "my_daily_share = (abs(daily - daily.mean()) > 2 * daily.std()).mean()",
            "my_weekly_share = None": "my_weekly_share = 0.0552",
        },
        "solved": ["Exercise 1, P(X-bar_10 >= 5): correct", "Exercise 2, subgroup mean: correct",
                   "Exercise 3, with the correction: correct", "Exercise 4, weekly sums: correct",
                   "exact (the sum of 10 counts is Poisson): P(X-bar_10 >= 5) = 0.0703",
                   "subgroup means above the limit:",
                   "P(X <= 50) is about 0.0567 (normal); exact binomial 0.0555"],
        "unsolved": ["Exercise 1, SD(X-bar_4): no answer yet", "Exercise 4, weekly sums: no answer yet",
                     "2085 days in 417 complete weeks", "receiver A: 73 of 500 fixes beyond 3 m"],
        "wrong": {
            "my_sd_four_data = None": "my_sd_four_data = means_of_four.std()",     # numpy's default divisor n
            "my_p_clt = None": "my_p_clt = 5.69",                                  # a percentage
            "my_p_mean = None": "my_p_mean = 0.2119",                              # one shaft for the mean
            "my_sd_x = None": "my_sd_x = 150 * 0.40 * 0.60",                       # the variance for the SD
            "my_p_with = None": "my_p_with = 0.0478",                              # without the correction
            "my_p_without = None": "my_p_without = 0.0567",                        # with the correction
            "my_weekly_share = None": "my_weekly_share = 5.52",                    # a percentage
            # the reviewers' cases (Block 3 reviews: B1, B2, B5, B7, B8)
            "my_sd_four = None": "my_sd_four = 2",                                 # SD of one exposure
            "my_z_mean = None": "my_z_mean = 1.79",                                # z rounded (B2)
            "my_daily_share = None": "my_daily_share = 6.00",                      # a percentage, 3 digits
            "my_p_exact = None": "my_p_exact = 1 - sl.binomial(150, 0.40).cdf(50)",
        },
        "wrong_lines": ["Exercise 1, SD of the means of four: not yet (that is the value with divisor n",
                        "Exercise 1, P(X-bar_10 >= 5): not yet (your value looks like a percentage",
                        "Exercise 2, subgroup mean: not yet (that uses the SD of ONE value",
                        "Exercise 3, SD(X): not yet (that is a variance",
                        "Exercise 3, with the correction: not yet (that is the value without the continuity",
                        "Exercise 3, without the correction: not yet (that is the value with the continuity",
                        "Exercise 4, weekly sums: not yet (your value looks like a percentage",
                        "Exercise 1, SD(X-bar_4): not yet (that uses the SD of ONE value",
                        "Exercise 2, z: not yet (your value 1.79 is the right one rounded",
                        "Exercise 4, days: not yet (your value looks like a percentage",
                        "Exercise 3, exact: not yet"],
        "wrong_2": {
            "my_p_with = None": "my_p_with = stats.norm.cdf((49.5 - 60) / 6)",     # the wrong half unit
            "my_p_one = None": "my_p_one = 0.7881",                                # the other side
            "my_sd_ten_data = None": "my_sd_ten_data = means_of_ten.std()",
            "my_sd_mean = None": "my_sd_mean = 0.010",
            # final pass (R1, R8): 1.1 is the answer rounded (not "divisor n"); the other side of 0.0478
            "my_sd_four_data = None": "my_sd_four_data = 1.1",
            "my_p_without = None": "my_p_without = 1 - 0.0478",
        },
        "wrong_lines_2": ["Exercise 3, with the correction: not yet (the half unit went the wrong way",
                          "Exercise 2, one shaft: not yet (that is the other side",
                          "Exercise 1, SD of the means of ten: not yet (that is the value with divisor n",
                          "Exercise 2, SD(X-bar_5): not yet (that uses the SD of ONE value",
                          "Exercise 1, SD of the means of four: not yet (your value 1.1 is the right one",
                          "Exercise 3, without the correction: not yet (that is the other side"],
        "sliders": ["show_valves(VALVES_RANGE[0])", "show_valves(VALVES_RANGE[1])",
                    "show_fixes(FIXES_RANGE[0])", "show_fixes(FIXES_RANGE[1])"],
    },
    "13_Estimation.ipynb": {
        "answers": {
            "my_lambda_hat = None": "my_lambda_hat = 10097 / 2608",
            "my_l_difference = None": "my_l_difference = 10097 * np.log(3.9 / 3.8) - 2608 * 0.1",
            "my_more_likely = None": 'my_more_likely = "higher"',
            "my_grid_best = None": "my_grid_best = 3.8715",                    # the formula value: atol 1e-3
            "my_se = None": "my_se = np.sqrt(3.8715 / 2608)",                  # from the printed lambda-hat
            "my_mse_a_one = None": "my_mse_a_one = 6 ** 2",
            "my_mse_b_one = None": "my_mse_b_one = 3 ** 2 + 3 ** 2",
            "my_mse_a_four = None": "my_mse_a_four = 36 / 4",
            "my_mse_b_four = None": "my_mse_b_four = 9 / 4 + 9",
            "my_equal_n = None": "my_equal_n = 3",
            "my_b_floor = None": "my_b_floor = 9",
            "my_better = None": 'my_better = "A"',
            "my_expected_var_n = None": "my_expected_var_n = 4 / 5 * 100",
            "my_factor = None": "my_factor = 5 / 4",
            "my_mean_var_n = None": "my_mean_var_n = subgroups.var(ddof=0).mean()",
            "my_mean_s2 = None": "my_mean_s2 = 90.37",                         # two decimals (atol 5e-3)
            "my_mean_without_one = None": "my_mean_without_one = (1730 + 44) / 65",
            "my_median_without = None": "my_median_without = (27 + 28) / 2",
            "my_trimmed_more = None": "my_trimmed_more = sl.trimmed_mean(times, 20)",
            "my_trimmed_more_without = None": "my_trimmed_more_without = 27.53",    # two decimals
        },
        "solved": ["Exercise 1, l difference: correct", "Exercise 1, more likely: correct",
                   "Exercise 1, grid maximum: correct", "Exercise 2, better gauge: correct",
                   "Exercise 3, mean s^2: correct", "Exercise 4, 20 % trimmed without both: correct",
                   "largest at 3.872", "gauge B, the mean of 4 readings", "n = 3: MSE A 12.00, B 12.00",
                   "the ratio of the two means: 1.2500",
                   "without both: mean 27.75, median 27.50, 10 % trimmed 27.65, 20 % trimmed 27.53 ns"],
        "unsolved": ["Exercise 1, lambda-hat: no answer yet",
                     "Exercise 4, 20 % trimmed without both: no answer yet",
                     "2608 intervals, 10097 particles", "below 5 us: 267 of 300",
                     "the cut model's maximum likelihood: lambda-hat = 0.4611 per us"],
        "wrong": {
            # 4-decimal logs
            "my_l_difference = None": "my_l_difference = 10097 * (1.3610 - 1.3350) - 2608 * 0.1",
            "my_lambda_hat = None": "my_lambda_hat = 2608 / 10097",
            # a number, not the word in quotes
            "my_more_likely = None": "my_more_likely = 3.9",
            "my_better = None": 'my_better = "B"',
            "my_factor = None": "my_factor = 4 / 5",
            "my_mean_s2 = None": "my_mean_s2 = subgroups.var(ddof=0).mean()",
            "my_median_without = None": "my_median_without = 27",
            # the reviewers' cases (Block 3 reviews: B1, B3, B11)
            "my_mean_var_n = None": "my_mean_var_n = subgroups.var().mean()",
            "my_se = None": "my_se = np.sqrt(3.8715)",
            "my_grid_best = None": "my_grid_best = sl.likelihood_grid(rg_loglik, 3.0, 4.8, points=1801)",
        },
        "wrong_lines": ["Exercise 1, l difference: not yet", "Exercise 1, lambda-hat: not yet",
                        "Exercise 1, more likely: not yet (type the word in quotes",
                        "Exercise 2, better gauge: not yet, try again", "Exercise 3, factor: not yet",
                        "Exercise 3, mean s^2: not yet (that is the value with divisor n (numpy",
                        "Exercise 4, median without both: not yet (your value 27, try again)",
                        "Exercise 3, mean divisor n: not yet (that is the value with divisor n - 1",
                        "Exercise 1, SE: not yet (that uses the SD of ONE value",
                        "Exercise 1, grid maximum: not yet (you typed the whole result of the sl function "
                        "(GridMax); one number is expected: add the field you want after the call or the "
                        "name, one of .best, .step, .value"],
        "sliders": ["show_lambda(LAMBDA_RANGE[0])", "show_lambda(LAMBDA_RANGE[1])", "show_bias(N_RANGE[0])",
                    "show_bias(N_RANGE[1])"],
    },
    "14_Confidence_Intervals.ipynb": {
        "answers": {
            "my_margin_95 = None": "my_margin_95 = 2.160 * 11.8 / np.sqrt(14)",          # the table's t
            "my_interval_95 = None": "my_interval_95 = (487.3 - 6.812, 487.3 + 6.812)",
            "my_margin_99 = None": "my_margin_99 = 3.012 * 11.8 / np.sqrt(14)",          # the table's t
            "my_margin_all = None": "my_margin_all = 1.9842 * 79.01 / np.sqrt(100)",     # the printed s
            "my_interval_all = None": "my_interval_all = (299852.4 - 15.68, 299852.4 + 15.68)",
            "my_ratio = None": "my_ratio = 49.11 / 15.68",                               # printed margins
            "my_interval_b = None": ("my_interval_b = (0.9161 - 1.960 * 1.9208 / np.sqrt(500), "
                                     "0.9161 + 1.960 * 1.9208 / np.sqrt(500))"),        # z for t (accepted)
            "my_interval_a = None": 'my_interval_a = tuple(sl.t_interval(north["A"], show=False)[1:3])',
            "my_biased = None": 'my_biased = "B"',
            "my_p_hat = None": "my_p_hat = 296 / 800",
            "my_se = None": "my_se = 0.0171",
            "my_margin_poll = None": "my_margin_poll = 1.96 * 0.0171",                   # 1.96 x the 4-dec SE
            "my_interval_poll = None": "my_interval_poll = (0.3365, 0.4035)",
            "my_n_poll = None": "my_n_poll = 2239",
            "my_sigma_interval = None": ("my_sigma_interval = (np.sqrt(24 * 1.348 ** 2 / 39.364), "
                                         "np.sqrt(24 * 1.348 ** 2 / 12.401))"),         # s rounded (accepted)
            "my_contains = None": 'my_contains = "yes"',
            "my_raw = None": "my_raw = (1.96 * 0.010 / 0.004) ** 2",
            "my_n_95 = None": "my_n_95 = 25",
            "my_n_99 = None": "my_n_99 = 42",
        },
        "solved": ["Exercise 1, 99 % margin: correct", "Exercise 2, interval: correct",
                   "Exercise 3, biased receiver: correct", "Exercise 4, n: correct",
                   "Exercise 5, contains the specification: correct", "Exercise 6, n at 99 %: correct",
                   "t_(0.005, 13) = 3.012", "t_(0.025, 99) = 1.9842", "receiver A:",
                   "rounded UP: n = 2239", "95 % interval for sigma: [1.053, 1.875] m",
                   "rounded UP: n = 42"],
        "unsolved": ["Exercise 1, 95 % margin: no answer yet", "Exercise 6, n at 99 %: no answer yet",
                     "all 100 speeds: x-bar = 299852.4 km/s, s = 79.01 km/s"],
        "wrong": {
            "my_margin_95 = None": "my_margin_95 = 6.181",
            "my_interval_all = None": "my_interval_all = (299852.4 - 15.49, 299852.4 + 15.49)",   # z, not t
            "my_biased = None": "my_biased = True",                                  # a word without quotes
            "my_n_poll = None": "my_n_poll = 2238",                                  # rounded down
            "my_sigma_interval = None": "my_sigma_interval = (1.108, 3.517)",         # sigma^2, not sigma
            "my_n_95 = None": "my_n_95 = 24.01",                                     # not rounded up
            # the reviewers' cases (Block 3 reviews: B1, B3, B5, B16)
            "my_margin_99 = None": "my_margin_99 = 2.576 * 11.8 / np.sqrt(14)",      # z for t
            "my_interval_a = None": 'my_interval_a = sl.t_interval(north["A"])',     # the whole result
            "my_interval_poll = None": "my_interval_poll = (33.65, 40.35)",          # percentages
            "my_margin_all = None": "my_margin_all = 15.49",                         # z for t
            "my_n_99 = None": "my_n_99 = 41",                                        # rounded down
        },
        "wrong_lines": ["Exercise 1, 95 % margin: not yet (that uses the normal's z",
                        "Exercise 2, interval: not yet (that uses the normal's z",
                        "Exercise 3, biased receiver: not yet (the answer is a word, typed in quotes",
                        "Exercise 4, n: not yet (a sample size is rounded UP, never down",
                        "Exercise 5, interval for sigma: not yet (that is the interval for sigma^2",
                        "Exercise 6, n at 95 %: not yet (the answer is a whole number",
                        "Exercise 1, 99 % margin: not yet (that uses the normal's z",
                        "Exercise 3, A: not yet (you typed the whole result of the sl function (Interval): "
                        "type its two ends, (r.lower, r.upper)",
                        "Exercise 4, interval: not yet (your ends look like percentages",
                        "Exercise 2, margin: not yet (that uses the normal's z",
                        "Exercise 6, n at 99 %: not yet (a sample size is rounded UP, never down"],
        "wrong_2": {
            "my_margin_95 = None": "my_margin_95 = 2.160 * 11.8",                     # SD for SE
            "my_interval_95 = None": "my_interval_95 = (487.3 - 6.181, 487.3 + 6.181)",   # z for t
            "my_n_95 = None": "my_n_95 = 24",                                         # rounded down
            "my_n_poll = None": "my_n_poll = 2240",                  # final pass (R1): 2239 rounded, not down
        },
        "wrong_lines_2": ["Exercise 1, 95 % margin: not yet (that uses the SD of ONE value",
                          "Exercise 1, 95 % interval: not yet (that uses the normal's z",
                          "Exercise 6, n at 95 %: not yet (a sample size is rounded UP, never down",
                          "Exercise 4, n: not yet (your value 2240 is the right one rounded"],
        "sliders": ["show_level(LEVEL_RANGE[0], N_RANGE[0])", "show_level(LEVEL_RANGE[1], N_RANGE[1])",
                    "show_small(SMALL_RANGE[0])", "show_small(SMALL_RANGE[1])",
                    "show_poll(POLL_RANGE[0])", "show_poll(POLL_RANGE[1])",
                    "show_coverage(P_RANGE[0])", "show_coverage(P_RANGE[1])"],
    },
    "15_Hypothesis_Tests_Power.ipynb": {
        "answers": {
            "my_alpha_2 = None": "my_alpha_2 = 1 - 0.9772",                      # the table (atol 5e-5)
            "my_beta_2 = None": "my_beta_2 = 0.3085",
            "my_power_2 = None": "my_power_2 = 1 - 0.3085",
            "my_alarm_share = None": "my_alarm_share = (signal[~present] > 2.0).mean()",
            "my_miss_share = None": "my_miss_share = 0.318",
            "my_z_20 = None": "my_z_20 = 0.0070 / (0.010 / np.sqrt(5))",
            "my_p_20 = None": "my_p_20 = 2 * (1 - 0.9418)",                      # the table's z = 1.57
            "my_decision_20 = None": 'my_decision_20 = "do not reject the null hypothesis"',   # B6
            "my_error_20 = None": 'my_error_20 = "Type 2"',                      # a synonym (B6)
            "my_z_stack = None": "my_z_stack = (4.9 - 4) / (2 / np.sqrt(25))",
            "my_p_stack = None": "my_p_stack = 1 - 0.9878",                      # the table, z = 2.25
            "my_decision_stack = None": 'my_decision_stack = "reject H0"',
            "my_z_sky = None": "my_z_sky = (sky25.mean() - 4) / (2 / np.sqrt(25))",
            "my_decision_sky = None": 'my_decision_sky = "do not reject H0"',
            "my_z_star = None": "my_z_star = (star25.mean() - 4) / (2 / np.sqrt(25))",
            "my_t_yield = None": "my_t_yield = (268.4 - 262) / (9.6 / np.sqrt(10))",
            "my_t_critical = None": "my_t_critical = 1.833",                     # Table A.5
            "my_decision_yield = None": 'my_decision_yield = "Reject H0"',
            "my_p_yield = None": "my_p_yield = 0.0321",
            "my_p_hat_rule = None": "my_p_hat_rule = 597 / 1210",
            "my_z_rule = None": "my_z_rule = (0.4934 - 0.5) / np.sqrt(0.25 / 1210)",   # four-decimal p-hat
            "my_p_rule = None": "my_p_rule = 0.6772",
            "my_decision_rule = None": 'my_decision_rule = "do not reject H0"',
            "my_power_8 = None": "my_power_8 = 0.6179",                          # the table's Phi(0.30)
            "my_n_95 = None": "my_n_95 = 21",
            "my_chi_b = None": "my_chi_b = 24 * 2.564 ** 2 / 1.5 ** 2",           # s rounded to 2.564
            "my_decision_b = None": 'my_decision_b = "reject H0"',
        },
        "solved": ["Exercise 1, data misses: correct", "Exercise 2, error: correct",
        "Exercise 3, star z: correct",
                   "Exercise 4, p-value: correct", "Exercise 5, decision: correct", "Exercise 6, n: correct",
                   "Exercise 7, decision: correct",
                   "threshold 2.0: alpha 0.0228 (data 0.022), beta 0.3085 (data 0.318)",
                   "the generator moved the mean by 0.012 mm from subgroup 19 on",
                   "means of the first 25: sky 3.8", "z: stack 2.25 (p 0.0122), sky -0.5, star 12",
                   "p-value = 0.0321", "p-value = 0.6772", "n = 20.3, rounded UP: n = 21",
                   "chi-square = (n - 1) s^2 / sigma_0^2 = 24 x 2.564^2 / 1.5^2 = 70.1143"],
        "unsolved": ["Exercise 1, alpha: no answer yet", "Exercise 7, decision: no answer yet",
                     "s = 1.5437 m; chi-square = 528.48; critical 552.07; p = 0.1746",
                     "Welch: t = 0.064, df 29.9993, p = 0.949",
                     "one-sided, H1: p > 0.5: P(Z >= -1.5606) = 0.9407"],
        "wrong": {
            "my_alpha_2 = None": "my_alpha_2 = 0.0455",                    # two tails
            "my_p_20 = None": "my_p_20 = 0.0588",                          # one-sided
            "my_decision_20 = None": 'my_decision_20 = "accept H0"',
            "my_error_20 = None": 'my_error_20 = "Type I"',
            "my_decision_stack = None": "my_decision_stack = True",        # a word typed as True
            "my_t_critical = None": "my_t_critical = 2.262",               # t_(0.025, 9): two-sided
            "my_z_rule = None": "my_z_rule = 0.46",                        # the sign
            "my_power_8 = None": "my_power_8 = 0.3027",                    # k - z, not Phi(k - z)
            "my_n_95 = None": "my_n_95 = 20.31",                           # not rounded up
            # the reviewers' cases (Block 3 reviews: B1, B23)
            "my_beta_2 = None": "my_beta_2 = 0.6915",                      # beta and power swapped
            "my_p_stack = None": "my_p_stack = 0.0244",                    # two tails for one
            "my_p_yield = None": "my_p_yield = 0.0643",                    # two tails for one
            "my_p_rule = None": "my_p_rule = 0.3228",                      # the lower tail (B23)
        },
        "wrong_lines": ["Exercise 1, alpha: not yet (that counts BOTH tails",
                        "Exercise 2, p-value: not yet (that is ONE tail",
                        "Exercise 2, decision: not yet (H0 is never accepted",
                        "Exercise 2, error: not yet, try again",
                        "Exercise 3, decision: not yet (the answer is a word, typed in quotes",
                        "Exercise 4, critical value: not yet (that is the two-sided critical value",
                        "Exercise 5, z: not yet (your value has the right size but the wrong sign",
                        "Exercise 6, power: not yet",
                        "Exercise 6, n: not yet (the answer is a whole number",
                        "Exercise 1, beta: not yet (power and beta are swapped",
                        "Exercise 3, p-value: not yet (that counts BOTH tails",
                        "Exercise 4, p-value: not yet (that counts BOTH tails",
                        "Exercise 5, p-value: not yet (that is the other side"],
        "wrong_2": {
            "my_t_critical = None": "my_t_critical = 1.645",               # z for t
            "my_p_yield = None": ('my_p_yield = sl.t_test(n=10, xbar=268.4, s=9.6, mu0=262, '
                                  'alternative="greater")'),               # the whole result (B3)
            "my_decision_20 = None": 'my_decision_20 = "H0 is true"',      # B6
            "my_error_20 = None": 'my_error_20 = "no error"',
            "my_n_95 = None": "my_n_95 = 20",                              # rounded down
            "my_power_2 = None": "my_power_2 = 0.3085",                    # beta for the power
            "my_power_8 = None": "my_power_8 = 0.3810",                    # beta for the power (R8)
        },
        "wrong_lines_2": ["Exercise 4, critical value: not yet (that uses the normal's z",
                          "Exercise 4, p-value: not yet (you typed the whole result of the sl function "
                          "(TestResult); one number is expected",
                          "Exercise 2, decision: not yet (H0 is never accepted",
                          "Exercise 2, error: not yet, try again",
                          "Exercise 6, n: not yet (a sample size is rounded UP, never down",
                          "Exercise 1, power: not yet (power and beta are swapped",
                          "Exercise 6, power: not yet (power and beta are swapped"],
        "sliders": ["show_threshold(THRESHOLD_RANGE[0])", "show_threshold(THRESHOLD_RANGE[1])",
                    "show_regions(ALPHA_RANGE[0])", "show_regions(ALPHA_RANGE[1])",
                    "show_power_n(N_RANGE[0])", "show_power_n(N_RANGE[1])",
                    "show_alpha_power(ALPHA_RANGE[0])", "show_alpha_power(ALPHA_RANGE[1])"],
    },
    "16_Simple_Linear_Regression.ipynb": {
        "answers": {
            "my_b1_wear = None": "my_b1_wear = 3.13 / 250",
            "my_b0_wear = None": "my_b0_wear = 0.0522",
            "my_r2_wear = None": "my_r2_wear = 0.9874",
            "my_wear_22 = None": "my_wear_22 = 0.3276",
            "my_b1_temperature = None": "my_b1_temperature = 17926.4 / 7409.79",
            "my_r2_temperature = None": "my_r2_temperature = 0.0702",
            "my_r2_planets = None": "my_r2_planets = 0.9773",
            "my_positive = None": "my_positive = 5",
            "my_proof = None": 'my_proof = "no"',
            "my_t_nominal = None": "my_t_nominal = (4.7836 - 5.0) / 0.04622",   # the printed b1 and SE
            "my_decision_nominal = None": 'my_decision_nominal = "Reject H0"',
            "my_k_interval = None": "my_k_interval = (1000 / 4.8807, 1000 / 4.6865)",
            "my_t_temperature = None": "my_t_temperature = 2.4193 / 0.8896",    # the printed table
            "my_p_temperature = None": "my_p_temperature = 0.0077",
            "my_decision_temperature = None": 'my_decision_temperature = "reject H0"',
            "my_fitted_small = None": "my_fitted_small = 1.570 + 4.7836 * 1.2",
            "my_mean_interval = None": "my_mean_interval = (7.105, 7.516)",
            "my_new_interval = None": "my_new_interval = (6.654, 7.967)",
        },
        "solved": ["Exercise 1, wear at 22 min: correct", "Exercise 3, proof: correct",
                   "Exercise 4, k: correct",
                   "Exercise 6, new reading: correct", "signs in order of distance: + + + + - - - +",
                   "k from 204.89 to 213.38 N/m", "t = 2.720, p = 0.0077, R^2 = 0.0702"],
        "unsolved": ["Exercise 1, b1: no answer yet", "Exercise 6, mean: no answer yet"],
        "wrong": {
            "my_b1_wear = None": "my_b1_wear = 78.87",                    # x on y
            "my_r2_temperature = None": "my_r2_temperature = 0.2649",     # r for R^2
            "my_r2_planets = None": "my_r2_planets = 0.9771",             # with Pluto
            "my_t_nominal = None": "my_t_nominal = 103.5",                # H0: beta_1 = 0
            # z = 1.96 for t (beginner review B3), from the printed b1 and SE
            "my_k_interval = None": ("my_k_interval = (1000 / (4.7836 + 1.96 * 0.04622), "
                                     "1000 / (4.7836 - 1.96 * 0.04622))"),
            "my_p_temperature = None": "my_p_temperature = 0.0039",       # one tail
            "my_mean_interval = None": "my_mean_interval = (6.654, 7.967)",   # the new reading's
            "my_proof = None": 'my_proof = "yes"',
        },
        "wrong_lines": ["Exercise 1, b1: not yet (that is Sxy / Syy",
                        "Exercise 2, R^2: not yet (that is r, the correlation",
                        "Exercise 3, R^2: not yet (your value 0.9771, try again)",
                        "Exercise 4, t: not yet (that tests the slope against zero",
                        "Exercise 4, k: not yet (that uses the normal's z; sigma is estimated by s",
                        "Exercise 5, p-value: not yet (that is ONE tail",
                        "Exercise 6, mean: not yet (that is the interval for ONE NEW reading",
                        "Exercise 3, proof: not yet, try again"],
        "wrong_2": {
            "my_new_interval = None": "my_new_interval = (7.105, 7.516)",     # the mean's
            "my_r2_wear = None": "my_r2_wear = 0.9937",                       # r for R^2
            "my_b1_temperature = None": "my_b1_temperature = 0.0290",         # x on y
            "my_decision_nominal = None": 'my_decision_nominal = "accept H0"',
            "my_proof = None": "my_proof = True",
            "my_t_nominal = None": "my_t_nominal = 4.681",                     # the sign (review B10)
            "my_mean_interval = None": "my_mean_interval = (7.11, 7.52)",      # rounded (review B5, M14)
            "my_t_temperature = None": "my_t_temperature = -2.720",            # the sign (re-check N5)
        },
        "wrong_lines_2": ["Exercise 6, new reading: not yet (that is the interval for the MEAN response",
                          "Exercise 1, R^2: not yet (that is r, the correlation",
                          "Exercise 2, b1: not yet (that is Sxy / Syy",
                          "Exercise 4, decision: not yet (H0 is never accepted",
                          "Exercise 3, proof: not yet (the answer is a word, typed in quotes",
                          "Exercise 4, t: not yet (that has the wrong sign",
                          "Exercise 6, mean: not yet (your ends are the right ones rounded",
                          "Exercise 5, t: not yet (that has the wrong sign"],
        "sliders": ["show_sse(SLOPE_RANGE[0])", "show_sse(SLOPE_RANGE[1])",
                    "show_move(GALAXY_RANGE[0], MOVE_RANGE[0])", "show_move(GALAXY_RANGE[1], MOVE_RANGE[1])",
                    "show_bands(LOAD_RANGE[0])", "show_bands(LOAD_RANGE[1])",
                    "show_power(POWER_RANGE[0])", "show_power(POWER_RANGE[1])"],
    },
    "17_Correlation.ipynb": {
        "answers": {
            "my_r_bars = None": "my_r_bars = 6120 / np.sqrt(1450 * 30200)",
            "my_t_bars = None": "my_t_bars = 0.9248 * np.sqrt(6) / np.sqrt(1 - 0.9248 ** 2)",   # r rounded
            "my_decision_bars = None": 'my_decision_bars = "reject H0"',
            "my_r_b = None": "my_r_b = 0.4262",
            "my_t_b = None": "my_t_b = 0.4262 * np.sqrt(498) / np.sqrt(1 - 0.4262 ** 2)",
            "my_beta_b = None": "my_beta_b = 0.4262 * 1.3385 / 1.0143",              # the printed SDs
            "my_r_2000s = None": ("my_r_2000s = sl.correlation(two_thousands[UNEMPLOYMENT], "
                                  "two_thousands[INFLATION], show=False)"),
            "my_t_2000s = None": "my_t_2000s = -0.7045 * np.sqrt(118) / np.sqrt(1 - 0.7045 ** 2)",
            "my_decision_2000s = None": 'my_decision_2000s = "we reject H0"',
            "my_r_1990s = None": "my_r_1990s = 0.3986",
            "my_r_lag = None": "my_r_lag = np.corrcoef(returns[:-1], returns[1:])[0, 1]",
            "my_t_lag = None": "my_t_lag = 0.803",
            "my_decision_lag = None": 'my_decision_lag = "fail to reject"',
        },
        "solved": ["Exercise 1, decision: correct", "Exercise 3, r 1990s: correct",
                   "Exercise 4, decision: correct",
                   "beta of B = 0.5624 (A: 1.2122)", "n = 2497 pairs"],
        "unsolved": ["Exercise 1, r: no answer yet", "Exercise 4, t: no answer yet"],
        "wrong": {
            "my_r_bars = None": "my_r_bars = 0.8553",                      # r^2
            "my_t_bars = None": "my_t_bars = 6.877",                       # sqrt(n) for sqrt(n - 2)
            "my_r_b = None": "my_r_b = 0.1816",                            # r^2
            "my_r_2000s = None": "my_r_2000s = 0.4964",                    # r^2
            "my_decision_lag = None": 'my_decision_lag = "accept H0"',
            "my_t_b = None": "my_t_b = 0.4262 * np.sqrt(500) / np.sqrt(1 - 0.4262 ** 2)",   # n for n - 2 (B3)
        },
        "wrong_lines": ["Exercise 1, r: not yet (that is r squared",
                        "Exercise 1, t: not yet (that uses n where the test of a correlation uses n minus",
                        "Exercise 2, r: not yet (that is r squared",
                        "Exercise 3, r 2000s: not yet (that is r squared",
                        "Exercise 4, decision: not yet (H0 is never accepted",
                        "Exercise 2, t: not yet (that uses n where the test of a correlation uses n minus"],
        "wrong_2": {
            "my_t_b = None": "my_t_b = 10.5",                              # rounded
            "my_t_2000s = None": "my_t_2000s = 10.78",                     # the sign (B10)
            "my_decision_bars = None": "my_decision_bars = True",
            "my_beta_b = None": "my_beta_b = 1.2122",                      # stock A's
            "my_t_bars = None": "my_t_bars = -5.956",                      # the sign (re-check N5)
            "my_t_lag = None": "my_t_lag = -0.803",                        # the sign (re-check N5)
        },
        "wrong_lines_2": ["Exercise 2, t: not yet (your value 10.5 is the right one rounded",
                          "Exercise 1, decision: not yet (the answer is a word, typed in quotes",
                          "Exercise 2, beta: not yet (your value 1.2122, try again)",
                          "Exercise 3, t 2000s: not yet (that has the wrong sign",
                          "Exercise 1, t: not yet (that has the wrong sign",
                          "Exercise 4, t: not yet (that has the wrong sign"],
        "sliders": ["show_rho(RHO_RANGE[0])", "show_rho(RHO_RANGE[1])", "show_critical(N_RANGE[0])",
                    "show_critical(N_RANGE[1])"],
    },
    "18_Chi_Square_Tests.ipynb": {
        "answers": {
            "my_chi_grades = None": "my_chi_grades = 144 / 100 + 100 / 60 + 4 / 40",
            "my_critical_grades = None": "my_critical_grades = 5.991",           # Table A.7
            "my_decision_grades = None": 'my_decision_grades = "do not reject H0"',
            "my_lambda_sky = None": "my_lambda_sky = sky.mean()",
            "my_e0_sky = None": "my_e0_sky = 200 * np.exp(-4.055)",
            "my_df_sky = None": "my_df_sky = 6",
            "my_chi_sky = None": "my_chi_sky = 8.774",
            "my_decision_sky = None": 'my_decision_sky = "fail to reject H0"',
            "my_e_up_up = None": "my_e_up_up = 1210 * 1210 / 2497",
            "my_chi_up = None": "my_chi_up = 0.7290",
            "my_decision_up = None": 'my_decision_up = "do not reject H0"',
        },
        "solved": ["Exercise 1, decision: correct", "Exercise 2, df: correct",
                   "Exercise 3, decision: correct",
                   "k - 1 - 1 estimated = 6 degrees of freedom", "p-value = 0.2012"],
        "unsolved": ["Exercise 1, chi-square: no answer yet", "Exercise 3, E(up, up): no answer yet"],
        "wrong": {
            "my_chi_grades = None": "my_chi_grades = 3.1602",               # divided by O
            "my_critical_grades = None": "my_critical_grades = 7.815",      # df = k
            "my_df_sky = None": "my_df_sky = 7",                            # lambda not counted
            "my_chi_up = None": "my_chi_up = 0.6622",                       # Yates
            "my_decision_sky = None": 'my_decision_sky = "reject H0"',
        },
        "wrong_lines": ["Exercise 1, chi-square: not yet (that divides by the observed counts O",
                        "Exercise 1, critical value: not yet (that uses as many degrees of freedom as",
                        "Exercise 2, df: not yet (that forgets the estimated parameter",
                        "Exercise 3, chi-square: not yet (that is the value with the continuity correction",
                        "Exercise 2, decision: not yet, try again"],
        "wrong_2": {
            "my_lambda_sky = None": "my_lambda_sky = 4.06",                 # rounded
            "my_decision_up = None": 'my_decision_up = "accept H0"',
            "my_e0_sky = None": "my_e0_sky = 3.4",
        },
        "wrong_lines_2": ["Exercise 2, lambda-hat: not yet (your value 4.06 is the right one rounded",
                          "Exercise 3, decision: not yet (H0 is never accepted",
                          "Exercise 2, E(0): not yet (your value 3.4, try again)"],
        "sliders": ["show_chi2(DF_RANGE[0])", "show_chi2(DF_RANGE[1])", "show_multiplier(M_RANGE[0])",
                    "show_multiplier(M_RANGE[1])"],
    },
    "19_One_Way_ANOVA.ipynb": {
        "answers": {
            "my_f_bolts = None": "my_f_bolts = 294 / 153.67",                   # MSE rounded
            "my_critical_bolts = None": "my_critical_bolts = 3.68",              # Table A.9 (two decimals)
            "my_decision_bolts = None": 'my_decision_bolts = "do not reject H0"',
            "my_f_blocks = None": "my_f_blocks = 4.288",
            "my_p_blocks = None": "my_p_blocks = 0.0031",
            "my_decision_blocks = None": 'my_decision_blocks = "reject H0"',
            "my_f_weekday = None": "my_f_weekday = 1.230",
            "my_p_weekday = None": "my_p_weekday = 0.2960",
            "my_decision_weekday = None": 'my_decision_weekday = "do not reject the null hypothesis"',
        },
        "solved": ["Exercise 1, decision: correct", "Exercise 3, decision: correct", "supplier 1: n = 6",
                   "F = 4.288 > F_(0.05, 4, 95) = 2.467; p = 0.0031", "weekday means of the log return"],
        "unsolved": ["Exercise 1, F: no answer yet", "Exercise 3, p-value: no answer yet"],
        "wrong": {
            "my_f_bolts = None": "my_f_bolts = 23.84",                     # SDs for variances
            "my_decision_blocks = None": 'my_decision_blocks = "do not reject H0"',
            "my_p_weekday = None": "my_p_weekday = 29.60",                 # a percentage
        },
        "wrong_lines": ["Exercise 1, F: not yet (that uses the SDs where the variances are needed",
                        "Exercise 2, decision: not yet, try again",
                        "Exercise 3, p-value: not yet (your value looks like a percentage"],
        "wrong_2": {
            "my_f_blocks = None": "my_f_blocks = 4.29",                    # rounded
            "my_decision_weekday = None": 'my_decision_weekday = "H0 is true"',
            "my_critical_bolts = None": "my_critical_bolts = 7.815",       # a chi-square value: refused
        },
        "wrong_lines_2": ["Exercise 2, F: not yet (your value 4.29 is the right one rounded",
                          "Exercise 3, decision: not yet (H0 is never accepted",
                          "Exercise 1, critical value: not yet (your value 7.815, try again)"],
        "sliders": ["show_f(DENOMINATOR_RANGE[0])", "show_f(DENOMINATOR_RANGE[1])",
                    "show_scatter(SD_RANGE[0])",
                    "show_scatter(SD_RANGE[1])"],
    },
    "20_Control_Charts_Capability.ipynb": {
        "answers": {
            "my_ucl_bores = None": "my_ucl_bores = 32.0150 + 3 * 0.0180 / 2.059 / 2",         # the table's d2
            "my_lcl_bores = None": "my_lcl_bores = 32.0150 - 3 * (0.0180 / 2.0588) / np.sqrt(4)",
            "my_run_length = None": "my_run_length = 3",
            "my_missed = None": "my_missed = 5",
            "my_p_small = None": "my_p_small = 0.1131",                     # the table at z = -1.21
            "my_arl_small = None": "my_arl_small = 1 / 0.1131",
            "my_revised_ucl = None": "my_revised_ucl = 0.0404 + 3 * np.sqrt(0.0404 * 0.9596 / 250)",
            "my_revised_lcl = None": "my_revised_lcl = 0.0030",             # from p-bar rounded to 0.0404
            "my_ucl_film = None": "my_ucl_film = 4.2 + 3 * 2.049",              # sqrt(4.2) rounded
            "my_film_signal = None": 'my_film_signal = "yes"',
            "my_cp_bores = None": "my_cp_bores = 0.040 / (6 * 0.0180 / 2.059)",
            "my_cpk_bores = None": "my_cpk_bores = 0.015 / (3 * 0.0180 / 2.0588)",
        },
        "solved": ["Exercise 2, missed: correct", "Exercise 5, signal: correct", "Exercise 6, Cpk: correct",
                   "limits 32.0150 +- 0.01311",
                   "signals [21, 22]: the first after 3 shifted subgroups, 5 of 7 missed; the ARL after the "
                   "shift is 2.66 subgroups",
                   "c-bar = 4.2; UCL = 10.348", "ARL = 1 / P = 8.856 subgroups"],
        "unsolved": ["Exercise 1, UCL: no answer yet", "Exercise 6, Cp: no answer yet"],
        "wrong": {
            "my_ucl_bores = None": "my_ucl_bores = 32.042",                 # r-bar as sigma
            "my_lcl_bores = None": "my_lcl_bores = 31.98877",               # sqrt(n) forgotten
            "my_arl_small = None": "my_arl_small = 0.1129",                 # P for the ARL
            "my_ucl_film = None": "my_ucl_film = 16.8",                     # 3 c-bar
            "my_cpk_bores = None": "my_cpk_bores = 0.7626",                 # Cp
            "my_missed = None": "my_missed = 4",                            # the s chart's (B20)
        },
        "wrong_lines": ["Exercise 1, UCL: not yet (that uses the mean range r-bar as sigma",
                        "Exercise 1, LCL: not yet (that uses the SD of ONE value",
                        "Exercise 3, ARL: not yet (that is the probability P of a signal",
                        "Exercise 5, UCL: not yet (that uses c-bar where its square root is needed",
                        "Exercise 6, Cpk: not yet (that is Cp, which ignores the centring",
                        "Exercise 2, missed: not yet (that reads the X-bar chart drawn with the s chart"],
        "wrong_2": {
            "my_ucl_bores = None": "my_ucl_bores = 32.04123",               # sqrt(n) forgotten
            "my_arl_small = None": "my_arl_small = 71.55",                  # sigma for sigma / sqrt(n)
            "my_cp_bores = None": "my_cp_bores = 0.3704",                   # r-bar as sigma
            "my_film_signal = None": 'my_film_signal = "no"',
            "my_run_length = None": "my_run_length = 1",                    # the s chart's (B20)
            "my_p_small = None": "my_p_small = 1 - 0.1129",                 # the complement (B3)
        },
        "wrong_lines_2": ["Exercise 1, UCL: not yet (that uses the SD of ONE value",
                          "Exercise 3, ARL: not yet (that uses the SD of ONE value",
                          "Exercise 6, Cp: not yet (that uses the mean range r-bar as sigma",
                          "Exercise 5, signal: not yet, try again",
                          "Exercise 2, run length: not yet (that reads the X-bar chart drawn with the s",
                          "Exercise 3, P(signal): not yet (that is the other side"],
        "sliders": ["show_shift(SHIFT_RANGE[0])", "show_shift(SHIFT_RANGE[1])", "show_size(SIZE_RANGE[0])",
                    "show_size(SIZE_RANGE[1])", "show_offset(OFFSET_RANGE[0])",
                    "show_offset(OFFSET_RANGE[1])",
                    "show_lcl(N_WELDS_RANGE[0])", "show_lcl(N_WELDS_RANGE[1])"],
    },
    "21_Simulation_Bootstrap_Synthesis.ipynb": {
        "answers": {
            "my_r_pump = None": "my_r_pump = np.exp(-(2 / 3) ** 1.5)",
            "my_r_system = None": "my_r_system = 1 - (1 - 0.5802) ** 2",
            "my_se_system = None": "my_se_system = 0.0038",
            "my_runs_system = None": "my_runs_system = 5577",
            "my_median_muons = None": "my_median_muons = times.median()",
            "my_se_muons = None": "my_se_muons = times.std() / np.sqrt(300)",
            "my_model_median = None": "my_model_median = 2.197 * 0.6931",           # ln 2 rounded
            "my_method_1 = None": 'my_method_1 = "correlation test"',
            "my_method_2 = None": 'my_method_2 = "chi-square test of independence"',  # a synonym
            "my_method_3 = None": 'my_method_3 = "goodness of fit"',
            "my_method_4 = None": 'my_method_4 = "ANOVA"',
            "my_method_5 = None": 'my_method_5 = "one-sample t test"',
        },
        "solved": ["Exercise 1, runs: correct", "Exercise 3, question 5: correct",
                   "the notebooks: 17 (correlation)", "pairs (exact 0.8238)"],
        "unsolved": ["Exercise 1, R: no answer yet", "Exercise 3, question 1: no answer yet"],
        "wrong": {
            "my_r_system = None": "my_r_system = 0.3367",                   # series
            "my_runs_system = None": "my_runs_system = 5576",               # rounded down
            "my_se_muons = None": "my_se_muons = 0.1260",                   # divisor n: a rounding
            "my_method_4 = None": 'my_method_4 = "regression"',
        },
        "wrong_lines": ["Exercise 1, system: not yet (that is the reliability of a SERIES system",
                        "Exercise 1, runs: not yet (a sample size is rounded UP, never down",
                        "Exercise 2, SE of the mean: not yet (your value 0.126 is the right one rounded",
                        "Exercise 3, question 4: not yet, try again"],
        "wrong_2": {
            "my_method_1 = None": 'my_method_1 = "accept H0"',
            "my_runs_system = None": "my_runs_system = 5576.4",
            "my_r_pump = None": "my_r_pump = 58.02",                        # a percentage
            "my_se_muons = None": "my_se_muons = np.std(times) / np.sqrt(300)",   # divisor n (M13)
        },
        "wrong_lines_2": ["Exercise 3, question 1: not yet (not one of the words",
                          "Exercise 1, runs: not yet (the answer is a whole number",
                          "Exercise 1, R: not yet (your value looks like a percentage",
                          "Exercise 2, SE of the mean: not yet (that is the value with divisor n"],
        "sliders": ["show_runs(LOG_RUNS_RANGE[0])", "show_runs(LOG_RUNS_RANGE[1])",
                    "show_replicates(REPLICATES_RANGE[0])", "show_replicates(REPLICATES_RANGE[1])"],
    },
}


# Right answers everywhere except ONE wrong answer in a cell whose printout gives the answers away: that
# printout must stay hidden (beginner review of 2026-11-28, B1: it used to appear for any typed answer), its
# cell prints the waiting line, and no other cell does.
LEAKS = {
    "01_First_Steps_with_Data.ipynb": ({"my_power = None": "my_power = 2 ^ 3"}, ["11 14 3.5 8 1"]),
    "04_Pictures_Outliers_Scatter.ipynb": ({"my_outlier_2016 = None": 'my_outlier_2016 = "yes"'},
                                           ["the 11 days:"]),
    "05_Probability_by_Simulation.ipynb": ({"my_three_right = None": "my_three_right = 0.0090"},
                                           ["jackpot: 1 / C(40, 5)"]),
    "06_Conditional_Probability_Reliability.ipynb": ({"my_best_upgrade = None": 'my_best_upgrade = "A"'},
                                                     ["upgrade A:"]),
    "07_Bayes_Detection_Diagnosis.ipynb": ({"my_source = None": 'my_source = "A"'}, []),
    "08_Random_Variables_Expectation.ipynb": ({"my_sd_profit = None": "my_sd_profit = -157.8"},
                                              ["E[C] = sum of x p(x) = 60"]),
    "09_Sums_Error_Propagation.ipynb": ({"my_independent = None": 'my_independent = "yes"'},
                                        ["if independent: Var(N)"]),
    "10_Discrete_Distributions.ipynb": ({"my_expected_empty = None": "my_expected_empty = 576 * 0.39"},
                                        ["expected: 226.74, 211.39"]),
    "11_Continuous_Distributions_CEP.ipynb": ({"my_r95 = None": "my_r95 = 2 * 2.5"}, ["simulated fixes"]),
    "12_Sampling_Distributions_CLT.ipynb": ({"my_p_with = None": "my_p_with = 0.0478"},
                                            ["exact binomial 0.0555"]),
    "13_Estimation.ipynb": ({"my_factor = None": "my_factor = 4 / 5"}, ["the ratio of the two means"]),
    "14_Confidence_Intervals.ipynb": ({"my_margin_99 = None": "my_margin_99 = 9.0"},
                                      ["t_(0.005, 13) = 3.012"]),
    "15_Hypothesis_Tests_Power.ipynb": ({"my_error_20 = None": 'my_error_20 = "Type I"'},
                                        ["the generator moved the mean by"]),
    "16_Simple_Linear_Regression.ipynb": ({"my_proof = None": 'my_proof = "yes"'},
                                          ["signs in order of distance"]),
    "17_Correlation.ipynb": ({"my_decision_lag = None": 'my_decision_lag = "reject H0"'}, ["n = 2497 pairs"]),
    "18_Chi_Square_Tests.ipynb": ({"my_decision_sky = None": 'my_decision_sky = "reject H0"'},
                                  ["k - 1 - 1 estimated = 6 degrees of freedom"]),
    "19_One_Way_ANOVA.ipynb": ({"my_decision_blocks = None": 'my_decision_blocks = "do not reject H0"'},
                               ["F = 4.288 > F_(0.05, 4, 95)"]),
    "20_Control_Charts_Capability.ipynb": ({"my_film_signal = None": 'my_film_signal = "no"'},
                                           ["c-bar = 4.2; UCL"]),
    "21_Simulation_Bootstrap_Synthesis.ipynb": ({"my_method_5 = None": 'my_method_5 = "t interval"'},
                                                ["the notebooks: 17 (correlation)"]),
}


def run(nb) -> str:
    """Execute a notebook in a fresh kernel; return all its printed text."""
    client = nbclient.NotebookClient(
        nb, timeout=TIMEOUT_SECONDS, kernel_name="python3", resources={"metadata": {"path": str(NOTEBOOKS)}}
    )
    client.execute()
    return "".join("".join(out.get("text", "")) for cell in nb.cells for out in cell.get("outputs", []))


def replaced(path: pathlib.Path, replacements: dict, extra: list | None = None):
    nb = nbformat.read(path, as_version=4)
    nb = copy.deepcopy(nb)
    found = set()
    for cell in nb.cells:
        for old, new in replacements.items():
            if cell.cell_type == "code" and old in cell.source:
                cell.source = cell.source.replace(old, new)
                found.add(old)
    missing = set(replacements) - found
    assert not missing, f"{path.name}: no cell holds {sorted(missing)} (renamed?)"
    for line in extra or []:
        nb.cells.append(nbformat.v4.new_code_cell(line))
    return nb


def test_every_notebook_has_its_exercise_table():
    assert sorted(p.name for p in PATHS) == sorted(EXERCISES)


# Run-only (the syllabus: in Sessions 2-3 the notebooks only ask to run cells and move sliders): no answer
# cell in notebook 02, nor in Part 1 of notebook 05 (before the line "Stop here in Week 2").
RUN_ONLY = {"02_Calculus_You_Need.ipynb": None,
            "05_Probability_by_Simulation.ipynb": "**Stop here in Week 2.**"}


@pytest.mark.parametrize("name, stop", RUN_ONLY.items())
def test_run_only_parts_have_no_answer_cells(name, stop):
    cells = nbformat.read(NOTEBOOKS / name, as_version=4).cells
    if stop is not None:
        cells = cells[:next(k for k, cell in enumerate(cells) if stop in cell.source)]
    assert cells and not any(cell.cell_type == "code" and "my_" in cell.source for cell in cells)


@pytest.mark.parametrize("path", PATHS, ids=lambda p: p.name)
def test_untouched(path):
    text = run(replaced(path, {}))
    assert all(line in text for line in EXERCISES[path.name]["unsolved"])


@pytest.mark.parametrize("path", PATHS, ids=lambda p: p.name)
def test_right_answers_and_slider_extremes(path):
    spec = EXERCISES[path.name]
    text = run(replaced(path, spec["answers"], spec["sliders"]))
    assert all(line in text for line in spec["solved"]), text[-2000:]
    if spec["answers"]:                       # every answer checked, and every check says "correct"
        correct = [line for line in text.splitlines() if line.endswith(": correct")]
        assert len(correct) == len(spec["answers"]), correct
        assert "not yet" not in text and sl_answer_later() not in text


def sl_answer_later() -> str:
    """The line of a cell that waits for right answers before printing (statlib.SOLVED_LATER)."""
    import sys
    sys.path.insert(0, str(NOTEBOOKS))
    import statlib
    return statlib.SOLVED_LATER


@pytest.mark.parametrize("name", sorted(LEAKS))
def test_a_wrong_answer_keeps_the_printout_hidden(name):
    spec = EXERCISES[name]
    wrong, hidden = LEAKS[name]
    answers = {**spec["answers"], **wrong}
    text = run(replaced(NOTEBOOKS / name, answers))
    assert text.count(sl_answer_later()) == 1, text[-2000:]
    assert not [line for line in hidden if line in text]


@pytest.mark.parametrize("path", PATHS, ids=lambda p: p.name)
def test_wrong_answers(path):
    spec = EXERCISES[path.name]
    text = run(replaced(path, spec["wrong"]))
    missing = [line for line in spec["wrong_lines"] if line not in text]
    assert not missing, missing


# A second set of wrong answers where one placeholder holds two typical mistakes (Block 3 reviews, B1)
SECOND_WRONG = sorted(name for name, spec in EXERCISES.items() if "wrong_2" in spec)


@pytest.mark.parametrize("name", SECOND_WRONG)
def test_more_typical_mistakes(name):
    spec = EXERCISES[name]
    text = run(replaced(NOTEBOOKS / name, spec["wrong_2"]))
    missing = [line for line in spec["wrong_lines_2"] if line not in text]
    assert not missing, missing


# An answer cell must not show its own answers (re-check of 2026-11-28, R1: comments such as
# "# accepts 7.0336 - 2.3909^2" on the check lines). The notebook runs untouched with sl.check, check_choice
# and check_interval wrapped to log, for each call, the expected values and the tolerances; then the source
# of the cell that made the call (comments, strings and code) is searched. A number of the source is a leak
# when it has at least MIN_LEAK_DIGITS significant digits (a single digit is an exercise number, an index or
# a power) and the check would accept it as the answer, or when it is the answer rounded to its own decimals
# with at least LEAK_DIGITS significant digits (2.39 for 2.3909); a word answer is a leak when it is written
# in quotes more often than every other choice (the choices list and a comment naming all of them are not).
MIN_LEAK_DIGITS = 2
LEAK_DIGITS = 3
LITERAL = re.compile(r"(?<![\w.])(\d+\.\d*|\.\d+|\d+)(?![\w.])")
LOG_PATCH = '''
import inspect as _inspect
import json as _json
import numpy as _np
_expected_log = []
def _logged(_function):
    _signature = _inspect.signature(_function)
    def _wrapper(*args, **kwargs):
        _bound = _signature.bind(*args, **kwargs)
        _bound.apply_defaults()
        _call = _bound.arguments
        try:
            _values = _np.asarray(_call["expected"], dtype=float).ravel().tolist()
        except (TypeError, ValueError):
            _values = [str(_call["expected"])]
        _expected_log.append({"count": get_ipython().execution_count, "label": _call["label"],
                              "values": _values, "choices": list(_call.get("choices", [])),
                              "tol": _call.get("tol", 0.0), "atol": _call.get("atol", 0.0)})
        return _function(*args, **kwargs)
    return _wrapper
sl.check = _logged(sl.check)
sl.check_choice = _logged(sl.check_choice)
sl.check_interval = _logged(sl.check_interval)
'''
LOG_MARK = "EXPECTED-LOG "


def significant_digits(literal: str) -> int:
    return len(literal.replace(".", "").lstrip("0"))


def leaks_of(source: str, call: dict) -> list:
    """The numbers or words of an answer cell's source that show the answer of one check call."""
    found = []
    for value in call["values"]:
        if isinstance(value, str):
            def quoted(word):
                return len(re.findall("[\"']" + re.escape(word) + "[\"']", source))
            others = [quoted(word) for word in call["choices"] if word != value]
            if others and quoted(value) > max(others):
                found.append(f'{call["label"]}: "{value}"')
            continue
        size = abs(value)
        for match in LITERAL.finditer(source):
            literal = match.group(1)
            if significant_digits(literal) < MIN_LEAK_DIGITS:
                continue
            decimals = len(literal.split(".")[1]) if "." in literal else 0
            accepted = abs(float(literal) - size) <= call["tol"] * size + call["atol"]
            rounded = significant_digits(literal) >= LEAK_DIGITS and round(size, decimals) == float(literal)
            if size != 0 and (accepted or rounded):
                line = source.splitlines()[source[:match.start()].count("\n")].strip()
                found.append(f'{call["label"]}: {literal} in "{line}"')
    return found


@pytest.mark.parametrize("path", [p for p in PATHS if p.name not in RUN_ONLY or RUN_ONLY[p.name]],
                         ids=lambda p: p.name)
def test_answer_cells_do_not_show_their_answers(path):
    nb = replaced(path, {}, [f'print("{LOG_MARK}" + _json.dumps(_expected_log))'])
    at = next(k for k, cell in enumerate(nb.cells) if "import statlib as sl" in cell.source)
    nb.cells.insert(at + 1, nbformat.v4.new_code_cell(LOG_PATCH))
    text = run(nb)
    log = json.loads(text.split(LOG_MARK, 1)[1])
    # during a cell the kernel's execution_count is already the next one: the cell is the one before
    by_count = {cell.execution_count + 1: cell for cell in nb.cells
                if cell.cell_type == "code" and cell.execution_count is not None}
    assert log, f"{path.name}: no check was called"
    leaks = []
    for call in log:
        source = by_count[call["count"]].source
        assert "sl.check" in source, (call["label"], source[:200])
        leaks += leaks_of(source, call)
    assert not leaks, f"{path.name}: answer cells show their answers: {leaks}"


def test_the_leak_search_finds_a_planted_answer():
    call = {"label": "E[X]", "values": [2.390887], "choices": [], "tol": 1e-6, "atol": 5e-5}
    assert leaks_of("x = None  # accepts 7.0336 - 2.3909^2", call)
    assert leaks_of("x = None  # about 2.39", call)
    assert not leaks_of("x = None  # E[X], four decimals", call)
    word = {"label": "memoryless", "values": ["valve"], "choices": ["valve", "pump"], "tol": 0, "atol": 0}
    assert leaks_of('sl.check_choice("m", m, "valve", ["valve", "pump"])', word)
    assert not leaks_of('m = None  # "valve" or "pump"\nsl.check_choice("m", m, best, ["valve", "pump"])',
                        word)
    single = {"label": "passes", "values": [4.0], "choices": [], "tol": 1e-6, "atol": 0.0}
    assert not leaks_of('sl.check("Exercise 4, passes", my_passes, best)', single)   # one digit: an index


@pytest.mark.parametrize("path", PATHS, ids=lambda p: p.name)
def test_notebook_file_is_ascii_with_fixed_ids(path):
    text = path.read_text(encoding="utf-8")
    assert text.isascii()
    ids = [cell["id"] for cell in json.loads(text)["cells"]]
    assert all(cell_id.startswith("nb205-" + path.name.split("_")[0] + "-") for cell_id in ids)
