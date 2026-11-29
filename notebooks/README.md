# MATH 205 notebooks

Open `00_Index.ipynb` first. Each notebook: the data first (a plot before a number), the model and its
assumptions, a worked example by hand and then by the computer, sliders where they teach, and
exercises in four steps (predict; by hand, then check; with code; interpret) with automatic checks.
Notebooks 02 and Part 1 of 05 (Sessions 2-3) are run-only: no answer cells.

* `statlib.py`: the tested helpers of the course. Data with units and provenance (`load`, `datasets`,
  `source`, `unit_of`); descriptive summaries that print every step (`summary`, `percentile`, `quartiles`
  by Ross's rule, `trimmed_mean`, `outliers`, `chebyshev`, `z_scores`, `frequency_table`); plots
  (`histogram`, `boxplot`, `stem_and_leaf`, `normal_plot`, `scatter`, `ecdf`, `pmf_plot`, `pdf_plot`);
  data curation with a log of every change (`read_raw`, `CurationLog`); probability (`relative_frequency`,
  `frequency_plot`, `venn2`, `two_way`, `draw_without_replacement`, `conditional_table`, `independence`,
  `total_probability`, `series_reliability`, `parallel_reliability`, `system_reliability`,
  `simulate_components`, `system_works`, `reliability_by_enumeration`, `bayes`, `diagnostic_test`,
  `bayes_update`); random variables and distributions with the course's parameters (`expectation`,
  `density_moments`, `joint_moments`, `combination`, `propagate`, `propagate_mc`; `bernoulli`, `binomial`,
  `geometric` and `negative_binomial` (both count trials), `poisson`, `hypergeometric(N, m, n)`, `uniform`,
  `exponential(rate)`, `gamma(alpha, rate)`, `weibull(shape, scale)`, `normal(mu, sigma)` (the SD),
  `rayleigh`; `prob`, `p_at_least_one`, `attempts_needed`, `expected_counts`, `cep`, `within_radius`);
  sampling distributions, estimation, intervals and tests (`sample_means`, `clt_plot`,
  `normal_approximation`, `likelihood_grid`, `mse_study`; `critical` (upper-tail, as the printed tables),
  `t_dist`, `chi2_dist`, `z_interval`, `t_interval`, `proportion_interval`, `variance_interval`,
  `coverage`, `interval_plot`, `sample_size_mean`, `sample_size_proportion`; `z_test`, `t_test`,
  `proportion_test`, `variance_test`, `power_z`, `power_curve`, `simulate_power`, `sample_size_power`,
  `two_sample_t` (Welch by default), `paired_t`); regression, correlation, chi-square, ANOVA, control
  charts and the bootstrap (`fit_line`, `regression_table`, `predict`, `residual_plots`, `correlation`,
  `correlation_test`, `chisq_gof`, `pool_cells`, `chisq_independence`, `f_dist`, `anova_oneway`,
  `control_constants`, `xbar_r_chart`, `xbar_s_chart`, `run_rules`, `average_run_length`, `p_chart`,
  `np_chart`, `c_chart`, `capability`, `bootstrap`, `bootstrap_plot`); checks for the exercises
  (`check`, `check_interval`, `check_choice`, and `solved`, which keeps a printout that would give an
  answer away until every answer of the cell is right; the Answers section at the end of each notebook
  has the solutions); the student guide (`guide`) and one-line hints
  under the usual error messages. The list of every public name is at the top of `statlib.py`. The library grows
  with the notebooks (distributions, intervals and tests, regression, ANOVA, control charts).
* `data/`: one CSV per data set, units in the column names (`speed [km/s]`); `SOURCES.md` and
  `catalog.json` give the source, licence, date, changes and SHA-256 of every file. `raw_*.csv` are raw
  files for the curation exercises. The generated data sets are made by `../datasets/generate/gen_*.py`
  (fixed seeds).
* `tests/`: `python -m pytest` (from this folder) checks `statlib` on made-up samples computed by hand and
  against numpy and scipy (`test_statlib.py`; the probability helpers against exact fractions, the listing
  of every state and seeded simulations: `test_statlib_probability.py`; the distributions against closed
  forms, brute-force sums and scipy's own parameters: `test_statlib_distributions.py`; the intervals, tests
  and power against scipy, the duality of tests and intervals and the sample sizes at the rounding
  boundary: `test_statlib_inference.py`; regression, chi-square, ANOVA, the control-chart constants and
  charts, the bootstrap, against scipy, numpy and published tables: `test_statlib_block4.py`), the data
  files and their provenance (`test_data.py`),
  independent routes (`test_cross_validation.py`; statsmodels where installed), and runs every notebook
  untouched, with right answers, with wrong answers and with the sliders at their ends
  (`test_notebooks_run.py`, skipped where Jupyter is not installed), and that the numbers of the worked
  examples and answers are the ones shown in the stored notebooks (`test_notebook_numbers.py`); the
  help a beginner gets (hints, replies of the checks, the guide: `test_statlib_help.py`; the corrections
  after the reviews of notebooks 08-11: `test_statlib_corrections.py`; of notebooks 12-15, the typical
  mistakes the checks name and the refusals in words: `test_statlib_block3_corrections.py`) and the builder
  of the notebooks (`test_nbbuild.py`: the notes, the answer marker, building twice gives the same bytes,
  every text file of the course stored with LF line ends).
* `plans/`: each notebook is generated by a script, `make_NN.py` (edit the script, not the `.ipynb`);
  `nbbuild.py` is shared: plain ASCII, fixed cell ids and widget ids, stored outputs, the "Before you
  start" note under every "Exercises" heading, and the dashed marker under the answer lines of a cell
  (which must come first in it).
* Sliders need a running kernel (Jupyter, JupyterLab, VS Code or the course site); every slider plot
  also has a stored picture.
