# Changelog

All notable changes to PsyStat are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [2.1.0] - 2026-12-29

New models (mixed models, multiple imputation, ordinal and multi-group CFA), one page of results per run, project files and
Word export. The new models were checked against R (`lavaan`, `lmerTest`, `mice`; see `docs/VALIDATION.md`).

Items marked ⚠ can change a number, a sign or a dataset compared with 2.0.0.

### Added
* **Mixed Models** module: random intercepts and slopes for longitudinal and nested data, from long or wide data, with
  Satterthwaite degrees of freedom, Type III tests, *R*² and ICC.
* **Multiple Imputation** module: chained equations, pooled linear and logistic regression, and export of the imputed data.
* **CFA for ordinal items** (WLSMV): thresholds, polychoric correlations and scaled fit indices.
* **Measurement invariance** in CFA: configural, metric, scalar and strict models across groups, with factor means.
* **Project files** (`.psystat`): data, labels, scales, results and model syntax in one file, and a question before
  unsaved work is closed.
* **Export of whole modules or all results** to Word (`.docx` with real, editable APA-style tables) or HTML, charts included.
* **One-sample *t*-test** and one-sample Wilcoxon signed-rank test against a chosen value.
* **Answer keys per item** and text answers in Item Analysis.
* **Analyze menu**, keyboard shortcuts, keyboard access to every module, and names for screen readers.
* Insert a row above or below; undo for typed cells, pastes and labels.
* **Cancel button** and elapsed time for slow analyses, which no longer freeze the window.
* **Kendall's tau-b** and **partial correlations** (Pearson, Spearman).
* **Dunn's test** after Kruskal-Wallis, with Holm-adjusted *p*-values. The 2.0.0 manual described it, but it was missing.

### Changed
* **One page per run:** the tables and charts of an analysis are sections of one page instead of separate tabs. *p*-values
  of correlations stand in the matrix.
* Clearer module icons. The first nine modules keep their shortcuts.
* ⚠ Confidence intervals for **Spearman** correlations use the standard error of Bonett and Wright (2000) and are slightly
  wider.
* Latent profile analysis is faster, with identical results.
* The data grid shows every row, not only the first 10,000.
* Autosave also keeps results and model syntax, and no longer offers windows that are still open.
* The source code is split into the package `psystat_lib`; `psystat.py` only starts the program.

### Fixed
* ⚠ **Median and mean splits and dummy codes** turned missing values into 0. They stay missing.
* ⚠ **Remove Matching Rows** could also remove cases whose value was missing.
* ⚠ **Independent-samples tests:** the sign of *t*, *d* and the mean difference depended on which group came first in the
  file. Groups are now taken in sorted order, as in R.
* ⚠ **Item analysis:** split-half reliability ignored the scoring key.
* ⚠ **SPSS files:** value labels replaced the numeric codes, which made Likert items unusable. Codes are kept, and labels
  and measurement levels appear under Variable Info.
* **Inserting a row** misaligned the table; **pasting** shifted columns when cells were empty; **recoding** text to numbers failed.
* **CVI:** items were renumbered when one had no ratings. Row numbers are kept and unrated items are reported.
* The ANOVA write-up called ANCOVA and factorial designs "one-way".
* Exports left out charts.
* **Labels containing `<`**, such as the group `<18`, disappeared from the results.
* **Dark mode:** result tables were hard to read. Results now stay on a white page.

## [2.0.0] - 2026-11-19

A **statistical-accuracy release.** Includes an Indonesian translation of the User Manual (`docs/USER_MANUAL.id.*`, *Panduan Pengguna*). Every inferential module was re-run on real datasets and compared with R
(`lavaan`, `psych`, `GPArotation`, `mclust`, `emmeans`, `car`, `afex`, `glmnet`, `forecast`, `qgraph`, `BayesFactor`,
`pwr`, `MASS`, `nnet`, `e1071`, `nortest`); about 650 numerical comparisons now agree (see `docs/VALIDATION.md`).
The comparison also exposed defects in 1.2.0, listed below. **If you published or relied on results of 1.2.0, read
`docs/UPGRADING.md` first**: the items marked ⚠ could change a conclusion.

### Fixed — results that were wrong in 1.2.0
* ⚠ **Logistic regression:** the modelled outcome was "the second value that appears in the data", so the signs of
  all coefficients and the odds ratios depended on row order. It is now P(Y = higher value), as in R and SPSS, and
  the output says so.
* ⚠ **Ordinal logistic regression** crashed (`UnboundLocalError`) and, had it run, would have shown raw log-increments
  as thresholds. Rewritten; coefficients, thresholds and deviance match `MASS::polr`.
* ⚠ **Power, one-way ANOVA, a priori:** the required N was multiplied by the number of groups a second time
  (N = 474 instead of 159 for f = .25, k = 3).
* ⚠ **ANCOVA and factorial post-hoc tests** compared raw group means and ignored covariates and the other factors.
  They are now model-based (adjusted marginal means, Tukey), identical to `emmeans`.
* ⚠ **"Welch's F"** in one-way ANOVA was the ordinary F test; a real Welch ANOVA is now reported. Levene's test is
  computed across all cells of the design.
* ⚠ **Crosstabs:** the Yates-corrected χ² was labelled "Pearson" and Cramér's V was computed from it. Pearson, G²,
  Yates and Fisher's exact test are now reported, V uses the uncorrected χ².
* ⚠ **CFA / SEM / growth curves:** the "log-likelihood" was the ML discrepancy value, so AIC and BIC were wrong; the
  parameter count included fixed parameters; the scaled baseline χ², SRMR convention and GFI differed from lavaan;
  MLR silently fell back to listwise deletion when FIML was selected; the SEM tab fitted z-scored data. A new
  lavaan-equivalent estimation core replaces them (see *Changed*).
* ⚠ **Bayesian regression / ANOVA:** the BIC approximation could point in the opposite direction from the exact JZS Bayes
  factor (BF₁₀ 0.92 vs 4.58 in a test case), and the "per-predictor" factors applied a *t*-test Bayes factor to a
  regression *t*. Exact JZS factors (as `BayesFactor::lmBF` / `anovaBF`) are now reported.
* ⚠ **Categorical PCA** was multiple correspondence analysis, not CATPCA, and reported impossible Cronbach's α
  (> 1). Replaced by optimal scaling.
* ⚠ **Mediation:** suppression (indirect and direct effects of opposite sign) was described as "partial mediation".
* **ANOVA / MANOVA with variable names containing dots, spaces or hyphens** (for example `Sepal.Length`, `Self-esteem`,
  `Age (years)`) failed with a formula error; the ANOVA APA sentence was never produced because its lookup never matched.
* **Content validity index:** the default threshold (0.5) made every item I-CVI = 1.00 on a 4-point scale; default is
  now 2.5 (0/1 coding is detected), and the N ≤ 5 rule and modified kappa are applied.
* **Lilliefors (K-S) *p*-values** were off by up to .05 (statsmodels approximation); now the Dallal–Wilkinson
  algorithm of `nortest::lillie.test`.
* **Mann–Whitney / Wilcoxon** *p*-values now follow R (exact for n < 50 without ties; continuity correction), and the
  paired statistic is R's V (sum of the positive ranks).
* **Power:** sensitivity mode failed for the independent *t*-test and correlation; correlation power now uses the exact
  bivariate-normal distribution (G*Power's exact method) instead of the Fisher-*z* approximation.
* **Latent profile analysis:** the adjusted BIC used the wrong parameter count; EM stopped before convergence and could
  return a different solution on each run.
* **Forecasting:** statsmodels' optimiser stopped at non-optimal smoothing parameters on some series; AIC was SSE-based.
* **Data Management:** a scale *sum* silently skipped missing items; *mean* now needs at least half the items.
* **Regression:** outlier removal was silent (the notice was lost); skewness / kurtosis used the biased formulas; the
  generated R / Python syntax was malformed.
* **Loading data:** `DATA.CSV` / `.XLSX` (upper case) were not recognised; European CSV files (`;` and decimal comma)
  loaded numbers as text; Excel files stayed open (file lock on Windows).
* **Cross-platform:** hard-coded Windows fonts (Segoe UI, Consolas) now fall back to native fonts on macOS / Linux.

### Fixed — graphs
Every graph-producing module was re-run and the numbers *inside* each figure were compared with independent calculations
(`tests/test_plots_correct.py`, 26 checks). The plotted values were correct; these presentation defects were fixed:
* **Line Plot** joined points in row order, so a numeric x variable produced a zig-zag; it is now drawn left to right.
* **Power curve** plotted the target power against a rounded-up N (a staircase at small N); it now plots the achieved power at each integer N.
* **Moderation chart** title was clipped at both edges; it is now a two-line title.
* **Latent profile plot** indicator names overlapped and the footnote was cut off.
* **Examples Guide** (answer key A9): the moderation numbers were wrong in 1.2.0 (interaction b = −0.15, p = .002).

### Documentation — graphs
* **User manual:** Chapter 6 now explains how to run every chart, how to read it and how to save it (PNG, TIFF, SVG, PDF), with examples
  of all five charts; every module that draws graphs has a new "Graphs" section (heat-map, raincloud, regression diagnostics and ROC,
  mediation path diagram, CATPCA biplot, profile plot, forecast and growth plots, scree plot, network plots, power curve). The 28 figures
  are real output of the app (`docs/images/`) and are embedded in the HTML and PDF. Regenerate them with `python tools/make_manual_figures.py`.
* The manual and the Examples Guide wrongly described the **Bar Chart** as a chart of group means; it plots category counts.

### Changed
* **New estimation core for CFA, SEM and growth curves** (ML / **MLR** / **FIML**, observed information, sandwich
  standard errors, Yuan–Bentler scaled test, scaled and robust CFI / TLI / RMSEA with the FIML correction of Zhang &
  Savalei, Bentler SRMR with mean residuals, log-likelihood, AIC, BIC, aBIC, GFI/AGFI/NFI as lavaan). **Global fit is now
  reported under FIML and for growth models.** The SEM tab gains an ML / MLR choice and uses raw data; observed
  exogenous predictors are treated as random (`fixed.x = FALSE`, stated in the output).
* **Exploratory factor analysis** re-implements `psych::fa`: minres, ml, pa, uls, wls, gls, principal; promax, oblimin,
  quartimin, geominQ, bentlerQ, varimax, quartimax, equamax, none. Factor order and sign follow psych. KMO and
  Bartlett are computed directly. The *factor_analyzer* dependency is gone.
* **Cluster & profile analysis:** own EM engine with six `mclust` covariance structures (default **EEI**, tidyLPA's
  default, instead of an unconstrained full covariance), multi-start fitting to tight tolerance, rejection of singular
  classes, BIC table across structures and *k*, reproducibility count. The *prince* dependency is gone.
* **Ridge / lasso** choose λ by 10-fold cross-validation (λ_min and λ_1se) and agree with `glmnet`.
* **Forecasting** fits ETS(A,A,N) (the model of `forecast::ets`) by exact maximum likelihood with a global search and
  adds prediction intervals, RMSE / MAE / MAPE / MASE and a Ljung–Box test.
* **Moderation chart** fits y ~ x × m and plots simple slopes at M − 1 SD, M, M + 1 SD with the interaction test.
* Minimum `semopy` raised to 2.3.10 (2.3.9 no longer installs). Version 2.0.0; README, manual, Examples Guide, tests and
  NOTICE updated accordingly.

### Added
* Compare means: mean-difference CI, Cohen's *d* / Hedges' *g* with noncentral-*t* CIs, rank-biserial effect size.
* Repeated-measures ANOVA: partial and generalised η², Huynh–Feldt, GG/HF-corrected df, Kendall's *W* for Friedman.
* Item analysis: Feldt confidence interval for Cronbach's α. CVI: modified kappa (κ*).
* Clear error messages for constant variables and too few cases in every module (instead of NaN output).
* `docs/VALIDATION.md`, `docs/UPGRADING.md` and a validation suite (`tests/validation/`) that re-runs the comparison with R.

## [1.2.0] - 2026-11-01

### Added
- **Network analysis:** EBICglasso (graphical lasso with extended-BIC selection), significance-tested partial correlations
  (Bonferroni, Holm, Benjamini-Hochberg), unregularised partial correlations and zero-order correlation networks;
  Pearson, Spearman and nonparanormal input; expected influence; bootstrap edge-weight accuracy and case-dropping
  stability (CS-coefficient); custom node colours for user-defined subscales; adjustable edge colours, label font and
  node size; scrollable plot (mouse wheel, Ctrl+wheel zoom), *Open in Window* and *Save 300 DPI*.
- **CFA:** robust **MLR** estimator (Huber-White sandwich standard errors, Satorra-Bentler scaled chi-square, scaled
  CFI/TLI/NFI/RMSEA); **raw-data metric** (unstandardised estimates in the instrument's own scale); model-implied
  Std.lv and Std.all for all models.
- **Mediation:** R-squared, adjusted R-squared, F and delta-R-squared for each regression equation.
- **Bayesian analysis:** 95% credible intervals (CrI), BF01 next to BF10, prior specification in every table, posterior
  median and mean (exact posteriors for the t-tests and the correlation), frequentist statistics in a separate
  reference table, stretched-beta prior width setting for correlations, Bayesian bootstrap for mediation.
- **Documentation:** full user manual (Markdown, HTML, PDF), four simulated example datasets with an examples guide,
  README, contribution and security policies, citation file.
- **Packaging:** PyInstaller specification for PyQt6, Windows installer script, macOS disk-image script, GitHub Actions
  workflows (CI and release builds for Windows, macOS Apple Silicon and macOS Intel), and a `--selftest` command
  that verifies a built application.
- Autosave failures now show a warning dialog (once per failure episode).

### Changed
- CFA and SEM: **listwise deletion is now the default** missing-data method; FIML uses all rows but does not provide
  global fit indices (see Fixed).
- The network plot layout is defined in inches, so the title, plot and legend keep proportional margins at any size.
- Network centralities (closeness, betweenness) use weighted path lengths (1/|weight|), as in qgraph.
- *p*-values are shown without a leading zero (APA 7), e.g. *p* = .032.
- CVI input label clarified (use 2.5 for a 4-point scale).

### Fixed
- Kamada-Kawai layout crashed with negative edge weights; layouts now use positive strengths.
- Partial-correlation networks with a total score and its items returned arbitrary (sign-flipping) values; the singular
  case is now detected and explained.
- Bridge analysis used signed weights for community detection and betweenness; it now uses absolute weights and the same
  grouping as the plot.
- CFA/SEM reported "FIML" while silently dropping incomplete rows; FIML now really uses incomplete rows, and the invalid
  fit indices that follow a FIML fit are no longer shown.
- Factor loadings appeared under "Regressions" instead of "Latent Variables"; CFI could exceed 1; the baseline chi-square
  *p*-value silently failed.
- Optimizer stopped early on raw-scale data (inflated chi-square); a tighter tolerance is now used.
- Mediation crashed if it was the first analysis run in a session; its APA write-up always said "significantly predicted".
- Bayesian: the Cauchy prior scale *r* was ignored, the Welch *t* was used for the Bayes factor, and the correlation note
  named the wrong prior.
- Repeated-measures ANOVA silently skipped Mauchly's test unless pingouin had already been loaded, and read column names
  that newer pingouin versions renamed.
- Categorical PCA failed for all-numeric selections and for text columns under pandas 3; text-column detection no longer
  depends on the `object` dtype.
- Typing text into a numeric spreadsheet cell no longer corrupts the column; invalid entries are rejected with a message.
- Autosave folder could be unusable for a second user on shared Linux/macOS computers.
- Latent growth models no longer print misleading global fit indices.
- Menu labels in the Network module were clipped in narrow side panels.
- README/Guide menu entries opened bare Markdown files; they are now rendered to HTML. Previous build specification
  referenced PyQt5 although the application uses PyQt6.

## [1.1.0]

Earlier releases: see the [GitHub releases page](https://github.com/terysetn02-source/psystat/releases).
