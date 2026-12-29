# How PsyStat was validated against R

PsyStat's modules were run headlessly on real datasets from R packages (base R, MASS, lme4, psych, lavaan, mclust). The
numbers printed by the app were parsed and compared with the same analysis in R. A statistic "agrees" when it matches to the
printed precision: |difference| ≤ max(0.0011, 0.15 %). Monte-Carlo quantities (bootstrap CIs) use a wider, stated tolerance.

| Module | R reference | Datasets |
|---|---|---|
| CFA / SEM / growth (ML, MLR, FIML) | lavaan 0.6 (`cfa`, `sem`, `growth`) | HolzingerSwineford1939, PoliticalDemocracy, Demo.growth |
| Ordinal CFA (WLSMV) and measurement invariance (ML, MLR) | lavaan 0.6 (`cfa` with `ordered`, `group`, `group.equal`; `lavTestLRT`) | HolzingerSwineford1939, bfi |
| EFA (7 extractions × 9 rotations) | psych::fa, GPArotation | bfi |
| Latent profile analysis (k = 2–4, six covariance structures) | mclust | banknote, iris |
| Network (EBICglasso) | qgraph | bfi |
| t tests, Mann–Whitney, Wilcoxon, ANOVA, Welch, Tukey, Kruskal | stats, car, emmeans | ToothGrowth, sleep, PlantGrowth, mtcars |
| Repeated measures, mixed models | afex, lme4 | sleepstudy |
| Mixed models (REML, ML; coefficients, Satterthwaite df, Type III *F*, R², ICC) | lme4, lmerTest, performance | sleepstudy, simulated wide data |
| Multiple imputation (pooling with Rubin's rules, joint tests, *R*²) | mice (`pool`, `D1`, `pool.r.squared`) | nhanes, boys |
| Regression, logistic, multinomial, ordinal | stats, nnet, MASS | mtcars, birthwt, housing |
| Ridge / lasso | glmnet | mtcars |
| Bayes factors (t, ANOVA, regression, correlation) | BayesFactor | sleep, PlantGrowth, mtcars |
| Item analysis, reliability | psych | bfi |
| Power analysis | pwr | – |
| Exponential smoothing | forecast::ets | WWWusage, Nile |
| Normality, correlation | nortest, stats | mtcars, airquality |

## Result

Live comparison with R (all drivers in `tests/validation/real`): **648 statistics compared, 646 agree, 0 differ, 2 had no usable R value.**
`tests/test_validated_against_r.py` replays the stored R references without needing R (516 comparisons; part of the normal
test suite). The manual **Validate against R** workflow regenerates the references with R and repeats the comparison.

## Graphs

`tests/test_plots_correct.py` runs every graph-producing module headlessly and compares the numbers inside each figure with an
independent calculation (numpy, scipy, statsmodels, scikit-learn, networkx): histogram bins, bar heights, scatter points and
regression line, moderation simple slopes, correlation heat-map, raincloud medians and raw points, regression diagnostics
(residuals, Q-Q, Cook's distance, observed vs predicted), ROC curve and AUC, mediation path labels and bootstrap histogram,
scree plot and parallel analysis, LPA profile and PCA views, growth trajectory, power curve, forecast, network edges and
centrality bars. It also checks dark-mode rendering, export to PNG/TIFF/SVG/PDF, and that titles and tick labels are not
clipped or overlapping. Findings are listed under "Fixed — graphs" in the changelog. Visual aesthetics were reviewed by eye
on rendered images but are not machine-checked.

## Where R itself was not the right yardstick

* `nnet::multinom` standard errors are unreliable when a predictor has a large scale; PsyStat's SEs were checked against the
  numerical Hessian of the likelihood (predictor rescaled).
* `forecast::ets` can stop at a local optimum (e.g. WWWusage); PsyStat's profile-likelihood fit was compared with `ets` at the
  best optimum found by multi-start.
* Mixture models have local optima; PsyStat reports how many random starts reproduced the best solution.
* Bootstrap intervals differ by Monte-Carlo error.

## Not covered

`tests/test_new_models.py` compares ordinal CFA, measurement invariance, mixed models and the pooling of imputed data with
stored R results. The imputed values themselves are random draws, so they cannot equal those of `mice`; the pooled results
were compared instead. The robust CFI, TLI and RMSEA of newer `lavaan` versions for WLSMV are not implemented. Windows and macOS builds are exercised by GitHub Actions (tests plus a frozen-app self-test); the validation above
was run on Linux.
