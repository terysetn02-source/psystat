# Upgrading from PsyStat 2.0.0 to 2.1.0

Install the new version over the old one. Your data files work as before. Results can differ from 2.0.0 in these cases:

* **Independent-samples tests:** the sign of *t*, *d* and the mean difference no longer depends on the order of the rows.
* **Median and mean splits, dummy codes and Remove Matching Rows** now leave missing values missing. Repeat them if your
  variable had missing values.
* **Split-half reliability** uses the scoring key.
* **Spearman confidence intervals** are slightly wider (Bonett & Wright, 2000).
* **SPSS files:** numeric codes are kept; value labels appear under Variable Info.

# Upgrading from PsyStat 1.2.x to 2.0.0

PsyStat 2.0.0 is a drop-in upgrade: same file layout, same application ID in the Windows installer (the installer upgrades
1.2.x in place), same data formats. Your datasets and exported files are unaffected.

## For users

* **Windows:** run the new `PsyStat-Setup-2.0.0.exe`; it replaces the old version. Or unzip the portable build.
* **macOS:** drag PsyStat from the new disk image over the old copy (use the Apple Silicon or Intel image to match your Mac).
* **From source:** `git pull`, then `pip install -r requirements.txt --upgrade`. `factor_analyzer` and `prince` are no longer
  needed (factor analysis and categorical PCA are now built in); you may uninstall them.

## What changes in your results

Because several estimators were rewritten to follow R, some numbers differ from 1.2.x. This is intended:

| Area | 1.2.x | 2.0.0 |
|---|---|---|
| CFA / SEM | semopy estimates with approximate robust corrections | lavaan-equivalent ML/MLR, FIML, Yuan–Bentler scaled χ², robust CFI/TLI/RMSEA, SRMR |
| CFA defaults | FIML, standardised | listwise deletion, raw estimates (as lavaan); choose FIML / standardised in the options |
| EFA | factor_analyzer | psych::fa-equivalent: 7 extraction methods, 9 rotations |
| Latent profile analysis | one covariance structure | six mclust structures, default EEI (as tidyLPA); optional BIC comparison table |
| Growth models | no fit indices | full lavaan-style fit with FIML |
| Power analysis (correlation) | Fisher-z approximation | exact bivariate-normal power (as G*Power) |
| Wilcoxon signed-rank | scipy statistic | R's V statistic |
| Forecasting | statsmodels Holt | ETS(A,A,N) maximum likelihood as `forecast::ets` |

Re-run any analysis you plan to report and use the new output. The full list is in `CHANGELOG.md`.

## For the maintainer: releasing 2.0.0

1. Replace the repository contents with this package (keep `.git`), commit on a branch, open a pull request, and wait for CI
   (tests on Windows, macOS and Linux) to pass.
2. Optional but recommended: run the manual **Validate against R** workflow (Actions tab) to re-check the numbers against R.
3. Merge, then tag and push: `git tag v2.0.0 && git push origin v2.0.0`. The tag must equal `APP_VERSION` in `psystat_lib/__init__.py`;
   the release notes are taken from the `## [2.0.0]` heading of `CHANGELOG.md`.
4. The build workflow publishes the Windows installer and portable zip and the two macOS disk images to GitHub Releases.
   Installers are not code-signed unless you add certificates (see `docs/RELEASING.md`); users may see a SmartScreen /
   Gatekeeper warning on first launch.
