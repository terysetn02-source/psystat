# PsyStat

**A free, open-source desktop application for statistical analysis in psychology and the social sciences.**
Point-and-click analysis with APA-style output, built for students and researchers who want more than a spreadsheet but do not want to write code.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Platforms](https://img.shields.io/badge/platforms-Windows%20%7C%20macOS-lightgrey)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-informational)
[![Latest release](https://img.shields.io/github/v/release/terysetn02-source/psystat)](https://github.com/terysetn02-source/psystat/releases/latest)
[![CI](https://github.com/terysetn02-source/psystat/actions/workflows/ci.yml/badge.svg)](https://github.com/terysetn02-source/psystat/actions/workflows/ci.yml)

![PsyStat network analysis](assets/screenshots/04_network_window.png)

PsyStat bridges the gap between programming environments (R, Python), which are powerful but have a steep learning curve, and commercial packages, which are easy to use but expensive and rigid. You load a dataset, choose variables from a list, press **Run**, and receive APA-styled tables, publication-ready charts and, for many analyses, reproducible **R and Python syntax**.

---

## Download

Go to the **[latest release](https://github.com/terysetn02-source/psystat/releases/latest)** and download the file for your system:

| System | File | Notes |
|---|---|---|
| **Windows 10/11** (64-bit) | `PsyStat-Setup-x.y.z.exe` | Installer. A portable `PsyStat-Windows-x.y.z.zip` is also provided |
| **macOS, Apple Silicon** (M1–M4) | `PsyStat-x.y.z-macOS-AppleSilicon.dmg` | Drag PsyStat to *Applications* |
| **macOS, Intel** | `PsyStat-x.y.z-macOS-Intel.dmg` | Drag PsyStat to *Applications* |

**First launch.** The app is free and not signed with a paid developer certificate, so your system will ask for confirmation once:

* **Windows:** *"Windows protected your PC"* → **More info → Run anyway**.
* **macOS:** *right-click (Control-click) PsyStat → Open → Open*, or *System Settings → Privacy & Security → Open Anyway*. If macOS says the app is "damaged": `xattr -dr com.apple.quarantine /Applications/PsyStat.app`.

Every release lists a **SHA-256 checksum** for each file (`SHA256SUMS.txt`) so you can verify your download.

---

## Features

| Area | Modules |
|---|---|
| **Data** | Import CSV / Excel / SPSS; spreadsheet-style editing with type-safe data entry; compute, recode, reverse-score, dummy-code; **multiple imputation** of missing values; undo/redo; autosave and crash recovery |
| **Describe** | Data Visualization · Descriptives & Crosstabs · Item Analysis & Content Validity Index (CVI) · Correlation |
| **Compare & predict** | Compare Means (t-tests) · ANOVA, ANCOVA, MANOVA, repeated measures · Regression (OLS with hierarchical blocks, polynomial, logistic, multinomial, ordinal, ridge/lasso) · Mediation (bootstrap CI, R² for every equation) · **Mixed Models** (random intercepts and slopes, long or wide data) |
| **Structure & groups** | Exploratory Factor Analysis (7 extraction methods, 9 rotations) · Categorical PCA (optimal scaling) · Cluster & Profile Analysis (latent profiles with 6 covariance structures, k-means, hierarchical) |
| **Latent-variable models** | Confirmatory Factor Analysis (ML or **robust MLR**, raw or standardised metric, FIML; **WLSMV** for ordinal items; **measurement invariance** across groups) · Structural Equation Modeling (graphical builder + syntax) · Latent Growth Curves |
| **Networks** | Psychometric Network Analysis: **EBICglasso**, significance-tested partial correlations, rank-based correlations, centrality, bridge analysis, bootstrap accuracy & stability (CS-coefficients), publication-ready plots |
| **Planning & inference** | Power Analysis (a priori, post-hoc, sensitivity; 10 designs) · **Bayesian analysis** (JZS Bayes factors, credible intervals, stated priors) · Forecasting (ETS with prediction intervals) |
| **Output** | APA 7-style tables, an **APA mode** for black-and-white journal formatting, 300 DPI figures, export of tables and charts to Word (editable tables) or HTML, project files that keep data and results together |

<p align="center">
  <img src="assets/screenshots/02_compare_means.png" width="48%" alt="Compare means with raincloud plot">
  <img src="assets/screenshots/03_cfa_results.png" width="48%" alt="Confirmatory factor analysis results">
</p>

### What is new in 2.1.0

* **New analyses:** mixed models (multilevel and longitudinal), multiple imputation, CFA for ordinal items (WLSMV), measurement invariance across groups, one-sample tests, partial correlations, Kendall's tau-b and Dunn's test. The new models were checked against R (`lavaan`, `lmerTest`, `mice`).
* **One page per run:** all tables and charts of an analysis are on one page, with buttons to jump to a section.
* **Project files** keep data, labels, results and model syntax together, and results can be exported to Word with editable tables.
* **Corrections:** some of them can change earlier results, for example splits and dummy codes of variables with missing values, and the sign of *t* in independent-samples tests. Read the [upgrade notes](docs/UPGRADING.md) and the [changelog](CHANGELOG.md).

### What is new in 2.0.0

2.0.0 is a **statistical-accuracy release**. Every inferential module was re-checked against R (`lavaan`, `psych`, `mclust`, `emmeans`, `glmnet`, `forecast`, `qgraph`, `BayesFactor`, `pwr` and others) on real datasets (about 650 numerical comparisons, all in agreement) and the defects that this revealed were fixed. **Read the [upgrade notes](docs/UPGRADING.md) if you published or relied on results from 1.2.0**: a few outputs changed because they were wrong.

* **CFA / SEM / growth curves:** a new estimation core reproduces `lavaan` (ML, **MLR** with Yuan–Bentler scaled χ², **FIML**): correct log-likelihood, AIC, BIC and parameter counts, robust CFI / TLI / RMSEA (including the FIML-corrected versions), SRMR, and **global fit under FIML and for growth models**. The SEM tab now offers ML / MLR.
* **Exploratory factor analysis:** seven extraction methods and nine rotations that follow `psych::fa` (loadings, factor correlations and SS loadings agree with R to display precision); no external factor-analysis library is needed any more.
* **Cluster & profile analysis:** a new latent-profile engine with **six covariance structures** (EII, VII, EEI, VVI, EEE, VVV, as in `mclust`), safeguards against singular solutions, a BIC comparison across structures and a report of how reproducible the solution is.
* **Categorical PCA:** real optimal scaling (numeric / ordinal / nominal), replacing a correspondence-analysis approximation.
* **Corrections:** logistic regression no longer depends on row order for the modelled outcome; ordinal regression works; post-hoc tests in ANCOVA and factorial designs are model-based; Welch's ANOVA is real Welch; exact Mann–Whitney / Wilcoxon *p*-values; exact JZS Bayes factors for regression and ANOVA; ANOVA power is no longer inflated; exact correlation power; honest Lilliefors *p*-values; and more (see the [changelog](CHANGELOG.md)).
* **Better reporting:** Hedges' *g* and CIs for effect sizes, ridge/lasso with cross-validated penalty, ETS forecasts with prediction intervals, Cronbach's α CI, modified kappa for the CVI.
* **Robustness:** clear messages instead of meaningless output for constant variables or too few cases; variable names with dots, spaces or hyphens work in ANOVA / MANOVA; CSV files with decimal commas, UTF-8 BOM and upper-case extensions load correctly; fonts adapt to Windows, macOS and Linux.

---

## Documentation

* 🔬 **[Validation against R](docs/VALIDATION.md)** · ⬆️ **[Upgrading from 1.x](docs/UPGRADING.md)**
* 📖 **[User Manual](docs/USER_MANUAL.md)** ([HTML](docs/USER_MANUAL.html) · [PDF](docs/USER_MANUAL.pdf)) · 🇮🇩 **[Panduan Pengguna (Bahasa Indonesia)](docs/USER_MANUAL.id.md)** ([HTML](docs/USER_MANUAL.id.html) · [PDF](docs/USER_MANUAL.id.pdf)): installation, every module step by step, tutorials, troubleshooting, references. Also available inside the app: **Help → User Manual**.
* 🧪 **[Example Datasets Guide](examples/EXAMPLES_GUIDE.md)**: four simulated datasets with variable dictionaries and an answer key. Load them from **File → Load Sample Data**.
* 🤝 **[Contributing](CONTRIBUTING.md)** · 🔒 **[Security policy](SECURITY.md)** · 📝 **[Changelog](CHANGELOG.md)**

---

## Quick start

1. Install PsyStat (see *Download*).
2. **File → Load Sample Data → Experiment Example (N=300)**.
3. Open **Compare Means**, choose *Independent Samples*, set the dependent variable to `contact_quality_post` and the grouping variable to `condition`, and press **Run Comparison**.
4. Click **Export to Word/HTML** to save the results, or **File → Save Project** to keep data and results together.

The [manual's Quick Start and tutorials](docs/USER_MANUAL.md#3-quick-start-10-minutes) take you through the other modules.

---

## Run from source

Python **3.11 or 3.12** is recommended.

```bash
git clone https://github.com/terysetn02-source/psystat.git
cd psystat
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python psystat.py
```

Check that the installation is complete with `python psystat.py --selftest` (prints `ALL CHECKS PASSED`).
Exact versions used for the release are pinned in [`requirements-lock.txt`](requirements-lock.txt).

### Build the installers yourself

```bash
pip install -r requirements-dev.txt
pyinstaller --noconfirm psystat.spec          # creates dist/PsyStat
```

The GitHub Actions workflow [`build-release.yml`](.github/workflows/build-release.yml) builds the Windows installer and both macOS disk images automatically when a version tag is pushed. See [docs/RELEASING.md](docs/RELEASING.md).

---

## Scope and limitations

PsyStat is designed for teaching and for routine research analyses. Some models are outside its scope: mixed models are linear with one grouping variable, ordinal estimation (WLSMV) and group comparisons are available in CFA but not in SEM, and imputed data are combined with linear and logistic regression only. The manual states the limitations of each module (Chapter 29). Results are checked against reference implementations and simulations, but **no software is bug-free: verify results that matter** with a second program, and please report discrepancies.

---

## Citing PsyStat

If you use PsyStat in published research, please cite it (GitHub's **"Cite this repository"** button uses [`CITATION.cff`](CITATION.cff)):

> Setiawan, T. (2026). PsyStat: A statistical analysis application for psychology and the social sciences (Version 2.1.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.21702055

Please also cite the statistical methods you used (the manual lists references for each module).

## License

PsyStat is released under the [MIT License](LICENSE). It builds on NumPy, pandas, SciPy, statsmodels, scikit-learn, matplotlib, pingouin, semopy, networkx and Qt (PyQt6), each distributed under its own licence. Note that PyQt6 is available under the GPL v3 or a commercial licence; see [NOTICE](NOTICE.md) for what this means when redistributing the application.

## Author

**Tery Setiawan**, Universitas Kristen Maranatha & Radboud University.

### Use of AI

PsyStat was conceived, designed and developed by Tery Setiawan. An AI assistant (Claude, Anthropic) was used for code review, bug fixes, additional features, tests and documentation. The author reviewed all changes and takes full responsibility for the software.

[![DOI](https://zenodo.org/badge/github/1316698083.svg)](https://doi.org/10.5281/zenodo.21702055)
