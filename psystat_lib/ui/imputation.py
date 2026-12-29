"""The Multiple Imputation module: settings, computation and results."""
import os
from html import escape

import numpy as np
import pandas as pd
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QAbstractItemView, QComboBox, QFormLayout, QGroupBox, QListWidget, QMessageBox, QPushButton, QSpinBox,
    QVBoxLayout, QWidget)

from psystat_lib import libs
from psystat_lib.background import _cancellable
from psystat_lib.engines.design import build_design
from psystat_lib.engines.imputation import impute, pool, pooled_r2, pooled_wald
from psystat_lib.libs import _lazy_load_statsmodels, Figure, MATPLOTLIB_AVAILABLE
from psystat_lib.ui.html import box, note, table, warn
from psystat_lib.ui.result_page import ResultPage
from psystat_lib.widgets import _make_err_tab

MAX_LEVELS = 20
MAX_CHARTS = 6


def fit_all(datasets, y, predictors, categorical, logistic, event=None):
    """Fit the same regression to every data set. Returns names, terms, estimates, covariances, R squared and residual df."""
    params, covs, r2 = [], [], []
    for d in datasets:
        X, names, terms = build_design(d, predictors, categorical)
        if logistic:
            target = (d[y] == event).astype(float).to_numpy()
            m = libs.sm.Logit(target, X).fit(disp=0, maxiter=200)
            if not m.mle_retvals.get("converged", True) or np.max(np.sqrt(np.diag(m.cov_params()))) > 1e3:
                raise ValueError("The logistic regression did not converge: a predictor may separate the two outcomes completely.")
        else:
            m = libs.sm.OLS(d[y].to_numpy(float), X).fit()
            r2.append(m.rsquared)
        params.append(np.asarray(m.params))
        covs.append(np.asarray(m.cov_params()))
    return names, terms, np.array(params), np.array(covs), r2, len(datasets[0]) - len(names)


class ImputationMixin:
    _imputed = None                                   # (completed data sets, variables, row index) of the last run

    def init_imputation_tab(self):
        cw = QWidget()
        cl = QVBoxLayout(cw)
        cl.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.add_info_box(cl, (
            "<b>Multiple Imputation (missing data):</b> Fills each missing value several times with plausible values, analyses every "
            "completed data set and combines the results with Rubin's rules, so that the uncertainty about the missing values is kept. "
            "Valid when missingness depends only on variables in the imputation model (missing at random)."))

        def variable_list(label, title, height):
            w = QListWidget()
            w.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
            w.setMinimumHeight(90)
            w.setMaximumHeight(height)
            self.setup_list_selection(cl, label, w, title)
            return w
        self.imp_vars = variable_list("Variables in the imputation model:", "Imputation Model", 170)
        self.imp_vars.setToolTip("Include every variable of the later analysis, the outcome too, and variables that are related to the\n"
                                 "missing values or to whether they are missing.")

        opt = QGroupBox("Imputation")
        of = QFormLayout(opt)
        of.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.imp_method = QComboBox()
        self.imp_method.addItems(["Predictive mean matching (recommended)", "Bayesian linear regression (normal)"])
        self.imp_method.setToolTip("Predictive mean matching fills in values that occur in the data, so scales keep their range and whole numbers.\n"
                                   "Categories are always imputed with logistic regression.")
        of.addRow("Method for numbers:", self.imp_method)

        def spin(low, high, value, label, tip):
            w = QSpinBox()
            w.setRange(low, high)
            w.setValue(value)
            w.setToolTip(tip)
            of.addRow(label, w)
            return w
        self.imp_m = spin(2, 200, 20, "Number of imputations:", "At least the percentage of incomplete cases (White, Royston & Wood, 2011).")
        self.imp_iter = spin(1, 100, 10, "Iterations:", "Check in the trace plot that the lines mix without a trend; raise this number if not.")
        self.imp_seed = spin(1, 999999, 1, "Random seed:", "The same seed gives the same imputations.")
        cl.addWidget(opt)

        ana = QGroupBox("Analysis of the Imputed Data")
        af = QFormLayout(ana)
        af.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.imp_analysis = QComboBox()
        self.imp_analysis.addItems(["Linear regression", "Logistic regression", "None: only impute"])
        af.addRow("Analysis:", self.imp_analysis)
        self.imp_y = QComboBox()
        self.enable_drag_drop_combo(self.imp_y)
        af.addRow("Dependent Variable (Y):", self.imp_y)
        cl.addWidget(ana)
        self.imp_x = variable_list("Predictors:", "Predictors", 150)

        def match(index):
            for w in (self.imp_y, self.imp_x):
                w.setEnabled(index < 2)
        self.imp_analysis.currentIndexChanged.connect(match)

        self._btn_run_imp = QPushButton("▶ Run Multiple Imputation")
        self._btn_run_imp.setStyleSheet("margin-top: 10px;")
        self._btn_run_imp.clicked.connect(self.run_imputation)
        cl.addWidget(self._btn_run_imp)
        self.imp_save = QPushButton("Save Imputed Data…")
        self.imp_save.setToolTip("All completed data sets below each other, with the original as number 0 (the long format of R's mice).")
        self.imp_save.setEnabled(False)
        self.imp_save.clicked.connect(self.save_imputed)
        cl.addWidget(self.imp_save)
        cl.addStretch()
        tab, self.imp_tabs = self.create_split_module(cw, bank=self.build_bank_panel())
        self.tabs.addWidget(tab)

    @_cancellable
    def run_imputation(self):
        if self.df is None:
            return
        kind = self.imp_analysis.currentIndex()
        y = self.imp_y.currentText() if kind < 2 else ""
        xs = [i.text() for i in self.imp_x.selectedItems()] if kind < 2 else []
        if kind < 2 and (not y or not xs):
            QMessageBox.warning(self, "Missing Variables", "Please select a dependent variable and at least one predictor, or choose 'None: only impute'.")
            return
        if y in xs:
            QMessageBox.warning(self, "Invalid Selection", "The dependent variable cannot be a predictor at the same time.")
            return
        chosen = {i.text() for i in self.imp_vars.selectedItems()} | set(xs) | ({y} if y else set())
        cols = [c for c in self.df.columns if c in chosen]
        if len(cols) < 2:
            QMessageBox.warning(self, "Missing Variables", "Please select at least two variables for the imputation model.")
            return
        try:
            if not _lazy_load_statsmodels():
                raise ValueError("statsmodels could not be loaded.")
            data = self.df[cols]
            data = data[data.notna().any(axis=1)]
            categorical = [c for c in cols if self._is_categorical(c)]
            for c in categorical:
                if data[c].nunique() > MAX_LEVELS:
                    raise ValueError(f"'{c}' is treated as a category and has {data[c].nunique()} different values. Leave it out, or mark it as "
                                     "Interval or Ratio under Variable Info if it is a number.")
            flat = [c for c in cols if data[c].nunique() < 2]
            if flat:
                raise ValueError(f"{', '.join(flat)}: all observed values are the same. Leave {'it' if len(flat) == 1 else 'them'} out.")
            if not data.isna().any().any():
                raise ValueError("None of the selected variables has missing values, so there is nothing to impute.")
            if len(data) < len(cols) + 5:
                raise ValueError(f"{len(data)} cases are too few to impute {len(cols)} variables. Choose fewer variables.")
            event = None
            if kind == 1:
                values = sorted(data[y].dropna().unique())
                if len(values) != 2:
                    raise ValueError(f"Logistic regression needs an outcome with two values; '{y}' has {len(values)}.")
                event = values[1]
            data = data.reset_index(drop=False).rename(columns={"index": "_row_"})
            rows = data.pop("_row_")
            for c in categorical:
                data[c] = data[c].astype(object)
            m, method = self.imp_m.value(), "pmm" if self.imp_method.currentIndex() == 0 else "norm"
            treated = categorical + ([y] if kind == 1 and y not in categorical else [])       # a two-valued outcome stays two-valued
            done, chains = self._compute("Imputing the missing values…", impute, data, m, self.imp_iter.value(), method, treated,
                                         self.imp_seed.value(), progress=True)
            fitted = plain = None
            if kind < 2:
                fitted = self._compute("Analysing the imputed data sets…", fit_all, done, y, xs, [c for c in categorical if c in xs], kind == 1, event)
                complete = data[[y] + xs].dropna()
                try:
                    plain = fit_all([complete], y, xs, [c for c in categorical if c in xs], kind == 1, event)
                    if len(complete) <= len(plain[0]) or not np.all(np.isfinite(plain[3])) or len(plain[0]) != len(fitted[0]):
                        plain = None
                except Exception:                                    # too few complete cases: the comparison is left out
                    plain = None
            self._imputed = (done, cols, rows.to_numpy())
            self.imp_save.setEnabled(True)
            self._imputation_page(data, done, chains, treated, method, fitted, plain, y, xs, kind, event)
        except Exception as e:
            self.imp_tabs.addTab(_make_err_tab(e), "⚠ Error")

    def _imputation_page(self, data, done, chains, categorical, method, fitted, plain, y, xs, kind, event):
        f, p = self.fmt, self.apa_p
        n, m = len(data), len(done)
        missing = data.isna()
        incomplete = int(missing.any(axis=1).sum())
        out = self.get_apa_css() + self.apa_banner() + "<h2>Multiple Imputation</h2>" + box(
            f"<b>Analysis Note:</b> <b>{n}</b> cases, <b>{incomplete}</b> with at least one missing value ({incomplete / n * 100:.1f}%) &nbsp;|&nbsp; "
            f"<b>{m}</b> imputations, <b>{self.imp_iter.value()}</b> iterations, seed {self.imp_seed.value()} &nbsp;|&nbsp; "
            f"Imputation model: <b>{', '.join(escape(c) for c in data.columns)}</b>")
        if m < incomplete / n * 100:
            out += warn(f"<b>More imputations advised:</b> {incomplete / n * 100:.0f}% of the cases are incomplete, so use at least "
                        f"{int(np.ceil(incomplete / n * 100))} imputations (White, Royston &amp; Wood, 2011).")
        heavy = [escape(c) for c in data.columns if missing[c].mean() > .5]
        if heavy:
            out += warn(f"<b>Mostly missing:</b> {', '.join(heavy)}. More than half of the values are imputed; results depend strongly on the imputation model.")
        if fitted:
            names, terms, E, V, r2, dof = fitted
            t = pool(E, np.array([np.diag(v) for v in V]), dof)
            title = "Logistic" if kind == 1 else "Linear"
            out += f"<h3>Pooled {title} Regression: {escape(y)}" + (f" = {escape(str(event))}" if kind == 1 else "") + "</h3>"
            head = ["Term", "Estimate", "SE", "t", "df", "p", "95% CI"] + (["Odds ratio [95% CI]"] if kind == 1 else []) + ["Missing information"]
            rows = []
            for name, (_i, q) in zip(names, t.iterrows()):
                rows.append([escape(name), f(q["estimate"]), f(q["se"]), f(q["t"]), f"{q['df']:.1f}", p(q["p"]), f"[{f(q['lower'])}, {f(q['upper'])}]"]
                            + ([f"{f(np.exp(q['estimate']))} [{f(np.exp(q['lower']))}, {f(np.exp(q['upper']))}]"] if kind == 1 else [])
                            + [f"{q['fmi'] * 100:.1f}%"])
            out += table(head, rows)
            out += note("Combined with Rubin's rules and the degrees of freedom of Barnard and Rubin (1999), as in R's <code>mice</code>. "
                        "Missing information: the share of the uncertainty that is due to the missing values.")
            K = np.eye(len(names))[1:]
            tests = [("All predictors", K)] + [(k, c) for k, c in terms.items() if len(c) > 1]
            rows, overall = [], None
            for label, c in tests:
                F, k, v, pv, _r = pooled_wald(E @ c.T, np.array([c @ s @ c.T for s in V]), dof)
                overall = overall or (F, k, v, pv)
                rows.append([escape(label), f(F), k, f"{v:.1f}", p(pv)])
            out += "<h3>Joint Tests</h3>" + table(["Test", "F", "df<sub>1</sub>", "df<sub>2</sub>", "p"], rows)
            fit_text = ""
            if r2:
                est, lo, hi = pooled_r2(r2, n)
                out += f"<p>R&sup2; = <b>{f(est)}</b>, 95% CI [{f(lo)}, {f(hi)}]</p>"
                fit_text = f", R&sup2; = {f(est)}"
            out += note("Joint tests: pooled Wald tests (D1; Li, Raghunathan &amp; Rubin, 1991)." + (" R&sup2; is pooled after Fisher's z transformation (Harel, 2009)." if r2 else ""))
            if plain:
                pe, ps = plain[2][0], np.sqrt(np.diag(plain[3][0]))
                kept = len(data[[y] + xs].dropna())
                out += f"<h3>Compared With Complete Cases Only (n = {kept})</h3>" + table(
                    ["Term", "Imputed: estimate (SE)", "Complete cases: estimate (SE)"],
                    [[escape(name), f"{f(a)} ({f(b)})", f"{f(c)} ({f(d)})"] for name, a, b, c, d in zip(names, t["estimate"], t["se"], pe, ps)])
            coef = "; ".join(f"{escape(name)}: <i>b</i> = {f(q['estimate'])}, <i>SE</i> = {f(q['se'])}, <i>t</i>({q['df']:.1f}) = {f(q['t'])}, {p(q['p'])}"
                             for name, (_i, q) in list(zip(names, t.iterrows()))[1:7])
            F, k, v, pv = overall
            used = ", ".join(([("predictive mean matching" if method == "pmm" else "Bayesian linear regression") + " for numeric variables"] if chains else [])
                             + (["logistic regression for categorical variables"] if any(missing[c].any() for c in categorical) else []))
            out += self.build_apa_writeup("Text", {"text": (
                f"Missing values ({incomplete / n * 100:.1f}% of the {n} cases were incomplete) were handled with multiple imputation by chained equations "
                f"({m} imputations, {self.imp_iter.value()} iterations; {used}). Estimates of the {title.lower()} "
                f"regression of {escape(y)} were combined with Rubin's rules. The predictors were {'' if pv < .05 else 'not '}jointly significant, "
                f"<i>F</i>({k}, {v:.1f}) = {f(F)}, {p(pv)}{fit_text}. {coef}.")})

        rows = []
        for c in data.columns:
            k = int(missing[c].sum())
            how = "–" if not k else "logistic regression" if c in categorical else "predictive mean matching" if method == "pmm" else "Bayesian regression"
            row = [escape(c), k, f"{k / n * 100:.1f}%", how]
            if c in chains:
                filled = np.concatenate([d.loc[missing[c], c].to_numpy(float) for d in done])
                seen = data[c].dropna().astype(float)
                row += [f"{f(seen.mean())} ({f(seen.std())})", f"{f(filled.mean())} ({f(filled.std())})"]
            else:
                row += ["–", "–"]
            rows.append(row)
        overview = "<h2>Missing Values</h2>" + table(["Variable", "Missing", "%", "Imputed with", "Observed: mean (SD)", "Imputed: mean (SD)"], rows)
        patterns = missing.loc[:, missing.any()]
        counts = patterns.value_counts()
        overview += "<h3>Patterns</h3>" + table(
            [""] + [escape(c) for c in patterns.columns] + ["Cases"],
            [[f"{i + 1}"] + ["missing" if v else "✓" for v in np.atleast_1d(key)] + [int(k)] for i, (key, k) in enumerate(counts.head(15).items())])
        if len(counts) > 15:
            overview += note(f"The 15 most common of {len(counts)} patterns.")
        overview += note("Imputed values may differ from the observed ones when values are missing at random; a large difference is a reason to look closer, not an error.")

        page = ResultPage(self.imp_tabs, "Imputation")
        if fitted:
            page.add("Results", out)
            page.add("Missing Values", self.get_apa_css() + overview)
        else:
            page.add("Missing Values", out + overview + "<p>Use <b>Save Imputed Data</b> to analyse the completed data sets elsewhere.</p>")
        if MATPLOTLIB_AVAILABLE and chains:
            shown = list(chains)[:MAX_CHARTS]
            page.add("Trace Plot", self.make_zoomable_chart(self._trace_chart(chains, shown)))
            page.add("Observed & Imputed", self.make_zoomable_chart(self._imputed_chart(data, done, shown)))

    @staticmethod
    def _grid(count):
        cols = min(count, 3)
        rows = -(-count // cols)
        fig = Figure(figsize=(9, 3.2 * rows + .4))
        axes = [fig.add_subplot(rows, cols, i + 1) for i in range(count)]
        for ax in axes:
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.tick_params(labelsize=8)
        fig.set_layout_engine("tight", pad=1.5)
        return fig, axes

    def _trace_chart(self, chains, shown):
        fig, axes = self._grid(len(shown))
        for ax, c in zip(axes, shown):
            ax.plot(np.arange(1, len(chains[c]) + 1), chains[c], linewidth=.8, alpha=.6)
            ax.set_title(c, fontsize=10, fontweight="bold")
            ax.set_xlabel("Iteration", fontsize=9)
            ax.set_ylabel("Mean of imputed values", fontsize=9)
            ax.xaxis.get_major_locator().set_params(integer=True)
        return fig

    def _imputed_chart(self, data, done, shown):
        fig, axes = self._grid(len(shown))
        for ax, c in zip(axes, shown):
            gone = data[c].isna()
            seen = data.loc[~gone, c].astype(float)
            filled = np.concatenate([d.loc[gone, c].to_numpy(float) for d in done])
            edges = np.histogram_bin_edges(np.concatenate([seen, filled]), bins=min(15, max(5, seen.nunique())))
            ax.hist(seen, bins=edges, density=True, color="#94A3B8", alpha=.7, label="Observed")
            ax.hist(filled, bins=edges, density=True, histtype="step", color="#B85450", linewidth=1.8, label="Imputed")
            ax.set_title(c, fontsize=10, fontweight="bold")
            ax.set_ylabel("Density", fontsize=9)
            ax.legend(fontsize=8)
        return fig

    def save_imputed(self):
        if self._imputed is None:
            return
        done, cols, rows = self._imputed
        if self.df is None or not set(rows) <= set(self.df.index) or not set(cols) <= set(self.df.columns):
            QMessageBox.warning(self, "Data Changed", "The data changed after the imputation. Run it again before saving.")
            return
        path = self._ask_save_path("Save Imputed Data", [("CSV — comma separated", ".csv"), ("Excel Workbook", ".xlsx")], "imputed_data.csv")
        if not path:
            return
        base = self.df.loc[rows]
        parts = []
        for i, d in enumerate([None] + done):
            part = base.copy()
            if d is not None:
                for c in cols:
                    part[c] = d[c].to_numpy()
            part.insert(0, ".id", np.arange(1, len(part) + 1))
            part.insert(0, ".imp", i)
            parts.append(part)
        long = pd.concat(parts, ignore_index=True)
        try:
            if path.lower().endswith(".xlsx"):
                long.to_excel(path, index=False, engine="openpyxl")
            else:
                long.to_csv(path, index=False, encoding="utf-8-sig")
        except (OSError, ValueError) as e:
            QMessageBox.critical(self, "Could Not Save", str(e))
            return
        self.statusBar().showMessage(f"Saved {len(done)} imputed data sets and the original to {os.path.basename(path)}.", 8000)
