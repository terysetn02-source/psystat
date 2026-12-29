"""The Mixed Models module: settings, computation and results."""
import numpy as np
import pandas as pd
from html import escape
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QFormLayout, QGroupBox, QListWidget, QMessageBox, QPushButton,
    QVBoxLayout, QWidget)
from scipy import stats as sps

from psystat_lib.background import _cancellable
from psystat_lib.engines.design import build_design
from psystat_lib.engines.mixed import fit_lmm
from psystat_lib.helpers import _assert_variation
from psystat_lib.libs import Figure, MATPLOTLIB_AVAILABLE
from psystat_lib.ui.html import box, note, table, warn
from psystat_lib.ui.result_page import ResultPage
from psystat_lib.widgets import _make_err_tab

ROW, OCCASION = "_row_", "Time"
MAX_LEVELS = 20


class MixedMixin:
    def init_mixed_tab(self):
        cw = QWidget()
        cl = QVBoxLayout(cw)
        cl.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.add_info_box(cl, (
            "<b>Mixed Models (multilevel, longitudinal):</b> Linear regression for observations that belong together: repeated "
            "measurements of the same person, pupils in classes, employees in teams. Everyone with at least one measurement counts, "
            "so missing occasions do not remove a person from the analysis."))

        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.mix_layout = QComboBox()
        self.mix_layout.addItems(["Long: one row per observation", "Wide: repeated measurements in columns"])
        self.mix_layout.setToolTip("Long: the outcome is one column and a grouping variable (person, class) repeats over rows.\n"
                                   "Wide: each row is a person and every occasion has its own column, as in Pre, Post, Follow-up.")
        form.addRow("My data are:", self.mix_layout)
        cl.addLayout(form)

        self._mix_long = QWidget()
        lf = QFormLayout(self._mix_long)
        lf.setContentsMargins(0, 0, 0, 0)
        lf.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.mix_y, self.mix_group = QComboBox(), QComboBox()
        self.enable_drag_drop_combo(self.mix_y)
        self.enable_drag_drop_combo(self.mix_group)
        lf.addRow("Dependent Variable (Y):", self.mix_y)
        lf.addRow("Grouping variable (person, class, ...):", self.mix_group)
        cl.addWidget(self._mix_long)

        def variable_list(layout, label, title, height=120):
            w = QListWidget()
            w.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
            w.setMinimumHeight(90)
            w.setMaximumHeight(height)
            self.setup_list_selection(layout, label, w, title)
            return w
        self._mix_wide_box = QWidget()
        wl = QVBoxLayout(self._mix_wide_box)
        wl.setContentsMargins(0, 0, 0, 0)
        self.mix_wide = variable_list(wl, "Repeated measurements, in order of time:", "Repeated Measurements")
        wf = QFormLayout()
        wf.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.mix_time = QComboBox()
        self.mix_time.addItems(["Categories (compare occasions)", "Number 0, 1, 2, ... (straight line)"])
        wf.addRow("Time as:", self.mix_time)
        wl.addLayout(wf)
        self.mix_time_slope = QCheckBox("Random slope of time")
        self.mix_time_slope.setEnabled(False)
        self.mix_time_slope.setToolTip("Lets every person change at an own pace. Available when time is a number, with at least three occasions.")
        wl.addWidget(self.mix_time_slope)
        cl.addWidget(self._mix_wide_box)

        self.mix_fixed = variable_list(cl, "Predictors (fixed effects):", "Predictors", 150)
        self._mix_slope_box = QWidget()
        sl = QVBoxLayout(self._mix_slope_box)
        sl.setContentsMargins(0, 0, 0, 0)
        self.mix_slopes = variable_list(sl, "Random slopes (optional; also select them as predictors):", "Random Slopes", 100)
        cl.addWidget(self._mix_slope_box)

        opt = QGroupBox("Options")
        of = QFormLayout(opt)
        of.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.mix_inter = QComboBox()
        self.mix_inter.addItems(["None", "All two-way interactions", "All two- and three-way interactions"])
        of.addRow("Interactions:", self.mix_inter)
        self.mix_method = QComboBox()
        self.mix_method.addItems(["REML (recommended)", "ML (to compare models with different predictors)"])
        of.addRow("Estimation:", self.mix_method)
        self.mix_centre = QCheckBox("Centre numeric predictors at their mean")
        self.mix_centre.setToolTip("The intercept and the main effects in an interaction then describe an average case.")
        of.addRow("", self.mix_centre)
        cl.addWidget(opt)

        self._btn_run_mix = QPushButton("▶ Run Mixed Model")
        self._btn_run_mix.setStyleSheet("margin-top: 10px;")
        self._btn_run_mix.clicked.connect(self.run_mixed)
        cl.addWidget(self._btn_run_mix)
        cl.addStretch()

        def match(_index=None):
            wide = self.mix_layout.currentIndex() == 1
            self._mix_long.setVisible(not wide)
            self._mix_slope_box.setVisible(not wide)
            self._mix_wide_box.setVisible(wide)
            self.mix_time_slope.setEnabled(self.mix_time.currentIndex() == 1)
        self.mix_layout.currentIndexChanged.connect(match)
        self.mix_time.currentIndexChanged.connect(match)
        match()
        tab, self.mix_tabs = self.create_split_module(cw, bank=self.build_bank_panel())
        self.tabs.addWidget(tab)

    def _is_categorical(self, name):
        """Text, or marked as Nominal under Variable Info."""
        return not pd.api.types.is_numeric_dtype(self.df[name]) or self.var_scales.get(name) == "Nominal"

    def _mixed_data(self):
        """The settings as (long data, outcome, group, predictors, slopes, occasions), or None after a warning."""
        def stop(text):
            QMessageBox.warning(self, "Missing Variables", text)
        fixed = [i.text() for i in self.mix_fixed.selectedItems()]
        if self.mix_layout.currentIndex() == 0:
            y, group = self.mix_y.currentText(), self.mix_group.currentText()
            slopes = [i.text() for i in self.mix_slopes.selectedItems()]
            if not y or not group:
                return stop("Please select the dependent variable and the grouping variable.")
            if y == group or y in fixed or group in fixed or {y, group} & set(slopes):
                return stop("The dependent variable, the grouping variable and the predictors must be different variables.")
            return self.df[list(dict.fromkeys([y, group] + fixed + slopes))].copy(), y, group, fixed, slopes, None
        order = {c: k for k, c in enumerate(self.df.columns)}
        occasions = sorted((i.text() for i in self.mix_wide.selectedItems()), key=lambda c: order.get(c, 0))
        if len(occasions) < 2:
            return stop("Please select at least two repeated measurements.")
        if set(occasions) & set(fixed):
            return stop("A repeated measurement cannot be a predictor at the same time.")
        time = OCCASION if OCCASION not in fixed else "Occasion"
        d = self.df[occasions + fixed].copy()
        d[ROW] = np.arange(len(d))
        long = d.melt(id_vars=[ROW] + fixed, value_vars=occasions, var_name=time, value_name="Score")
        if self.mix_time.currentIndex() == 1:
            long[time] = long[time].map({c: k for k, c in enumerate(occasions)}).astype(float)
            slopes = [time] if self.mix_time_slope.isChecked() else []
        else:
            long[time] = pd.Categorical(long[time], categories=occasions)
            slopes = []
        return long, "Score", ROW, [time] + fixed, slopes, (time, occasions)

    @_cancellable
    def run_mixed(self):
        if self.df is None:
            return
        setup = self._mixed_data()
        if setup is None:
            return
        data, y, group, fixed, slopes, wide = setup
        try:
            self.statusBar().showMessage("Fitting the mixed model…", 0)
            total = len(data)
            data = data.dropna()
            _assert_variation(data, [y] + fixed + slopes, min_n=len(fixed) + 5, what="the mixed model")
            time = wide[0] if wide else None
            categorical = [c for c in fixed if (isinstance(data[c].dtype, pd.CategoricalDtype) if c == time else self._is_categorical(c))]
            for c in categorical:
                if data[c].nunique() > MAX_LEVELS:
                    raise ValueError(f"'{c}' is treated as a category and has {data[c].nunique()} different values. Mark it as Interval or Ratio "
                                     "under Variable Info if it is a number, or choose another variable.")
                if isinstance(data[c].dtype, pd.CategoricalDtype):
                    data[c] = data[c].cat.remove_unused_categories()
            text = [c for c in slopes if c in categorical]
            if text:
                raise ValueError(f"{', '.join(text)}: random slopes need a numeric variable.")
            if wide and slopes and len(wide[1]) < 3:
                raise ValueError("A random slope of time needs at least three occasions.")
            centred = [c for c in fixed if c not in categorical] if self.mix_centre.isChecked() else []
            means = {c: float(data[c].mean()) for c in centred}
            for c in centred:
                data[c] = data[c].astype(float) - means[c]
            X, names, terms = build_design(data, fixed, categorical, self.mix_inter.currentIndex() + 1)
            Z = np.column_stack([np.ones(len(data))] + [data[c].to_numpy(float) for c in slopes])
            reml = self.mix_method.currentIndex() == 0
            r = self._compute("Fitting the mixed model…", fit_lmm, data[y].to_numpy(float), X, Z, data[group].to_numpy(), names,
                              ["Intercept"] + slopes, reml, terms)
            self._mixed_page(r, data, y, group, fixed, slopes, wide, categorical, means, total)
        except Exception as e:
            self.mix_tabs.addTab(_make_err_tab(e), "⚠ Error")
        finally:
            self.statusBar().clearMessage()

    def _mixed_page(self, r, data, y, group, fixed, slopes, wide, categorical, means, total):
        f, p = self.fmt, self.apa_p
        unit = "person" if wide else escape(str(group))
        outcome = f"{escape(wide[1][0])} to {escape(wide[1][-1])}" if wide else escape(y)
        sizes = r["sizes"]
        dropped = total - r["n"]
        out = self.get_apa_css() + self.apa_banner() + "<h2>Linear Mixed Model</h2>" + box(
            f"<b>Analysis Note:</b> Dependent variable: <b>{outcome}</b> &nbsp;|&nbsp; Grouping: <b>{unit}</b> &nbsp;|&nbsp; "
            f"<b>{r['n']}</b> observations in <b>{r['groups']}</b> groups ({sizes.min()} to {sizes.max()} per group, mean {sizes.mean():.1f})"
            + (f" &nbsp;|&nbsp; {dropped} observation{'s' if dropped != 1 else ''} left out because of missing values" if dropped else "")
            + f" &nbsp;|&nbsp; Estimation: <b>{'REML' if r['reml'] else 'ML'}</b>"
            + (f"<br>Centred at the mean: {', '.join(f'{escape(c)} ({f(m)})' for c, m in means.items())}" if means else ""))
        if r["singular"]:
            out += warn("<b>Singular fit:</b> a random effect has a variance of (almost) zero, or two random effects are perfectly correlated. "
                        "The data do not support this random part; " + ("leave out a random slope." if slopes else "the groups hardly differ."))
        if r["groups"] < 20:
            out += warn(f"<b>Few groups:</b> {r['groups']}. With fewer than about 20 groups, the random-effect variances are uncertain "
                        "(Maas &amp; Hox, 2005).")

        out += "<h3>Fixed Effects</h3>" + table(["Term", "Estimate", "SE", "df", "t", "p", "95% CI"], [
            [escape(c["term"]), f(c["estimate"]), f(c["se"]), f"{c['df']:.1f}", f(c["t"]), p(c["p"]), f"[{f(c['lower'])}, {f(c['upper'])}]"]
            for c in r["coef"]])
        text = "Degrees of freedom by Satterthwaite's method, as in R's <code>lmerTest</code>."
        if categorical:
            text += " A category in brackets is compared with the first category of that variable."
        if self.mix_inter.currentIndex() and len(fixed) > 1:
            text += " With interactions, a main effect holds where the other variables are 0 or in their first category."
        out += note(text)
        if r["tests"] and (categorical or self.mix_inter.currentIndex()):
            out += "<h3>Tests of the Terms (Type III)</h3>" + table(["Term", "F", "df<sub>1</sub>", "df<sub>2</sub>", "p"], [
                [escape(t["term"]), f(t["F"]), t["df1"], f"{t['df2']:.1f}", p(t["p"])] for t in r["tests"]])
        rows = []
        for k, name in enumerate(r["random_names"]):
            rows.append([f"{unit}: {escape(name)}", f(r["G"][k, k]), f(r["sd"][k])]
                        + ([f(r["corr"][k, j]) if j < k else "" for j in range(len(slopes))] if slopes else []))
        rows.append(["Residual", f(r["sigma"] ** 2), f(r["sigma"])] + [""] * len(slopes))
        out += "<h3>Random Effects</h3>" + table(["Effect", "Variance", "SD"] + ["r with " + escape(n) for n in r["random_names"][:len(slopes)]], rows)
        lrt_p = float(sps.chi2.sf(r["random_lrt"], r["random_df"]))
        out += note(f"Test of the random part against an ordinary regression: &chi;&sup2;({r['random_df']}) = {f(r['random_lrt'])}, {p(lrt_p)}. "
                    "This test is conservative, because a variance cannot be negative.")
        out += "<h3>Model Fit</h3>" + table(["R&sup2; marginal", "R&sup2; conditional"] + (["ICC"] if r["icc"] is not None else [])
                                            + ["Log-likelihood", "AIC", "BIC", "Parameters"],
                                            [[f(r["r2_marginal"]), f(r["r2_conditional"])] + ([f(r["icc"])] if r["icc"] is not None else [])
                                             + [f(r["loglik"]), f(r["aic"]), f(r["bic"]), r["npar"]]])
        out += note("Marginal R&sup2;: variance explained by the predictors. Conditional R&sup2;: by the predictors and the groups together (Nakagawa &amp; "
                    "Schielzeth, 2013; Johnson, 2014)." + (" ICC: share of the variance left by the predictors that lies between groups." if r["icc"] is not None else "")
                    + (" AIC and BIC from REML can only be compared between models with the same predictors; use ML otherwise." if r["reml"] else ""))
        shown = [c for c in r["coef"] if c["term"] != "Intercept"][:6]
        effects = "; ".join(f"{escape(c['term'])}: <i>b</i> = {f(c['estimate'])}, <i>SE</i> = {f(c['se'])}, <i>t</i>({c['df']:.1f}) = {f(c['t'])}, {p(c['p'])}"
                            for c in shown)
        out += self.build_apa_writeup("Text", {"text": (
            f"A linear mixed model with a random intercept{' and random slopes of ' + ', '.join(escape(s) for s in slopes) if slopes else ''} per {unit} "
            f"was fitted by {'restricted ' if r['reml'] else ''}maximum likelihood to {r['n']} observations of {r['groups']} groups. "
            + (f"Fixed effects were {effects}. " if shown else "")
            + f"The model explained {r['r2_marginal'] * 100:.1f}% of the variance through the predictors and {r['r2_conditional'] * 100:.1f}% in total. "
            "Degrees of freedom were approximated with Satterthwaite's method.")})

        page = ResultPage(self.mix_tabs, "Mixed Model")
        page.add("Results", out)
        if MATPLOTLIB_AVAILABLE:
            for title, fig in self._mixed_charts(r, data, y, group, fixed, slopes, wide, categorical, outcome, unit):
                page.add(title, self.make_zoomable_chart(fig), half=True)
        def in_r(c):
            c_ = c if c.isidentifier() else f"`{c}`"
            return f"factor({c_})" if c in categorical and c != (wide or [None])[0] and pd.api.types.is_numeric_dtype(self.df[c]) else c_
        formula = " + ".join(["1"] + [in_r(c) for c in fixed])
        if self.mix_inter.currentIndex() and len(fixed) > 1:
            formula = f"({' + '.join(formula.split(' + ')[1:])})^{self.mix_inter.currentIndex() + 1}"
        inside = " + ".join(["1"] + slopes)
        page.add("Same Model in R", self.get_apa_css() + f"<pre>library(lmerTest)\nfit &lt;- lmer({escape(y)} ~ {escape(formula)} + "
                 f"({escape(inside)} | {'person' if wide else escape(group)}), data = d, REML = {'TRUE' if r['reml'] else 'FALSE'})\n"
                 "summary(fit)\nanova(fit)</pre>" + ("<p>In R, bring the data into long format first, with one row per person and occasion.</p>" if wide else ""), collapsed=True)

    def _mixed_charts(self, r, data, y, group, fixed, slopes, wide, categorical, outcome, unit):
        def axes(title, xlabel, ylabel):
            fig = Figure(figsize=(7, 5))
            ax = fig.add_subplot(111)
            ax.set_title(title, fontsize=11, fontweight="bold")
            ax.set_xlabel(xlabel, fontsize=10)
            ax.set_ylabel(ylabel, fontsize=10)
            ax.grid(True, linestyle="--", alpha=0.25)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            fig.set_layout_engine("tight", pad=1.8)
            return fig, ax
        charts = []
        unescape = outcome.replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
        along = slopes[0] if slopes else next((c for c in fixed if c not in categorical), None)
        if wide and wide[0] in categorical:
            along = wide[0]
        if along is not None:
            shown = pd.unique(data[group])[:60]
            fig, ax = axes(f"Fitted Lines per {unit.capitalize() if wide else unit}" + (" (first 60)" if data[group].nunique() > 60 else ""), along, unescape)
            pos = data[along].cat.codes.to_numpy() if along in categorical else data[along].to_numpy(float)
            values = data[group].to_numpy()
            for g in shown:
                at = np.flatnonzero(values == g)
                at = at[np.argsort(pos[at], kind="stable")]
                ax.plot(pos[at], r["fitted"][at], color="#64748B", alpha=0.45, linewidth=0.9)
            means = pd.Series(data[y].to_numpy(float)).groupby(pos).mean()
            if len(means) <= 12:
                ax.plot(means.index, means.values, color="#B85450", linewidth=2.4, marker="o", label="Observed mean")
                ax.legend(fontsize=9)
            if along in categorical:
                cats = list(data[along].cat.categories)
                ax.set_xticks(range(len(cats)))
                ax.set_xticklabels([str(c) for c in cats], rotation=20 if max(map(len, map(str, cats))) > 12 else 0, ha="right" if max(map(len, map(str, cats))) > 12 else "center")
            charts.append(("Fitted Lines", fig))
        fig, ax = axes("Differences Between Groups\nrandom intercepts, smallest to largest", "Groups in order", "Deviation from the average")
        u = np.sort(r["ranef"][:, 0])
        ax.scatter(range(1, len(u) + 1), u, s=16, color="#334155", alpha=0.7)
        ax.axhline(0, color="#B85450", linestyle="--", linewidth=1.2)
        charts.append(("Random Intercepts", fig))
        fig, ax = axes("Residuals vs. Fitted\nFunnel or curve = assumption in doubt", "Fitted values", "Residuals")
        ax.scatter(r["fitted"], r["residuals"], s=20, color="#334155", alpha=0.5, edgecolor="white", linewidth=0.3)
        ax.axhline(0, color="#B85450", linestyle="--", linewidth=1.2)
        charts.append(("Residuals", fig))
        fig, ax = axes("Normal Q-Q of the Residuals\nPoints near the line = normal", "Theoretical quantiles", "Sample quantiles")
        (q, s), (slope, icpt, _r) = sps.probplot(r["residuals"], dist="norm")
        ax.scatter(q, s, s=20, color="#334155", alpha=0.6, edgecolor="white", linewidth=0.3)
        ax.plot(q, icpt + slope * q, color="#B85450", linestyle="--", linewidth=1.4)
        charts.append(("Q-Q Plot", fig))
        return charts
