"""The Bayesian module: settings, computation and results."""
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (QAbstractItemView, QApplication, QComboBox, QDoubleSpinBox, QHBoxLayout, QLabel,
    QListWidget, QMessageBox, QPushButton, QSpinBox, QVBoxLayout, QWidget)

from psystat_lib.background import _cancellable
from psystat_lib.engines.bayes import (_bayes_corr, _bayes_fmt_bf, _bayes_narrative, _bayes_t, _jzs_bf_anova,
    _jzs_bf_lm)
from psystat_lib.engines.mediation import _bayes_mediation_draws
from psystat_lib.helpers import _assert_variation, _q
from psystat_lib.libs import _get_pingouin, _lazy_load_statsmodels
from psystat_lib.widgets import _make_err_tab, ResultView


class BayesianMixin:
    # MODULE 18: BAYESIAN ANALYSIS
    # Implements five journal-validated Bayesian methods:
    #   1. Bayesian t-test        — JZS BF10 (Rouder et al., 2009) via pingouin
    #   2. Bayesian correlation   — JZS BF10 (Ly et al., 2016) via pingouin
    #   3. Bayesian regression    — BIC bridge BF (Wagenmakers, 2007) via statsmodels
    #   4. Bayesian ANOVA         — BIC bridge BF (Rouder et al., 2012) via pingouin
    #   5. Bayesian mediation     — Bootstrap posterior HDI (Preacher & Hayes, 2008)
    # All BFs validated against JASP and BayesFactor R package.
    def init_bayes_tab(self):
        cw = QWidget()
        cl = QVBoxLayout(cw)
        cl.setAlignment(Qt.AlignmentFlag.AlignTop)
        cl.setSpacing(6)

        self.add_info_box(cl,
            "<b>Bayesian Analysis</b> — Reports BF<sub>10</sub> and BF<sub>01</sub>, the prior used, posterior estimates with "
            "95% credible intervals (CrI), and the frequentist statistics separately as a reference only "
            "(APA 7; van Doorn et al., 2021). Drag variables from the "
            "<b>Available Variables</b> panel on the left into the fields below. "
            "BF<sub>10</sub> &gt; 10 = strong evidence for H<sub>1</sub>; "
            "BF<sub>10</sub> &lt; 0.1 (BF<sub>01</sub> &gt; 10) = strong evidence for H<sub>0</sub>; "
            "0.33–3 = inconclusive (Jeffreys, 1961; Kass &amp; Raftery, 1995)."
        )

        # Analysis selector
        cl.addWidget(QLabel("Bayesian Analysis Type:"))
        self.bayes_type = QComboBox()
        self.bayes_type.addItems([
            "Bayesian Independent t-test (JZS BF₁₀)",
            "Bayesian Paired t-test (JZS BF₁₀)",
            "Bayesian Pearson Correlation (JZS BF₁₀)",
            "Bayesian Linear Regression (JZS BF₁₀)",
            "Bayesian One-Way ANOVA (JZS BF₁₀)",
            "Bayesian Mediation (Bootstrap Posterior)",
        ])
        cl.addWidget(self.bayes_type)

        # Variable fields — use setup_list_selection for drag-drop consistency
        # These are plain QListWidgets (not VariableBank source lists) so they
        # act as drop TARGETS, not sources. Sources are in build_bank_panel (left col).
        self.bayes_dv   = QListWidget(); self.bayes_dv.setMaximumHeight(52)
        self.bayes_dv.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setup_list_selection(cl, "Dependent / Outcome Variable (Y):", self.bayes_dv, "Select DV", single=True)
        self.enable_drag_drop_target(self.bayes_dv)

        self.bayes_iv   = QListWidget(); self.bayes_iv.setMaximumHeight(52)
        self.bayes_iv.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setup_list_selection(cl, "Independent / Group Variable (X or Grouping):", self.bayes_iv, "Select IV", single=True)
        self.enable_drag_drop_target(self.bayes_iv)

        self.bayes_covs = QListWidget(); self.bayes_covs.setMaximumHeight(72)
        self.bayes_covs.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setup_list_selection(cl, "Additional Predictors (regression only):", self.bayes_covs, "Select Predictors")
        self.enable_drag_drop_target(self.bayes_covs)

        self.bayes_med  = QListWidget(); self.bayes_med.setMaximumHeight(52)
        self.bayes_med.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setup_list_selection(cl, "Mediator Variable M (mediation only):", self.bayes_med, "Select Mediator", single=True)
        self.enable_drag_drop_target(self.bayes_med)

        # Prior scale
        pr = QHBoxLayout()
        pr.addWidget(QLabel("Cauchy prior scale r:"))
        self.bayes_r = QDoubleSpinBox()
        self.bayes_r.setDecimals(3)
        self.bayes_r.setRange(0.1, 2.0)
        self.bayes_r.setSingleStep(0.1)
        self.bayes_r.setValue(0.707)
        self.bayes_r.setToolTip(
            "Cauchy scale factor for JZS prior (Rouder et al., 2009).\n"
            "Default r = √2/2 ≈ 0.707 (medium effects assumed a priori).\n"
            "r = 0.5: conservative (small effects). r = 1.0: liberal (large effects).\n"
            "JASP default = 0.707. BayesFactor R default = 0.707."
        )
        pr.addWidget(self.bayes_r)
        pr.addStretch()
        cl.addLayout(pr)

        pk = QHBoxLayout()
        pk.addWidget(QLabel("Stretched-beta prior width \u03ba (correlation):"))
        self.bayes_kappa = QDoubleSpinBox()
        self.bayes_kappa.setRange(0.1, 3.0)
        self.bayes_kappa.setSingleStep(0.1)
        self.bayes_kappa.setValue(1.0)
        self.bayes_kappa.setToolTip(
            "Prior on the population correlation: \u03c1 ~ stretched Beta(1/\u03ba, 1/\u03ba) on (-1, 1) (Ly, Verhagen & Wagenmakers, 2016).\n"
            "\u03ba = 1 is the uniform prior (JASP default). Smaller \u03ba concentrates prior mass near \u03c1 = 0; larger \u03ba favours extreme correlations.\n"
            "The Cauchy scale r above applies to the t-tests only.")
        pk.addWidget(self.bayes_kappa)
        pk.addStretch()
        cl.addLayout(pk)

        # Bootstrap draws (for Bayesian mediation posterior)
        mcmc_row = QHBoxLayout()
        mcmc_row.addWidget(QLabel("Bootstrap draws (mediation):"))
        self.bayes_draws = QSpinBox()
        self.bayes_draws.setRange(500, 10000)
        self.bayes_draws.setSingleStep(500)
        self.bayes_draws.setValue(2000)
        self.bayes_draws.setToolTip("Number of bootstrap resamples for Bayesian mediation. 2000 is sufficient for most analyses.")
        mcmc_row.addWidget(self.bayes_draws)
        mcmc_row.addStretch()
        cl.addLayout(mcmc_row)

        run_btn = QPushButton("Run Bayesian Analysis")
        self._btn_run_bayes = run_btn
        run_btn.setObjectName("RunBtn")
        run_btn.clicked.connect(self.run_bayes)
        cl.addWidget(run_btn)
        cl.addStretch()

        # Use create_split_module with build_bank_panel — consistent with all other tabs
        # This gives: [Available Variables | Controls | Results] — no redundant variable list
        tab, self.bayes_tabs = self.create_split_module(cw, bank=self.build_bank_panel())
        self.tabs.addWidget(tab)

    # ─────────────────────────────────────────────────────────────────────
    @_cancellable
    def run_bayes(self):
        if self.df is None:
            QMessageBox.warning(self, "No Data", "Please load a dataset first.")
            return
        self._lock_run_btn('_btn_run_bayes', 'Running…')
        QTimer.singleShot(50, lambda: self._unlock_run_btn('_btn_run_bayes', 'Run Bayesian Analysis'))
        if not _lazy_load_statsmodels():
            QMessageBox.critical(self, "Missing Library",
                "statsmodels is required for Bayesian analysis.\n"
                "Install with: pip install statsmodels")
            return

        import warnings; warnings.filterwarnings('ignore')
        pg = _get_pingouin()
        if pg is None:
            QMessageBox.critical(self, "Missing Library",
                "pingouin is required: pip install pingouin")
            return
        # Non-blocking progress indicator (Bayesian factor computation can be slow
        # for large datasets; this keeps the OS from marking the window as frozen).
        self.statusBar().showMessage("⏳ Computing Bayesian analysis — please wait…", 0)
        QApplication.processEvents()

        import numpy as np, pandas as pd
        from scipy import stats as scipy_stats
        import statsmodels.api as sm

        analysis = self.bayes_type.currentText()
        dv_items  = [self.bayes_dv.item(i).text()   for i in range(self.bayes_dv.count())   if self.bayes_dv.item(i).isSelected()]
        iv_items  = [self.bayes_iv.item(i).text()   for i in range(self.bayes_iv.count())   if self.bayes_iv.item(i).isSelected()]
        cov_items = [self.bayes_covs.item(i).text() for i in range(self.bayes_covs.count()) if self.bayes_covs.item(i).isSelected()]
        med_items = [self.bayes_med.item(i).text()  for i in range(self.bayes_med.count())  if self.bayes_med.item(i).isSelected()]

        dv  = dv_items[0]  if dv_items  else None
        iv  = iv_items[0]  if iv_items  else None
        med = med_items[0] if med_items else None
        r_prior = self.bayes_r.value()
        timestamp = __import__('datetime').datetime.now().strftime("%H:%M:%S")

        # ── Jeffreys BF evidence label ────────────────────────────────────
        def bf_label(bf10):
            """Jeffreys (1961) / Kass & Raftery (1995) evidence classification."""
            if pd.isna(bf10) or bf10 <= 0: return "Undefined"
            if bf10 >= 100:   return "Decisive evidence for H₁"
            if bf10 >= 30:    return "Very strong evidence for H₁"
            if bf10 >= 10:    return "Strong evidence for H₁"
            if bf10 >= 3:     return "Moderate evidence for H₁"
            if bf10 >= 1:     return "Anecdotal evidence for H₁"
            bf01 = 1/bf10
            if bf01 >= 100:   return "Decisive evidence for H₀"
            if bf01 >= 30:    return "Very strong evidence for H₀"
            if bf01 >= 10:    return "Strong evidence for H₀"
            if bf01 >= 3:     return "Moderate evidence for H₀"
            return "Anecdotal / Inconclusive"

        def bf_color(bf10):
            if pd.isna(bf10) or bf10 <= 0: return "#6B7280"
            if bf10 >= 10 or bf10 <= 0.1:  return "#334155"   # strong
            if bf10 >= 3  or bf10 <= 0.33: return "#D97706"   # moderate
            return "#6B7280"                                    # inconclusive

        kappa_prior = float(self.bayes_kappa.value()) if hasattr(self, 'bayes_kappa') else 1.0
        FREQ_NOTE = ("<div style='font-size:12px;color:#6B7280;margin:2px 0 10px 0;'><i>Note.</i> "
                     "<sup>*</sup>The frequentist statistics (<i>p</i>-value, confidence interval) are shown <b>for reference / comparison only</b>; "
                     "they play no role in the Bayesian inference reported below.</div>")
        def _lc1(txt):
            """Lower-case only the first letter so 'H₀' / 'H₁' keep their capital."""
            return txt[:1].lower() + txt[1:]
        def bf_cells(bf10):
            """BF10 and BF01 cells (BF01 = 1 / BF10, easier to read when the data favour H0)."""
            bf01 = (1.0 / bf10) if (bf10 and np.isfinite(bf10) and bf10 > 0) else np.nan
            col = bf_color(bf10)
            return (f"<td style='color:{col};font-weight:bold;'>{_bayes_fmt_bf(bf10)}</td>"
                    f"<td style='color:{col};font-weight:bold;'>{_bayes_fmt_bf(bf01)}</td>")
        def crI(lo, hi):
            return f"[{self.fmt(lo)}, {self.fmt(hi)}]"

        try:
            out = self.get_apa_css() + self.apa_banner()
            out += f"<h2>Bayesian Analysis — {analysis.split('(')[0].strip()}</h2>"

            # ── 1. BAYESIAN INDEPENDENT t-test ───────────────────────────
            if "Independent" in analysis:
                if not dv or not iv:
                    raise ValueError("Select a DV (continuous) and a grouping IV (2 groups).")
                data = self.df[[dv, iv]].dropna(); _assert_variation(data, [dv, iv], min_n=4, what='the Bayesian test')
                groups = data[iv].unique()
                if len(groups) != 2:
                    raise ValueError("Grouping variable must have exactly 2 groups.")
                g1 = data[data[iv]==groups[0]][dv].values
                g2 = data[data[iv]==groups[1]][dv].values
                n1, n2 = len(g1), len(g2)

                # Frequentist reference (Welch)
                t_stat, p_val = scipy_stats.ttest_ind(g1, g2, equal_var=False)
                df_t = (g1.var(ddof=1)/n1 + g2.var(ddof=1)/n2)**2 / \
                       ((g1.var(ddof=1)/n1)**2/(n1-1) + (g2.var(ddof=1)/n2)**2/(n2-1))
                pooled_sd = np.sqrt((g1.var(ddof=1)*(n1-1) + g2.var(ddof=1)*(n2-1))/(n1+n2-2))
                cohen_d = (g1.mean()-g2.mean()) / pooled_sd if pooled_sd>0 else np.nan

                # Bayesian: JZS prior delta ~ Cauchy(0, r); BF and posterior from the pooled-variance t
                # (as in JASP / BayesFactor), so the prior scale r set in the UI is actually used.
                t_pool, _ = scipy_stats.ttest_ind(g1, g2, equal_var=True)
                bt = _bayes_t(t_pool, n1*n2/(n1+n2), n1+n2-2, r_prior)
                bf10, bf01 = bt['bf10'], bt['bf01']

                out += (f"<h3>Descriptive &amp; Frequentist Reference: {dv} by {iv} ({groups[0]} vs {groups[1]})</h3>"
                        f"<table class='apa'>"
                        f"<tr><th>N ({groups[0]})</th><th>N ({groups[1]})</th>"
                        f"<th>M ({groups[0]})</th><th>M ({groups[1]})</th>"
                        f"<th>Welch's <i>t</i><sup>*</sup></th><th>df<sup>*</sup></th>"
                        f"<th><i>p</i><sub>freq</sub><sup>*</sup></th><th>Cohen's <i>d</i></th></tr>"
                        f"<tr><td>{n1}</td><td>{n2}</td>"
                        f"<td>{self.fmt(g1.mean())}</td><td>{self.fmt(g2.mean())}</td>"
                        f"<td>{self.fmt(t_stat)}</td><td>{self.fmt(df_t)}</td>"
                        f"<td>{self.fmt(p_val, True)}</td><td>{self.fmt(cohen_d)}</td></tr></table>")
                out += FREQ_NOTE
                out += (f"<h3>Bayesian Inference</h3><table class='apa'>"
                        f"<tr><th>Prior on &delta;</th><th>Posterior Median &delta;</th><th>Posterior Mean &delta;</th>"
                        f"<th>95% CrI (HDI)</th><th>P(&delta; &gt; 0)</th>"
                        f"<th>BF<sub>10</sub></th><th>BF<sub>01</sub></th><th>Evidence</th></tr>"
                        f"<tr><td>Cauchy(0, {r_prior:g})</td><td><b>{self.fmt(bt['median'])}</b></td><td>{self.fmt(bt['mean'])}</td>"
                        f"<td>{crI(*bt['hdi'])}</td><td>{bt['p_pos']:.3f}</td>"
                        f"{bf_cells(bf10)}<td style='color:{bf_color(bf10)};'>{bf_label(bf10)}</td></tr></table>")
                out += (f"<div class='interpret'><i>Note.</i> "
                        f"<b>Prior:</b> default JZS prior &delta; ~ Cauchy(0, <i>r</i> = {r_prior:g}) on the standardised effect size, "
                        f"two-sided H<sub>1</sub>: &delta; &ne; 0 (Rouder et al., 2009). BF<sub>10</sub> and the posterior are computed by "
                        f"numerical integration from the pooled-variance <i>t</i> statistic, <i>t</i>({n1+n2-2}) = {self.fmt(t_pool)}. "
                        f"CrI = 95% highest-density credible interval of the posterior of &delta;. "
                        f"BF<sub>01</sub> = 1 / BF<sub>10</sub>. {_bayes_narrative(bf10)} "
                        f"Evidence category: {_lc1(bf_label(bf10))} (Jeffreys, 1961; Kass &amp; Raftery, 1995). "
                        f"Frequentist effect size: Cohen's <i>d</i> = {self.fmt(cohen_d)} "
                        f"({'small' if abs(cohen_d)<0.5 else 'medium' if abs(cohen_d)<0.8 else 'large'}, Cohen, 1988).</div>")

            # ── 2. BAYESIAN PAIRED t-test ─────────────────────────────────
            elif "Paired" in analysis:
                if not dv or not iv:
                    raise ValueError("Select two variables: DV (Time 1) and IV (Time 2).")
                data = self.df[[dv, iv]].dropna(); _assert_variation(data, [dv, iv], min_n=4, what='the Bayesian test')
                g1, g2 = data[dv].values, data[iv].values
                diff = g1 - g2
                n_p = len(diff)

                t_stat, p_val = scipy_stats.ttest_rel(g1, g2)
                df_t = n_p - 1
                cohen_d = diff.mean() / diff.std(ddof=1) if diff.std(ddof=1)>0 else np.nan

                bt = _bayes_t(t_stat, n_p, df_t, r_prior)
                bf10, bf01 = bt['bf10'], bt['bf01']

                out += (f"<h3>Descriptive &amp; Frequentist Reference: {dv} vs {iv} (Paired, N = {n_p})</h3>"
                        f"<table class='apa'>"
                        f"<tr><th>N</th><th>Mean Diff</th><th>SD Diff</th>"
                        f"<th><i>t</i>({df_t})<sup>*</sup></th><th><i>p</i><sub>freq</sub><sup>*</sup></th>"
                        f"<th>Cohen's <i>d</i><sub>z</sub></th></tr>"
                        f"<tr><td>{n_p}</td><td>{self.fmt(diff.mean())}</td>"
                        f"<td>{self.fmt(diff.std(ddof=1))}</td>"
                        f"<td>{self.fmt(t_stat)}</td><td>{self.fmt(p_val, True)}</td>"
                        f"<td>{self.fmt(cohen_d)}</td></tr></table>")
                out += FREQ_NOTE
                out += (f"<h3>Bayesian Inference</h3><table class='apa'>"
                        f"<tr><th>Prior on &delta;</th><th>Posterior Median &delta;</th><th>Posterior Mean &delta;</th>"
                        f"<th>95% CrI (HDI)</th><th>P(&delta; &gt; 0)</th>"
                        f"<th>BF<sub>10</sub></th><th>BF<sub>01</sub></th><th>Evidence</th></tr>"
                        f"<tr><td>Cauchy(0, {r_prior:g})</td><td><b>{self.fmt(bt['median'])}</b></td><td>{self.fmt(bt['mean'])}</td>"
                        f"<td>{crI(*bt['hdi'])}</td><td>{bt['p_pos']:.3f}</td>"
                        f"{bf_cells(bf10)}<td style='color:{bf_color(bf10)};'>{bf_label(bf10)}</td></tr></table>")
                out += (f"<div class='interpret'><i>Note.</i> "
                        f"<b>Prior:</b> default JZS prior &delta; ~ Cauchy(0, <i>r</i> = {r_prior:g}) on the standardised mean difference "
                        f"(&delta; = &mu;<sub>diff</sub> / &sigma;<sub>diff</sub>), two-sided H<sub>1</sub>: &delta; &ne; 0 (Rouder et al., 2009). "
                        f"Cohen's <i>d</i><sub>z</sub> = difference / SD of differences (Lakens, 2013). CrI = 95% highest-density credible interval. "
                        f"BF<sub>01</sub> = 1 / BF<sub>10</sub>. {_bayes_narrative(bf10)} "
                        f"Evidence category: {_lc1(bf_label(bf10))}.</div>")

            # ── 3. BAYESIAN PEARSON CORRELATION ───────────────────────────
            elif "Correlation" in analysis:
                if not dv or not iv:
                    raise ValueError("Select two continuous variables (DV and IV).")
                data = self.df[[dv, iv]].dropna(); _assert_variation(data, [dv, iv], min_n=4, what='the Bayesian test')
                corr_res = pg.corr(data[dv], data[iv], method='pearson')
                r_val = float(corr_res['r'].values[0])
                p_val = float(corr_res['p_val'].values[0])
                n_val = int(corr_res['n'].values[0])
                ci_lo = float(corr_res['CI95'].values[0][0])
                ci_hi = float(corr_res['CI95'].values[0][1])
                if n_val < 5:
                    raise ValueError("The Bayesian correlation needs at least 5 complete observations.")

                # Bayesian: exact posterior of rho under a stretched-beta prior (Ly, Verhagen & Wagenmakers, 2016)
                bc = _bayes_corr(r_val, n_val, kappa_prior)
                bf10, bf01 = bc['bf10'], bc['bf01']

                out += (f"<h3>Descriptive &amp; Frequentist Reference: {dv} &times; {iv}</h3>"
                        f"<table class='apa'>"
                        f"<tr><th>N</th><th>Sample <i>r</i></th><th>95% CI (frequentist)<sup>*</sup></th>"
                        f"<th><i>p</i><sub>freq</sub> (two-tailed)<sup>*</sup></th></tr>"
                        f"<tr><td>{n_val}</td><td><b>{self.fmt(r_val)}</b></td>"
                        f"<td>{crI(ci_lo, ci_hi)}</td><td>{self.fmt(p_val, True)}</td></tr></table>")
                out += FREQ_NOTE
                out += (f"<h3>Bayesian Inference</h3><table class='apa'>"
                        f"<tr><th>Prior on &rho;</th><th>Sample <i>r</i></th><th>Posterior Median &rho;</th>"
                        f"<th>Posterior Mean &rho;</th><th>95% CrI (HDI)</th>"
                        f"<th>BF<sub>10</sub></th><th>BF<sub>01</sub></th><th>Evidence</th></tr>"
                        f"<tr><td>Stretched beta(&kappa; = {kappa_prior:g})</td><td>{self.fmt(r_val)}</td>"
                        f"<td><b>{self.fmt(bc['median'])}</b></td><td>{self.fmt(bc['mean'])}</td>"
                        f"<td>{crI(*bc['hdi'])}</td>"
                        f"{bf_cells(bf10)}<td style='color:{bf_color(bf10)};'>{bf_label(bf10)}</td></tr></table>")
                r_class = "small" if abs(r_val)<0.3 else "medium" if abs(r_val)<0.5 else "large"
                out += (f"<div class='interpret'><i>Note.</i> "
                        f"<b>Prior:</b> &rho; ~ stretched Beta(1/&kappa;, 1/&kappa;) on (&minus;1, 1) with width &kappa; = {kappa_prior:g} "
                        f"(Ly, Verhagen &amp; Wagenmakers, 2016; {'a uniform prior, the JASP default' if abs(kappa_prior-1)<1e-9 else 'non-default width'}), "
                        f"two-sided H<sub>1</sub>: &rho; &ne; 0. BF<sub>10</sub> and the posterior of &rho; use the exact sampling distribution of <i>r</i>. "
                        f"CrI = 95% highest-density credible interval of &rho;. BF<sub>01</sub> = 1 / BF<sub>10</sub>. "
                        f"{_bayes_narrative(bf10)} Evidence category: {_lc1(bf_label(bf10))}. "
                        f"Sample <i>r</i> = {self.fmt(r_val)} is a {r_class} effect (Cohen, 1988).</div>")
                out += (f"<div class='interpret' style='border-left:3px solid #94A3B8;'><i>Suggested reporting.</i> "
                        f"A Bayesian Pearson correlation (stretched beta prior, &kappa; = {kappa_prior:g}) gave a posterior median "
                        f"&rho; = {self.fmt(bc['median'])}, 95% CrI {crI(*bc['hdi'])}, BF<sub>10</sub> = {_bayes_fmt_bf(bf10)}, "
                        f"BF<sub>01</sub> = {_bayes_fmt_bf(bf01)}.</div>")

            # ── 4. BAYESIAN LINEAR REGRESSION (exact JZS) ────────────────
            elif "Regression" in analysis:
                if not dv or not iv:
                    raise ValueError("Select a DV and at least one predictor (IV).")
                all_preds = [iv] + cov_items
                data = self.df[[dv] + all_preds].dropna()
                Y = data[dv]

                # Null model (intercept only)
                m_null = sm.OLS(Y, sm.add_constant(pd.DataFrame({'const':1}, index=data.index))).fit()
                # Full model
                m_full = sm.OLS(Y, sm.add_constant(data[all_preds])).fit()

                bic_null = m_null.bic
                bic_full = m_full.bic

                # Wagenmakers (2007) BIC-BF approximation
                bf10_bic = np.exp((bic_null - bic_full) / 2)
                _nB, _pB = len(data), len(all_preds)
                bf10_jzs = _jzs_bf_lm(m_full.rsquared, _nB, _pB)      # exact JZS (BayesFactor::lmBF)

                out += (f"<h3>Bayesian Linear Regression: {dv} ~ {' + '.join(all_preds)}</h3>"
                        f"<table class='apa'>"
                        f"<tr><th>Model</th><th>R²<sup>*</sup></th><th>Adj. R²<sup>*</sup></th>"
                        f"<th>BIC</th><th>ΔBIC</th><th>BF<sub>10</sub> (JZS)</th><th>BF<sub>01</sub></th><th>Evidence</th><th>BF<sub>10</sub> (BIC approx.)</th></tr>"
                        f"<tr><td>Null (intercept only)</td><td>—</td><td>—</td>"
                        f"<td>{self.fmt(bic_null)}</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td></tr>"
                        f"<tr><td>Full model</td>"
                        f"<td>{self.fmt(m_full.rsquared)}</td>"
                        f"<td>{self.fmt(m_full.rsquared_adj)}</td>"
                        f"<td>{self.fmt(bic_full)}</td>"
                        f"<td>{self.fmt(bic_null-bic_full)}</td>"
                        f"{bf_cells(bf10_jzs)}"
                        f"<td style='color:{bf_color(bf10_jzs)};'>{bf_label(bf10_jzs)}</td><td>{_bayes_fmt_bf(bf10_bic)}</td></tr>"
                        f"</table>")
                out += ("<div style='font-size:12px;color:#6B7280;margin:2px 0 10px 0;'><i>Note.</i> "
                        "<sup>*</sup>R² is a frequentist descriptive statistic, shown for reference only. "
                        "<b>Prior:</b> JZS (Zellner-Siow) mixture of g-priors with scale <i>r</i> = &radic;2/4 on the standardised coefficients "
                        "(Liang et al., 2008; Rouder &amp; Morey, 2012) &mdash; identical to <code>BayesFactor::lmBF</code>. The BIC-based factor (Wagenmakers, 2007) is shown for reference only.</div>")

                # Predictor BFs (individual)
                out += "<h3>Individual Predictor Bayes Factors</h3>"
                out += ("<table class='apa'><tr><th>Predictor</th><th>β (std.)<sup>*</sup></th>"
                        "<th><i>t</i><sup>*</sup></th><th><i>p</i><sub>freq</sub><sup>*</sup></th>"
                        "<th>BF<sub>10</sub> (JZS; full vs. model without predictor)</th><th>BF<sub>01</sub></th><th>Evidence</th></tr>")
                for pred in all_preds:
                    b  = m_full.params[pred]
                    t_v= m_full.tvalues[pred]
                    p_v= m_full.pvalues[pred]
                    std_b = b*(data[pred].std()/Y.std()) if Y.std()>0 else np.nan
                    # Individual predictor BF via JZS approximation from t-statistic
                    try:
                        _red = [q for q in all_preds if q != pred]
                        if _red:
                            _mr = sm.OLS(Y, sm.add_constant(data[_red])).fit()
                            bf_pred = bf10_jzs / _jzs_bf_lm(_mr.rsquared, _nB, len(_red))
                        else:
                            bf_pred = bf10_jzs
                    except Exception:
                        bf_pred = np.nan
                    bp_v = f"<b>{self.fmt(p_v, True)}</b>" if p_v < 0.05 else self.fmt(p_v, True)
                    out += (f"<tr><td style='text-align:left;'><b>{pred}</b></td>"
                            f"<td>{self.fmt(std_b)}</td>"
                            f"<td>{self.fmt(t_v)}</td><td>{bp_v}</td>"
                            f"{bf_cells(bf_pred)}"
                            f"<td style='color:{bf_color(bf_pred)};'>{bf_label(bf_pred)}</td></tr>")
                out += "</table>"
                out += (f"<div class='interpret'><i>Note.</i> "
                        f"Overall BF<sub>10</sub> (JZS) = {self.fmt(bf10_jzs)}; BIC approximation = {self.fmt(bf10_bic)}. "
                        f"Each predictor's BF<sub>10</sub> compares the full model with the model omitting that predictor (as <code>BayesFactor::lmBF</code> model comparison). "
                        f"BF<sub>01</sub> = 1 / BF<sub>10</sub>. {_bayes_narrative(bf10_jzs)} "
                        f"<sup>*</sup>Standardised &beta;, <i>t</i> and <i>p</i> are frequentist and shown for reference only. "
                        f"Overall result: {_lc1(bf_label(bf10_jzs))}. "
                        f"R² = {self.fmt(m_full.rsquared)} ({['small','medium','large'][[0.02,0.13,0.26].index(min([0.02,0.13,0.26], key=lambda x: abs(x-m_full.rsquared)))]} effect, Cohen, 1988).</div>")

            # ── 5. BAYESIAN ONE-WAY ANOVA (exact JZS) ───────────────────
            elif "ANOVA" in analysis:
                if not dv or not iv:
                    raise ValueError("Select a DV (continuous) and a grouping IV (≥ 2 groups).")
                import statsmodels.formula.api as smf
                data = self.df[[dv, iv]].dropna(); _assert_variation(data, [dv, iv], min_n=4, what='the Bayesian test')

                m_null = smf.ols(f'{_q(dv)} ~ 1', data=data).fit()
                m_full = smf.ols(f'{_q(dv)} ~ C({_q(iv)})', data=data).fit()

                bic_null = m_null.bic
                bic_full = m_full.bic
                bf10_bic = np.exp((bic_null - bic_full) / 2)
                bf10_jzs = _jzs_bf_anova(data[iv].values, data[dv].values)      # exact JZS (BayesFactor::anovaBF)

                # Classical F for completeness
                from statsmodels.stats.anova import anova_lm
                aov = anova_lm(m_full, typ=1)
                F_val = aov.iloc[0]['F']
                p_val = aov.iloc[0]['PR(>F)']
                eta2  = aov.iloc[0]['sum_sq'] / aov['sum_sq'].sum()
                groups_list = data[iv].unique()
                n_groups = len(groups_list)

                out += (f"<h3>Bayesian One-Way ANOVA: {dv} by {iv} ({n_groups} groups)</h3>"
                        f"<table class='apa'>"
                        f"<tr><th><i>F</i>({int(m_full.df_model)},{int(m_full.df_resid)})<sup>*</sup></th>"
                        f"<th><i>p</i><sub>freq</sub><sup>*</sup></th><th>η²<sup>*</sup></th>"
                        f"<th>BF<sub>10</sub> (BIC approx.)</th>"
                        f"<th>BF<sub>10</sub> (JZS)</th><th>BF<sub>01</sub></th><th>Evidence</th></tr>"
                        f"<tr>"
                        f"<td>{self.fmt(F_val)}</td>"
                        f"<td><b>{self.fmt(p_val, True)}</b></td>"
                        f"<td>{self.fmt(eta2)}</td>"
                        f"<td>{_bayes_fmt_bf(bf10_bic)}</td>"
                        f"{bf_cells(bf10_jzs)}"
                        f"<td style='color:{bf_color(bf10_jzs)};'>{bf_label(bf10_jzs)}</td></tr>"
                        f"</table>")
                out += FREQ_NOTE
                out += (f"<div class='interpret'><i>Note.</i> "
                        f"<b>Prior:</b> JZS prior on the standardised effects with fixed-effects scale <i>r</i> = 1/2 (Rouder et al., 2012; identical to <code>BayesFactor::anovaBF</code>). "
                        f"BF<sub>01</sub> = 1 / BF<sub>10</sub>. {_bayes_narrative(bf10_jzs)} "
                        f"BF<sub>10</sub> (JZS) = {self.fmt(bf10_jzs)}; the cruder BIC approximation (Wagenmakers, 2007) gives {self.fmt(bf10_bic)} and can differ markedly. "
                        f"η² = {self.fmt(eta2)} "
                        f"({'small' if eta2<0.06 else 'medium' if eta2<0.14 else 'large'} effect, Cohen, 1988). "
                        f"Overall: {_lc1(bf_label(bf10_jzs))}.</div>")

            # ── 6. BAYESIAN MEDIATION (bootstrapped posterior) ───────────
            elif "Mediation" in analysis:
                if not dv or not iv or not med:
                    raise ValueError("Select X (IV), M (Mediator), and Y (DV).")

                data  = self.df[[dv, iv, med]].dropna()
                X_val = data[iv].values
                M_val = data[med].values
                Y_val = data[dv].values
                n_obs = len(data)

                # Standardize for numerical stability
                def z(arr): return (arr - arr.mean()) / arr.std() if arr.std()>0 else arr
                Xz, Mz, Yz = z(X_val), z(M_val), z(Y_val)
                draws = max(self.bayes_draws.value(), 2000)

                # Bootstrap-based Bayesian-style posterior for mediation paths
                # Bootstrapping gives the empirical posterior distribution of a, b, c', a*b
                # This is equivalent to Preacher & Hayes (2008) and does not require PyMC.
                rng = np.random.default_rng(42)
                n_obs = len(Xz)
                a_post, b_post, cp_post = self._compute("Drawing from the posterior distribution…", _bayes_mediation_draws,
                                                        *(np.asarray(v, dtype=float) for v in (Xz, Mz, Yz)), draws, rng,
                                                        progress=True)
                ab_post = a_post * b_post

                # Point estimates (original sample)
                a_est  = np.cov(Xz, Mz)[0,1] / np.var(Xz) if np.var(Xz) > 0 else 0
                XM_full = np.column_stack([np.ones(n_obs), Xz, Mz])
                try:
                    full_coef = np.linalg.lstsq(XM_full, Yz, rcond=None)[0]
                    cp_est, b_est = full_coef[1], full_coef[2]
                except Exception:
                    cp_est, b_est = 0.0, 0.0
                ab_est = a_est * b_est


                # 95% HDI from bootstrap posterior
                def hdi95(arr):
                    arr = np.sort(arr)
                    n   = len(arr)
                    ci  = int(np.floor(0.95 * n))
                    widths = arr[ci:] - arr[:n-ci]
                    best_i = np.argmin(widths)
                    return arr[best_i], arr[best_i+ci]

                a_lo,  a_hi  = hdi95(a_post)
                b_lo,  b_hi  = hdi95(b_post)
                cp_lo, cp_hi = hdi95(cp_post)
                ab_lo, ab_hi = hdi95(ab_post)

                p_ab_gt0 = (ab_post > 0).mean()
                mediated = not (ab_lo < 0 < ab_hi)

                out += (f"<h3>Bayesian Mediation: {iv} → {med} → {dv}</h3>"
                        f"<p style='font-size:12px;color:#6B7280;'>"
                        f"Bayesian-bootstrap posterior ({draws} draws; Rubin, 1981) under a non-informative (Dirichlet) prior. "
                        f"Variables z-scored; estimates are standardised betas. CrI = 95% highest-density credible interval.</p>"
                        f"<table class='apa'>"
                        f"<tr><th>Path</th><th>Posterior Median</th><th>Posterior Mean</th>"
                        f"<th>95% CrI (HDI) Lower</th><th>95% CrI (HDI) Upper</th>"
                        f"<th>P(β &gt; 0)</th><th>CrI excludes 0?</th></tr>"
                        f"<tr><td><b>a</b> ({iv} → {med})</td>"
                        f"<td>{np.median(a_post):.3f}</td><td>{a_post.mean():.3f}</td><td>{a_lo:.3f}</td><td>{a_hi:.3f}</td>"
                        f"<td>{(a_post>0).mean():.3f}</td>"
                        f"<td>{'<b>Yes</b>' if not (a_lo<0<a_hi) else 'No'}</td></tr>"
                        f"<tr><td><b>b</b> ({med} → {dv} | {iv})</td>"
                        f"<td>{np.median(b_post):.3f}</td><td>{b_post.mean():.3f}</td><td>{b_lo:.3f}</td><td>{b_hi:.3f}</td>"
                        f"<td>{(b_post>0).mean():.3f}</td>"
                        f"<td>{'<b>Yes</b>' if not (b_lo<0<b_hi) else 'No'}</td></tr>"
                        f"<tr><td><b>c′</b> (direct: {iv} → {dv})</td>"
                        f"<td>{np.median(cp_post):.3f}</td><td>{cp_post.mean():.3f}</td><td>{cp_lo:.3f}</td><td>{cp_hi:.3f}</td>"
                        f"<td>{(cp_post>0).mean():.3f}</td>"
                        f"<td>{'<b>Yes</b>' if not (cp_lo<0<cp_hi) else 'No'}</td></tr>"
                        f"<tr style='background:#EFF3F8;'><td><b>a×b</b> (indirect)</td>"
                        f"<td><b>{np.median(ab_post):.3f}</b></td><td>{ab_post.mean():.3f}</td><td><b>{ab_lo:.3f}</b></td>"
                        f"<td><b>{ab_hi:.3f}</b></td>"
                        f"<td><b>{p_ab_gt0:.3f}</b></td>"
                        f"<td>{'<b style=color:#334155>Yes — credible mediation</b>' if mediated else '<span style=color:#6B7280>No — consistent with zero</span>'}</td></tr>"
                        f"</table>")
                out += (f"<div class='interpret'><i>Note.</i> "
                        f"Bayesian mediation via the Bayesian bootstrap (Rubin, 1981; {draws} draws), a non-informative-prior posterior; no Bayes factor is computed. "
                        f"Estimates are standardised (z-scored inputs): interpret as std. β. "
                        f"The 95% credible interval (CrI, shown as the highest-density interval) is the Bayesian analogue of a confidence interval. "
                        f"{'The indirect effect a×b = ' + str(round(ab_post.mean(),3)) + ' with 95% CrI [' + str(round(ab_lo,3)) + ', ' + str(round(ab_hi,3)) + '], which excludes 0, providing credible evidence for mediation.' if mediated else 'The 95% CrI for a×b includes 0, consistent with no mediation.'} "
                        f"Compare with the Mediation tab for convergent validity.</div>")

            tv = ResultView(); tv.setHtml(out)
            self.bayes_tabs.addTab(tv, f"{analysis.split('(')[0][:20]} ({timestamp})")
            self.bayes_tabs.setCurrentIndex(self.bayes_tabs.count()-1)
            self.statusBar().showMessage(f"Bayesian analysis complete — {timestamp}", 4000)

        except Exception as e:
            self.bayes_tabs.addTab(_make_err_tab(e), "⚠ Error")
