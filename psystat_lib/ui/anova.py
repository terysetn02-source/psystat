"""The Anova module: settings, computation and results."""
from datetime import datetime

import numpy as np
import pandas as pd
import scipy.stats as stats
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QFrame, QGroupBox, QLabel, QListWidget,
    QMessageBox, QPushButton, QRadioButton, QScrollArea, QSizePolicy, QStackedWidget, QVBoxLayout, QWidget)

from psystat_lib import libs
from psystat_lib.engines.group_tests import _emm_means, _emm_pairwise_tukey, _games_howell, _tukey_hsd, _welch_anova
from psystat_lib.helpers import _assert_variation, _clean_term, _q, _sorted_levels
from psystat_lib.libs import _get_pingouin, _lazy_load_statsmodels
from psystat_lib.widgets import _make_err_tab, ResultView
from psystat_lib.engines import ranks


class AnovaMixin:
    def init_anova_tab(self):
        cw = QWidget()
        cl = QVBoxLayout(cw)
        cl.setAlignment(Qt.AlignmentFlag.AlignTop)
        
        self.add_info_box(cl, "<b>Analysis of Variance:</b> Test for mean differences across 3 or more groups. Use 'Between-Subjects' when each group is a different set of people; use 'Repeated Measures' when the same people were measured at multiple time points or conditions.")

        # Vertical toggle instead of side-by-side tabs: choosing "Between-Subjects" or
        # "Repeated Measures" switches which configuration panel is shown below, stacked
        # in the same narrow column rather than needing two tab labels to fit side by
        # side -- the window never needs to be widened to read either option.
        design_toggle_box = QGroupBox("Design")
        design_toggle_box.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        design_toggle_layout = QVBoxLayout(design_toggle_box)
        self.anova_design_bw = QRadioButton("Between-Subjects (ANOVA / MANOVA)")
        self.anova_design_rm = QRadioButton("Repeated Measures (RM-ANOVA / Friedman)")
        self.anova_design_bw.setChecked(True)
        design_toggle_layout.addWidget(self.anova_design_bw)
        design_toggle_layout.addWidget(self.anova_design_rm)
        cl.addWidget(design_toggle_box)

        anova_mode_stack = QStackedWidget()

        # --- Between-Subjects (Factorial) ANOVA / MANOVA / Kruskal-Wallis ---
        bw_tab = QWidget()
        bw_cl = QVBoxLayout(bw_tab)
        bw_cl.setAlignment(Qt.AlignmentFlag.AlignTop)
        bw_cl.setContentsMargins(10, 10, 10, 10)

        ag = QGroupBox("Configuration")
        ag.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        agl = QVBoxLayout(ag)
        agl.setSpacing(5)

        self.anova_dv = QListWidget(); self.anova_dv.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.anova_dv.setMinimumHeight(80)
        self.setup_list_selection(agl, "Dependent Variables (Select 1 for ANOVA, >1 for MANOVA):", self.anova_dv, "Dependent Variables")
        
        self.anova_iv = QListWidget(); self.anova_iv.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.anova_iv.setMinimumHeight(80)
        self.setup_list_selection(agl, "Fixed Factors (Categorical):", self.anova_iv, "Fixed Factors")
        
        self.anova_covar = QListWidget(); self.anova_covar.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.anova_covar.setMinimumHeight(80)
        self.setup_list_selection(agl, "Covariates (Optional Metric):", self.anova_covar, "Covariates")
        
        self.anova_interact = QCheckBox("Full Factorial (Include Interaction Effects for Factors)")
        agl.addWidget(self.anova_interact)

        self.anova_kw = QCheckBox("Also run Kruskal-Wallis (non-parametric one-way alternative)")
        self.anova_kw.setToolTip(
            "Kruskal-Wallis H test (Kruskal & Wallis, 1952) is the non-parametric equivalent of one-way ANOVA. "
            "It does not assume normally distributed residuals or equal variances, and works on ranks instead of "
            "raw scores. Use it when Levene's test or the residual normality check flags a violation, or when "
            "your dependent variable is ordinal rather than truly continuous. Only available for a single DV and "
            "a single factor (the classic one-way design)."
        )
        agl.addWidget(self.anova_kw)

        self.anova_show_desc = QCheckBox("Include Descriptive Statistics (Mean, SD, N per group)")
        self.anova_show_desc.setChecked(True)
        agl.addWidget(self.anova_show_desc)
        
        btn = QPushButton("▶ Run Analysis of Variance")
        self._btn_run_anova = btn
        btn.setStyleSheet("margin-top: 10px;")
        btn.clicked.connect(self.run_anova)
        agl.addWidget(btn)
        bw_cl.addWidget(ag)
        bw_cl.addStretch()

        bw_scroll = QScrollArea()
        bw_scroll.setWidgetResizable(True)
        bw_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        bw_scroll.setFrameShape(QFrame.Shape.NoFrame)
        bw_scroll.setWidget(bw_tab)
        anova_mode_stack.addWidget(bw_scroll)

        # --- Repeated Measures: RM-ANOVA (parametric) + Friedman (non-parametric) ---
        rm_tab = QWidget()
        rm_cl = QVBoxLayout(rm_tab)
        rm_cl.setAlignment(Qt.AlignmentFlag.AlignTop)
        rm_cl.setContentsMargins(10, 10, 10, 10)

        self.add_info_box(rm_cl, "<b>Repeated Measures:</b> Select 3 or more columns representing the SAME measure taken at different time points or conditions on the SAME subjects (e.g. Pretest, Midtest, Posttest). For exactly 2 time points, use the Paired T-Test in Compare Means instead.")

        rmg = QGroupBox("Repeated Measures Configuration")
        rmg.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        rmgl = QVBoxLayout(rmg)
        rmgl.setSpacing(5)

        self.rm_vars = QListWidget(); self.rm_vars.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.rm_vars.setMinimumHeight(120)
        self.setup_list_selection(rmgl, "Repeated Measures (select 3+, in time order):", self.rm_vars, "Repeated Measures")

        self.rm_test_type = QComboBox()
        self.rm_test_type.addItems([
            "Repeated-Measures ANOVA (Parametric)",
            "Friedman Test (Non-Parametric)",
            "Both",
        ])
        self.rm_test_type.setToolTip(
            "RM-ANOVA assumes the differences between each pair of conditions have roughly equal variance "
            "(sphericity) -- Mauchly's test and Greenhouse-Geisser / Huynh-Feldt corrections are reported. "
            "Friedman's test (Friedman, 1937) makes no such assumption, working on ranks instead, and is the "
            "safer default with ordinal data, non-normal residuals, or unequal within-subject variances."
        )
        rmgl.addWidget(QLabel("Test:"))
        rmgl.addWidget(self.rm_test_type)

        self.rm_show_desc = QCheckBox("Include Descriptive Statistics (Mean, SD, N per timepoint)")
        self.rm_show_desc.setChecked(True)
        rmgl.addWidget(self.rm_show_desc)

        btn_rm = QPushButton("▶ Run Repeated Measures Test")
        self._btn_run_rm = btn_rm
        btn_rm.setStyleSheet("margin-top: 10px;")
        btn_rm.clicked.connect(self.run_repeated_measures)
        rmgl.addWidget(btn_rm)
        rm_cl.addWidget(rmg)
        rm_cl.addStretch()

        rm_scroll = QScrollArea()
        rm_scroll.setWidgetResizable(True)
        rm_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        rm_scroll.setFrameShape(QFrame.Shape.NoFrame)
        rm_scroll.setWidget(rm_tab)
        anova_mode_stack.addWidget(rm_scroll)

        self.anova_design_bw.toggled.connect(lambda checked: anova_mode_stack.setCurrentIndex(0) if checked else None)
        self.anova_design_rm.toggled.connect(lambda checked: anova_mode_stack.setCurrentIndex(1) if checked else None)

        cl.addWidget(anova_mode_stack)
        

        tab, self.anova_tabs = self.create_split_module(cw, bank=self.build_bank_panel())
        self.tabs.addWidget(tab)

    def run_anova(self):
        self._lock_run_btn('_btn_run_anova', 'Running…')
        QTimer.singleShot(50, lambda: self._unlock_run_btn('_btn_run_anova', '▶ Run Analysis of Variance'))
        if self.df is None: return
        if not _lazy_load_statsmodels():
            QMessageBox.critical(self, "Missing Library",
                "statsmodels is required for ANOVA.\n"
                "Install with: pip install statsmodels")
            return
        dvs = [i.text() for i in self.anova_dv.selectedItems()]
        ivs = [i.text() for i in self.anova_iv.selectedItems()]
        covs = [i.text() for i in self.anova_covar.selectedItems()]
        if not dvs or not ivs: return
        
        try:
            factor_term = " * ".join([f"C({_q(iv)})" for iv in ivs]) if self.anova_interact.isChecked() else " + ".join([f"C({_q(iv)})" for iv in ivs])
            cov_term = " + " + " + ".join(_q(c) for c in covs) if covs else ""
            
            data_sub = self.df[dvs + ivs + covs].dropna()
            _assert_variation(data_sub, dvs + covs, min_n=4, what='the ANOVA')
            out = self.get_apa_css() + self.apa_banner()
            out += self.build_missing_data_note(self.df, dvs + ivs + covs, len(data_sub))
            timestamp = datetime.now().strftime("%H:%M:%S")

            if self.anova_show_desc.isChecked():
                out += self.build_group_descriptives_table(data_sub, dvs, ivs[0])

            if len(dvs) == 1:
                dv = dvs[0]
                # Always use Type III SS with sum (effects) coding — matches SPSS GLM
                # for both balanced and UNBALANCED designs.  Type II was previously used
                # for the main-effects-only case, which can give different main-effect
                # F-values from SPSS when cell sizes differ (unbalanced factorial).
                sum_coded_ivs = [f"C({_q(iv)}, Sum)" for iv in ivs]
                if self.anova_interact.isChecked():
                    factor_term_sc = " * ".join(sum_coded_ivs)
                else:
                    factor_term_sc = " + ".join(sum_coded_ivs)
                cov_term_sc = " + " + " + ".join(_q(c) for c in covs) if covs else ""
                formula = f"{_q(dv)} ~ {factor_term_sc}{cov_term_sc}"
                model = libs.smf.ols(formula, data=data_sub).fit()
                aov = libs.sm.stats.anova_lm(model, typ=3)
                aov = aov.drop("Intercept", errors="ignore")
                ss_type_label = "Type III (SPSS-equivalent)"
                
                if 'Residual' in aov.index:
                    aov['Partial η²'] = aov['sum_sq'] / (aov['sum_sq'] + aov.loc['Residual', 'sum_sq'])
                    aov.loc['Residual', 'Partial η²'] = np.nan
                
                out += f"<h2>ANOVA / ANCOVA Results ({ss_type_label} Sums of Squares)</h2>"
                out += f"<p><b>Dependent Variable Analyzed:</b> {dv}</p>"
                out += "<table class='apa'><tr><th>Source</th><th>Sum of Sq.</th><th>df</th><th>F-value</th><th>p-value</th><th>Partial η²</th></tr>"
                for row in aov.itertuples():
                    source = _clean_term(row.Index).replace(' \u00d7 ', ' &times; ')
                    ss = self.fmt(row.sum_sq)
                    df_v = str(int(round(row.df))) if abs(row.df - round(row.df)) < 1e-9 else self.fmt(row.df)
                    f_v = self.fmt(row.F) if hasattr(row, 'F') and not pd.isna(row.F) else ""
                    p_v = row._4 if hasattr(row, '_4') else np.nan
                    
                    if pd.isna(p_v): p_str = ""
                    elif p_v < 0.05: p_str = f"<span class='sig'>{self.fmt(p_v, True)}</span>"
                    else: p_str = self.fmt(p_v, True)
                    
                    eta = self.fmt(getattr(row, '_5', np.nan)) if hasattr(row, '_5') else ""
                    out += f"<tr><td style='text-align:left;'>{source}</td><td>{ss}</td><td>{df_v}</td><td>{f_v}</td><td>{p_str}</td><td>{eta}</td></tr>"
                
                out += "</table><div class='interpret'><i>Note.</i> <b>Interpretation (Field, 2013):</b> If p &lt; .05, the factor (or interaction) has a significant effect. Partial η² is the effect size (0.01=Small, 0.06=Medium, 0.14=Large).</div>"

                # FIX: first_iv must be defined BEFORE the ANCOVA block below that uses it.
                # It was previously assigned on line ~6650 (after this block), causing Python's
                # scope analysis to treat it as 'local but not yet assigned' → UnboundLocalError.
                first_iv = ivs[0]

                # ── ANCOVA: Adjusted Means + Homogeneity of Regression Slopes ─
                if covs:
                    out += "<h3>ANCOVA: Adjusted Group Means</h3>"
                    out += ("<div style='font-size:12.5px;color:#6B7280;margin:0 0 6px 0;'>"
                            "Estimated marginal (adjusted) means: covariates held at their grand mean"
                            + (", other factors averaged with equal weights" if len(ivs) > 1 else "")
                            + " (identical to R <code>emmeans(model, ~ " + str(first_iv) + ")</code>). Raw means are shown for comparison.</div>")
                    out += "<table class='apa'><tr><th>Group</th><th>N</th><th>Raw Mean</th><th>Adjusted Mean</th><th>SE</th><th>95% CI</th>"
                    for cov in covs:
                        out += f"<th>Covariate ({cov}) Mean</th>"
                    out += "</tr>"
                    try:
                        _emm = {r['level']: r for r in _emm_means(model, data_sub, first_iv, list(ivs), list(covs))}
                        for grp_val, grp_df in data_sub.groupby(first_iv):
                            _e = _emm.get(grp_val)
                            out += (f"<tr><td><b>{grp_val}</b></td><td>{len(grp_df)}</td><td>{self.fmt(grp_df[dv].mean())}</td>"
                                    f"<td>{self.fmt(_e['emmean'] if _e else np.nan)}</td><td>{self.fmt(_e['se'] if _e else np.nan)}</td>"
                                    f"<td>[{self.fmt(_e['lo'] if _e else np.nan)}, {self.fmt(_e['hi'] if _e else np.nan)}]</td>")
                            for cov in covs:
                                out += f"<td>{self.fmt(grp_df[cov].mean())}</td>"
                            out += "</tr>"
                    except Exception as e:
                        out += f"<tr><td colspan='6'>Could not compute adjusted means: {e}</td></tr>"
                    out += "</table>"

                    # Homogeneity of regression slopes test
                    out += "<h3>Homogeneity of Regression Slopes (ANCOVA Assumption)</h3>"
                    try:
                        cov_inter_terms = " + ".join(
                            [f"C({_q(first_iv)}):{_q(cov)}" for cov in covs]
                        )
                        formula_slopes = f"{_q(dv)} ~ C({_q(first_iv)}) + {' + '.join(_q(c) for c in covs)} + {cov_inter_terms}"
                        model_slopes = libs.smf.ols(formula_slopes, data=data_sub).fit()
                        aov_slopes   = libs.sm.stats.anova_lm(model_slopes, typ=3)
                        inter_keys   = [k for k in aov_slopes.index if ':' in k and first_iv in k]
                        if inter_keys:
                            for ik in inter_keys:
                                ik_p = aov_slopes.loc[ik, 'PR(>F)']
                                ik_f = aov_slopes.loc[ik, 'F']
                                ok   = ik_p > 0.05
                                col  = '#334155' if ok else '#B85450'
                                icon = '✅ Assumption met' if ok else '⚠ Assumption violated — slopes differ across groups'
                                out += (f"<div style='background:#F9FAFB;border-left:4px solid {col};"
                                        f"padding:8px 12px;margin:6px 0;font-size:13px;'>"
                                        f"<b>{ik}:</b> F = {self.fmt(ik_f)}, {self.apa_p(ik_p)} "
                                        f"<span style='color:{col};font-weight:bold;'>{icon}</span>"
                                        f"<br><small>A significant interaction means the covariate–DV relationship "
                                        f"differs across groups, violating a key ANCOVA assumption. "
                                        f"Consider stratified analyses or a moderation approach.</small></div>")
                    except Exception as e:
                        out += f"<p style='color:#6B7280;font-size:12px;'>Slopes test error: {e}</p>"
                
                # APA write-up for the first factor's main effect (covers the common one-way case cleanly)
                main_effect_row = None
                for row_idx in aov.index:
                    if _clean_term(row_idx) == str(first_iv):
                        main_effect_row = aov.loc[row_idx]
                        break
                if main_effect_row is not None and 'Residual' in aov.index:
                    out += self.build_apa_writeup("ANOVA", {
                        "dv": dv, "iv_term": first_iv, "covs": covs, "others": ivs[1:],
                        "f_val": main_effect_row.get('F', np.nan),
                        "df1": int(main_effect_row['df']) if not pd.isna(main_effect_row['df']) else "—",
                        "df2": int(aov.loc['Residual', 'df']) if not pd.isna(aov.loc['Residual', 'df']) else "—",
                        "p": main_effect_row.get('PR(>F)', np.nan),
                        "eta2": main_effect_row.get('Partial η²', np.nan),
                    })

                min_group_n = data_sub.groupby(first_iv).size().min() if first_iv in data_sub.columns else len(data_sub)
                out += self.build_sample_size_warning(int(min_group_n), "anova")

                # Levene's test for homogeneity of variance across the first factor's groups
                # -- a standard prerequisite check for ANOVA, alongside the post-hoc tests below.
                try:
                    lev_groups = [g[dv].values for _, g in data_sub.groupby(list(ivs) if len(ivs) > 1 else first_iv) if len(g) > 1]
                    if len(lev_groups) >= 2:
                        levene_stat, levene_p = stats.levene(*lev_groups, center='median')
                        lev_status = "Violated" if levene_p < 0.05 else "Pass"
                        lev_color = "#B85450" if levene_p < 0.05 else "#334155"
                        out += (f"<div style='background:#F8F7F5; border-left:2px solid #C5C2BE; padding:8px 12px; margin:6px 0; font-size:13px;'>"
                                f"<b>Levene's Test for Equality of Variances (Brown-Forsythe, median-centred)</b> (across <i>{' &times; '.join(ivs)}</i> "
                                f"{'cells' if len(ivs) > 1 else 'groups'}): W = {self.fmt(levene_stat)}, {self.apa_p(levene_p)} &mdash; "
                                f"<span style='color:{lev_color};'><b>{lev_status}</b></span> "
                                f"({'variances differ; consider Welch / Games-Howell' if levene_p < 0.05 else 'equal variances assumption holds'}).</div>")
                        welch_note = ""
                        # Welch's heteroscedastic one-way ANOVA (R: oneway.test(var.equal = FALSE)), one-way designs only
                        if len(ivs) == 1 and not covs and len(lev_groups) >= 2:
                            try:
                                _wf, _wdf1, _wdf2, _wp = _welch_anova(lev_groups)
                                welch_note = (
                                    f"<div style='background:#F8F7F5; border-left:2px solid #C5C2BE; "
                                    f"padding:8px 12px; margin:6px 0; font-size:13px;'>"
                                    f"<b>Welch's ANOVA</b> (robust to unequal variances; R <code>oneway.test</code>): "
                                    f"<i>F</i>({_wdf1}, {_wdf2:.2f}) = {self.fmt(_wf)}, {self.apa_p(_wp)}"
                                    + (" &mdash; recommended because Levene's test is violated." if levene_p < 0.05 else ".") + "</div>")
                            except Exception:
                                welch_note = ""
                        if welch_note:
                            out += welch_note
                except Exception:
                    pass

                # Kruskal-Wallis (non-parametric one-way alternative), only meaningful for the
                # classic single-DV, single-factor design -- skipped for MANOVA/factorial designs
                # where there's no single well-defined non-parametric equivalent here.
                if self.anova_kw.isChecked() and len(ivs) == 1 and not covs:
                    try:
                        kw_groups = [g[dv].values for _, g in data_sub.groupby(first_iv) if len(g) > 0]
                        if len(kw_groups) >= 2:
                            kw_stat, kw_p = stats.kruskal(*kw_groups)
                            kw_sig = f"<span class='sig'>{self.apa_p(kw_p)}</span>" if kw_p < 0.05 else self.apa_p(kw_p)
                            out += "<h2>Kruskal-Wallis Test (Non-Parametric)</h2>"
                            out += (
                                f"<p>H({len(kw_groups)-1}) = {self.fmt(kw_stat)}, {kw_sig}</p>"
                                f"<div class='interpret'><i>Note.</i> The Kruskal-Wallis H test (Kruskal &amp; Wallis, 1952) "
                                f"compares the ranked distributions of <i>{dv}</i> across <i>{first_iv}</i> groups without "
                                f"assuming normality or equal variances. A significant result (p &lt; .05) indicates at "
                                f"least one group's distribution differs. Dunn's test below shows which.</div>"
                            )
                            if len(kw_groups) > 2:
                                levels = _sorted_levels(data_sub[first_iv])
                                by_level = {g: data_sub.loc[data_sub[first_iv] == g, dv].to_numpy(dtype=float) for g in levels}
                                out += ("<h3>Dunn's Test (Pairwise Comparisons of Mean Ranks)</h3><table class='apa'><tr><th>Comparison</th>"
                                        "<th>Mean rank 1</th><th>Mean rank 2</th><th>z</th><th>p</th><th>p (Holm)</th></tr>")
                                for g1, g2, m1, m2, z, p, p_holm in ranks.dunn_test(by_level):
                                    holm_txt = f"<span class='sig'>{self.apa_p(p_holm)}</span>" if p_holm < 0.05 else self.apa_p(p_holm)
                                    out += (f"<tr><td style='text-align:left;'>{g1} vs {g2}</td><td>{self.fmt(m1)}</td><td>{self.fmt(m2)}</td>"
                                            f"<td>{self.fmt(z)}</td><td>{self.apa_p(p)}</td><td>{holm_txt}</td></tr>")
                                out += ("</table><div class='interpret'><i>Note.</i> Dunn's (1964) test uses the ranks and the tie correction of the "
                                        "Kruskal-Wallis test. Judge significance by the Holm-adjusted p-value (Holm, 1979)"
                                        + ("" if kw_p < 0.05 else "; the overall test is not significant, so do not interpret single comparisons") + ".</div>")
                    except Exception:
                        pass
                elif self.anova_kw.isChecked():
                    out += ("<p style='color:#6B7280; font-size:13px;'><i>Kruskal-Wallis was requested but skipped: "
                            "it requires exactly one Dependent Variable, one Fixed Factor, and no Covariates.</i></p>")
                
                out += "<h2>Post-Hoc Pairwise Comparisons</h2>"
                post_hoc_run = False
                # Games-Howell when Levene's test is violated (one factor, no covariates), Tukey HSD otherwise
                try:
                    _levene_violated = bool(levene_p < 0.05) if ('levene_p' in locals() and np.isfinite(levene_p)) else False
                except Exception:
                    _levene_violated = False

                for iv in ivs:
                    uniq_groups = data_sub[iv].unique()
                    if len(uniq_groups) > 2:
                        post_hoc_run = True
                        out += f"<h3>Pairwise comparisons for {dv} across {iv}</h3>"
                        if (covs or len(ivs) > 1):
                            try:
                                _rows = _emm_pairwise_tukey(model, data_sub, iv, list(ivs), list(covs))
                                out += ("<div style='font-size:12.5px;color:#6B7280;margin:0 0 6px 0;'>Model-based comparisons of estimated marginal means "
                                        "(equivalent to R <code>emmeans</code> + Tukey adjustment): covariates held at their means, other factors "
                                        "averaged with equal weights, model error term.</div>")
                                out += ("<table class='apa'><tr><th>Group 1</th><th>Group 2</th><th>Mean Diff (Group 2 &minus; Group 1)</th><th>SE</th>"
                                        "<th>t</th><th>p-value (Tukey adj.)</th><th>95% CI [Lower, Upper]</th></tr>")
                                for _r in _rows:
                                    _bp = f"<span class='sig'>{self.fmt(_r['p'], True)}</span>" if _r['p'] < 0.05 else self.fmt(_r['p'], True)
                                    out += (f"<tr><td>{_r['group1']}</td><td>{_r['group2']}</td><td>{self.fmt(_r['diff'])}</td><td>{self.fmt(_r['se'])}</td>"
                                            f"<td>{self.fmt(_r['t'])}</td><td>{_bp}</td><td>[{self.fmt(_r['lo'])}, {self.fmt(_r['hi'])}]</td></tr>")
                                out += "</table>"
                            except Exception as _e:
                                out += f"<p style='color:#B85450;font-size:12px;'>Could not compute model-based comparisons: {_e}</p>"
                            continue
                        if _levene_violated:
                            _gh = _games_howell(data_sub[dv].values, data_sub[iv].values)
                            out += ("<div style='background:#F8F7F5;border-left:2px solid #C5C2BE;"
                                    "padding:6px 12px;margin:6px 0;font-size:12.5px;'>"
                                    "ℹ Levene's test was violated — showing <b>Games-Howell</b> "
                                    "post-hoc comparisons (Welch SE and df per pair; do not assume equal variances).</div>")
                            out += ("<table class='apa'><tr><th>Group 1</th><th>Group 2</th>"
                                    "<th>Mean Diff (Group 2 &minus; Group 1)</th><th>SE</th><th>t</th><th>df</th>"
                                    "<th>p-value (Games-Howell adj.)</th><th>95% CI [Lower, Upper]</th><th>Hedges' g</th></tr>")
                            for _r in _gh:
                                _bp = (f"<span class='sig'>{self.fmt(_r['p'], True)}</span>" if _r['p'] < 0.05 else self.fmt(_r['p'], True))
                                out += (f"<tr><td>{_r['group1']}</td><td>{_r['group2']}</td><td>{self.fmt(_r['diff'])}</td>"
                                        f"<td>{self.fmt(_r['se'])}</td><td>{self.fmt(_r['t'])}</td><td>{self.fmt(_r['df'])}</td>"
                                        f"<td>{_bp}</td><td>[{self.fmt(_r['lo'])}, {self.fmt(_r['hi'])}]</td><td>{self.fmt(_r['hedges_g'])}</td></tr>")
                            out += "</table>"
                            out += ("<div style='font-size:12px;color:#6B7280;margin:4px 0 10px 0;'>"
                                    "<i>Note.</i> Games-Howell (1976) controls the familywise error rate without assuming equal variances or equal "
                                    "group sizes (R: <code>rstatix::games_howell_test</code>).</div>")
                        else:
                            _tk = _tukey_hsd(data_sub[dv].values, data_sub[iv].values)
                            out += ("<table class='apa'><tr><th>Group 1</th><th>Group 2</th>"
                                    "<th>Mean Diff (Group 2 &minus; Group 1)</th><th>SE</th><th>p-value (Tukey adj.)</th>"
                                    "<th>95% CI [Lower, Upper]</th><th>Reject H₀?</th></tr>")
                            for _r in _tk:
                                _sig = _r['p'] < 0.05
                                _bp = (f"<span class='sig'>{self.fmt(_r['p'], True)}</span>" if _sig else self.fmt(_r['p'], True))
                                _reject_str = ("<span style='color:#334155;font-weight:700;'>Yes</span>" if _sig else "No")
                                out += (f"<tr><td>{_r['group1']}</td><td>{_r['group2']}</td><td>{self.fmt(_r['diff'])}</td>"
                                        f"<td>{self.fmt(_r['se'])}</td><td>{_bp}</td><td>[{self.fmt(_r['lo'])}, {self.fmt(_r['hi'])}]</td>"
                                        f"<td>{_reject_str}</td></tr>")
                            out += "</table>"
                            out += ("<div style='font-size:12px;color:#6B7280;margin:4px 0 10px 0;'>"
                                    "<i>Note.</i> Tukey HSD (Tukey-Kramer for unequal group sizes) controls the familywise error rate across all "
                                    "pairwise comparisons (R: <code>TukeyHSD(aov(...))</code>). CI excludes 0 when H₀ is rejected.</div>")
                if not post_hoc_run:
                    out += ("<p style='color:#6B7280;'><i>No post-hoc tests run — "
                            "no factor had more than 2 distinct groups.</i></p>")

                tv = ResultView(); tv.setHtml(out)
                self.anova_tabs.addTab(tv, f"ANOVA ({timestamp})")

                # ── ANOVA reproducible syntax tab ──────────────────────────────
                _anova_ivs_r   = " * ".join(f"`{v}`" for v in ivs)
                _anova_covs_r  = (" + " + " + ".join(f"`{v}`" for v in covs)) if covs else ""
                _anova_dv_r    = f"`{dv}`"
                _anova_ivs_py  = '", "'.join(ivs)
                _anova_formula = f"{dv} ~ {' + '.join(ivs + covs)}"
                _syn_anova_html = self.get_apa_css() + self.apa_banner() + (
                    "<h2>Reproducible Syntax</h2>"
                    "<p style='font-size:13px;'>Replace <code>your_data</code> with your actual data frame name.</p>"
                    "<h3>R (ez package — recommended for ANOVA)</h3>"
                    "<pre style='background:#F3F4F6; border:1px solid #D1D5DB; border-radius:6px; "
                    "padding:14px; font-size:13px; font-family:Consolas,Menlo,'DejaVu Sans Mono',monospace; white-space:pre-wrap;'>"
                    f"library(ez)\n\n"
                    f"# Add a participant ID column if not already present\nyour_data$ID &lt;- 1:nrow(your_data)\n\n"
                    f"# Between-subjects ANOVA\nezANOVA(\n"
                    f"  data   = your_data,\n"
                    f"  dv     = {repr(dv)},\n"
                    f"  wid    = ID,\n"
                    f"  between = c({', '.join(repr(v) for v in ivs)})"
                    + (f",\n  covariate = c({', '.join(repr(v) for v in covs)})" if covs else "")
                    + f",\n  detailed = TRUE,  # shows SS, MSE, partial eta-squared\n  type = 3         # Type III SS (matches SPSS default)\n)\n"
                    + (f"\n# Post-hoc pairwise comparisons\nTukeyHSD(aov({dv} ~ {_anova_ivs_r}, data = your_data))\n" if len(ivs) == 1 else "")
                    + "</pre>"
                    "<h3>Python (pingouin — simplest)</h3>"
                    "<pre style='background:#F3F4F6; border:1px solid #D1D5DB; border-radius:6px; "
                    "padding:14px; font-size:13px; font-family:Consolas,Menlo,'DejaVu Sans Mono',monospace; white-space:pre-wrap;'>"
                    f"import pingouin as pg\n\n"
                    f"# Between-subjects ANOVA\nresult = pg.anova(\n"
                    f"  data    = your_data,\n"
                    f"  dv      = '{dv}',\n"
                    f"  between = ['{_anova_ivs_py}'],\n"
                    + (f"  covariate = {covs},\n" if covs else "")
                    + f"  detailed= True\n"
                    f")\nprint(result)\n\n"
                    + (f"# Post-hoc (Tukey)\npost_hoc = pg.pairwise_tukey(data=your_data, dv='{dv}', between='{ivs[0]}')\nprint(post_hoc)\n" if len(ivs) == 1 else "")
                    + "</pre>"
                    "<div class='interpret'><i>Note.</i> Type III Sums of Squares is used throughout PsyStat (matching SPSS defaults). "
                    "Specify <code>type = 3</code> in R to match.</div>"
                )
                _syn_anova_tv = ResultView(); _syn_anova_tv.setHtml(_syn_anova_html)
                self.anova_tabs.addTab(_syn_anova_tv, f"Syntax ({timestamp})")

                # Raincloud plot is hard-coded to trigger alongside One-Way ANOVA
                # (single factor, no covariates, no interaction needed for a clean group comparison).
                if len(ivs) == 1 and not covs:
                    try:
                        group_dict = {str(k): v[dv].values for k, v in data_sub.groupby(first_iv)}
                        rc_widget = self.build_raincloud_plot(group_dict, dv, title=f"{dv} by {first_iv}")
                        if rc_widget is not None:
                            self.anova_tabs.addTab(rc_widget, f"Raincloud ({timestamp})")
                    except Exception:
                        pass
            
            else:
                dv_str = " + ".join(_q(d) for d in dvs)
                formula = f"{dv_str} ~ {factor_term}{cov_term}"
                manova = libs.MANOVA.from_formula(formula, data=data_sub)
                res = manova.mv_test()
                
                out += "<h2>MANOVA Results (Multivariate Tests)</h2>"
                out += f"<p><b>Dependent Variables Analyzed:</b> {', '.join(dvs)}</p>"
                out += "<table class='apa'><tr><th>Effect</th><th>Statistic</th><th>Value</th><th>F-value</th><th>Num DF</th><th>Den DF</th><th>p-value</th></tr>"
                for effect in res.results:
                    if effect == 'Intercept': continue
                    stats_df = res.results[effect]['stat']
                    for stat_name in ['Wilks\' lambda', 'Pillai\'s trace']:
                        if stat_name in stats_df.index:
                            row = stats_df.loc[stat_name]
                            val = self.fmt(row['Value'])
                            f_v = self.fmt(row['F Value'])
                            ndf = self.fmt(row['Num DF'])
                            ddf = self.fmt(row['Den DF'])
                            p_v = row['Pr > F']
                            
                            p_str = "" if pd.isna(p_v) else (f"<span class='sig'>{self.fmt(p_v, True)}</span>" if p_v<0.05 else self.fmt(p_v, True))
                            out += f"<tr><td style='text-align:left;'><b>{_clean_term(effect)}</b></td><td style='text-align:left;'>{stat_name}</td><td>{val}</td><td>{f_v}</td><td>{ndf}</td><td>{ddf}</td><td>{p_str}</td></tr>"
                
                out += "</table><div class='interpret'><i>Note.</i> <b>Interpretation (Hair et al., 2010):</b> MANOVA tests whether mean differences among groups on a combination of DVs are likely to have occurred by chance. A significant Wilks' Lambda or Pillai's Trace (p < .05) indicates the groups differ significantly on the combined dependent variables.</div>"
                
                out += "<h2>Univariate Post-Hoc Pairwise Comparisons (Tukey HSD)</h2>"
                post_hoc_run = False
                for curr_dv in dvs:
                    for curr_iv in ivs:
                        if len(data_sub[curr_iv].unique()) > 2:
                            post_hoc_run = True
                            out += f"<h3>Dependent Variable: {curr_dv} across {curr_iv} groups</h3>"
                            out += ("<table class='apa'><tr><th>Group 1</th><th>Group 2</th><th>Mean Diff (Group 2 &minus; Group 1)</th>"
                                    "<th>SE</th><th>p-value (Tukey adj.)</th><th>95% CI [Lower, Upper]</th></tr>")
                            for _r in _tukey_hsd(data_sub[curr_dv].values, data_sub[curr_iv].values):
                                _bp = (f"<span class='sig'>{self.fmt(_r['p'], True)}</span>" if _r['p'] < 0.05 else self.fmt(_r['p'], True))
                                out += (f"<tr><td>{_r['group1']}</td><td>{_r['group2']}</td><td>{self.fmt(_r['diff'])}</td><td>{self.fmt(_r['se'])}</td>"
                                        f"<td>{_bp}</td><td>[{self.fmt(_r['lo'])}, {self.fmt(_r['hi'])}]</td></tr>")
                            out += "</table>"
                if not post_hoc_run:
                    out += "<p style='color:#6B7280;'><i>No post-hoc tests run because no categorical factor had more than 2 distinct groups.</i></p>"

                tv = ResultView(); tv.setHtml(out)
                self.anova_tabs.addTab(tv, f"MANOVA ({timestamp})")

            self.anova_tabs.setCurrentIndex(self.anova_tabs.count() - 1)
        except Exception as e:
            self.anova_tabs.addTab(_make_err_tab(e), "⚠ Error")

    def run_repeated_measures(self):
        self._lock_run_btn('_btn_run_rm', 'Running…')
        QTimer.singleShot(50, lambda: self._unlock_run_btn('_btn_run_rm', '▶ Run Repeated Measures Test'))
        """
        Runs Repeated-Measures ANOVA (parametric) and/or the Friedman test
        (non-parametric) on 3+ repeated-measure columns (e.g. Pretest/Midtest/
        Posttest) belonging to the same subjects. The app stores data wide (one
        column per timepoint), but statsmodels' AnovaRM requires long format
        (subject id, condition, value), so the wide selection is melted first.
        """
        if self.df is None: return
        if not _lazy_load_statsmodels():
            QMessageBox.critical(self, "Missing Library",
                "statsmodels is required for repeated measures analysis.\n"
                "Install with: pip install statsmodels")
            return
        measures = [i.text() for i in self.rm_vars.selectedItems()]
        if len(measures) < 3:
            QMessageBox.warning(self, "Select Variables", "Please select at least 3 repeated-measure columns (use the Paired T-Test in Compare Means for exactly 2 time points).")
            return

        try:
            data = self.df[measures].dropna().reset_index(drop=True)
            _assert_variation(data, measures, min_n=3, what='the repeated-measures ANOVA')
            timestamp = datetime.now().strftime("%H:%M:%S")
            out = self.get_apa_css() + self.apa_banner() + f"<h2>Repeated Measures: {' → '.join(measures)}</h2>"
            out += self.build_missing_data_note(self.df, measures, len(data))
            out += self.build_sample_size_warning(len(data), "anova")

            if self.rm_show_desc.isChecked():
                out += self.build_repeated_measures_descriptives_table(data, measures)

            if len(data) < 3:
                raise ValueError("Not enough complete cases (need at least 3 subjects with no missing data across all selected measures).")

            # Long-format reshape: one row per (subject, condition) pair, as required
            # by statsmodels.stats.anova.AnovaRM (Hsu, 1994 framework).
            data_long = data.copy()
            data_long['_subject_id'] = data_long.index
            long_df = pd.melt(data_long, id_vars=['_subject_id'], value_vars=measures,
                               var_name='_condition', value_name='_value')

            run_type = self.rm_test_type.currentText()
            run_parametric = "ANOVA" in run_type or run_type == "Both"
            run_friedman = "Friedman" in run_type or run_type == "Both"

            if run_parametric:
                try:
                    pg = _get_pingouin()      # lazy-loaded; PINGOUIN_AVAILABLE is None until this is called
                    if libs.PINGOUIN_AVAILABLE:
                        # pingouin.rm_anova provides Mauchly's W, Greenhouse-Geisser ε,
                        # Huynh-Feldt ε, and corrected p-values — matching SPSS GLM output.
                        pg_result = pg.rm_anova(
                            data=long_df, dv='_value',
                            within='_condition', subject='_subject_id',
                            detailed=True, correction=True
                        )
                        row0 = pg_result.iloc[0]
                        # pingouin >= 0.6 renamed its columns (p-unc -> p_unc, W-spher -> W_spher, ...) and returns the
                        # degrees of freedom as 'DF' (effect row, error row); older versions used ddof1 / ddof2.
                        # Accept both so the sphericity test works whichever version is installed.
                        def _pgc(*names, _row=row0):
                            for _n in names:
                                if _n in _row.index and pd.notna(_row[_n]):
                                    try:
                                        return float(_row[_n])
                                    except (TypeError, ValueError):
                                        pass
                            return None
                        f_val = _pgc('F')
                        df1   = _pgc('ddof1', 'DF')
                        df2   = _pgc('ddof2')
                        if df2 is None and len(pg_result) > 1 and 'DF' in pg_result.columns:
                            df2 = float(pg_result.iloc[1]['DF'])
                        p_val = _pgc('p-unc', 'p_unc')

                        # Sphericity diagnostics
                        p_spher   = _pgc('p-spher', 'p_spher')
                        has_spher = p_spher is not None
                        w_spher   = _pgc('W-spher', 'W_spher')
                        eps_gg    = _pgc('eps')
                        p_gg      = _pgc('p-GG-corr', 'p_GG_corr')

                        out += "<h2>Repeated-Measures ANOVA</h2>"
                        out += ("<table class='apa'><tr><th>Source</th><th>F-value</th><th>df (Num)</th><th>df (Den)</th>"
                                "<th>p-value (uncorrected)</th><th>Partial &eta;&sup2;</th><th>Generalised &eta;&sup2;</th></tr>")
                        p_str = f"<span class='sig'>{self.apa_p(p_val)}</span>" if p_val < 0.05 else self.apa_p(p_val)
                        _ss_eff, _ss_err = _pgc('SS'), None
                        try:
                            _ss_err = float(pg_result.iloc[1]['SS'])
                        except Exception:
                            pass
                        _np2 = (_ss_eff / (_ss_eff + _ss_err)) if (_ss_eff is not None and _ss_err is not None) else None
                        _ng2 = _pgc('ng2')
                        _fi = lambda v: str(int(round(v))) if v is not None and abs(v - round(v)) < 1e-9 else self.fmt(v)
                        out += (f"<tr><td style='text-align:left;'>{', '.join(measures)}</td><td>{self.fmt(f_val)}</td><td>{_fi(df1)}</td><td>{_fi(df2)}</td>"
                                f"<td>{p_str}</td><td>{self.fmt(_np2) if _np2 is not None else '—'}</td><td>{self.fmt(_ng2) if _ng2 is not None else '—'}</td></tr>")
                        out += "</table>"
                        # Sphericity-corrected tests (Greenhouse-Geisser and Huynh-Feldt, as car::Anova / afex in R)
                        _eg = _pgc('eps')
                        if _eg is not None and df1 and df2:
                            _kk, _nn = int(round(df1)) + 1, int(round(df2 / df1)) + 1
                            _hf = (_nn * (_kk - 1) * _eg - 2) / ((_kk - 1) * (_nn - 1 - (_kk - 1) * _eg))
                            _rows = [("Greenhouse-Geisser", min(_eg, 1.0)), ("Huynh-Feldt", min(max(_hf, _eg), 1.0))]
                            out += ("<table class='apa'><tr><th>Correction</th><th>&epsilon;</th><th>df (Num)</th><th>df (Den)</th><th>F-value</th><th>p-value (corrected)</th></tr>")
                            for _nm, _e in _rows:
                                _pc = float(stats.f.sf(f_val, df1 * _e, df2 * _e))
                                out += (f"<tr><td style='text-align:left;'>{_nm}</td><td>{self.fmt(_e)}</td><td>{self.fmt(df1 * _e)}</td><td>{self.fmt(df2 * _e)}</td>"
                                        f"<td>{self.fmt(f_val)}</td><td>{self.apa_p(_pc)}</td></tr>")
                            out += "</table>"

                        # Sphericity section
                        if p_spher is not None:
                            spher_violated = p_spher < 0.05
                            spher_color  = "#B85450" if spher_violated else "#334155"
                            spher_icon   = "⚠" if spher_violated else "✔"
                            spher_status = "VIOLATED" if spher_violated else "Assumed"
                            out += (
                                f"<div style='background:#F9FAFB; border-left:4px solid {spher_color}; "
                                f"padding:8px 12px; margin:10px 0; font-size:13px;'>"
                                f"<b>Mauchly's Test of Sphericity:</b> "
                                f"W = {self.fmt(w_spher)}, {self.apa_p(p_spher)} &mdash; "
                                f"<span style='color:{spher_color}; font-weight:bold;'>{spher_icon} Sphericity {spher_status}</span>"
                            )
                            if eps_gg is not None:
                                gg_p_str = self.apa_p(p_gg) if p_gg is not None else "N/A"
                                gg_p_fmt = f"<span class='sig'>{gg_p_str}</span>" if p_gg is not None and p_gg < 0.05 else gg_p_str
                                out += (
                                    f"<br>Greenhouse-Geisser &epsilon; = {self.fmt(eps_gg)}, "
                                    f"GG-corrected {gg_p_fmt}"
                                )
                            if spher_violated:
                                out += (
                                    "<br><i>Recommendation: report the GG-corrected p-value above. "
                                    "If &epsilon; &ge; .75, Huynh-Feldt correction is a less conservative alternative.</i>"
                                )
                            out += "</div>"

                        out += (
                            "<div class='interpret'><i>Note.</i> <b>Interpretation (Field, 2013):</b> If p &lt; .05, "
                            "at least one timepoint/condition differs from the others. Sphericity is tested via "
                            "Mauchly's W; when violated, use the Greenhouse-Geisser corrected p-value.</div>"
                        )
                    else:
                        # Fallback: statsmodels AnovaRM (no sphericity correction)
                        aovrm = libs.AnovaRM(long_df, depvar='_value', subject='_subject_id', within=['_condition'])
                        res = aovrm.fit()
                        res_table = res.anova_table
                        f_val = res_table.loc['_condition', 'F Value']
                        df1   = res_table.loc['_condition', 'Num DF']
                        df2   = res_table.loc['_condition', 'Den DF']
                        p_val = res_table.loc['_condition', 'Pr > F']

                        out += "<h2>Repeated-Measures ANOVA</h2>"
                        out += "<table class='apa'><tr><th>Source</th><th>F-value</th><th>df (Num)</th><th>df (Den)</th><th>p-value</th></tr>"
                        p_str = f"<span class='sig'>{self.apa_p(p_val)}</span>" if p_val < 0.05 else self.apa_p(p_val)
                        out += f"<tr><td style='text-align:left;'>{', '.join(measures)}</td><td>{self.fmt(f_val)}</td><td>{self.fmt(df1)}</td><td>{self.fmt(df2)}</td><td>{p_str}</td></tr>"
                        out += "</table>"
                        out += (
                            "<div class='interpret'><i>Note.</i> <b>Interpretation (Field, 2013):</b> If p &lt; .05, at least "
                            "one timepoint/condition differs from the others. <b>Warning:</b> Install <code>pingouin</code> "
                            "to enable Mauchly's sphericity test and GG/HF corrections.</div>"
                        )

                    if not pd.isna(p_val) and p_val < 0.05:
                        out += "<h3>Post-Hoc Pairwise Comparisons (Paired T-Tests, Bonferroni-corrected)</h3>"
                        out += self.build_pairwise_corrected_table(data, measures, paired=True)
                except Exception as e:
                    out += f"<p class='warn'>Repeated-Measures ANOVA could not be computed: {str(e)}</p>"

            if run_friedman:
                try:
                    arrays = [data[m].values for m in measures]
                    fr_stat, fr_p = stats.friedmanchisquare(*arrays)
                    out += "<h2>Friedman Test (Non-Parametric)</h2>"
                    fr_p_str = f"<span class='sig'>{self.apa_p(fr_p)}</span>" if fr_p < 0.05 else self.apa_p(fr_p)
                    out += (f"<p>χ²({len(measures)-1}, N = {len(data)}) = {self.fmt(fr_stat)}, {fr_p_str}, "
                            f"Kendall's <i>W</i> = {self.fmt(fr_stat / (len(data) * (len(measures) - 1)))}</p>")
                    out += (
                        "<div class='interpret'><i>Note.</i> The Friedman test (Friedman, 1937) is the non-parametric "
                        "equivalent of repeated-measures ANOVA: it ranks each subject's scores across conditions "
                        "instead of using raw values, so it does not require normally distributed residuals or "
                        "sphericity. A significant result (p &lt; .05) indicates at least one condition differs; "
                        "consider Wilcoxon signed-rank pairwise comparisons with a Bonferroni correction as a post-hoc "
                        "follow-up.</div>"
                    )
                    if not pd.isna(fr_p) and fr_p < 0.05:
                        out += "<h3>Post-Hoc Pairwise Comparisons (Wilcoxon Signed-Rank, Bonferroni-corrected)</h3>"
                        out += self.build_pairwise_corrected_table(data, measures, paired=True, nonparametric=True)
                except Exception as e:
                    out += f"<p class='warn'>Friedman test could not be computed: {str(e)}</p>"

            tv = ResultView(); tv.setHtml(out)
            self.anova_tabs.addTab(tv, f"Repeated Measures ({timestamp})")

            # Raincloud-style visual: one "group" per timepoint, reusing the same
            # raincloud builder used for independent t-tests / one-way ANOVA.
            try:
                group_dict = {m: data[m].values for m in measures}
                rc_widget = self.build_raincloud_plot(group_dict, "Value", title="Repeated Measures by Timepoint/Condition")
                if rc_widget is not None:
                    self.anova_tabs.addTab(rc_widget, f"Raincloud ({timestamp})")
            except Exception:
                pass

            self.anova_tabs.setCurrentIndex(self.anova_tabs.count() - 1)
        except Exception as e:
            self.anova_tabs.addTab(_make_err_tab(e), "⚠ Error")
