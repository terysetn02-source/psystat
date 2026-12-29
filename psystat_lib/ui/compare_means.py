"""The Compare means module: settings, computation and results."""
from datetime import datetime

import numpy as np
import pandas as pd
import scipy.stats as stats
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox, QLabel, QMessageBox,
    QPushButton, QRadioButton, QSizePolicy, QTextEdit, QVBoxLayout, QWidget)

from psystat_lib.engines.group_tests import _d_ci_nct, _r_wilcox_paired, _r_wilcox_two_sample, _signed_rank_rb
from psystat_lib.helpers import _assert_variation, _sorted_levels
from psystat_lib.widgets import ResultView


class CompareMeansMixin:
    def init_compare_means_tab(self):
        cw = QWidget()
        cl = QVBoxLayout(cw)
        cl.setAlignment(Qt.AlignmentFlag.AlignTop) 
        
        self.add_info_box(cl, "<b>Compare Means (T-Tests):</b> Evaluate if there is a statistically significant difference between the means of two groups (Independent) or two time points/conditions (Paired), or between one mean and a fixed value (One Sample).")


        self.r_indep = QRadioButton("Independent Samples"); self.r_paired = QRadioButton("Paired Samples"); self.r_one = QRadioButton("One Sample"); self.r_indep.setChecked(True)
        tg = QGroupBox("Test Design"); tg.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        tl = QVBoxLayout(tg); tl.addWidget(self.r_indep); tl.addWidget(self.r_paired); tl.addWidget(self.r_one); cl.addWidget(tg)
        self.t_mu = QDoubleSpinBox(); self.t_mu.setRange(-1e9, 1e9); self.t_mu.setDecimals(4)
        self.t_mu.setToolTip("The population or reference value that the mean is compared with, e.g. the midpoint of a scale.")
        
        self.r_param = QRadioButton("Parametric (T-Tests)"); self.r_nonparam = QRadioButton("Non-Parametric (U/W)"); self.r_param.setChecked(True)
        ag = QGroupBox("Assumption"); ag.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        al = QVBoxLayout(ag); al.addWidget(self.r_param); al.addWidget(self.r_nonparam)
        self.t_welch = QCheckBox("Use Welch's correction if Levene's test is significant")
        self.t_welch.setChecked(True)
        self.t_welch.setToolTip(
            "Welch's t-test (Welch, 1947) does not assume the two groups have equal variances, unlike the "
            "classic Student's t-test. When Levene's test below flags unequal variances, Welch's correction "
            "is the modern recommended default -- it costs almost nothing when variances ARE equal, but "
            "protects against an inflated Type I error rate when they aren't."
        )
        al.addWidget(self.t_welch)
        cl.addWidget(ag)

        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows) # Corrected Fluid Layout Fix
        self.t_dv = QComboBox()
        self.t_iv = QComboBox()
        self.enable_drag_drop_combo(self.t_dv)
        self.enable_drag_drop_combo(self.t_iv)
        form.addRow(QLabel("Dependent Variable:"), self.t_dv)
        self.t_iv_label = QLabel("Grouping Variable:")
        form.addRow(self.t_iv_label, self.t_iv)
        form.addRow(QLabel("Test Value:"), self.t_mu)

        def _sync_design():
            one = self.r_one.isChecked()
            self.t_iv.setEnabled(not one)
            self.t_mu.setEnabled(one)
            self.t_welch.setEnabled(self.r_indep.isChecked())
            self.t_iv_label.setText("Second Variable:" if self.r_paired.isChecked() else "Grouping Variable:")
        for _rb in (self.r_indep, self.r_paired, self.r_one):
            _rb.toggled.connect(lambda _checked: _sync_design())
        _sync_design()
        cl.addLayout(form)
        
        btn = QPushButton("▶ Run Comparison")
        self._btn_run_comp = btn
        btn.setStyleSheet("margin-top: 15px;")
        btn.clicked.connect(self.run_compare)
        cl.addWidget(btn)
        cl.addStretch()
        

        tab, self.t_tabs = self.create_split_module(cw, bank=self.build_bank_panel())
        self.tabs.addWidget(tab)

    def _run_one_sample(self, dv, mu):
        """One-sample t-test, or Wilcoxon signed-rank test, against a fixed value (R: t.test / wilcox.test with mu)."""
        data = self.df[[dv]].dropna()
        try:
            _assert_variation(data, [dv], min_n=3, what='the one-sample test')
        except ValueError as e:
            QMessageBox.warning(self, "Cannot run comparison", str(e)); return
        x = data[dv].to_numpy(dtype=float)
        n, m, md, sd = len(x), x.mean(), float(np.median(x)), x.std(ddof=1)
        se, df = sd / np.sqrt(n), n - 1
        f, mu_txt = self.fmt, f"{mu:g}"
        out = self.get_apa_css() + self.apa_banner() + f"<h2>One-Sample Test: {dv} against {mu_txt}</h2>"
        out += self.build_missing_data_note(self.df, [dv], n)
        out += ("<table class='apa'><tr><th>Variable</th><th>N</th><th>Mean</th><th>Median</th><th>SD</th><th>SE</th></tr>"
                f"<tr><td>{dv}</td><td>{n}</td><td>{f(m)}</td><td>{f(md)}</td><td>{f(sd)}</td><td>{f(se)}</td></tr></table>")
        if self.r_param.isChecked():
            t, p = stats.ttest_1samp(x, mu)
            tc = stats.t.ppf(0.975, df)
            d = (m - mu) / sd
            lo, hi = _d_ci_nct(d, np.sqrt(n), df)
            out += ("<table class='apa'><tr><th>t</th><th>df</th><th>p-value</th><th>Mean difference</th><th>95% CI of the difference</th>"
                    f"<th>Cohen's d [95% CI]</th></tr><tr><td>{f(t)}</td><td>{df}</td><td>{f(p, True)}</td><td>{f(m - mu)}</td>"
                    f"<td>[{f(m - mu - tc * se)}, {f(m - mu + tc * se)}]</td><td>{f(d)} [{f(lo)}, {f(hi)}]</td></tr></table>")
            name, result = "one-sample <i>t</i>-test", (f"<i>M</i> = {f(m)}, <i>SD</i> = {f(sd)}, <i>t</i>({df}) = {f(t)}, "
                                                          f"{self.apa_p(p)}, <i>d</i> = {f(d)}")
            what = "mean"
        else:
            ref = np.full(n, mu)
            if np.all(x == ref[0]):
                QMessageBox.warning(self, "Cannot run comparison", "Every value equals the test value."); return
            v, p = _r_wilcox_paired(x, ref)
            rb = _signed_rank_rb(x, ref)
            out += ("<table class='apa'><tr><th>V</th><th>p-value</th><th>Rank-biserial r</th></tr>"
                    f"<tr><td>{f(v)}</td><td>{f(p, True)}</td><td>{f(rb)}</td></tr></table>"
                    "<div class='interpret'><i>Note.</i> V is the sum of the ranks of the values above the test value "
                    "(R: <code>wilcox.test(x, mu)</code>). The test assumes that the differences are symmetric.</div>")
            name, result = "Wilcoxon signed-rank test", (f"<i>Mdn</i> = {f(md)}, <i>V</i> = {f(v)}, {self.apa_p(p)}, "
                                                          f"<i>r</i><sub>rb</sub> = {f(rb)}")
            what = "median"
        out += self.build_sample_size_warning(n, "ttest")
        verdict = "differed significantly" if p < 0.05 else "did not differ significantly"
        out += self.build_apa_writeup("Text", {"text": f"A {name} showed that the {what} of <i>{dv}</i> {verdict} from {mu_txt}, {result}."})
        tv = ResultView(); tv.setHtml(out)
        self.t_tabs.addTab(tv, f"One Sample ({datetime.now().strftime('%H:%M:%S')})")
        self.t_tabs.setCurrentIndex(self.t_tabs.count() - 1)

    def run_compare(self):
        self._lock_run_btn('_btn_run_comp', 'Running…')
        QTimer.singleShot(50, lambda: self._unlock_run_btn('_btn_run_comp', '▶ Run Comparison'))
        if self.df is None: return
        dv, iv = self.t_dv.currentText(), self.t_iv.currentText()
        if self.r_one.isChecked():
            if dv:
                self._run_one_sample(dv, self.t_mu.value())
            return
        if not dv or not iv: return

        # FIX: Prevent using the same variable as both DV and grouping variable
        if dv == iv:
            QMessageBox.warning(self, "Variable Selection Error",
                f"'{dv}' is selected as both the Dependent Variable and the Grouping Variable.\n"
                "These must be different variables. Please change one of them.")
            return

        out = self.get_apa_css() + self.apa_banner() + f"<h2>Compare Means: {dv} by {iv}</h2>"
        raincloud_groups = None
        apa_payload = None
        
        if self.r_indep.isChecked():
            data = self.df[[dv, iv]].dropna()
            try:
                if self.r_indep.isChecked():
                    _assert_variation(data, [dv], min_n=4, what='the group comparison')
            except ValueError as _ve:
                QMessageBox.warning(self, "Cannot run comparison", str(_ve)); return
            out += self.build_missing_data_note(self.df, [dv, iv], len(data))
            # ── Descriptive Statistics summary before the test table ─────────
            import scipy.stats as _sc
            _grps = _sorted_levels(data[iv])
            out += f"<h3>Descriptive Statistics — {dv} by {iv}</h3>"
            out += "<table class='apa'><tr><th>Group</th><th>N</th><th>Mean</th><th>Median</th><th>SD</th><th>SE</th><th>95% CI Lower</th><th>95% CI Upper</th><th>Skewness</th><th>Kurtosis</th></tr>"
            for _g in _grps:
                _d = data.loc[data[iv]==_g, dv].values.astype(float)
                _n, _m, _md = len(_d), _d.mean(), float(np.median(_d))
                _sd = _d.std(ddof=1) if _n>1 else 0.0
                _se = _sd/np.sqrt(_n) if _n>0 else 0.0
                _tc = _sc.t.ppf(0.975, max(_n-1,1))
                _lo, _hi = _m - _tc*_se, _m + _tc*_se
                _sk = float(_sc.skew(_d, bias=False)) if _n>2 else float('nan')        # SPSS / psych type 2, as in Descriptives
                _ku = float(_sc.kurtosis(_d, bias=False)) if _n>3 else float('nan')
                out += (f"<tr><td>{_g}</td><td>{_n}</td><td>{_m:.3f}</td><td>{_md:.3f}</td>"
                        f"<td>{_sd:.3f}</td><td>{_se:.3f}</td><td>{_lo:.3f}</td><td>{_hi:.3f}</td>"
                        f"<td>{_sk:.3f}</td><td>{_ku:.3f}</td></tr>")
            out += "</table>"
            out += "<table class='apa'><tr><th>Group</th><th>N</th><th>Mean</th><th>95% CI [Lower, Upper]</th><th>SD</th><th>SE</th><th>Statistic</th><th>p-value</th><th>Effect Size</th></tr>"
            groups = _grps                       # sorted, as in R: the sign of t must not depend on the row order
            if len(groups) != 2: 
                err_tv = QTextEdit("<p class='warn'>Error: Independent test requires exactly 2 groups in the Grouping Variable.</p>")
                self.t_tabs.addTab(err_tv, "Error")
                self.t_tabs.setCurrentIndex(self.t_tabs.count() - 1)
                return
            g1, g2 = data[data[iv] == groups[0]][dv], data[data[iv] == groups[1]][dv]
            
            s_pool = np.sqrt(((len(g1)-1)*g1.std()**2 + (len(g2)-1)*g2.std()**2) / (len(g1)+len(g2)-2))
            cd = abs(g1.mean() - g2.mean()) / s_pool if s_pool > 0 else 0

            levene_stat, levene_p = (np.nan, np.nan)
            use_welch = False
            try:
                levene_stat, levene_p = stats.levene(g1, g2, center='median')
                use_welch = self.t_welch.isChecked() and (not pd.isna(levene_p)) and levene_p < 0.05
            except Exception as _lev_e:
                import sys as _s; print(f"[PsyStat] Levene test failed: {_lev_e}", file=_s.stderr)
            
            if self.r_param.isChecked():
                stat, p = stats.ttest_ind(g1, g2, equal_var=not use_welch)
                s_name = f"t = {self.fmt(stat)}"
                if use_welch:
                    # Welch-Satterthwaite approximate df is non-integer; scipy computes it
                    # internally but doesn't return it directly, so derive it the same way.
                    v1, v2, n1, n2 = g1.var(ddof=1), g2.var(ddof=1), len(g1), len(g2)
                    df_val = ((v1/n1 + v2/n2)**2) / (((v1/n1)**2)/(n1-1) + ((v2/n2)**2)/(n2-1))
                else:
                    df_val = len(g1) + len(g2) - 2
            else:
                # FIX: explicit alternative='two-sided' required since scipy 1.7
                stat, p = _r_wilcox_two_sample(g1, g2)
                s_name = f"U = {self.fmt(stat)}"
                df_val = None
                # Rank-biserial correlation r = 1 - (2U)/(n1*n2), a non-parametric effect size
                n1_u, n2_u = len(g1), len(g2)
                if n1_u * n2_u > 0:
                    cd = abs(1 - (2 * stat) / (n1_u * n2_u))  # reuse cd variable for display
            
            bp = f"<span class='sig'>{self.fmt(p, True)}</span>" if p < 0.05 else self.fmt(p, True)
            # Compute 95% CI for each group mean using t-distribution
            def _mean_ci(grp):
                n = len(grp); se = grp.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
                t_crit = stats.t.ppf(0.975, df=n - 1) if n > 1 else np.nan
                return grp.mean() - t_crit * se, grp.mean() + t_crit * se, se
            ci1_lo, ci1_hi, se1 = _mean_ci(g1)
            ci2_lo, ci2_hi, se2 = _mean_ci(g2)
            es_label = "Cohen's d" if self.r_param.isChecked() else "Rank-biserial r"
            out += (f"<tr><td>{groups[0]}</td><td>{len(g1)}</td><td>{self.fmt(g1.mean())}</td>"
                    f"<td>[{self.fmt(ci1_lo)}, {self.fmt(ci1_hi)}]</td>"
                    f"<td>{self.fmt(g1.std())}</td><td>{self.fmt(se1)}</td>"
                    f"<td rowspan='2' style='vertical-align:middle;'>{s_name}</td>"
                    f"<td rowspan='2' style='vertical-align:middle;'>{bp}</td>"
                    f"<td rowspan='2' style='vertical-align:middle;'>{self.fmt(cd)}<br><small>{es_label}</small></td></tr>")
            out += (f"<tr><td>{groups[1]}</td><td>{len(g2)}</td><td>{self.fmt(g2.mean())}</td>"
                    f"<td>[{self.fmt(ci2_lo)}, {self.fmt(ci2_hi)}]</td>"
                    f"<td>{self.fmt(g2.std())}</td><td>{self.fmt(se2)}</td></tr></table>")

            es_extra = ""
            if self.r_param.isChecked():
                _n1, _n2 = len(g1), len(g2)
                _md = g1.mean() - g2.mean()
                if use_welch:
                    _se_d = np.sqrt(g1.var(ddof=1)/_n1 + g2.var(ddof=1)/_n2); _dfd = df_val
                else:
                    _se_d = s_pool * np.sqrt(1/_n1 + 1/_n2); _dfd = _n1 + _n2 - 2
                _tc = stats.t.ppf(0.975, _dfd)
                _dsg = (g1.mean() - g2.mean()) / s_pool if s_pool > 0 else 0.0
                _J = 1 - 3/(4*(_n1 + _n2 - 2) - 1)
                _nf = np.sqrt(_n1*_n2/(_n1 + _n2))
                _dlo, _dhi = _d_ci_nct(_dsg, _nf, _n1 + _n2 - 2)
                es_extra = ("<h3>Mean Difference and Effect Size</h3><table class='apa'><tr><th>Mean difference (" + str(groups[0]) + " &minus; " + str(groups[1]) + ")</th>"
                            "<th>95% CI</th><th>Cohen's d [95% CI]</th><th>Hedges' g [95% CI]</th></tr>"
                            f"<tr><td>{self.fmt(_md)}</td><td>[{self.fmt(_md - _tc*_se_d)}, {self.fmt(_md + _tc*_se_d)}]</td>"
                            f"<td>{self.fmt(_dsg)} [{self.fmt(_dlo)}, {self.fmt(_dhi)}]</td>"
                            f"<td>{self.fmt(_dsg*_J)} [{self.fmt(_dlo*_J)}, {self.fmt(_dhi*_J)}]</td></tr></table>"
                            "<div style='font-size:12px;color:#6B7280;'>d uses the pooled SD (as R's <code>effectsize::cohens_d</code>); CIs by the non-central t method.</div>")
            raincloud_groups = {str(groups[0]): g1.values, str(groups[1]): g2.values}
            apa_payload = {
                "dv": dv, "iv": iv, "design": "independent-samples", "stat_name": s_name.split(" = ")[0],
                "stat": stat, "df_val": df_val, "p": p, "d_val": cd,
                "g1_name": str(groups[0]), "g1_mean": g1.mean(), "g1_sd": g1.std(),
                "g2_name": str(groups[1]), "g2_mean": g2.mean(), "g2_sd": g2.std(),
                "welch_used": use_welch, "np_test": (None if self.r_param.isChecked() else "Mann-Whitney U test"),
            }
            out += self.build_sample_size_warning(min(len(g1), len(g2)), "ttest")

            if not pd.isna(levene_p):
                lev_status = "Violated" if levene_p < 0.05 else "Pass"
                lev_color = "#B85450" if levene_p < 0.05 else "#334155"
                welch_note = ""
                if levene_p < 0.05:
                    welch_note = (" Welch's correction was automatically applied above." if use_welch
                                   else " Consider enabling Welch's correction (checkbox on the left) since this assumption is violated.")
                out += (
                    f"<div style='background:#F9FAFB; border-left:4px solid {lev_color}; padding:8px 12px; "
                    f"margin:10px 0; font-size:13px;'>"
                    f"<b>Levene's Test for Equality of Variances:</b> W = {self.fmt(levene_stat)}, "
                    f"{self.apa_p(levene_p)} &mdash; <span style='color:{lev_color}; font-weight:bold;'>{lev_status}</span> "
                    f"(p &gt; .05 indicates equal variances, the assumption of the classic Student's t-test).{welch_note}</div>"
                )
        else:
            # IMPORTANT: paired-samples designs require row-wise correspondence between
            # dv and iv (e.g. each row is one subject's pre/post pair). Dropping NAs from
            # each column independently (the previous behavior) can silently misalign
            # subjects whenever the two columns have missing values in different rows --
            # scipy's ttest_rel/wilcoxon pair by position, not by index, so a coincidental
            # length match would produce a wrong result with no error raised. A single
            # paired dropna() on both columns together is required for correctness.
            paired_data = self.df[[dv, iv]].dropna()
            out += self.build_missing_data_note(self.df, [dv, iv], len(paired_data))
            # ── Descriptives ────────────────────────────────────────────
            import scipy.stats as _sc2
            out += "<h3>Descriptive Statistics</h3>"
            out += "<table class='apa'><tr><th>Variable</th><th>N</th><th>Mean</th><th>Median</th><th>SD</th><th>SE</th><th>95% CI Lower</th><th>95% CI Upper</th><th>Skewness</th></tr>"
            for _col2 in [dv, iv]:
                _d2 = paired_data[_col2].values.astype(float)
                _n2, _m2 = len(_d2), _d2.mean()
                _sd2 = _d2.std(ddof=1) if _n2>1 else 0.0
                _se2 = _sd2/np.sqrt(_n2) if _n2>0 else 0.0
                _tc2 = _sc2.t.ppf(0.975, max(_n2-1,1))
                _sk2 = float(_sc2.skew(_d2, bias=False)) if _n2>2 else float("nan")
                out += (f"<tr><td>{_col2}</td><td>{_n2}</td><td>{_m2:.3f}</td>"
                        f"<td>{float(np.median(_d2)):.3f}</td><td>{_sd2:.3f}</td><td>{_se2:.3f}</td>"
                        f"<td>{_m2-_tc2*_se2:.3f}</td><td>{_m2+_tc2*_se2:.3f}</td><td>{_sk2:.3f}</td></tr>")
            _dffdiff = paired_data[dv].values - paired_data[iv].values
            _ddm, _dds = _dffdiff.mean(), _dffdiff.std(ddof=1) if len(_dffdiff)>1 else 0.0
            _dse3 = _dds/np.sqrt(len(_dffdiff))
            _tc3 = _sc2.t.ppf(0.975, max(len(_dffdiff)-1,1))
            out += (f"<tr><td><i>Difference ({dv} − {iv})</i></td><td>{len(_dffdiff)}</td><td>{_ddm:.3f}</td>"
                    f"<td>{float(np.median(_dffdiff)):.3f}</td><td>{_dds:.3f}</td><td>{_dse3:.3f}</td>"
                    f"<td>{_ddm-_tc3*_dse3:.3f}</td><td>{_ddm+_tc3*_dse3:.3f}</td><td>—</td></tr>")
            out += "</table>"
            out += "<table class='apa'><tr><th>Variable</th><th>N</th><th>Mean</th><th>95% CI [Lower, Upper]</th><th>SD</th><th>SE</th><th>Statistic</th><th>p-value</th><th>Effect Size</th></tr>"
            g1, g2 = paired_data[dv], paired_data[iv]
            diff = g1 - g2
            cd = abs(g1.mean() - g2.mean()) / diff.std(ddof=1) if diff.std(ddof=1) > 0 else 0
            if self.r_param.isChecked():
                stat, p = stats.ttest_rel(g1, g2); s_name = f"t = {self.fmt(stat)}"
                df_val = min(len(g1), len(g2)) - 1
            else:
                # FIX: explicit alternative='two-sided' for clarity and future-proofing
                stat, p = _r_wilcox_paired(g1, g2)
                s_name = f"W = {self.fmt(stat)}"
                cd = abs(_signed_rank_rb(g1, g2))
                df_val = None

            def _mean_ci_p(grp):
                n = len(grp); se = grp.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
                t_crit = stats.t.ppf(0.975, df=n - 1) if n > 1 else np.nan
                return grp.mean() - t_crit * se, grp.mean() + t_crit * se, se
            ci1_lo, ci1_hi, se1 = _mean_ci_p(g1)
            ci2_lo, ci2_hi, se2 = _mean_ci_p(g2)

            bp = f"<span class='sig'>{self.fmt(p, True)}</span>" if p < 0.05 else self.fmt(p, True)
            out += (f"<tr><td>{dv}</td><td>{len(g1)}</td><td>{self.fmt(g1.mean())}</td>"
                    f"<td>[{self.fmt(ci1_lo)}, {self.fmt(ci1_hi)}]</td>"
                    f"<td>{self.fmt(g1.std())}</td><td>{self.fmt(se1)}</td>"
                    f"<td rowspan='2' style='vertical-align:middle;'>{s_name}</td>"
                    f"<td rowspan='2' style='vertical-align:middle;'>{bp}</td>"
                    f"<td rowspan='2' style='vertical-align:middle;'>{self.fmt(cd)}<br><small>{"Cohen's d<sub>z</sub>" if self.r_param.isChecked() else "Rank-biserial r"}</small></td></tr>")
            out += (f"<tr><td>{iv}</td><td>{len(g2)}</td><td>{self.fmt(g2.mean())}</td>"
                    f"<td>[{self.fmt(ci2_lo)}, {self.fmt(ci2_hi)}]</td>"
                    f"<td>{self.fmt(g2.std())}</td><td>{self.fmt(se2)}</td></tr></table>")

            es_extra = ""
            if self.r_param.isChecked():
                _nn = len(diff); _sdd = diff.std(ddof=1)
                if _sdd > 0 and _nn > 2:
                    _md = diff.mean(); _tc = stats.t.ppf(0.975, _nn - 1); _sed = _sdd/np.sqrt(_nn)
                    _dz = _md/_sdd; _J = 1 - 3/(4*(_nn - 1) - 1)
                    _dlo, _dhi = _d_ci_nct(_dz, np.sqrt(_nn), _nn - 1)
                    es_extra = ("<h3>Mean Difference and Effect Size</h3><table class='apa'><tr><th>Mean difference (" + str(dv) + " &minus; " + str(iv) + ")</th>"
                                "<th>95% CI</th><th>Cohen's d<sub>z</sub> [95% CI]</th><th>Hedges' g<sub>z</sub> [95% CI]</th></tr>"
                                f"<tr><td>{self.fmt(_md)}</td><td>[{self.fmt(_md - _tc*_sed)}, {self.fmt(_md + _tc*_sed)}]</td>"
                                f"<td>{self.fmt(_dz)} [{self.fmt(_dlo)}, {self.fmt(_dhi)}]</td>"
                                f"<td>{self.fmt(_dz*_J)} [{self.fmt(_dlo*_J)}, {self.fmt(_dhi*_J)}]</td></tr></table>")
            apa_payload = {
                "dv": dv, "iv": iv, "design": "paired-samples", "stat_name": s_name.split(" = ")[0],
                "stat": stat, "df_val": df_val, "p": p, "d_val": cd,
                "g1_name": dv, "g1_mean": g1.mean(), "g1_sd": g1.std(),
                "g2_name": iv, "g2_mean": g2.mean(), "g2_sd": g2.std(),
                "np_test": (None if self.r_param.isChecked() else "Wilcoxon signed-rank test"),
            }
            out += self.build_sample_size_warning(len(g1), "ttest")
            
        out += "<div class='interpret'><i>Note.</i> <b>Interpretation (Field, 2013):</b> A p-value &lt; .05 indicates that the mean difference is statistically significant. <b>Cohen (1988) Effect Size:</b> 0.2 (Small), 0.5 (Medium), 0.8 (Large).</div>"
        out += locals().get('es_extra', '')
        if apa_payload is not None:
            out += self.build_apa_writeup("TTest", apa_payload)
        tv = ResultView(); tv.setHtml(out)
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.t_tabs.addTab(tv, f"T-Test ({timestamp})")
        self.t_tabs.setCurrentIndex(self.t_tabs.count() - 1)

        # Raincloud plot is hard-coded to trigger alongside Independent T-Tests.
        if raincloud_groups is not None:
            try:
                rc_widget = self.build_raincloud_plot(raincloud_groups, dv, title=f"{dv} by {iv}")
                if rc_widget is not None:
                    self.t_tabs.addTab(rc_widget, f"Raincloud ({timestamp})")
            except Exception:
                pass
        self.t_tabs.setCurrentIndex(self.t_tabs.count() - 1)
