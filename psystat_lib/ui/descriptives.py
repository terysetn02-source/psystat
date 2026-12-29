"""The Descriptives module: settings, computation and results."""
from datetime import datetime

import numpy as np
import pandas as pd
import scipy.stats as stats
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (QAbstractItemView, QCheckBox, QGroupBox, QHBoxLayout, QListWidget, QMessageBox,
    QPushButton, QSizePolicy, QVBoxLayout, QWidget)

from psystat_lib.engines.group_tests import _lilliefors_norm
from psystat_lib.widgets import ResultView


class DescriptivesMixin:
    def init_descriptives_tab(self):
        cw = QWidget()
        cl = QVBoxLayout(cw)
        cl.setAlignment(Qt.AlignmentFlag.AlignTop)
        
        self.add_info_box(cl, "<b>Descriptives & Crosstabs:</b> Use this to get an overview of your data (Means, Standard Deviations, Normality). Crosstabs allow you to see the breakdown of two categorical variables and test if they are dependent using Chi-Square.")


        dg = QGroupBox("Descriptive Statistics")
        dg.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        dgl = QVBoxLayout(dg)
        dgl.setSpacing(5)
        
        self.desc_list = QListWidget()
        self.desc_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.desc_list.setMinimumHeight(120)
        self.setup_list_selection(dgl, "Variables to Analyze:", self.desc_list, "Descriptives")
        
        self.chk_desc = QCheckBox("Generate Descriptives (Mean, SD, etc.)"); self.chk_desc.setChecked(True)
        self.chk_freq = QCheckBox("Generate Frequencies")
        dgl.addWidget(self.chk_desc); dgl.addWidget(self.chk_freq)
        
        btn = QPushButton("▶ Run Selected Analysis")
        self._btn_run_desc = btn
        btn.clicked.connect(self.run_descriptives)
        dgl.addWidget(btn)
        cl.addWidget(dg)
        
        cg = QGroupBox("Crosstabs (Contingency Table)")
        cg.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        cgl = QVBoxLayout(cg)
        cgl.setSpacing(5)
        
        self.xtab_v1 = QListWidget()
        self.xtab_v1.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.xtab_v1.setMinimumHeight(80)
        self.setup_list_selection(cgl, "Row Variables:", self.xtab_v1, "Row Variables")
        
        self.xtab_v2 = QListWidget()
        self.xtab_v2.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.xtab_v2.setMinimumHeight(80)
        self.setup_list_selection(cgl, "Column Variables:", self.xtab_v2, "Column Variables")
        
        opts = QHBoxLayout()
        self.chk_xtab_row = QCheckBox("Row Percentages")
        self.chk_xtab_col = QCheckBox("Column Percentages")
        self.chk_xtab_tot = QCheckBox("Total Percentages")
        self.chk_xtab_chi = QCheckBox("Chi-Square Test")
        self.chk_xtab_chi.setChecked(True)
        
        opts.addWidget(self.chk_xtab_row); opts.addWidget(self.chk_xtab_col)
        opts.addWidget(self.chk_xtab_tot); opts.addWidget(self.chk_xtab_chi)
        cgl.addLayout(opts)
        
        btn_xtab = QPushButton("▶ Run Crosstab")
        self._btn_run_xtab = btn_xtab
        btn_xtab.clicked.connect(self.run_crosstab)
        cgl.addWidget(btn_xtab)
        cl.addWidget(cg)


        tab, self.desc_tabs = self.create_split_module(cw, bank=self.build_bank_panel())
        self.tabs.addWidget(tab)

    def run_descriptives(self):
        self._lock_run_btn('_btn_run_desc', 'Running…')
        QTimer.singleShot(50, lambda: self._unlock_run_btn('_btn_run_desc', '▶ Run Selected Analysis'))
        if self.df is None: return
        selected = [item.text() for item in self.desc_list.selectedItems()]
        # If nothing explicitly selected, use ALL variables (natural default)
        if not selected:
            selected = [self.desc_list.item(i).text() for i in range(self.desc_list.count())]
        if not selected:
            QMessageBox.warning(self, "No Variables", "Please load a dataset first.")
            return

        numeric_cols = [c for c in selected if pd.api.types.is_numeric_dtype(self.df[c])]
        nonnumeric_cols = [c for c in selected if c not in numeric_cols]

        out = self.get_apa_css() + self.apa_banner()

        if self.chk_desc.isChecked():
            if numeric_cols:
                # FIX: Use per-variable valid N instead of listwise deletion.
                # The old code did self.df[numeric_cols].dropna() which dropped ANY
                # row that had a missing value in ANY of the selected variables.
                # With 15 variables, a participant missing on 1 variable was excluded
                # from the descriptives of all 14 others — inflating N loss and
                # producing means/SDs that represent the complete-case subset only.
                # Fix: each statistic is now computed on that variable's own non-missing
                # values (pairwise valid N), matching SPSS and JASP behaviour.
                _n_listwise = len(self.df[numeric_cols].dropna())
                out += self.build_missing_data_note(self.df, numeric_cols, _n_listwise)
                out += "<h2>Descriptive Statistics</h2><table class='apa'><tr><th>Variable</th><th>N (valid)</th><th>Mean</th><th>95% CI [LL, UL]</th><th>Median</th><th>SD</th><th>SE</th><th>Min</th><th>Max</th><th>Skewness</th><th>Kurtosis</th><th>Shapiro-Wilk W</th><th>p (normality)</th><th>K-S (Lilliefors) D</th><th>p (K-S)</th></tr>"
                desc_apa_payloads = []
                for col in numeric_cols:
                    d = self.df[col].dropna()   # per-variable valid cases only
                    sk, ku = stats.skew(d, bias=False), stats.kurtosis(d, bias=False)
                    sk_c = "inherit" if abs(sk) <= 2 else "#B85450"
                    ku_c = "inherit" if abs(ku) <= 7 else "#B85450"
                    n = len(d); se = d.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
                    t_crit = stats.t.ppf(0.975, df=n - 1) if n > 1 else np.nan
                    ci_lo = d.mean() - t_crit * se; ci_hi = d.mean() + t_crit * se
                    shapiro_w_val, shapiro_p = np.nan, None
                    # SPEED: Shapiro-Wilk is valid only for N ≤ 5000 (Royston, 1995)
                    # and is unreliable for N > 2000 (flags trivial deviations).
                    # Skip entirely for N > 5000 to save computation time.
                    if 3 <= len(d) <= 5000:
                        try:
                            shapiro_w_val, shapiro_p = stats.shapiro(d)
                        except Exception:
                            shapiro_w_val, shapiro_p = np.nan, None
                    # Shapiro-Wilk column — green = normal, red = non-normal
                    if shapiro_p is not None and not np.isnan(shapiro_p):
                        sw_col  = "#334155" if shapiro_p > 0.05 else "#B85450"
                        sw_icon = "✅" if shapiro_p > 0.05 else "⚠"
                        sw_str  = self.fmt(shapiro_w_val)
                        sp_str  = f"<span style='color:{sw_col};font-weight:bold;'>{sw_icon} {self.fmt(shapiro_p, True)}</span>"
                    else:
                        sw_str = "—"
                        sp_str = "<span style='color:#9CA3AF;font-size:11px;'>N/A</span>"
                    # Lilliefors-corrected K-S test (matches SPSS Explore output)
                    ks_d_str, ks_p_str = "—", "<span style='color:#9CA3AF;font-size:11px;'>N/A</span>"
                    try:
                        _ks_d, _ks_p = _lilliefors_norm(d)
                        _ks_col = "#334155" if _ks_p > 0.05 else "#B85450"
                        _ks_icon = "✅" if _ks_p > 0.05 else "⚠"
                        ks_d_str  = self.fmt(_ks_d)
                        ks_p_str  = f"<span style='color:{_ks_col};font-weight:bold;'>{_ks_icon} {self.fmt(_ks_p, True)}</span>"
                    except Exception:
                        pass
                    out += (f"<tr><td style='text-align:left;'><b>{col}</b></td>"
                            f"<td>{n}</td>"
                            f"<td>{self.fmt(d.mean())}</td>"
                            f"<td>[{self.fmt(ci_lo)}, {self.fmt(ci_hi)}]</td>"
                            f"<td>{self.fmt(d.median())}</td>"
                            f"<td>{self.fmt(d.std())}</td>"
                            f"<td>{self.fmt(se)}</td>"
                            f"<td>{self.fmt(d.min())}</td>"
                            f"<td>{self.fmt(d.max())}</td>"
                            f"<td style='color:{sk_c}'>{self.fmt(sk)}</td>"
                            f"<td style='color:{ku_c}'>{self.fmt(ku)}</td>"
                            f"<td>{sw_str}</td>"
                            f"<td>{sp_str}</td>"
                            f"<td>{ks_d_str}</td>"
                            f"<td>{ks_p_str}</td></tr>")
                    desc_apa_payloads.append({"var": col, "n": len(d), "mean": d.mean(), "sd": d.std(), "shapiro_p": shapiro_p})
                out += "</table><div class='interpret'><i>Note.</i> <b>Normality Guidelines (Kim, 2013):</b><br>For psychometric evaluation, an absolute Skewness value &lt; 2 and Kurtosis &lt; 7 suggest that departure from normality is not severe enough to distort parametric tests.</div>"

                for payload in desc_apa_payloads:
                    out += self.build_apa_writeup("Descriptives", payload)

            if nonnumeric_cols:
                out += (
                    f"<p style='color:#6B7280; font-size:13px;'><i>Mean/SD/Skewness/Kurtosis were not computed for "
                    f"{', '.join(nonnumeric_cols)} (not numeric). Use Frequencies below for these variables, or "
                    f"Crosstabs to cross-tabulate them against another variable.</i></p>"
                )

        if self.chk_freq.isChecked():
            out += "<h2>Frequency Tables</h2>"
            for col in selected:
                d = self.df[col].dropna()
                vc = d.value_counts()
                # BUGFIX: sort_index() raises TypeError when the index contains
                # mixed types (e.g. both int and str values in the same column).
                # Cast the index to str first so comparison always works.
                try:
                    counts = vc.sort_index()
                except TypeError:
                    counts = vc.reindex(sorted(vc.index, key=lambda x: str(x)))
                percs = (counts / len(d) * 100).round(2) if len(d) > 0 else counts
                out += f"<h3>{col}</h3><table class='apa'><tr><th>Value</th><th>Count</th><th>Percent (%)</th></tr>"
                for val, cnt in counts.items():
                    pct = percs.get(val, percs[val]) if hasattr(percs, 'get') else percs[val]
                    out += f"<tr><td>{val}</td><td>{cnt}</td><td>{pct}%</td></tr>"
                out += "</table>"
                
        if not self.chk_desc.isChecked() and not self.chk_freq.isChecked(): return
        
        tv = ResultView(); tv.setHtml(out)
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.desc_tabs.addTab(tv, f"Descriptives ({timestamp})")
        self.desc_tabs.setCurrentIndex(self.desc_tabs.count() - 1)

    def run_crosstab(self):
        self._lock_run_btn('_btn_run_xtab', 'Running…')
        QTimer.singleShot(50, lambda: self._unlock_run_btn('_btn_run_xtab', '▶ Run Crosstab'))
        if self.df is None: return
        rows = [item.text() for item in self.xtab_v1.selectedItems()]
        cols = [item.text() for item in self.xtab_v2.selectedItems()]
        if not rows or not cols: return
        
        out = self.get_apa_css() + self.apa_banner() + f"<h2>Crosstabs Analysis</h2>"
        timestamp = datetime.now().strftime("%H:%M:%S")
        
        for v1 in rows:
            for v2 in cols:
                if v1 == v2: continue
                
                data = self.df[[v1, v2]].dropna()
                if data.empty: continue
                
                out += f"<h3>Crosstab: {v1} (Row) by {v2} (Column)</h3>"
                xtab_cnt = pd.crosstab(data[v1], data[v2], margins=True, margins_name="Total")
                
                out += "<table class='apa'><tr><th></th>"
                for col in xtab_cnt.columns: out += f"<th>{col}</th>"
                out += "</tr>"
                
                for idx in xtab_cnt.index:
                    out += f"<tr><td style='text-align:left; font-weight:bold;'>{idx}</td>"
                    for col in xtab_cnt.columns:
                        count_val = xtab_cnt.loc[idx, col]
                        cell_text = f"{count_val}"
                        
                        if self.chk_xtab_row.isChecked() and xtab_cnt.loc[idx, 'Total'] > 0:
                            pct = (count_val / xtab_cnt.loc[idx, 'Total']) * 100
                            cell_text += f"<br><span style='font-size:12px; color:#6B7280;'>{pct:.1f}% (Row)</span>"
                        if self.chk_xtab_col.isChecked() and xtab_cnt.loc['Total', col] > 0:
                            pct = (count_val / xtab_cnt.loc['Total', col]) * 100
                            cell_text += f"<br><span style='font-size:12px; color:#6B7280;'>{pct:.1f}% (Col)</span>"
                        if self.chk_xtab_tot.isChecked() and xtab_cnt.loc['Total', 'Total'] > 0:
                            pct = (count_val / xtab_cnt.loc['Total', 'Total']) * 100
                            cell_text += f"<br><span style='font-size:12px; color:#6B7280;'>{pct:.1f}% (Tot)</span>"
                            
                        out += f"<td>{cell_text}</td>"
                    out += "</tr>"
                out += "</table>"
                
                if self.chk_xtab_chi.isChecked():
                    xtab_no_margins = pd.crosstab(data[v1], data[v2])
                    try:
                        chi2, p, dof, ex = stats.chi2_contingency(xtab_no_margins, correction=False)   # Pearson (uncorrected), as R chisq.test(correct = FALSE)
                        n_total = xtab_no_margins.values.sum()
                        # Cramer's V effect size
                        min_dim = min(xtab_no_margins.shape) - 1
                        cramers_v = np.sqrt(chi2 / (n_total * min_dim)) if (n_total * min_dim) > 0 else np.nan
                        # Expected cell count warning (< 5 in > 20% of cells)
                        n_cells = ex.size
                        n_low = (ex < 5).sum()
                        pct_low = n_low / n_cells * 100
                        out += f"<h4>Chi-Square Test of Independence</h4>"
                        out += f"<table class='apa'><tr><th>Statistic</th><th>Value</th><th>df</th><th>p-value</th><th>Cramér's V</th></tr>"
                        p_str = f"<span class='sig'>{self.fmt(p, True)}</span>" if p < 0.05 else self.fmt(p, True)
                        _pf = lambda pv: (f"<span class='sig'>{self.fmt(pv, True)}</span>" if pv < 0.05 else self.fmt(pv, True))
                        _vlab = "Phi (= V)" if xtab_no_margins.shape == (2, 2) else "Cramér's V"
                        out += f"<tr><td>Pearson Chi-Square (N = {int(n_total)})</td><td>{self.fmt(chi2)}</td><td>{dof}</td><td>{p_str}</td><td>{self.fmt(cramers_v)}</td></tr>"
                        try:
                            _g, _gp, _gd, _ = stats.chi2_contingency(xtab_no_margins, correction=False, lambda_="log-likelihood")
                            out += f"<tr><td>Likelihood Ratio (G&sup2;)</td><td>{self.fmt(_g)}</td><td>{_gd}</td><td>{_pf(_gp)}</td><td>—</td></tr>"
                        except Exception:
                            pass
                        if xtab_no_margins.shape == (2, 2):
                            _yc, _yp, _yd, _ = stats.chi2_contingency(xtab_no_margins, correction=True)
                            out += f"<tr><td>Continuity Correction (Yates)</td><td>{self.fmt(_yc)}</td><td>{_yd}</td><td>{_pf(_yp)}</td><td>—</td></tr>"
                            _or, _fp = stats.fisher_exact(xtab_no_margins.values)
                            out += f"<tr><td>Fisher's Exact Test (two-sided)</td><td>OR = {self.fmt(_or)}</td><td>—</td><td>{_pf(_fp)}</td><td>—</td></tr>"
                        out += f"</table><div style='font-size:12px;color:#6B7280;'>Effect size: {_vlab} computed from the uncorrected Pearson &chi;&sup2; (R: <code>chisq.test(correct = FALSE)</code>; <code>fisher.test</code> for the exact p-value; OR is the sample odds ratio).</div>"
                        # ENHANCEMENT: Flag expected cell count violations (Cohen, 1988; Cochran, 1954 rule)
                        if pct_low > 20:
                            out += (f"<div style='background:#FEF9F0; border-left:2px solid #C89A4A; padding:8px 12px; "
                                    f"margin:8px 0; font-size:13px;'>"
                                    f"⚠ <b>Expected Cell Count Assumption Violated:</b> {n_low} of {n_cells} cells ({pct_low:.0f}%) "
                                    f"have expected counts &lt; 5 (Cochran, 1954 rule: ≤ 20% allowed). "
                                    f"The chi-square result may be unreliable. Consider: collapsing categories, "
                                    f"using Fisher's Exact Test (for 2×2 tables), or collecting more data.</div>")
                        elif n_low > 0:
                            out += (f"<div style='background:#EFF3F8; border-left:2px solid #334155; padding:6px 12px; "
                                    f"margin:8px 0; font-size:13px;'>"
                                    f"ℹ {n_low} cell(s) with expected count &lt; 5 ({pct_low:.0f}% of cells) — within the "
                                    f"acceptable range (≤ 20%). Chi-square results are generally trustworthy.</div>")
                    except Exception as e:
                        out += f"<p class='warn'>Chi-Square test could not be computed: {str(e)}</p>"
                out += "<hr>"
                
        out += "<div class='interpret'><i>Note.</i> <b>Interpretation:</b> A significant Pearson Chi-Square (p &lt; .05) indicates that the row and column categorical variables are dependent.</div>"

        tv = ResultView(); tv.setHtml(out)
        self.desc_tabs.addTab(tv, f"Crosstabs ({timestamp})")
        self.desc_tabs.setCurrentIndex(self.desc_tabs.count() - 1)
