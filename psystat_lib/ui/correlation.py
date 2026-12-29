"""The Correlation module: settings, computation and results."""
from datetime import datetime

import numpy as np
import pandas as pd
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (QAbstractItemView, QComboBox, QLabel, QListWidget, QMessageBox, QPushButton, QVBoxLayout,
    QWidget)

from psystat_lib import libs
from psystat_lib.helpers import _assert_variation
from psystat_lib.libs import _get_pingouin, _lazy_load_statsmodels, Figure, matplotlib, MATPLOTLIB_AVAILABLE
from psystat_lib.widgets import ResultView
from psystat_lib.engines import ranks


class CorrelationMixin:
    def init_correlation_tab(self):
        cw = QWidget()
        cl = QVBoxLayout(cw)
        cl.setAlignment(Qt.AlignmentFlag.AlignTop)
        
        self.add_info_box(cl, "<b>Correlation:</b> Used to evaluate the strength and direction of a linear relationship between two numeric variables. It tells you if they move together (positive) or in opposite directions (negative).")


        cl.addWidget(QLabel("Method:"))
        self.corr_method = QComboBox()
        self.corr_method.addItems(["Pearson (Parametric)", "Spearman (Non-Parametric)", "Kendall's tau-b (Non-Parametric, small samples or many ties)"])
        cl.addWidget(self.corr_method)

        cl.addWidget(QLabel("Missing Value Handling:"))
        self.corr_missing = QComboBox()
        self.corr_missing.addItems(["Listwise Deletion (exclude case if ANY variable missing)", "Pairwise Deletion (use all available data per pair)"])
        self.corr_missing.setToolTip(
            "Listwise: every correlation in the matrix uses the same N (rows with any missing value across "
            "all selected variables are dropped). Conservative and guarantees a consistent, valid covariance "
            "structure, but discards usable data.\n\n"
            "Pairwise: each correlation uses all cases with non-missing data for that specific pair, so N can "
            "differ cell-to-cell. Uses more of your data, but with enough missingness the resulting matrix is "
            "not guaranteed to be positive semi-definite (a mathematical requirement for some downstream "
            "techniques, e.g. factor analysis or SEM run on a correlation matrix directly)."
        )
        cl.addWidget(self.corr_missing)

        cl.addWidget(QLabel("Multiple Comparisons Correction:"))
        self.corr_correction = QComboBox()
        self.corr_correction.addItems(["None (raw p-values)", "Bonferroni", "Benjamini-Hochberg (FDR)"])
        self.corr_correction.setToolTip(
            "When testing many correlations at once, each individual test still carries a 5% false-positive "
            "risk, so the chance that AT LEAST ONE comes out 'significant' purely by chance grows quickly with "
            "the number of variables. Bonferroni is the strictest, simplest correction (controls the chance of "
            "ANY false positive); Benjamini-Hochberg FDR is less conservative (controls the expected PROPORTION "
            "of false positives among significant results) and retains more power -- a common practical choice "
            "when screening many correlations exploratively."
        )
        cl.addWidget(self.corr_correction)
        
        self.corr_vars = QListWidget()
        self.corr_vars.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.corr_vars.setMinimumHeight(150)
        self.setup_list_selection(cl, "Select Variables:", self.corr_vars, "Correlation Variables")

        self.corr_covs = QListWidget()
        self.corr_covs.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.corr_covs.setMinimumHeight(80)
        self.setup_list_selection(cl, "Control for (optional, gives partial correlations):", self.corr_covs, "Covariates")
        
        btn = QPushButton("▶ Run Correlation")
        self._btn_run_corr = btn
        btn.clicked.connect(self.run_correlation)
        cl.addWidget(btn)
        
        tab, self.corr_tabs = self.create_split_module(cw, bank=self.build_bank_panel())
        self.tabs.addWidget(tab)

    def run_correlation(self):
        pg = _get_pingouin()  # deferred import
        self._lock_run_btn('_btn_run_corr', 'Running…')
        QTimer.singleShot(50, lambda: self._unlock_run_btn('_btn_run_corr', '▶ Run Correlation'))
        if self.df is None: return
        if not _lazy_load_statsmodels():
            QMessageBox.critical(self, "Missing Library",
                "statsmodels is required for correlation analysis.\n"
                "Install with: pip install statsmodels")
            return
        selected = [item.text() for item in self.corr_vars.selectedItems()]
        if not selected:
            selected = [self.corr_vars.item(i).text() for i in range(self.corr_vars.count())]
        if len(selected) < 2: return
        
        method = self.corr_method.currentText().split("'")[0].split()[0].lower()
        covs = [item.text() for item in self.corr_covs.selectedItems()]
        selected = [v for v in selected if v not in covs]
        if len(selected) < 2:
            QMessageBox.warning(self, "Too Few Variables", "Select at least two variables that are not also control variables."); return
        if covs and method == "kendall":
            QMessageBox.warning(self, "Not Available", "Partial correlations are available for Pearson and Spearman only."); return
        r_symbol = {"pearson": "r", "spearman": "r<sub>s</sub>", "kendall": "τ<sub>b</sub>"}[method]
        is_pairwise = "Pairwise" in self.corr_missing.currentText()
        
        out = self.get_apa_css() + self.apa_banner()

        r_mat = pd.DataFrame(np.eye(len(selected)), index=selected, columns=selected)
        p_mat = pd.DataFrame(np.zeros((len(selected), len(selected))), index=selected, columns=selected)
        n_mat = pd.DataFrame(np.zeros((len(selected), len(selected)), dtype=int), index=selected, columns=selected)

        if is_pairwise:
            try:
                _assert_variation(self.df[selected].dropna(how='all'), selected, min_n=3, what='the correlation matrix')
            except ValueError as _ve:
                QMessageBox.warning(self, "Cannot run correlation", str(_ve)); return
            # Each cell uses its own maximal available pair -- N can differ cell to cell.
            # No single shared "clean data" exists, so the missing-data note is computed
            # per-variable instead of as one shared listwise drop.
            out += self.build_missing_data_note(self.df, selected + covs, len(self.df[selected + covs].dropna()))
            out += ("<p style='font-size:12.5px; color:#6B7280;'><i>Pairwise deletion in use: the figures above "
                    "describe what listwise deletion would have discarded. Each correlation below instead uses "
                    "its own maximum available N (shown in parentheses), which may differ cell to cell.</i></p>")
        else:
            data = self.df[selected + covs].dropna()
            try:
                _assert_variation(data, selected + covs, min_n=3 + len(covs), what='the correlation matrix')
            except ValueError as _ve:
                QMessageBox.warning(self, "Cannot run correlation", str(_ve)); return
            out += self.build_missing_data_note(self.df, selected + covs, len(data))

        out += f"<h2>{method.capitalize()} {'Partial ' if covs else ''}Correlation Matrix ({'Pairwise' if is_pairwise else 'Listwise'} Deletion)</h2>"
        if covs:
            out += f"<p>Partial correlations, controlling for <b>{', '.join(covs)}</b>.</p>"

        # --- Pass 1: compute every unique pairwise correlation first (without rendering),
        # so a multiple-comparisons correction can be applied across the full set of
        # p-values before anything is drawn -- the correction needs to know about every
        # test in the family at once, not just the ones rendered so far. ---
        cell_results = {}  # (var1, var2) unordered pair -> (r, p, n)
        for i, var1 in enumerate(selected):
            for j, var2 in enumerate(selected):
                if i >= j:
                    continue
                if is_pairwise:
                    pair_data = self.df[[var1, var2] + covs].dropna()
                else:
                    pair_data = data
                n_pair = len(pair_data)
                if n_pair < 3:
                    r, p = np.nan, np.nan
                else:
                    r, p = ranks.correlation(pair_data[var1], pair_data[var2], method, pair_data[covs] if covs else None)
                cell_results[(var1, var2)] = (r, p, n_pair)
                r_mat.loc[var1, var2] = r; r_mat.loc[var2, var1] = r
                p_mat.loc[var1, var2] = p; p_mat.loc[var2, var1] = p
                n_mat.loc[var1, var2] = n_pair; n_mat.loc[var2, var1] = n_pair

        correction_choice = self.corr_correction.currentText()
        corrected_lookup = {}
        if "None" not in correction_choice:
            pair_keys = [k for k, v in cell_results.items() if not pd.isna(v[1])]
            raw_ps = [cell_results[k][1] for k in pair_keys]
            if raw_ps:
                try:
                    method_code = 'bonferroni' if 'Bonferroni' in correction_choice else 'fdr_bh'
                    _, p_corr, _, _ = libs.multipletests(raw_ps, alpha=0.05, method=method_code)
                    corrected_lookup = dict(zip(pair_keys, p_corr))
                except Exception as _mt_e:
                    import sys as _s; print(f"[PsyStat] multipletests failed: {_mt_e}", file=_s.stderr)

        strongest = None  # (abs_r, var1, var2, r, p, n)
        for k, (r, p, n_pair) in cell_results.items():
            if not pd.isna(r) and (strongest is None or abs(r) > strongest[0]):
                strongest = (abs(r), k[0], k[1], r, p, n_pair)

        # --- Pass 2: render the table using the already-computed matrix + corrections ---
        out += "<table class='apa'><tr><th>Variable</th>"
        for col in selected: out += f"<th>{col}</th>"
        out += "</tr>"
        
        for i, var1 in enumerate(selected):
            out += f"<tr><td style='text-align:left;'><b>{var1}</b></td>"
            for j, var2 in enumerate(selected):
                if i == j: 
                    out += "<td>-</td>"
                else:
                    key = (var1, var2) if (var1, var2) in cell_results else (var2, var1)
                    r, p, n_pair = cell_results.get(key, (np.nan, np.nan, 0))
                    p_corr = corrected_lookup.get(key, None)
                    stars = "" if pd.isna(p) else ("***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "")
                    n_suffix = f"<br><span style='font-size:11px;color:#9CA3AF;'>(n={n_pair})</span>" if is_pairwise else ""

                    sig_for_color = (not pd.isna(p_corr)) if p_corr is not None else (not pd.isna(p) and p < 0.05)
                    if p_corr is not None:
                        sig_for_color = (not pd.isna(p_corr)) and p_corr < 0.05

                    p_line = f"({self.apa_p(p)})"
                    if p_corr is not None:
                        p_line += f"<br>(corrected {self.apa_p(p_corr)})"
                    
                    if sig_for_color:
                        val = f"<span class='sig'>{self.fmt(r)}{stars}</span><br><span style='font-size:12px;color:#6B7280;'>{p_line}</span>{n_suffix}"
                    else:
                        val = f"{self.fmt(r)}{stars}<br><span style='font-size:12px;color:#6B7280;'>{p_line}</span>{n_suffix}"
                    out += f"<td>{val}</td>"
            out += "</tr>"
            
        out += "</table><p style='font-size:13px;'><i>* p < .05, ** p < .01, *** p < .001 (uncorrected). Bolded values are significant after any correction applied below.</i></p>"
        out += "<div class='interpret'><i>Note.</i> <b>Interpretation (Cohen, 1988):</b> Effect sizes for correlations: <i>r</i> &approx; .10 (Small), .30 (Medium), .50 (Large). Significant values are bolded.</div>"
        if method == "kendall":
            out += "<p style='font-size:12.5px;color:#6B7280;'>Kendall's τ is on a different scale from <i>r</i>: the same relationship gives a smaller number, so Cohen's benchmarks do not apply to it.</p>"
        if "None" not in correction_choice:
            n_tests = len([v for v in cell_results.values() if not pd.isna(v[1])])
            out += (
                f"<div style='background:#F8F7F5; border-left:2px solid #C5C2BE; padding:8px 12px; margin:10px 0; "
                f"font-size:13px; color:#1B5E3B;'><b>{correction_choice} correction applied</b> across "
                f"{n_tests} pairwise tests. Bolding above now reflects the corrected p-value, not the raw one.</div>"
            )
        
        min_n_used = int(n_mat.values[~np.eye(len(selected), dtype=bool)].min()) if len(selected) > 1 else len(self.df)
        out += self.build_sample_size_warning(min_n_used, "correlation")
        
        if strongest is not None:
            _, v1, v2, r_s, p_s, n_s = strongest
            out += self.build_apa_writeup("Correlation", {
                "method": method.capitalize(), "var1": v1, "var2": v2,
                "r": r_s, "p": p_s, "n": n_s, "covs": covs
            })
        
        tv = ResultView(); tv.setHtml(out)
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.corr_tabs.addTab(tv, f"Correlation ({timestamp})")
        self.corr_tabs.setCurrentIndex(self.corr_tabs.count() - 1)

        # ── ENHANCEMENT: Separate p-value matrix tab (SPSS / JASP style) ────
        try:
            out_p = self.get_apa_css() + self.apa_banner() + f"<h2>Significance (p-value) Matrix</h2>"
            out_p += ("<p style='font-size:12.5px;color:#6B7280;'>"
                      "Each cell shows the two-tailed p-value for the corresponding pair. "
                      "Significant at α = .05 are highlighted.</p>")
            out_p += "<table class='apa'><tr><th>Variable</th>"
            for col in selected: out_p += f"<th>{col}</th>"
            out_p += "</tr>"
            for i, var1 in enumerate(selected):
                out_p += f"<tr><td style='text-align:left;'><b>{var1}</b></td>"
                for j, var2 in enumerate(selected):
                    if i == j:
                        out_p += "<td style='background:#F3F4F6;'>—</td>"
                    else:
                        key = (var1, var2) if (var1, var2) in cell_results else (var2, var1)
                        _, p_val, n_pair = cell_results.get(key, (np.nan, np.nan, 0))
                        p_corr = corrected_lookup.get(key, None)
                        p_show = p_corr if p_corr is not None else p_val
                        if pd.isna(p_show):
                            out_p += "<td>—</td>"
                        elif p_show < 0.05:
                            out_p += f"<td><span class='sig'><b>{self.fmt(p_show, True)}</b></span></td>"
                        else:
                            out_p += f"<td>{self.fmt(p_show, True)}</td>"
                out_p += "</tr>"
            out_p += "</table>"
            if "None" not in correction_choice:
                out_p += (f"<p style='font-size:12px;color:#6B7280;'><i>Showing "
                          f"{correction_choice}-corrected p-values.</i></p>")
            tv_p = ResultView(); tv_p.setHtml(out_p)
            self.corr_tabs.addTab(tv_p, f"p-values ({timestamp})")
        except Exception:
            pass

        # ── ENHANCEMENT: 95% CI matrix tab (Fisher's Z) ───────────────────────
        try:
            out_ci = self.get_apa_css() + self.apa_banner() + f"<h2>95% Confidence Intervals for {r_symbol} (Fisher's Z)</h2>"
            out_ci += ("<p style='font-size:12.5px;color:#6B7280;'>"
                       "CIs computed via Fisher's Z transformation: "
                       "Z' = arctanh(r), CI on Z scale, back-transformed to r. "
                       + {"pearson": "", "spearman": "Standard error after Bonett and Wright (2000). ",
                          "kendall": "Standard error after Bonett and Wright (2000). "}[method] +
                       "CIs are not adjusted for multiple comparisons.</p>")
            out_ci += "<table class='apa'><tr><th>Variable</th>"
            for col in selected: out_ci += f"<th>{col}</th>"
            out_ci += "</tr>"
            for i, var1 in enumerate(selected):
                out_ci += f"<tr><td style='text-align:left;'><b>{var1}</b></td>"
                for j, var2 in enumerate(selected):
                    if i == j:
                        out_ci += "<td style='background:#F3F4F6;'>—</td>"
                    else:
                        key = (var1, var2) if (var1, var2) in cell_results else (var2, var1)
                        r_val, p_val, n_pair = cell_results.get(key, (np.nan, np.nan, 0))
                        ci_lo, ci_hi = ranks.correlation_ci(r_val, n_pair, method, len(covs))
                        if pd.isna(ci_lo):
                            out_ci += "<td>N/A</td>"
                        else:
                            sig   = (ci_lo > 0 or ci_hi < 0)  # CI excludes 0
                            cell_str = (f"{r_symbol} = {self.fmt(r_val)}<br>"
                                        f"<span style='font-size:11px;'>"
                                        f"[{self.fmt(ci_lo)}, {self.fmt(ci_hi)}]</span>")
                            if sig:
                                out_ci += f"<td><span class='sig'>{cell_str}</span></td>"
                            else:
                                out_ci += f"<td>{cell_str}</td>"
                out_ci += "</tr>"
            out_ci += "</table>"
            tv_ci = ResultView(); tv_ci.setHtml(out_ci)
            self.corr_tabs.addTab(tv_ci, f"95% CIs ({timestamp})")
        except Exception:
            pass

        # --- Modern diagonal correlation heatmap (lower triangle only) ---
        if MATPLOTLIB_AVAILABLE:
            try:
                heat_widget = self.build_correlation_heatmap(r_mat, p_mat, method + (" partial" if covs else ""))
                if heat_widget is not None:
                    self.corr_tabs.addTab(heat_widget, f"Heatmap ({timestamp})")
            except Exception:
                pass

        self.corr_tabs.setCurrentIndex(self.corr_tabs.count() - 1)

    def build_correlation_heatmap(self, r_mat, p_mat, method):
        """
        Builds a publication-ready, lower-triangle-only correlation heatmap (the
        upper triangle and diagonal are masked, matching the modern style popularized
        by seaborn's corrplot examples and JASP's correlation matrix plot). Significant
        cells (p < .05) are annotated with an asterisk. Returns a QWidget for the
        results tab, or None if too few variables are present.
        """
        n = r_mat.shape[0]
        if n < 2:
            return None
        labels = r_mat.columns.tolist()
        mask = np.triu(np.ones((n, n), dtype=bool), k=0)  # hide diagonal + upper triangle
        vals = r_mat.values.copy()
        vals_masked = np.ma.array(vals, mask=mask)

        fig = Figure(figsize=(max(5, n * 0.9), max(4, n * 0.8)))
        ax = fig.add_subplot(111)
        is_dark = self.is_dark_mode
        if is_dark:
            fig.patch.set_facecolor('#1F2937'); ax.set_facecolor('#1F2937')
        import matplotlib.cm as cm
        try:
            cmap = matplotlib.colormaps['RdBu_r']
        except Exception:
            cmap = cm.get_cmap('RdBu_r')
        cmap = cmap.copy()
        cmap.set_bad(color=(0, 0, 0, 0))  # masked cells fully transparent

        im = ax.imshow(vals_masked, cmap=cmap, vmin=-1, vmax=1, aspect='equal')

        ax.set_xticks(range(n)); ax.set_yticks(range(n))
        ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=9)
        ax.set_yticklabels(labels, fontsize=9)
        tick_color = 'white' if is_dark else 'black'
        ax.tick_params(colors=tick_color)
        for spine in ax.spines.values():
            spine.set_visible(False)

        for i in range(n):
            for j in range(n):
                if mask[i, j]:
                    continue
                r_val = r_mat.values[i, j]
                p_val = p_mat.values[i, j]
                star = "*" if p_val < 0.05 else ""
                text_color = 'white' if abs(r_val) > 0.55 else ('#E5E7EB' if is_dark else '#111827')
                ax.text(j, i, f"{r_val:.2f}{star}", ha='center', va='center', fontsize=8.5, color=text_color)

        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(colors=tick_color)
        title_color = 'white' if is_dark else 'black'
        ax.set_title(f"{method.capitalize()} Correlation Heatmap", fontweight='bold', color=title_color, fontsize=13)
        fig.tight_layout(pad=1.5)

        chart = self.make_zoomable_chart(fig)
        wrapper = QWidget()
        wl = QVBoxLayout(wrapper)
        note = QLabel("Lower-triangle heatmap. Color intensity = correlation strength. * indicates p < .05.")
        note.setObjectName("InfoLabel")
        note.setWordWrap(True)
        wl.addWidget(note)
        wl.addWidget(chart)
        return wrapper
