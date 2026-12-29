"""The Clusters module: settings, computation and results."""
from datetime import datetime

import numpy as np
import scipy.stats as stats
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QFormLayout, QGroupBox, QLabel,
    QListWidget, QMessageBox, QPushButton, QSizePolicy, QSpinBox, QVBoxLayout, QWidget)

from psystat_lib import libs
from psystat_lib.background import _cancellable
from psystat_lib.engines.mixture import _fit_lpa, _LPA_MODEL_LABELS, _LPA_MODELS
from psystat_lib.helpers import _assert_variation
from psystat_lib.libs import _lazy_load_sklearn, Figure, MATPLOTLIB_AVAILABLE, SKLEARN_AVAILABLE
from psystat_lib.widgets import _make_err_tab, ResultView


class ClustersMixin:
    def init_lca_tab(self):
        cw = QWidget()
        cl = QVBoxLayout(cw)
        cl.setAlignment(Qt.AlignmentFlag.AlignTop)
        
        if not SKLEARN_AVAILABLE:
            lbl = QLabel("Missing scikit-learn module. Cannot run cluster analysis.")
            lbl.setWordWrap(True); lbl.setMinimumWidth(10)
            cl.addWidget(lbl)
            tab, self.lca_tabs = self.create_split_module(cw, bank=self.build_bank_panel())
            self.tabs.addWidget(tab); return

        self.add_info_box(cl, "<b>Latent Class / Profile Analysis:</b> Discover hidden categorical subgroups (classes/profiles) in your population based on continuous variables using Gaussian Mixture Modeling (LPA) or standard K-Means.")

        lg = QGroupBox("Configuration")
        lg.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        lgl = QVBoxLayout(lg)
        lgl.setSpacing(5)

        self.lca_vars = QListWidget(); self.lca_vars.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.lca_vars.setMinimumHeight(150)
        self.setup_list_selection(lgl, "Variables (Indicators):", self.lca_vars, "Indicators")
        
        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows) # Corrected Fluid Layout Fix
        self.lca_method = QComboBox()
        self.lca_method.addItems(["Latent Profile Analysis (Gaussian Mixture)", "K-Means Clustering", "Hierarchical Clustering"])
        self.lca_k = QSpinBox(); self.lca_k.setRange(2, 20); self.lca_k.setValue(3)
        
        self.lca_cov = QComboBox()
        self.lca_cov.addItems([_LPA_MODEL_LABELS[m] for m in _LPA_MODELS])
        self.lca_cov.setCurrentIndex(_LPA_MODELS.index('EEI'))     # tidyLPA's default: equal variances, no within-class correlations (stable)
        self.lca_cov.setToolTip(
            "Covariance structure of the Gaussian mixture (LPA only); names follow R's mclust.\n"
            "Equal (E) = shared across classes, Varying (V) = free per class; spherical/diagonal models assume\n"
            "uncorrelated indicators within a class (local independence), full models allow within-class correlations.\n"
            "Default EEI (as in tidyLPA): the most parsimonious, stable structure. Unconstrained models (VVV) often split off a tiny\n"
            "'outlier' class; use the comparison table (BIC) before choosing a less constrained structure.")
        self.lca_compare_all = QCheckBox("Also compare all six covariance structures (BIC table, as mclust)")
        self.lca_compare_all.setChecked(False)
        form.addRow("Extraction Method:", self.lca_method)
        form.addRow("Number of Classes/Clusters (k):", self.lca_k)
        form.addRow("Covariance structure (LPA):", self.lca_cov)
        form.addRow("", self.lca_compare_all)
        lgl.addLayout(form)
        
        btn = QPushButton("▶ Run Latent Profile / Cluster Analysis")
        self._btn_run_lca = btn
        btn.setStyleSheet("margin-top: 10px;")
        btn.clicked.connect(self.run_lca)
        lgl.addWidget(btn)
        
        cl.addWidget(lg)
        
        tab, self.lca_tabs = self.create_split_module(cw, bank=self.build_bank_panel())
        self.tabs.addWidget(tab)

    @_cancellable
    def run_lca(self):
        self._lock_run_btn('_btn_run_lca', 'Running…')
        QTimer.singleShot(50, lambda: self._unlock_run_btn('_btn_run_lca', '▶ Run Latent Profile / Cluster Analysis'))
        if self.df is None or not SKLEARN_AVAILABLE: return
        selected = [item.text() for item in self.lca_vars.selectedItems()]
        if not selected:
            selected = [self.lca_vars.item(i).text() for i in range(self.lca_vars.count())]
        if len(selected) < 2:
            QMessageBox.warning(self, "Too Few Variables", "Please select at least 2 variables for LCA/LPA.")
            return
        # Lazy-load sklearn on first run (shows wait cursor during import)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            if not _lazy_load_sklearn():
                QApplication.restoreOverrideCursor()
                QMessageBox.critical(self, "Module Missing", "scikit-learn could not be loaded.")
                return
        finally:
            QApplication.restoreOverrideCursor()

        method = self.lca_method.currentText()
        k      = self.lca_k.value()
        is_lpa = "Latent Profile" in method

        try:
            raw_data = self.df[selected].dropna()
            _assert_variation(raw_data, selected, min_n=len(selected) + 2, what='the cluster analysis')
            total_n  = len(self.df[selected])
            clean_n  = len(raw_data)

            # ── Standardise for extraction only; keep raw for reporting ────────
            z_data = (raw_data - raw_data.mean()) / raw_data.std()

            timestamp = datetime.now().strftime("%H:%M:%S")

            # ══════════════════════════════════════════════════════════════════
            # 1.  FIT THE REQUESTED MODEL
            # ══════════════════════════════════════════════════════════════════
            if "K-Means" in method:
                model  = libs.KMeans(n_clusters=k, random_state=42, n_init=20)
                labels = self._compute("Clustering the cases…", model.fit_predict, z_data)
                probs  = None
            elif "Hierarchical" in method:
                model  = libs.AgglomerativeClustering(n_clusters=k)
                labels = self._compute("Clustering the cases…", model.fit_predict, z_data)
                probs  = None
            else:   # Latent Profile Analysis (Gaussian Mixture)
                _cov_model = self.lca_cov.currentText().split(" ")[0]
                _lpa_main = self._compute(f"Fitting {k} profiles…", _fit_lpa, z_data.to_numpy(dtype=float), k, _cov_model, n_starts=40)
                model  = _lpa_main
                labels = _lpa_main['labels']
                probs  = _lpa_main['resp']

            # Add class labels (1-based) and raw data
            result_df          = raw_data.copy()
            result_df['_Class'] = labels + 1

            # ── Class sizes ────────────────────────────────────────────────────
            _vc_lca = result_df['_Class'].value_counts()
            try:
                counts = _vc_lca.sort_index()
            except TypeError:
                counts = _vc_lca.reindex(sorted(_vc_lca.index, key=lambda x: str(x)))
            n_total = len(result_df)

            # ══════════════════════════════════════════════════════════════════
            # 2.  MULTI-K MODEL FIT COMPARISON  (LPA only, k-1 through k+2)
            # ══════════════════════════════════════════════════════════════════
            fit_rows = []
            if is_lpa:
                for ki in range(max(2, k - 1), k + 3):
                    try:
                        _fk = _lpa_main if ki == k else self._compute(f"Comparing models: {ki} profiles…", _fit_lpa, z_data.to_numpy(dtype=float), ki, _cov_model, n_starts=40)
                        _info_ki = _fk
                        labs_ki = _fk['labels']
                        probs_ki = _fk['resp']
                        aic_ki, bic_ki, abic_ki = _fk['aic'], _fk['bic'], _fk['abic']
                        ent_ki = _fk['entropy']
                        # Mean posterior probability diagonal
                        pp_diag = []
                        for c in range(ki):
                            mask = labs_ki == c
                            if mask.sum() > 0:
                                pp_diag.append(probs_ki[mask, c].mean())
                        mean_pp = np.mean(pp_diag) if pp_diag else np.nan
                        fit_rows.append({
                            'k': ki, 'AIC': aic_ki, 'BIC': bic_ki, 'aBIC': abic_ki,
                            'Entropy': ent_ki, 'Mean Posterior Prob': mean_pp, 'LL': float(_fk['ll']),
                            'Replic': f"{_info_ki['n_replicated']}/{_info_ki['n_valid'] if _info_ki['n_valid'] else _info_ki['n_starts']}",
                            'Fallback': _info_ki['degenerate_fallback'], 'MinN': _info_ki['min_class'],
                            '_selected': ki == k
                        })
                    except Exception:
                        pass

            # ══════════════════════════════════════════════════════════════════
            # 3.  POSTERIOR PROBABILITY TABLE  (LPA only)
            # ══════════════════════════════════════════════════════════════════
            pp_table_html = ""
            if probs is not None:
                pp_table_html += "<h3>Average Posterior Probabilities of Class Membership</h3>"
                pp_table_html += ("<div class='interpret'><i>Note.</i> Diagonal values (bolded) are average "
                                  "posterior probabilities for members assigned to that class. "
                                  "Values ≥ .70 indicate acceptable separation (Nagin, 2005). "
                                  "Off-diagonal values show average probability of being in another class.</div>")
                pp_table_html += "<table class='apa'><tr><th>Assigned Class</th>"
                for c in range(k):
                    pp_table_html += f"<th>Class {c+1} Prob</th>"
                pp_table_html += "<th>Class N</th><th>Class %</th></tr>"
                for c_assigned in range(k):
                    mask = labels == c_assigned
                    if mask.sum() == 0:
                        continue
                    pp_table_html += f"<tr><td><b>Class {c_assigned+1}</b></td>"
                    for c_col in range(k):
                        val  = probs[mask, c_col].mean()
                        cell = f"<b>{self.fmt(val)}</b>" if c_col == c_assigned else self.fmt(val)
                        # Colour-code low diagonal
                        if c_col == c_assigned and val < 0.70:
                            cell = f"<span style='color:#B85450; font-weight:bold;'>{self.fmt(val)} ⚠</span>"
                        pp_table_html += f"<td>{cell}</td>"
                    cnt = mask.sum()
                    pp_table_html += f"<td>{cnt}</td><td>{self.fmt(cnt/n_total*100)}%</td></tr>"
                pp_table_html += "</table>"

            # ══════════════════════════════════════════════════════════════════
            # 4.  CLASS PROFILES  (Means ± SD, raw scale)
            # ══════════════════════════════════════════════════════════════════
            profile_html = "<h3>Class Profiles — Means and Standard Deviations (Raw Scale)</h3>"
            profile_html += "<table class='apa'><tr><th>Variable</th>"
            for c in range(1, k + 1):
                n_c = (result_df['_Class'] == c).sum()
                profile_html += f"<th>Class {c}<br><small>N={n_c}, {self.fmt(n_c/n_total*100)}%</small></th>"
            profile_html += "<th>Overall M (SD)</th></tr>"

            means_by_class  = {}   # {c: {var: mean}} — for profile plot
            for var in selected:
                profile_html += f"<tr><td style='text-align:left;'><b>{var}</b></td>"
                row_means = []
                for c in range(1, k + 1):
                    grp   = result_df[result_df['_Class'] == c][var]
                    m, sd = grp.mean(), grp.std()
                    row_means.append(m)
                    means_by_class.setdefault(c, {})[var] = m
                    profile_html += f"<td>{self.fmt(m)} <span style='color:#6B7280;'>({self.fmt(sd)})</span></td>"
                ov_m, ov_sd = result_df[var].mean(), result_df[var].std()
                profile_html += f"<td>{self.fmt(ov_m)} ({self.fmt(ov_sd)})</td></tr>"
            profile_html += "</table>"
            profile_html += ("<div class='interpret'><i>Note.</i> Values shown as Mean (SD) on the original raw scale. "
                             "Classes are numbered by the algorithm's internal ordering — not by any theoretical hierarchy. "
                             "Rename classes based on their theoretical meaning after inspecting the profile plot.</div>")

            # ══════════════════════════════════════════════════════════════════
            # 5.  ONE-WAY ANOVAs: do classes differ on each indicator?
            # ══════════════════════════════════════════════════════════════════
            anova_html = "<h3>Class Discrimination — One-Way ANOVA per Indicator</h3>"
            anova_html += ("<div class='interpret'><i>Note.</i> A significant F-test indicates the classes differ "
                           "meaningfully on that variable, supporting its discriminant validity as a class indicator. "
                           "η² = SS_between / SS_total (partial effect size; ≥ .01 small, ≥ .06 medium, ≥ .14 large).</div>")
            anova_html += "<table class='apa'><tr><th>Variable</th><th>F</th><th>df₁</th><th>df₂</th><th>p</th><th>η²</th></tr>"
            for var in selected:
                groups_var = [result_df[result_df['_Class'] == c][var].dropna().values for c in range(1, k + 1)]
                groups_var = [g for g in groups_var if len(g) > 1]
                if len(groups_var) < 2:
                    continue
                try:
                    f_stat, p_val = stats.f_oneway(*groups_var)
                    # η²
                    grand_mean   = result_df[var].mean()
                    ss_between   = sum(len(g) * (g.mean() - grand_mean)**2 for g in groups_var)
                    ss_total     = sum((result_df[var] - grand_mean)**2)
                    eta2         = ss_between / ss_total if ss_total > 0 else np.nan
                    df1          = k - 1
                    df2          = n_total - k
                    p_cell       = f"<span class='sig'>{self.apa_p(p_val)}</span>" if p_val < 0.05 else self.apa_p(p_val)
                    anova_html  += f"<tr><td style='text-align:left;'><b>{var}</b></td><td>{self.fmt(f_stat)}</td><td>{df1}</td><td>{df2}</td><td>{p_cell}</td><td>{self.fmt(eta2)}</td></tr>"
                except Exception:
                    anova_html  += f"<tr><td>{var}</td><td colspan='5'>Could not compute ANOVA</td></tr>"
            anova_html += "</table>"

            # ══════════════════════════════════════════════════════════════════
            # 6.  ASSEMBLE MAIN RESULTS HTML
            # ══════════════════════════════════════════════════════════════════
            out = self.get_apa_css() + self.apa_banner()
            out += (
                f"<h2>{'Latent Profile Analysis' if is_lpa else method} — k = {k} Classes</h2>"
                f"<div style='background:#F8F7F5; border-left:2px solid #C5C2BE; padding:8px 12px; "
                f"margin:10px 0; font-size:13px; color:#1B5E3B;'>"
                f"<b>Analysis Note:</b> Variables: <b>{', '.join(selected)}</b> &nbsp;|&nbsp; "
                f"Total N: <b>{total_n}</b> &nbsp;|&nbsp; "
                f"Complete cases: <b>{clean_n}</b>"
                + (f" &nbsp;|&nbsp; <b>{total_n - clean_n} excluded</b> (missing data)." if clean_n < total_n else ".")
                + f" &nbsp;|&nbsp; Method: <b>{method}</b>" + (f" &nbsp;|&nbsp; Covariance structure: <b>{_cov_model}</b> (mclust notation)" if is_lpa else "") + f" &nbsp;|&nbsp; Classes extracted: <b>{k}</b>."
                + (f" Extraction on z-standardised data; profiles reported on raw scale." if is_lpa else "")
                + "</div>"
            )

            # Model fit comparison table (LPA only)
            if fit_rows:
                out += "<h3>Model Fit Comparison across k</h3>"
                out += ("<div class='interpret'><i>Note.</i> <b>Lower AIC and BIC = better fit.</b> "
                        "aBIC (sample-size adjusted BIC) is more accurate in smaller samples. "
                        "<b>Entropy ≥ .80</b> indicates good class separation. "
                        "<b>Mean posterior probability ≥ .70</b> is acceptable (Nagin, 2005). "
                        "The highlighted row is the model you selected. Consider both statistical "
                        "fit and interpretability when choosing k.</div>")
                out += ("<table class='apa'><tr><th>k</th><th>Log-lik.</th><th>AIC</th><th>BIC</th><th>aBIC</th>"
                        "<th>Entropy</th><th>Mean Post. Prob.</th><th>Smallest class (n)</th><th>Best solution reproduced (starts)</th></tr>")
                for row in fit_rows:
                    style = "background:#EFF3F8; font-weight:bold;" if row['_selected'] else ""
                    flag  = " ← selected" if row['_selected'] else ""
                    ent_col = (f"<span style='color:#334155; font-weight:bold;'>{self.fmt(row['Entropy'])}</span>"
                               if row['Entropy'] >= 0.80
                               else f"<span style='color:#B85450;'>{self.fmt(row['Entropy'])}</span>")
                    out += (f"<tr style='{style}'><td>{row['k']}{flag}</td><td>{self.fmt(row['LL'])}</td>"
                            f"<td>{self.fmt(row['AIC'])}</td><td>{self.fmt(row['BIC'])}</td>"
                            f"<td>{self.fmt(row['aBIC'])}</td><td>{ent_col}</td>"
                            f"<td>{self.fmt(row['Mean Posterior Prob'])}</td><td>{row['MinN']}</td>"
                            f"<td>{row['Replic']}{' <span style=color:#B85450;>(degenerate)</span>' if row['Fallback'] else ''}</td></tr>")
                out += "</table>"
                out += ("<div class='interpret'><i>Note.</i> Mixtures with free covariance matrices (e.g. mclust's <code>VVV</code>) have an unbounded likelihood: a class of a few cases can "
                        "collapse onto a subspace and fit &lsquo;perfectly&rsquo;. PsyStat therefore runs EM from many starts to a tight tolerance, <b>rejects singular or "
                        "tiny classes</b> (fewer than p+1 cases or a near-singular covariance), and reports how many starts reproduced the best solution; a low "
                        "count means the solution is unstable and k (or the covariance structure) should be reconsidered. Results can differ from R's "
                        "<code>mclust</code>, which starts from hierarchical clustering and does not report this: compare the log-likelihoods of "
                        "<i>non-degenerate</i> solutions rather than the labels.</div>")
                if self.lca_compare_all.isChecked():
                    try:
                        _ks = list(range(max(2, k - 1), k + 3))
                        _Zv = z_data.to_numpy(dtype=float)
                        _grid = {}
                        for _m in _LPA_MODELS:
                            for _kk in _ks:
                                try:
                                    _g = self._compute(f"Comparing covariance structures: {_m} with {_kk} profiles…", _fit_lpa, _Zv, _kk, _m, n_starts=40)
                                    _grid[(_m, _kk)] = (-_g['bic'], _g['degenerate_fallback'], _g['n_replicated'], _g['n_valid'])
                                except Exception:
                                    _grid[(_m, _kk)] = (np.nan, True, 0, 0)
                        _best = max((v[0], key) for key, v in _grid.items() if np.isfinite(v[0]) and not v[1])[1] if any(np.isfinite(v[0]) and not v[1] for v in _grid.values()) else None
                        out += ("<h3>BIC by Covariance Structure and Number of Classes (mclust scale: larger = better)</h3>"
                                "<table class='apa'><tr><th>Structure</th>" + "".join(f"<th>k = {_kk}</th>" for _kk in _ks) + "</tr>")
                        for _m in _LPA_MODELS:
                            out += f"<tr><td style='text-align:left;'><b>{_m}</b></td>"
                            for _kk in _ks:
                                _v = _grid[(_m, _kk)]
                                _txt = "—" if not np.isfinite(_v[0]) else self.fmt(_v[0])
                                if _v[1] and np.isfinite(_v[0]): _txt += "*"
                                if _best == (_m, _kk): _txt = f"<b style='color:#1B5E3B;'>{_txt}</b>"
                                out += f"<td>{_txt}</td>"
                            out += "</tr>"
                        out += ("</table><div class='interpret'><i>Note.</i> BIC is on <code>mclust</code>'s scale (2&middot;logL &minus; npar&middot;ln n): <b>larger is better</b>. "
                                "The best non-degenerate combination is bold. &lsquo;&mdash;&rsquo; = no valid fit; * = only degenerate (singular) solutions were found. "
                                "The six structures are the closed-form <code>mclust</code> models EII, VII, EEI, VVI, EEE and VVV; "
                                "the remaining mclust models (e.g. EVE, VEV) are not implemented.</div>")
                    except Exception as _e:
                        out += f"<p style='color:#B85450;'>Could not compare covariance structures: {_e}</p>"

            # Class sizes
            out += "<h3>Class Sizes</h3>"
            out += "<table class='apa'><tr><th>Class</th><th>N</th><th>Percent</th></tr>"
            for c, cnt in counts.items():
                warn = " <span style='color:#D97706;'>⚠ &lt;5% of sample</span>" if cnt / n_total < 0.05 else ""
                out += f"<tr><td><b>Class {c}</b></td><td>{cnt}</td><td>{self.fmt(cnt/n_total*100)}%{warn}</td></tr>"
            out += "</table>"

            out += pp_table_html
            out += profile_html
            out += anova_html

            out += ("<div class='interpret'><i>Best Practices (Weller et al., 2020; Nylund et al., 2007):</i> "
                    "Select k using a combination of BIC (or aBIC), entropy, and theoretical interpretability. "
                    "Avoid classes with &lt;5% of the sample. "
                    "Report the full model comparison table, not just the selected model. "
                    "Validate classes by predicting distal outcomes or covariates not used in extraction.</div>")

            tv = ResultView(); tv.setHtml(out)
            self.lca_tabs.addTab(tv, f"LCA Results ({timestamp})")

            # ══════════════════════════════════════════════════════════════════
            # 7.  PROFILE PLOT  (standardised means per class — the key visual)
            # ══════════════════════════════════════════════════════════════════
            if MATPLOTLIB_AVAILABLE:
                is_dark = self.is_dark_mode
                bg_fig  = '#1F2937' if is_dark else '#FFFFFF'
                bg_ax   = '#374151' if is_dark else '#F9FAFB'
                fg      = '#E5E7EB' if is_dark else '#111827'
                grid_c  = '#4B5563' if is_dark else '#D1D5DB'

                palette = ['#334155', '#2196A6', '#B85450', '#C89A4A',
                           '#8B5CF6', '#06B6D4', '#EC4899', '#84CC16']

                fig = Figure(figsize=(max(7, len(selected) * 0.9), 5.5))
                fig.patch.set_facecolor(bg_fig)
                ax = fig.add_subplot(111)
                ax.set_facecolor(bg_ax)
                for spine in ax.spines.values():
                    spine.set_edgecolor(grid_c)
                ax.tick_params(colors=fg)
                ax.xaxis.label.set_color(fg)
                ax.yaxis.label.set_color(fg)
                ax.title.set_color(fg)

                x_pos = np.arange(len(selected))

                # Compute standardised means for plotting (z-score each variable globally)
                global_means = raw_data[selected].mean()
                global_sds   = raw_data[selected].std().replace(0, 1)

                for ci in range(1, k + 1):
                    grp   = result_df[result_df['_Class'] == ci][selected]
                    z_means = (grp.mean() - global_means) / global_sds
                    color = palette[(ci - 1) % len(palette)]
                    cnt   = (result_df['_Class'] == ci).sum()
                    ax.plot(x_pos, z_means.values,
                            marker='o', linewidth=2.2, markersize=7,
                            color=color, label=f"Class {ci}  (n={cnt}, {cnt/n_total*100:.0f}%)",
                            zorder=3)
                    ax.fill_between(x_pos, z_means.values, 0,
                                    color=color, alpha=0.07, zorder=1)

                ax.axhline(0, color=grid_c, linewidth=1.0, linestyle='--', zorder=2)
                ax.set_xticks(x_pos)
                _long = len(selected) > 5 or max(len(str(v)) for v in selected) * len(selected) > 48
                ax.set_xticklabels(selected, rotation=30 if _long else 0,
                                   ha='right' if _long else 'center',
                                   fontsize=10, color=fg)
                ax.set_ylabel("Standardised Mean (z-score)", fontsize=11, color=fg)
                ax.set_xlabel("Indicator Variable", fontsize=11, color=fg)
                ax.set_title(
                    f"{'LPA' if is_lpa else method} Profile Plot — k = {k} Classes",
                    fontsize=12, fontweight='bold', color=fg
                , pad=10)
                ax.grid(True, axis='y', linestyle='--', alpha=0.4, color=grid_c)
                ax.legend(fontsize=9, facecolor=bg_fig, edgecolor=grid_c, labelcolor=fg, loc='best')

                fig.text(0.5, 0.012, "Note: Y-axis shows z-standardised class means. Lines above 0 = above average; below 0 = below average.",
                         ha='center', va='bottom', fontsize=8.5, color=fg, style='italic', wrap=True)
                fig.tight_layout(pad=2.0, rect=(0, 0.05, 1, 1))
                chart = self.make_zoomable_chart(fig)
                self.lca_tabs.addTab(chart, f"Profile Plot ({timestamp})")

                # ── Scatter plot (PCA, as before) — now a secondary optional tab ──
                try:
                    pca_     = libs.PCA(n_components=2)
                    X_pca_   = pca_.fit_transform(z_data)
                    expl     = pca_.explained_variance_ratio_

                    fig2 = Figure(figsize=(7, 5))
                    fig2.patch.set_facecolor(bg_fig)
                    ax2 = fig2.add_subplot(111)
                    ax2.set_facecolor(bg_ax)
                    for spine in ax2.spines.values():
                        spine.set_edgecolor(grid_c)
                    ax2.tick_params(colors=fg)

                    scatter = ax2.scatter(X_pca_[:, 0], X_pca_[:, 1],
                                          c=labels, cmap='tab10', alpha=0.6, s=30)
                    ax2.set_xlabel(f"PC1 ({expl[0]*100:.1f}% variance)", fontsize=10, color=fg)
                    ax2.set_ylabel(f"PC2 ({expl[1]*100:.1f}% variance)", fontsize=10, color=fg)
                    ax2.set_title("PCA Scatter (2-D reduction — secondary view)", fontsize=11, color=fg)
                    ax2.title.set_color(fg)
                    lgd = ax2.legend(*scatter.legend_elements(), title="Classes",
                                     facecolor=bg_fig, edgecolor=grid_c, labelcolor=fg)
                    fig2.tight_layout()
                    chart2 = self.make_zoomable_chart(fig2)
                    self.lca_tabs.addTab(chart2, f"PCA View ({timestamp})")
                except Exception:
                    pass

            self.lca_tabs.setCurrentIndex(self.lca_tabs.count() - 1)
        except Exception as e:
            self.lca_tabs.addTab(_make_err_tab(e), "⚠ Error")
