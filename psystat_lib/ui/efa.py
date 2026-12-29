"""The Efa module: settings, computation and results."""
from datetime import datetime

import numpy as np
import pandas as pd
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (QAbstractItemView, QApplication, QComboBox, QDoubleSpinBox, QFormLayout, QLabel,
    QListWidget, QMessageBox, QPushButton, QSpinBox, QSplitter, QVBoxLayout, QWidget)

from psystat_lib.background import _cancellable
from psystat_lib.engines.efa import _efa_bartlett, _efa_kmo, _EFA_ROTATIONS, _EFAResult
from psystat_lib.helpers import _assert_variation, calc_cronbach_alpha, calc_mcdonalds_omega
from psystat_lib.libs import Figure, MATPLOTLIB_AVAILABLE
from psystat_lib.widgets import _make_err_tab, ResultView


class EfaMixin:
    def init_efa_tab(self):
        cw = QWidget()
        cl = QVBoxLayout(cw)
        cl.setAlignment(Qt.AlignmentFlag.AlignTop)
        if False:
            lbl = QLabel("Missing module: factor_analyzer")
            lbl.setWordWrap(True); lbl.setMinimumWidth(10)
            cl.addWidget(lbl)
            tab, self.efa_tabs = self.create_split_module(cw, bank=self.build_bank_panel(numeric_only=True))
            self.tabs.addWidget(tab); return

        self.add_info_box(cl, "<b>Exploratory Factor Analysis (EFA):</b> A dimension-reduction technique used to uncover the underlying structure of a large set of variables. It helps you group survey items into 'Factors' based on how strongly they correlate with each other.")


        self.efa_vars = QListWidget(); self.efa_vars.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.efa_vars.setMinimumHeight(150)
        self.setup_list_selection(cl, "Select Items for EFA:", self.efa_vars, "EFA Items")

        lbl_ext = QLabel("Extraction Method:")
        lbl_ext.setWordWrap(True); lbl_ext.setMinimumWidth(10)
        cl.addWidget(lbl_ext)
        self.efa_ext = QComboBox(); self.efa_ext.addItems(["minres (minimum residual, psych default)", "ml (Maximum Likelihood)", "pa (Principal Axis Factoring)",
                               "uls (Unweighted Least Squares)", "wls (Weighted Least Squares)", "gls (Generalized Least Squares)",
                               "principal (Principal Components, psych::principal)"])
        cl.addWidget(self.efa_ext)
        
        lbl_rot = QLabel("Rotation Method:")
        lbl_rot.setWordWrap(True); lbl_rot.setMinimumWidth(10)
        cl.addWidget(lbl_rot)
        self.efa_rot = QComboBox(); self.efa_rot.addItems(list(_EFA_ROTATIONS))
        cl.addWidget(self.efa_rot)
        
        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows) # Corrected Fluid Layout Fix
        self.efa_fac = QSpinBox(); self.efa_fac.setRange(0, 20)
        self.efa_sup = QDoubleSpinBox(); self.efa_sup.setRange(0.0, 0.99); self.efa_sup.setValue(0.30); self.efa_sup.setSingleStep(0.05)
        form.addRow("Number of Factors (0 = Auto Kaiser):", self.efa_fac)
        form.addRow("Suppress Loadings < :", self.efa_sup)
        cl.addLayout(form)
        
        btn = QPushButton("▶ Run EFA")
        self._btn_run_efa = btn
        btn.clicked.connect(self.run_efa)
        btn.setStyleSheet("margin-top: 15px;")
        cl.addWidget(btn)
        
        tab, self.efa_tabs = self.create_split_module(cw, bank=self.build_bank_panel(numeric_only=True))
        self.tabs.addWidget(tab)

    @_cancellable
    def run_efa(self):
        if self.df is None: return
        self._lock_run_btn('_btn_run_efa', 'Running…')
        QTimer.singleShot(50, lambda: self._unlock_run_btn('_btn_run_efa', '▶ Run EFA'))
        items = [i.text() for i in self.efa_vars.selectedItems()]
        if not items:
            items = [self.efa_vars.item(i).text() for i in range(self.efa_vars.count())]
        if len(items) == 0:
            QMessageBox.warning(self, "No Items Selected",
                "Please select at least 3 items for the EFA.\n\n"
                "Drag variables from the Variable Bank on the right into the Items list, "
                "or use the \U0001f50d Pop-up Select button above the list.")
            return
        if len(items) < 3:
            QMessageBox.warning(self, "Too Few Items",
                f"EFA requires at least 3 items. You selected {len(items)}.\n\n"
                "Please add more items and try again.")
            return
        # Non-blocking indicator — factor extraction (especially ML) can be slow
        self.statusBar().showMessage(
            f"⏳ Running EFA ({len(items)} items) — please wait…", 0)
        QApplication.processEvents()

        try:
            df_efa = self.df[items].dropna()
            _assert_variation(df_efa, items, min_n=len(items) + 1, what='the factor analysis')
            # ENHANCEMENT: Validate N > p (more cases than variables required for EFA)
            n_cases, n_items = df_efa.shape
            if n_cases <= n_items:
                raise ValueError(
                    f"EFA requires more complete cases (N) than items (p). "
                    f"You have N = {n_cases} complete cases for p = {n_items} items. "
                    f"Please remove some items or collect more data."
                )
            if n_cases < 50:
                QMessageBox.warning(self, "Small Sample Warning",
                    f"N = {n_cases} complete cases is very small for EFA (recommended: N ≥ 100–200). "
                    "Factor solutions may be unstable. Results should be interpreted with caution.")
            data = df_efa.to_numpy(dtype=float)
            R_efa = np.corrcoef(data, rowvar=False)
            if not np.all(np.isfinite(R_efa)):
                raise ValueError("The correlation matrix contains undefined values (a selected item has zero variance).")
            kmo, _kmo_i = _efa_kmo(R_efa)
            chi, p_val = _efa_bartlett(R_efa, n_cases)

            n_fac = self.efa_fac.value()
            ext = self.efa_ext.currentText().split(" ")[0]
            rot = self.efa_rot.currentText()
            sup = self.efa_sup.value()

            ev = np.sort(np.linalg.eigvalsh(R_efa))[::-1]       # eigenvalues of the correlation matrix (psych: e.values)
            if n_fac == 0:
                n_fac = max(int(np.sum(ev > 1)), 1)
            fa = self._compute("Extracting and rotating factors…", _EFAResult, R_efa, n_fac, fm=ext, rotate=rot, n_obs=n_cases, items=items)
            loadings = pd.DataFrame(fa.loadings_, index=items, columns=[f"Factor {i+1}" for i in range(n_fac)])

            # --- 1. Assumption & Scree Plot Merge ---
            out1 = self.get_apa_css() + self.apa_banner() + "<h2>Analysis Summary</h2>"
            out1 += self.build_missing_data_note(self.df, items, len(df_efa))
            out1 += f"<p><b>Items Analyzed:</b> {len(items)}<br><b>Extraction Method:</b> {self.efa_ext.currentText()}<br><b>Rotation Method:</b> {self.efa_rot.currentText()}<br><b>Factors Extracted:</b> {n_fac}</p>"
            out1 += self.build_sample_size_warning(len(df_efa), "factor")
            
            out1 += "<h2>1. Assumption Checks</h2>"
            kmo_stat = "Pass" if kmo >= 0.60 else "<span class='warn'>Violated</span>"
            out1 += f"<p><b>KMO (Sampling Adequacy):</b> {self.fmt(kmo)} (Ideal > 0.60) - {kmo_stat}</p>"
            out1 += f"<p><b>Bartlett's Test of Sphericity:</b> Approx. Chi-Square = {self.fmt(chi)}, {self.apa_p(p_val)}</p>"
            
            var_exp = fa.get_factor_variance()
            out1 += ("<h2>2. Total Variance Explained</h2><table class='apa'><tr><th>Factor</th><th>Initial eigenvalue (correlation matrix)</th>"
                     "<th>SS loadings</th><th>% of Variance</th><th>Cumulative %</th></tr>")
            for i in range(n_fac):
                out1 += (f"<tr><td>Factor {i+1}</td><td>{self.fmt(ev[i])}</td><td>{self.fmt(var_exp[0][i])}</td>"
                         f"<td>{self.fmt(var_exp[1][i]*100)}%</td><td>{self.fmt(var_exp[2][i]*100)}%</td></tr>")
            out1 += "</table>"
            if fa.oblique:
                out1 += ("<p style='font-size:12px;color:#6B7280;'><i>Note.</i> With an oblique rotation the factors overlap, so SS loadings are "
                         "computed as in <code>psych::fa</code> (diag(Phi &middot; L'L)) and the percentages are not strictly additive.</p>")

            w_assump = QWidget(); l_assump = QVBoxLayout(w_assump)
            tv1 = ResultView(); tv1.setHtml(out1)
            
            splitter = QSplitter(Qt.Orientation.Vertical)
            splitter.addWidget(tv1)
            
            if MATPLOTLIB_AVAILABLE:
                fig = Figure(figsize=(7,3))
                ax = fig.add_subplot(111)
                if self.is_dark_mode:
                    fig.patch.set_facecolor('#1F2937'); ax.set_facecolor('#374151')
                    ax.xaxis.label.set_color('white'); ax.yaxis.label.set_color('white')
                    ax.title.set_color('white'); ax.tick_params(colors='white')
                
                x_factors = np.arange(1, len(ev) + 1)
                ax.plot(x_factors, ev, 'o-', color='#334155', linewidth=2, markersize=8,
                        label='Observed eigenvalues')
                ax.axhline(y=1, color='#B85450', linestyle='--', linewidth=1.5,
                           label='Kaiser criterion (eigenvalue = 1)')

                # ENHANCEMENT: Parallel Analysis reference line (Horn, 1965)
                # SPEED: 50 reps is sufficient for stable mean eigenvalue estimates
                # in interactive use (vs 200 for publication — add a Publish Mode option)
                try:
                    n_pa, p_pa = df_efa.shape
                    n_pa_reps = 50   # fast interactive mode; 200 for publication
                    pa_evs = np.zeros((n_pa_reps, p_pa))
                    rng_pa = np.random.default_rng(42)
                    for rep in range(n_pa_reps):
                        rand_data = rng_pa.standard_normal((n_pa, p_pa))
                        rand_corr = np.corrcoef(rand_data, rowvar=False)
                        rand_evs  = np.linalg.eigvalsh(rand_corr)[::-1]
                        pa_evs[rep, :len(rand_evs)] = rand_evs
                    pa_mean_evs = pa_evs.mean(axis=0)
                    pa_x = np.arange(1, len(pa_mean_evs) + 1)
                    ax.plot(pa_x, pa_mean_evs, 's--', color='#334155', linewidth=1.8,
                            markersize=6, alpha=0.85, label='Parallel analysis (random data mean)')
                    # Shade where observed > parallel (factors to retain)
                    retain_mask = ev[:len(pa_mean_evs)] > pa_mean_evs[:len(ev)]
                    n_retain_pa = int(retain_mask.sum())
                    if n_retain_pa > 0:
                        ax.axvspan(0.5, n_retain_pa + 0.5, alpha=0.08, color='#334155',
                                   label=f'Retain {n_retain_pa} factor(s) (parallel analysis)')
                except Exception:
                    pass  # parallel analysis is optional enhancement; silently skip on error

                ax.set_title("Scree Plot with Parallel Analysis\n"
                             "(Retain factors where observed eigenvalue > parallel analysis line)",
                             fontweight='bold', fontsize=10)
                ax.set_xlabel("Component / Factor Number")
                ax.set_ylabel("Eigenvalue")
                ax.set_xticks(x_factors)
                ax.legend(facecolor='#374151' if self.is_dark_mode else 'white',
                          labelcolor='white' if self.is_dark_mode else 'black',
                          fontsize=8.5, loc='upper right')

                fig.tight_layout(pad=1.5)
                chart = self.make_zoomable_chart(fig)
                splitter.addWidget(chart)
            
            l_assump.addWidget(splitter)
            splitter.setStretchFactor(0, 1)
            splitter.setStretchFactor(1, 1)
            timestamp = datetime.now().strftime("%H:%M:%S")
            self.efa_tabs.addTab(w_assump, f"Assumptions & Scree ({timestamp})")
            
            # --- 2. Factor Matrix & Correlations Merge ---
            # ── EFA method / missing data note ────────────────────────────────
            efa_total_n = len(self.df[items])
            efa_clean_n = len(df_efa)
            efa_method_note = (
                f"<div style='background:#F8F7F5; border-left:2px solid #C5C2BE; padding:8px 12px; "
                f"margin:10px 0; font-size:13px; color:#1B5E3B;'>"
                f"<b>Analysis Note:</b> Items analysed: <b>{len(items)}</b> &nbsp;|&nbsp; "
                f"Total N: <b>{efa_total_n}</b> &nbsp;|&nbsp; "
                f"Complete cases (listwise): <b>{efa_clean_n}</b>"
                + (f" &nbsp;|&nbsp; <b>{efa_total_n - efa_clean_n} rows excluded</b> due to missing data on selected items."
                   if efa_clean_n < efa_total_n else " &nbsp;|&nbsp; No missing data detected.")
                + f" &nbsp;|&nbsp; Extraction: <b>{self.efa_ext.currentText()}</b> &nbsp;|&nbsp; "
                f"Rotation: <b>{self.efa_rot.currentText()}</b> &nbsp;|&nbsp; "
                f"Factors extracted: <b>{n_fac}</b> &nbsp;|&nbsp; Suppression threshold: <b>{sup}</b>."
                + "</div>"
            )

            mat = self.get_apa_css() + self.apa_banner() + efa_method_note + f"<h2>3. Factor Matrix & Communalities</h2>"
            mat += "<table class='apa'><tr><th>Item</th>"
            for i in range(n_fac): mat += f"<th>Factor {i+1}</th>"
            mat += "<th>h² (Communality)</th><th>Uniqueness</th></tr>"
            
            h2 = fa.get_communalities()
            uniq = fa.get_uniquenesses()

            # Pre-compute the dominant factor for each item (winner-takes-all among
            # loadings that survive the suppression threshold). Used both for bolding
            # the primary loading in the table and for assigning items to exactly one
            # factor in the reliability section.
            item_dominant_factor = {}   # item_name -> factor_index (0-based) or None
            for idx, item in enumerate(items):
                row_abs = {j: abs(fa.loadings_[idx, j]) for j in range(n_fac)
                           if abs(fa.loadings_[idx, j]) >= sup}
                if row_abs:
                    item_dominant_factor[item] = max(row_abs, key=row_abs.get)
                else:
                    item_dominant_factor[item] = None

            # Sign / order convention follows psych::fa: each factor is signed so its loadings sum to a positive value,
            # and factors are ordered by their (rotated) sums of squared loadings.

            # For cross-loading detection use the structure matrix when available
            # (oblique rotations: pattern ≠ structure; orthogonal: they're equal).
            # We display pattern matrix values (scholarly standard) but flag
            # cross-loaders based on structure matrix correlations.
            try:
                struct_matrix = fa.structure_ if hasattr(fa, 'structure_') and fa.structure_ is not None else fa.loadings_
            except Exception:
                struct_matrix = fa.loadings_

            for idx, item in enumerate(items):
                mat += f"<tr><td style='text-align:left;'><b>{item}</b></td>"
                dom_j = item_dominant_factor.get(item)
                n_visible = sum(1 for j in range(n_fac) if abs(fa.loadings_[idx, j]) >= sup)
                # Cross-loading flag based on structure matrix (catches oblique rotation sharing)
                n_struct_visible = sum(1 for j in range(n_fac) if abs(struct_matrix[idx, j]) >= sup)
                is_cross = n_visible > 1 or n_struct_visible > 1
                for j in range(n_fac):
                    val = fa.loadings_[idx, j]
                    if abs(val) < sup:
                        mat += "<td></td>"
                    elif j == dom_j:
                        # Primary (dominant) loading — always bold, add cross-load flag if needed
                        cross_flag = "<sup style='color:#B85450;font-size:10px;'>CL</sup>" if is_cross else ""
                        mat += f'<td><b><span style="font-weight:700">{self.fmt(val)}{cross_flag}</span></b></td>'
                    else:
                        # Secondary cross-loading above threshold — shown but not bolded
                        mat += f"<td>{self.fmt(val)}</td>"
                mat += f"<td>{self.fmt(h2[idx])}</td><td>{self.fmt(uniq[idx])}</td></tr>"
            mat += "</table>"
            mat += (f"<div class='interpret'><i>Note.</i> <b>Interpretation Guidelines (Hair et al., 2010):</b> "
                    f"Loadings &lt; {sup} are suppressed. Factor loadings &ge; .40 are typically considered "
                    f"substantial. <b>Bold</b> = primary (dominant) loading for that item. "
                    f"<b><sup style='color:#B85450;'>CL</sup></b> = cross-loading item (appears on ≥2 factors above threshold); "
                    f"the bolded value is the stronger one. Secondary cross-loadings are shown for "
                    f"transparency but are not bolded. "
                    f"<b>h² (Communality):</b> Proportion of item variance explained by the extracted factors. "
                    f"<b>Uniqueness:</b> Variance not shared with the factors.<br>"
                    f"<b>Comparison to R (psych):</b> extraction, rotation, sign and factor order follow "
                    f"<code>psych::fa</code> (<code>psych::principal</code> for PCA) with GPArotation criteria; loadings, communalities "
                    f"and factor correlations should agree with R to at least 4 decimals when the same correlation matrix is analysed.</div>")

            # ── Reliability: winner-takes-all item assignment ──────────────────
            # Items are assigned to their dominant factor only; cross-loaders are NOT
            # counted twice. Items with no loading above the threshold are excluded.
            factor_item_sets = {col: [] for col in loadings.columns}
            for item in items:
                dom_j = item_dominant_factor.get(item)
                if dom_j is not None:
                    factor_item_sets[loadings.columns[dom_j]].append(item)

            mat += "<h2>Internal Consistency (Reliability)</h2>"
            mat += "<table class='apa'><tr><th>Factor</th><th>Items Assigned (Primary Loaders)</th><th>Cronbach's α</th><th>McDonald's ω</th></tr>"
            for col in loadings.columns:
                factor_items = factor_item_sets[col]
                alpha = calc_cronbach_alpha(df_efa[factor_items]) if len(factor_items) > 1 else np.nan
                omega_val, _omega_info = calc_mcdonalds_omega(df_efa[factor_items]) if len(factor_items) > 2 else (np.nan, None)
                _omega_fail = _omega_info if isinstance(_omega_info, str) else None
                alpha_cell = f"<span style='font-weight:900; color:#1E293B; font-size:16px;'>{self.fmt(alpha)}</span>"
                _omega_is_nan = np.isnan(omega_val) if isinstance(omega_val, float) else True
                omega_cell = (
                    f"<span style='font-weight:900; color:#047857; font-size:16px;'>{self.fmt(omega_val)}</span>"
                    if not _omega_is_nan else
                    (f"<span style='color:#B45309; font-size:11px;' title='{_omega_fail}'>N/A ⓘ</span>"
                     if _omega_fail else
                     "<span style='color:#9CA3AF;'>N/A (&lt;3 items)</span>"))
                mat += f"<tr><td>{col}</td><td>{', '.join(factor_items) if factor_items else 'None'}</td><td>{alpha_cell}</td><td>{omega_cell}</td></tr>"
            mat += "</table>"
            mat += ("<p style='font-size:12px; color:#6B7280;'>"
                    "<i>Reliability uses <b>winner-takes-all</b> assignment: cross-loaders contribute to the "
                    "factor where they load most strongly, not to both. Items with no loading above the "
                    "suppression threshold are excluded. "
                    "ω (McDonald, 1999) does not assume equal item loadings and is generally more accurate "
                    "when loadings differ across items.</i></p>")
            mat += ("<div style='background:#F3F4F6; border-left:4px solid #6B7280; padding:8px 12px; "
                    "margin:10px 0; font-size:12px; color:#374151;'>"
                    "<b>Note on SPSS:</b> <i>minres</i> (psych's default) and SPSS's Principal Axis Factoring are different "
                    "estimators and give slightly different loadings; choose <i>pa</i> to use principal-axis iteration "
                    "(psych::fa fm = 'pa')."
                    "</div>")
            
            if n_fac > 1:
                mat += "<h2>4. Factor Correlation Matrix</h2>"
                if hasattr(fa, 'phi_') and fa.phi_ is not None:
                    phi = fa.phi_
                    mat += "<table class='apa'><tr><th></th>"
                    for i in range(n_fac): mat += f"<th>Factor {i+1}</th>"
                    mat += "</tr>"
                    for i in range(n_fac):
                        mat += f"<tr><td style='text-align:left;'><b>Factor {i+1}</b></td>"
                        for j in range(n_fac):
                            if i == j: mat += "<td>-</td>"
                            else: mat += f"<td>{self.fmt(phi[i, j])}</td>"
                        mat += "</tr>"
                    mat += "</table>"
                else:
                    mat += "<p style='color:#6B7280;'><i>Inter-factor correlations are assumed to be zero (0) because you used an Orthogonal rotation method (e.g., Varimax) or extracted factors without rotation. Use 'promax' or 'oblimin' rotation to allow factors to correlate with one another.</i></p>"

            tv2 = ResultView(); tv2.setHtml(mat)
            self.efa_tabs.addTab(tv2, f"Matrix & Corr ({timestamp})")

            # ── EFA reproducible syntax tab ────────────────────────────────────
            _efa_items_r   = ', '.join(f'"{v}"' for v in items)
            if ext == 'principal':
                _efa_call = (f"fa_result <- principal(\n  r        = data_efa,\n  nfactors = {n_fac},\n  rotate   = '{rot}',\n"
                             f"  use      = 'complete.obs'\n)\n")
            else:
                _efa_call = (f"fa_result <- fa(\n  r        = data_efa,\n  nfactors = {n_fac},\n  fm       = '{ext}',\n"
                             f"  rotate   = '{rot}',\n  use      = 'complete.obs'   # listwise deletion, as in PsyStat\n)\n")
            _syn2_html = self.get_apa_css() + self.apa_banner() + (
                "<h2>Reproducible Syntax</h2>"
                "<p style='font-size:13px;'>Copy these commands to reproduce this EFA in R. "
                "Replace <code>your_data</code> with your actual data frame.</p>"
                "<h3>R (psych + GPArotation)</h3>"
                "<pre style='background:#F3F4F6; border:1px solid #D1D5DB; border-radius:6px; "
                "padding:14px; font-size:13px; font-family:Consolas,Menlo,'DejaVu Sans Mono',monospace; white-space:pre-wrap;'>"
                f"library(psych)\nlibrary(GPArotation)\n\n"
                f"# Select items\nitems &lt;- c({_efa_items_r})\ndata_efa &lt;- your_data[, items]\n\n"
                f"# Run EFA\n" + _efa_call.replace('<', '&lt;') +
                f"print(fa_result, cut = {sup}, sort = TRUE)\n"
                "</pre>"
                "<div class='interpret'><i>Note.</i> PsyStat reproduces psych's algorithms (extraction, GPArotation criteria, "
                "Kaiser-normalised promax, sign and ordering rules), so loadings, communalities, factor correlations and "
                "SS loadings agree with this R code. KMO and Bartlett's test correspond to <code>psych::KMO()</code> and "
                "<code>psych::cortest.bartlett()</code>.</div>"
            )
            _syn2_tv = ResultView(); _syn2_tv.setHtml(_syn2_html)
            self.efa_tabs.addTab(_syn2_tv, f"Syntax ({timestamp})")

            self.efa_tabs.setCurrentIndex(self.efa_tabs.count() - 1)
            self.statusBar().clearMessage()
        except Exception as e:
            self.statusBar().clearMessage()
            self.efa_tabs.addTab(_make_err_tab(e), "⚠ Error")
