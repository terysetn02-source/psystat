"""The Regression module: settings, computation and results."""
from datetime import datetime

import numpy as np
import pandas as pd
import scipy.stats as stats
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QFormLayout, QGroupBox,
    QHBoxLayout, QLabel, QListWidget, QMessageBox, QPushButton, QSizePolicy, QVBoxLayout, QWidget)

from psystat_lib import libs
from psystat_lib.engines.regression import _glmnet_beta, _glmnet_cv, _glmnet_std
from psystat_lib.engines.sem import _sem_num_jac
from psystat_lib.helpers import _assert_variation, _is_text_col
from psystat_lib.libs import (_lazy_load_sklearn, _lazy_load_statsmodels, Figure, MATPLOTLIB_AVAILABLE,
    SKLEARN_AVAILABLE)
from psystat_lib.widgets import _make_err_tab, ResultView


class RegressionMixin:
    def init_regression_tab(self):
        cw = QWidget()
        cl = QVBoxLayout(cw)
        cl.setAlignment(Qt.AlignmentFlag.AlignTop)
        
        self.add_info_box(cl, "<b>Regression:</b> Determine how strongly independent variables predict a dependent variable. Includes Standard (OLS), Logistic, Polynomial, and Penalized (Ridge/Lasso) Regression models.")


        mg = QGroupBox("Model Configuration")
        mg.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        mgl = QFormLayout(mg)
        mgl.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows) # Corrected Fluid Layout Fix
        mgl.setVerticalSpacing(5)
        
        self.reg_type = QComboBox()
        self.reg_type.addItems([
            "Linear Regression (OLS - Hierarchical & Moderation)", 
            "Logistic Regression (Binary Y)", 
            "Multinomial Logistic Regression (Nominal Y, 3+ Categories)",
            "Ordinal Logistic Regression (Ordered Y, 3+ Categories)",
            "Polynomial Regression (Quadratic)", 
            "Ridge Regression (L2 Regularization)", 
            "Lasso Regression (L1 Regularization)"
        ])
        self.reg_type.setToolTip(
            "Linear: continuous Y.\n"
            "Logistic: binary Y (exactly 2 categories), e.g. pass/fail.\n"
            "Multinomial Logistic: nominal Y with 3+ unordered categories, e.g. preferred brand A/B/C.\n"
            "Ordinal Logistic: ordered Y with 3+ ranked categories, e.g. low/medium/high satisfaction.\n"
            "Polynomial: continuous Y with a curved (quadratic) relationship to predictors.\n"
            "Ridge/Lasso: continuous Y with many/collinear predictors, trading some bias for stability."
        )
        mgl.addRow("Regression Model Type:", self.reg_type)
        
        self.reg_dv = QComboBox(); self.enable_drag_drop_combo(self.reg_dv); mgl.addRow("Dependent Variable (Y):", self.reg_dv)
        cl.addWidget(mg)
        
        pg = QGroupBox("Predictors (Independent Variables)")
        pg.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        pgl = QVBoxLayout(pg)
        pgl.setSpacing(5)
        
        self.reg_block1 = QListWidget(); self.reg_block1.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.reg_block1.setMinimumHeight(80)
        self.setup_list_selection(pgl, "Block 1 (Controls / All Predictors for Non-OLS):", self.reg_block1, "Block 1 Predictors")
        
        self.reg_block2 = QListWidget(); self.reg_block2.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.reg_block2.setMinimumHeight(80)
        self.setup_list_selection(pgl, "Block 2 (Main Predictors - Hierarchical OLS Only):", self.reg_block2, "Block 2 Predictors")
        
        self.reg_block3 = QListWidget(); self.reg_block3.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.reg_block3.setMinimumHeight(80)
        self.setup_list_selection(pgl, "Block 3 (Additional Predictors / Interactions):", self.reg_block3, "Block 3 Predictors")
        
        self.reg_remove_outliers = QCheckBox("Remove Outliers Before Running (Cook's D)")
        self.reg_remove_outliers.setChecked(False)
        self.reg_remove_outliers.setToolTip(
            "When checked, cases flagged by Cook's Distance are excluded before fitting.\n"
            "Choose threshold below: 4/N (recommended), 1.0 (SPSS default), or custom."
        )
        pgl.addWidget(self.reg_remove_outliers)
        _cook_row = QHBoxLayout()
        _cook_lbl = QLabel("Cook's D threshold:")
        _cook_lbl.setWordWrap(True); _cook_lbl.setMinimumWidth(1)
        self.reg_cook_threshold = QComboBox()
        self.reg_cook_threshold.addItems(["4/N  (recommended — sensitive)", "1.0  (SPSS default — lenient)", "0.5  (moderate)"])
        self.reg_cook_threshold.setToolTip(
            "4/N  — flags ~top 5% of influential cases; recommended by Fox (1991) and Field (2013)\n"
            "1.0  — SPSS default; much more lenient; rarely flags any case in typical datasets\n"
            "0.5  — compromise between the two"
        )
        _cook_row.addWidget(_cook_lbl)
        _cook_row.addWidget(self.reg_cook_threshold)
        pgl.addLayout(_cook_row)

        btn = QPushButton("▶ Run Regression")
        self._btn_run_reg = btn
        btn.setStyleSheet("margin-top: 10px;")
        btn.clicked.connect(self.run_regression)
        pgl.addWidget(btn)
        
        cl.addWidget(pg)
        

        tab, self.reg_tabs = self.create_split_module(cw, bank=self.build_bank_panel())
        self.tabs.addWidget(tab)

    def run_regression(self):
        self._lock_run_btn('_btn_run_reg', 'Running…')
        QTimer.singleShot(50, lambda: self._unlock_run_btn('_btn_run_reg', '▶ Run Regression'))
        if self.df is None: return
        if not _lazy_load_statsmodels():
            QMessageBox.critical(self, "Missing Library",
                "statsmodels is required for regression analysis.\n"
                "Install with: pip install statsmodels")
            return
        dv = self.reg_dv.currentText()
        
        b1_raw = [i.text() for i in self.reg_block1.selectedItems()]
        b2_raw = [i.text() for i in self.reg_block2.selectedItems()]
        b3_raw = [i.text() for i in self.reg_block3.selectedItems()]
        
        b1 = list(dict.fromkeys(b1_raw))
        b2 = [x for x in b2_raw if x not in b1]
        b3 = [x for x in b3_raw if x not in b1 + b2]
        
        all_ivs = list(dict.fromkeys(b1 + b2 + b3))
        
        reg_type = self.reg_type.currentText()
        if not dv or not all_ivs: return
        
        try:
            data = self.df[[dv] + all_ivs].dropna()
            _assert_variation(data, [dv] + all_ivs, min_n=len(all_ivs) + 3, what='the regression')
            Y = data[dv]

            # Pre-screening outlier removal (Cook's D > 4/N) when requested
            _outlier_notice = ''
            if "Linear" in reg_type and hasattr(self, 'reg_remove_outliers') and self.reg_remove_outliers.isChecked():
                try:
                    import statsmodels.api as _sm
                    _X_pre = _sm.add_constant(data[all_ivs])
                    _m_pre = _sm.OLS(data[dv], _X_pre).fit()
                    _cooks, _ = _m_pre.get_influence().cooks_distance
                    _cook_sel = getattr(self, 'reg_cook_threshold', None)
                    if _cook_sel is not None:
                        _cook_txt = _cook_sel.currentText()
                        if '1.0' in _cook_txt:
                            _threshold = 1.0
                        elif '0.5' in _cook_txt:
                            _threshold = 0.5
                        else:
                            _threshold = 4 / max(len(data), 1)
                    else:
                        _threshold = 4 / max(len(data), 1)
                    _outlier_mask = _cooks > _threshold
                    _n_removed = int(_outlier_mask.sum())
                    if _n_removed > 0:
                        data = data[~_outlier_mask].reset_index(drop=True)
                        Y = data[dv]
                        _outlier_notice = (f"<div style='background:#FEF3C7; border-left:4px solid #D97706; padding:8px 12px; "
                                f"margin:8px 0; font-size:13px; color:#78350F;'>"
                                f"⚠ <b>Outlier removal:</b> {_n_removed} case(s) with Cook's D > {_threshold:.4f} "
                                f"were excluded before fitting. N analysed = {len(data)}.</div>")
                except Exception:
                    pass  # If outlier detection fails, proceed with full dataset
            
            timestamp = datetime.now().strftime("%H:%M:%S")
            total_n_reg = len(self.df[[dv] + all_ivs])
            clean_n_reg = len(data)
            out = self.get_apa_css() + self.apa_banner() + f"<h2>Model Summary ({reg_type.split('(')[0].strip()})</h2>" + _outlier_notice
            out += (
                f"<div style='background:#F8F7F5; border-left:2px solid #C5C2BE; padding:8px 12px; "
                f"margin:10px 0; font-size:13px; color:#1B5E3B;'>"
                f"<b>Analysis Note:</b> "
                f"Dependent Variable (Y): <b>{dv}</b> &nbsp;|&nbsp; "
                f"Predictors: <b>{', '.join(all_ivs)}</b><br>"
                f"Total N in dataset: <b>{total_n_reg}</b> &nbsp;|&nbsp; "
                f"Complete cases (listwise): <b>{clean_n_reg}</b>"
                + (f" &nbsp;|&nbsp; <b>{total_n_reg - clean_n_reg} rows excluded</b> due to missing data on these variables." if clean_n_reg < total_n_reg else " &nbsp;|&nbsp; No missing data on these variables.")
                + f" &nbsp;|&nbsp; Model: <b>{reg_type.split('(')[0].strip()}</b>."
                + "</div>"
            )
            out += self.build_missing_data_note(self.df, [dv] + all_ivs, len(data))

            # ── Descriptive Statistics for all model variables ───────────
            import scipy.stats as _sc_reg
            _desc_cols = [dv] + [v for v in all_ivs if not _is_text_col(data[v])]
            out += '<h3>Descriptive Statistics</h3>'
            out += ("<table class='apa'><tr><th>Variable</th><th>Role</th><th>N</th>"
                    "<th>Mean</th><th>Median</th><th>SD</th><th>Min</th><th>Max</th>"
                    "<th>Skewness</th><th>Kurtosis</th></tr>")
            for _vc in _desc_cols:
                try:
                    _dv2 = data[_vc].values.astype(float)
                    _nv, _mv = len(_dv2), _dv2.mean()
                    _sdv = _dv2.std(ddof=1) if _nv>1 else 0.0
                    _skv = float(_sc_reg.skew(_dv2, bias=False)) if _nv>2 else float('nan')
                    _kuv = float(_sc_reg.kurtosis(_dv2, bias=False)) if _nv>3 else float('nan')
                    _role = 'Outcome (Y)' if _vc == dv else 'Predictor (X)'
                    out += (f"<tr><td>{_vc}</td><td>{_role}</td><td>{_nv}</td>"
                            f"<td>{_mv:.3f}</td><td>{float(np.median(_dv2)):.3f}</td>"
                            f"<td>{_sdv:.3f}</td><td>{_dv2.min():.3f}</td><td>{_dv2.max():.3f}</td>"
                            f"<td>{_skv:.3f}</td><td>{_kuv:.3f}</td></tr>")
                except Exception:
                    pass
            out += '</table>'

            cases_per_predictor = len(data) / max(len(all_ivs), 1)
            if cases_per_predictor < 10:
                out += (
                    "<div style='background:#FDF4F4; border-left:2px solid #B85450; padding:8px 12px; "
                    "margin:10px 0; font-size:13px; color:#7F1D1D;'>"
                    f"⚠ <b>Low cases-to-predictor ratio:</b> N = {len(data)} with {len(all_ivs)} predictor(s) "
                    f"gives only {cases_per_predictor:.1f} cases per predictor. Regression models are commonly "
                    "recommended to have at least 10–20 cases per predictor to avoid overfitting and unstable "
                    "coefficient estimates (Green, 1991). Results are still reported below, but treat coefficients "
                    "and R² with caution.</div>"
                )
            
            out += f"<div style='background-color:#EFF3F8; border-left: 3px solid #334155; padding: 10px; margin-bottom: 12px; color:#1B5E3B;'>"
            out += f"<b>Target / Dependent Variable (Y):</b> {dv}</div>"

            if "Linear" in reg_type:
                models = []
                
                if len(b1) > 0:
                    X1 = libs.sm.add_constant(data[b1])
                    models.append(('Model 1 (Block 1)', libs.sm.OLS(Y, X1).fit(), data[b1]))
                if len(b2) > 0:
                    X2 = libs.sm.add_constant(data[b1 + b2])
                    models.append(('Model 2 (Block 1+2)', libs.sm.OLS(Y, X2).fit(), data[b1 + b2]))
                if len(b3) > 0:
                    X3 = libs.sm.add_constant(data[b1 + b2 + b3])
                    models.append(('Model 3 (Block 1+2+3)', libs.sm.OLS(Y, X3).fit(), data[b1 + b2 + b3]))
                    
                if not models:
                    X_all = libs.sm.add_constant(data[all_ivs])
                    models.append(('Final Model', libs.sm.OLS(Y, X_all).fit(), data[all_ivs]))
                    
                final_model = models[-1][1]
                X_final = libs.sm.add_constant(models[-1][2])
                res = final_model.resid
                
                asm = self.get_apa_css() + self.apa_banner() + "<h2>Classic Assumption Tests (Final Model)</h2><table class='apa'><tr><th>Assumption</th><th>Metric</th><th>Value</th><th>Cut-off Guidelines</th><th>Status</th></tr>"

                vif_details = ""
                max_vif = 1
                vif_table_html = ""
                if X_final.shape[1] > 1:
                    vifs = [(X_final.columns[i], libs.variance_inflation_factor(X_final.values, i))
                            for i in range(1, X_final.shape[1])]
                    max_vif = max([v[1] for v in vifs]) if vifs else 1
                    # Inline summary for assumptions row
                    vif_details = "<br>".join(
                        [f"<span style='font-size:12px;color:{'#B85450' if v>10 else '#D97706' if v>5 else 'inherit'};'>"
                         f"{k}: VIF = {self.fmt(v)}, Tolerance = {self.fmt(1/v if v>0 else np.nan)}"
                         f"{'  ⚠ SEVERE' if v>10 else '  ⚠ Moderate' if v>5 else ''}</span>"
                         for k, v in vifs]
                    )
                    # Full standalone VIF table appended after assumptions
                    vif_table_html = (
                        "<h3>Multicollinearity Diagnostics — VIF & Tolerance</h3>"
                        "<table class='apa'><tr><th>Predictor</th><th>VIF</th>"
                        "<th>Tolerance (1/VIF)</th><th>Status</th></tr>"
                    )
                    for k, v in vifs:
                        tol = 1 / v if v > 0 else np.nan
                        if v > 10:
                            _vs = "<span style='color:#B85450;font-weight:600;'>⚠ Severe (&gt;10)</span>"
                        elif v > 5:
                            _vs = "<span style='color:#D97706;font-weight:bold;'>⚠ Moderate (&gt;5)</span>"
                        else:
                            _vs = "<span style='color:#334155;'>✅ OK (&lt;5)</span>"
                        vif_table_html += (f"<tr><td style='text-align:left;'><b>{k}</b></td>"
                                           f"<td>{self.fmt(v)}</td><td>{self.fmt(tol)}</td>"
                                           f"<td>{_vs}</td></tr>")
                    vif_table_html += ("</table>"
                                       "<div style='font-size:12px;color:#6B7280;margin:4px 0 10px 0;'>"
                                       "<i>Note.</i> VIF &lt; 5 = no concern; 5–10 = moderate; &gt;10 = severe multicollinearity "
                                       "(Hair et al., 2010). Tolerance = 1/VIF; values &lt; 0.10 indicate a problem.</div>")

                v_stat = "<span class='sig'>Pass</span>" if max_vif < 5 else ("<span class='warn'>Moderate</span>" if max_vif < 10 else "<span style='color:#B85450;font-weight:600;'>⚠ Severe</span>")
                asm += (f"<tr><td style='text-align:left; vertical-align:top;'>Multicollinearity</td>"
                        f"<td style='vertical-align:top;'>Max VIF</td>"
                        f"<td style='vertical-align:top;'>Max VIF: <b>{self.fmt(max_vif)}</b><br>{vif_details}</td>"
                        f"<td style='vertical-align:top;'>&lt; 5 (acceptable); &lt; 10 (Hair et al., 2010)</td>"
                        f"<td style='vertical-align:top;'>{v_stat}</td></tr>")
                
                dw = libs.durbin_watson(res)
                dw_stat = "<span class='sig'>Pass</span>" if 1.5 <= dw <= 2.5 else "<span class='warn'>Violated</span>"
                asm += f"<tr><td style='text-align:left;'>Auto-Correlation</td><td>Durbin-Watson</td><td>{self.fmt(dw)}</td><td>1.5 - 2.5 (Field, 2013)</td><td>{dw_stat}</td></tr>"
                
                bp_p = libs.het_breuschpagan(res, final_model.model.exog)[1]
                bp_stat = "<span class='sig'>Pass</span>" if bp_p > 0.05 else "<span class='warn'>Violated</span>"
                asm += f"<tr><td style='text-align:left;'>Homoscedasticity</td><td>Breusch-Pagan p-val</td><td>{self.fmt(bp_p, True)}</td><td>&gt; .05 (Field, 2013)</td><td>{bp_stat}</td></tr>"

                sk, ku = stats.skew(res, bias=False), stats.kurtosis(res, bias=False)
                norm_stat = "<span class='sig'>Pass</span>" if abs(sk)<2 and abs(ku)<7 else "<span class='warn'>Violated</span>"
                asm += f"<tr><td style='text-align:left;'>Normality of Residuals</td><td>Skew / Kurtosis</td><td>Sk: {self.fmt(sk)}<br>Ku: {self.fmt(ku)}</td><td>|Sk| &lt; 2, |Ku| &lt; 7 (Kim, 2013)</td><td>{norm_stat}</td></tr>"

                shapiro_w, shapiro_p = (np.nan, np.nan)
                if 3 <= len(res) <= 5000:
                    try:
                        shapiro_w, shapiro_p = stats.shapiro(res)
                    except Exception:
                        shapiro_w, shapiro_p = (np.nan, np.nan)
                if not np.isnan(shapiro_p):
                    sw_stat = "<span class='sig'>Pass</span>" if shapiro_p > 0.05 else "<span class='warn'>Violated</span>"
                    asm += f"<tr><td style='text-align:left;'>Normality of Residuals</td><td>Shapiro-Wilk</td><td>W = {self.fmt(shapiro_w)}<br>{self.apa_p(shapiro_p)}</td><td>p &gt; .05 (Shapiro &amp; Wilk, 1965)</td><td>{sw_stat}</td></tr>"
                else:
                    asm += f"<tr><td style='text-align:left;'>Normality of Residuals</td><td>Shapiro-Wilk</td><td colspan='3' style='color:#9CA3AF;'>N/A (requires 3–5000 residuals)</td></tr>"

                # --- Outliers & Influential Cases (Cook's Distance, studentized residuals, leverage) ---
                outlier_table_html = ""
                try:
                    influence = final_model.get_influence()
                    cooks_d, _ = influence.cooks_distance
                    student_resid = influence.resid_studentized_external
                    leverage = influence.hat_matrix_diag
                    n_obs = len(cooks_d)
                    cooks_threshold = 4 / n_obs if n_obs > 0 else np.nan

                    n_flagged_cooks = int(np.sum(cooks_d > cooks_threshold)) if n_obs > 0 else 0
                    n_flagged_resid = int(np.sum(np.abs(student_resid) > 3))
                    max_cooks = np.max(cooks_d) if n_obs > 0 else np.nan

                    outlier_stat = "<span class='sig'>Pass</span>" if (n_flagged_cooks == 0 and n_flagged_resid == 0) else "<span class='warn'>Review</span>"
                    asm += (f"<tr><td style='text-align:left; vertical-align:top;'>Outliers &amp; Influence</td>"
                            f"<td style='vertical-align:top;'>Cook's D / Studentized Resid.</td>"
                            f"<td style='vertical-align:top;'>Max Cook's D: <b>{self.fmt(max_cooks)}</b><br>"
                            f"{n_flagged_cooks} case(s) &gt; 4/N<br>{n_flagged_resid} case(s) with |resid| &gt; 3</td>"
                            f"<td style='vertical-align:top;'>Cook's D &lt; 4/N (Cook, 1977)<br>|Studentized resid| &lt; 3</td>"
                            f"<td style='vertical-align:top;'>{outlier_stat}</td></tr>")

                    flagged_idx = sorted(set(np.where(cooks_d > cooks_threshold)[0]) | set(np.where(np.abs(student_resid) > 3)[0]))
                    if flagged_idx:
                        row_index_labels = data.index[flagged_idx] if hasattr(data, 'index') else flagged_idx
                        rows_html = ""
                        for pos, orig_idx in zip(flagged_idx, row_index_labels):
                            rows_html += (f"<tr><td>{orig_idx}</td><td>{self.fmt(cooks_d[pos])}</td>"
                                          f"<td>{self.fmt(student_resid[pos])}</td><td>{self.fmt(leverage[pos])}</td></tr>")
                        outlier_table_html = (
                            "<h3 style='margin-top:18px;'>Flagged Influential Cases</h3>"
                            "<table class='apa'><tr><th>Row (Dataset Index)</th><th>Cook's Distance</th><th>Studentized Residual</th><th>Leverage (h)</th></tr>"
                            f"{rows_html}</table>"
                            "<p style='font-size:12.5px; color:#6B7280;'><i>These cases disproportionately influence the regression fit. "
                            "Inspect them for data entry errors before deciding whether to retain, transform, or exclude them — "
                            "exclusion should be justified and reported, never done purely to improve significance.</i></p>"
                        )
                except Exception:
                    asm += "<tr><td style='text-align:left;'>Outliers &amp; Influence</td><td colspan='4' style='color:#9CA3AF;'>Could not be computed for this model.</td></tr>"
                
                asm += "</table><div class='interpret'><i>Note.</i> <b>Assumption Guidelines:</b><br>"
                asm += "<b>Multicollinearity (VIF):</b> VIF &lt; 5 = no concern; 5–10 = moderate; &gt;10 = severe (Hair et al., 2010). Tolerance = 1/VIF; &lt; 0.10 indicates a problem.<br>"
                asm += "<b>Auto-Correlation (Durbin-Watson):</b> Values between 1.5 and 2.5 are generally acceptable (Field, 2013).<br>"
                asm += "<b>Homoscedasticity (Breusch-Pagan):</b> A p-value &gt; .05 indicates residuals have roughly equal variance.<br>"
                asm += "<b>Normality (Skew/Kurtosis):</b> Absolute Skewness &lt; 2 and Kurtosis &lt; 7 suggest normal distribution of residuals (Kim, 2013).<br>"
                asm += "<b>Normality (Shapiro-Wilk):</b> A p-value &gt; .05 indicates the residuals do not significantly deviate from a normal distribution. Shapiro-Wilk is a formal significance test and is more sensitive than skew/kurtosis with larger samples (n &gt; ~300), where it can flag trivial deviations as significant — always interpret it alongside the Normal P-P/Q-Q plot rather than in isolation.<br>"
                asm += "<b>Outliers &amp; Influence:</b> Cook's Distance flags cases that disproportionately pull the regression coefficients; a common rule of thumb is D &gt; 4/N (Cook, 1977). Studentized residuals beyond ±3 flag cases the model fits poorly. Neither test alone proves a case should be removed.</div>"
                asm += outlier_table_html
                # Append the standalone VIF table (only if multiple predictors)
                if vif_table_html:
                    asm += vif_table_html
                
                # Store assumption HTML — will be added as Tab 1 after Results is built
                _asm_html_for_tab = asm

                out += ("<table class='apa'><tr><th>Model</th><th>R²</th><th>Adj. R²</th>"
                        "<th>R² Change (ΔR²)</th><th>df₁</th><th>df₂</th>"
                        "<th>F Change</th><th>Sig. F Change</th></tr>")

                prev_r2 = 0
                prev_df1 = 0
                prev_df2 = 0

                for i, (m_name, m_fit, m_data) in enumerate(models):
                    r2   = m_fit.rsquared
                    df1  = int(m_fit.df_model)
                    df2  = int(m_fit.df_resid)
                    r2_diff    = r2 - prev_r2
                    change_df1 = df1 - prev_df1 if i > 0 else df1
                    f_change   = ((r2_diff / change_df1) / ((1 - r2) / df2)
                                  if change_df1 > 0 and df2 > 0 else np.nan)
                    p_change   = (stats.f.sf(f_change, change_df1, df2)
                                  if not np.isnan(f_change) else np.nan)
                    bold_p     = (f"<span class='sig'>{self.fmt(p_change, True)}</span>"
                                  if (not np.isnan(p_change) and p_change < 0.05)
                                  else self.fmt(p_change, True) if not np.isnan(p_change) else "—")
                    out += (f"<tr><td style='text-align:left;'>{m_name}</td>"
                            f"<td>{self.fmt(r2)}</td><td>{self.fmt(m_fit.rsquared_adj)}</td>"
                            f"<td><b>{self.fmt(r2_diff)}</b></td>"
                            f"<td>{change_df1}</td><td>{df2}</td>"
                            f"<td>{self.fmt(f_change) if not np.isnan(f_change) else '—'}</td>"
                            f"<td>{bold_p}</td></tr>")
                    prev_r2 = r2
                    prev_df1 = df1
                    prev_df2 = df2

                out += ("</table>"
                        "<div style='font-size:12px;color:#6B7280;margin:4px 0 10px 0;'>"
                        "<i>Note.</i> ΔR² = change in R² from previous model. F Change tests whether "
                        "the new block of predictors explains a statistically significant additional "
                        "proportion of variance (Cohen et al., 2003). df₁ = predictors added; "
                        "df₂ = N − total predictors in model − 1.</div>")
                
                for m_name, m_fit, m_data in models:
                    out += (f"<h2>Coefficients ({m_name})</h2>"
                            f"<table class='apa'><tr><th>Predictor</th><th>B</th>"
                            f"<th>95% CI [LL, UL]</th>"
                            f"<th>Std. β</th><th>SE</th><th>t</th><th>p</th><th>sr²</th></tr>")
                    # Semi-partial r² (unique variance explained)
                    try:
                        _influence_m = m_fit.get_influence()
                        _n_m = m_fit.nobs
                        _k_m = m_fit.df_model
                    except Exception:
                        _influence_m = None
                    for col in m_fit.params.index:
                        b   = m_fit.params[col]
                        se  = m_fit.bse[col]
                        t_val = m_fit.tvalues[col]
                        p   = m_fit.pvalues[col]
                        # 95% CI from the model's conf_int()
                        try:
                            ci_lo, ci_hi = m_fit.conf_int().loc[col]
                        except Exception:
                            ci_lo, ci_hi = np.nan, np.nan
                        # Standardised beta
                        std_b = b * (data[col].std() / Y.std()) if col != 'const' and Y.std() > 0 else "-"
                        # Semi-partial r² = (t² / df_resid) * (1 - R²) ... simplified: (t/df)² * (1-R²)
                        if col != 'const' and m_fit.df_resid > 0:
                            sr2 = (t_val**2 / m_fit.df_resid) * (1 - m_fit.rsquared)
                            sr2_str = self.fmt(abs(sr2))
                        else:
                            sr2_str = "—"
                        bp = f"<span class='sig'>{self.fmt(p, True)}</span>" if p < 0.05 else self.fmt(p, True)
                        ci_str = f"[{self.fmt(ci_lo)}, {self.fmt(ci_hi)}]" if not np.isnan(ci_lo) else "—"
                        out += (f"<tr><td style='text-align:left;'><b>{col}</b></td>"
                                f"<td>{self.fmt(b)}</td>"
                                f"<td style='font-size:12px;'>{ci_str}</td>"
                                f"<td>{self.fmt(std_b) if std_b != '-' else '—'}</td>"
                                f"<td>{self.fmt(se)}</td><td>{self.fmt(t_val)}</td>"
                                f"<td>{bp}</td><td>{sr2_str}</td></tr>")
                    out += "</table>"

                out += ("<div class='interpret'><i>Note.</i> <b>Interpretation (Field, 2013; Cohen et al., 2003):</b> "
                        "B = unstandardised coefficient (unit change in Y per 1-unit change in X). "
                        "95% CI = confidence interval for B; CIs that exclude zero match p &lt; .05. "
                        "Std. β = standardised beta (compare predictor importance on common scale). "
                        "sr² = squared semi-partial correlation (unique % of Y variance this predictor adds beyond all others)."
                        "</div>")
                
                out += self.build_apa_writeup("Regression", {
                    "dv": dv, "r2": final_model.rsquared, "f_val": final_model.fvalue,
                    "df1": int(final_model.df_model), "df2": int(final_model.df_resid),
                    "p": final_model.f_pvalue,
                })
                
                # ── Append syntax inline at the bottom of Results (no separate tab) ──
                _block_args = []
                _acc = []
                for _bi, _bv in enumerate([b1, b2, b3], 1):
                    if _bv:
                        _acc = _acc + list(_bv)
                        _block_args.append(f"model{_bi} &lt;- lm({dv} ~ {' + '.join(_acc)}, data = your_data)")
                _r_preds  = " + ".join(all_ivs)
                _py_preds = "', '".join(all_ivs)
                out += (
                    "<h2>Reproducible Syntax</h2>"
                    "<p style='font-size:13px; color:#374151;'>Copy these commands to reproduce this "
                    "analysis in R or Python. Replace <code>your_data</code> with your data frame name.</p>"
                    "<h3>R (base + lm)</h3>"
                    "<pre style='background:#F3F4F6; border:1px solid #D1D5DB; border-radius:6px; "
                    "padding:14px; font-size:13px; font-family:Consolas,Menlo,'DejaVu Sans Mono',monospace; white-space:pre-wrap;'>"
                    f"# Linear Regression — PsyStat equivalent\n"
                    f"model &lt;- lm({dv} ~ {_r_preds}, data = your_data)\n"
                    f"summary(model)\n"
                    + (f"\n# Hierarchical (blockwise) R² change\n"
                       f"{chr(10).join(_block_args)}\n"
                       f"anova({', '.join('model' + str(i) for i in range(1, len(_block_args) + 1))})   # F change test\n"
                       if (b2 or b3) else "")
                    + (f"\n# Standardized beta coefficients\nlibrary(lm.beta)\nlm.beta(model)\n" if all_ivs else "")
                    + "</pre>"
                    "<h3>Python (statsmodels)</h3>"
                    "<pre style='background:#F3F4F6; border:1px solid #D1D5DB; border-radius:6px; "
                    "padding:14px; font-size:13px; font-family:Consolas,Menlo,'DejaVu Sans Mono',monospace; white-space:pre-wrap;'>"
                    f"import statsmodels.api as sm\n\n"
                    f"X = sm.add_constant(your_data[['{_py_preds}']])\n"
                    f"model = sm.OLS(your_data['{dv}'], X).fit()\n"
                    f"print(model.summary())\n"
                    "</pre>"
                    "<div class='interpret'><i>Note.</i> Syntax reproduces this exact model. "
                    "Pasting into R or Python with the same dataset gives identical coefficients, R², and p-values.</div>"
                )

                # ── Tab 1 of 3: Assumptions ──────────────────────────────────
                t1 = ResultView(); t1.setHtml(_asm_html_for_tab)
                self.reg_tabs.addTab(t1, f"📋 Assumptions ({timestamp})")

                # ── Tab 2 of 3: Results + Syntax (combined) ──────────────────
                t_main = ResultView(); t_main.setHtml(out)
                self.reg_tabs.addTab(t_main, f"📊 Results ({timestamp})")

                # ── Tab 3 of 3: Diagnostics — all 4 plots in one 2×2 figure ─
                # (Fit Plot · Normal P-P/Q-Q · Residuals vs Fitted · Cook's D)
                # Consolidating avoids tab proliferation while keeping every
                # essential diagnostic visible in a single scrollable panel.
                if MATPLOTLIB_AVAILABLE:
                    try:
                        _bg    = '#1F2937' if self.is_dark_mode else '#FFFFFF'
                        _ax_bg = '#374151' if self.is_dark_mode else '#F9FAFB'
                        _fg    = '#E5E7EB' if self.is_dark_mode else '#111827'
                        _gc    = '#4B5563' if self.is_dark_mode else '#D1D5DB'

                        def _style_ax(a):
                            a.set_facecolor(_ax_bg)
                            for sp in a.spines.values(): sp.set_edgecolor(_gc)
                            a.tick_params(colors=_fg, labelsize=9)
                            a.xaxis.label.set_color(_fg)
                            a.yaxis.label.set_color(_fg)
                            a.title.set_color(_fg)

                        def _make_single_fig():
                            f = Figure(figsize=(7, 5))
                            f.patch.set_facecolor(_bg)
                            return f

                        # ── Tab 1: Observed vs Predicted ─────────────────────
                        _fig1 = _make_single_fig()
                        _ax1  = _fig1.add_subplot(111)
                        _style_ax(_ax1)
                        predicted  = final_model.predict(X_final)
                        pred_std   = (predicted - predicted.mean()) / (predicted.std() or 1)
                        Y_std      = (Y - Y.mean()) / (Y.std() or 1)
                        _ax1.scatter(pred_std, Y_std, alpha=0.55, color='#334155',
                                     edgecolor='white', linewidth=0.4, s=35)
                        try:
                            self.plot_smooth_fit(_ax1, pd.Series(pred_std), Y_std, '#B85450')
                        except Exception:
                            pass
                        _ax1.set_xlabel("Predicted (Standardised)", fontsize=10)
                        _ax1.set_ylabel("Observed (Standardised)", fontsize=10)
                        _ax1.set_title(f"Observed vs. Predicted\n{dv}", fontsize=11, fontweight='bold')
                        _ax1.grid(True, linestyle='--', alpha=0.25, color=_gc)
                        _fig1.tight_layout(pad=1.8)
                        self.reg_tabs.addTab(self.make_zoomable_chart(_fig1), f"Obs vs Pred ({timestamp})")

                        # ── Tab 2: Residuals vs Fitted ────────────────────────
                        _fig2 = _make_single_fig()
                        _ax2  = _fig2.add_subplot(111)
                        _style_ax(_ax2)
                        predicted_rv = final_model.fittedvalues
                        res_rv       = final_model.resid
                        _ax2.scatter(predicted_rv, res_rv, alpha=0.5, color='#6366F1',
                                     edgecolors='white', linewidths=0.3, s=35)
                        _ax2.axhline(0, color='#B85450', linewidth=1.5, linestyle='--', alpha=0.8)
                        try:
                            _si   = np.argsort(np.array(predicted_rv))
                            _xs   = np.array(predicted_rv)[_si]
                            _ys   = np.array(res_rv)[_si]
                            _deg  = min(3, len(_xs) - 1)
                            if _deg >= 1:
                                _poly = np.polyfit(_xs, _ys, _deg)
                                _xl   = np.linspace(_xs.min(), _xs.max(), 200)
                                _ax2.plot(_xl, np.polyval(_poly, _xl),
                                          color='#F59E0B', linewidth=1.8, alpha=0.85)
                        except Exception:
                            pass
                        _ax2.set_xlabel("Fitted Values", fontsize=10)
                        _ax2.set_ylabel("Residuals", fontsize=10)
                        _ax2.set_title(f"Residuals vs. Fitted\nFunnel / pattern = heteroscedasticity", fontsize=11, fontweight='bold')
                        _ax2.grid(True, linestyle='--', alpha=0.25, color=_gc)
                        _fig2.tight_layout(pad=1.8)
                        self.reg_tabs.addTab(self.make_zoomable_chart(_fig2), f"Residuals ({timestamp})")

                        # ── Tab 3: Normal Q-Q of residuals ───────────────────
                        _fig3 = _make_single_fig()
                        _ax3  = _fig3.add_subplot(111)
                        _style_ax(_ax3)
                        try:
                            from scipy.stats import probplot as _probplot
                            (_qt, _qr), _ = _probplot(res_rv, dist='norm')
                            _ax3.scatter(_qt, _qr, alpha=0.55, color='#334155',
                                         edgecolor='white', linewidth=0.3, s=28)
                            _lo, _hi = min(_qt), max(_qt)
                            _ax3.plot([_lo, _hi], [_qr[0], _qr[-1]],
                                      color='#B85450', linewidth=1.5, linestyle='--')
                        except Exception:
                            _ax3.text(0.5, 0.5, "Q-Q plot unavailable",
                                      ha='center', va='center', color=_fg,
                                      transform=_ax3.transAxes, fontsize=11)
                        _ax3.set_xlabel("Theoretical Quantiles", fontsize=10)
                        _ax3.set_ylabel("Sample Quantiles", fontsize=10)
                        _ax3.set_title("Normal Q-Q — Residuals\nPoints near the line → normality OK", fontsize=11, fontweight='bold')
                        _ax3.grid(True, linestyle='--', alpha=0.25, color=_gc)
                        _fig3.tight_layout(pad=1.8)
                        self.reg_tabs.addTab(self.make_zoomable_chart(_fig3), f"Q-Q Plot ({timestamp})")

                        # ── Tab 4: Cook's Distance ────────────────────────────
                        _fig4 = _make_single_fig()
                        _ax4  = _fig4.add_subplot(111)
                        _style_ax(_ax4)
                        try:
                            _inf      = final_model.get_influence()
                            _cooks, _ = _inf.cooks_distance
                            _n_cd     = len(_cooks)
                            _cook_sel_diag = getattr(self, 'reg_cook_threshold', None)
                            if _cook_sel_diag is not None:
                                _ct = _cook_sel_diag.currentText()
                                _thresh_cd = (1.0 if '1.0' in _ct else (0.5 if '0.5' in _ct else 4/_n_cd)) if _n_cd > 0 else 0.0
                            else:
                                _thresh_cd = 4 / _n_cd if _n_cd > 0 else 0.0
                            _cols_cd  = ['#B85450' if d > _thresh_cd else '#334155' for d in _cooks]
                            _ax4.bar(range(_n_cd), _cooks, color=_cols_cd, alpha=0.7, width=0.8)
                            _ax4.axhline(_thresh_cd, color='#B85450', linestyle='--',
                                         linewidth=1.4, label=f"4/N threshold = {_thresh_cd:.4f}")
                            _ax4.legend(fontsize=9, facecolor=_bg, edgecolor=_gc, labelcolor=_fg)
                        except Exception:
                            _ax4.text(0.5, 0.5, "Cook's D unavailable",
                                      ha='center', va='center', color=_fg,
                                      transform=_ax4.transAxes, fontsize=11)
                        _ax4.set_xlabel("Observation Index", fontsize=10)
                        _ax4.set_ylabel("Cook's Distance", fontsize=10)
                        _ax4.set_title("Cook's Distance\nRed bars = influential cases (> 4/N)", fontsize=11, fontweight='bold')
                        _ax4.grid(True, axis='y', linestyle='--', alpha=0.25, color=_gc)
                        _fig4.tight_layout(pad=1.8)
                        self.reg_tabs.addTab(self.make_zoomable_chart(_fig4), f"Cook's D ({timestamp})")

                    except Exception:
                        pass
            
            elif "Multinomial" in reg_type:
                if Y.nunique() < 3:
                    raise ValueError("Multinomial Logistic Regression requires the Dependent Variable to have 3 or more categories. For exactly 2 categories, use 'Logistic Regression (Binary Y)' instead.")

                y_cat = pd.Series(pd.Categorical(Y, categories=sorted(Y.unique()), ordered=True), index=Y.index)
                categories = list(y_cat.cat.categories)
                y_codes = y_cat.cat.codes  # 0-indexed integer codes; statsmodels treats the lowest code as the reference category
                ref_category = categories[0]

                X2 = libs.sm.add_constant(data[all_ivs])
                final_model = libs.sm.MNLogit(y_codes, X2).fit(disp=0)

                _n_mn = len(y_codes)
                _ll0_mn  = final_model.llnull
                _llm_mn  = final_model.llf
                _cs_mn   = 1.0 - np.exp((2.0 / _n_mn) * (_ll0_mn - _llm_mn))
                _nk_mn   = _cs_mn / (1.0 - np.exp(2.0 * _ll0_mn / _n_mn))
                out += "<table class='apa'><tr><th>Metric</th><th>Value</th></tr>"
                out += f"<tr><td>Log-Likelihood (null model)</td><td>{self.fmt(_ll0_mn)}</td></tr>"
                out += f"<tr><td>Log-Likelihood (fitted model)</td><td>{self.fmt(_llm_mn)}</td></tr>"
                out += f"<tr><td>Pseudo R² — McFadden</td><td>{self.fmt(final_model.prsquared)}</td></tr>"
                out += f"<tr><td>Pseudo R² — Cox &amp; Snell <i>(SPSS default)</i></td><td>{self.fmt(_cs_mn)}</td></tr>"
                out += f"<tr><td>Pseudo R² — Nagelkerke <i>(SPSS default)</i></td><td>{self.fmt(_nk_mn)}</td></tr>"
                out += f"<tr><td>LLR p-value (omnibus model test)</td><td>{self.fmt(final_model.llr_pvalue, True)}</td></tr>"
                out += f"<tr><td>Reference Category</td><td>{ref_category}</td></tr>"
                out += "</table>"
                out += ("<div style='background:#F8F7F5; border-left:2px solid #C5C2BE; padding:8px 12px; "
                        "margin:10px 0; font-size:12px; color:#1B5E3B;'>"
                        "<i>Note on R²:</i> SPSS reports Cox &amp; Snell and Nagelkerke by default. "
                        "McFadden values of 0.20–0.40 indicate excellent fit despite appearing lower. "
                        "Nagelkerke R² is rescaled to a 0–1 range and is most comparable to OLS R².</div>")
                out += (
                    f"<div class='interpret'><i>Note.</i> All coefficients below describe the log-odds of being in "
                    f"each category <b>relative to the reference category ({ref_category})</b> -- the category "
                    f"statsmodels assigns the lowest internal code to, which here is the first category in "
                    f"alphabetical/sorted order. There is one full set of coefficients per non-reference category.</div>"
                )

                # final_model.params is a DataFrame: rows = predictors, columns = one per
                # non-reference outcome category (statsmodels' MNLogit convention).
                for col_idx in final_model.params.columns:
                    cat_label = categories[col_idx + 1] if col_idx + 1 < len(categories) else f"Category {col_idx + 1}"
                    out += f"<h2>{cat_label} vs. {ref_category}</h2>"
                    out += "<table class='apa'><tr><th>Predictor</th><th>Log-Odds (B)</th><th>Odds Ratio (exp(B))</th><th>Std.Error</th><th>z-value</th><th>Sig. (p)</th></tr>"
                    for row in final_model.params.index:
                        b = final_model.params.loc[row, col_idx]
                        odds = np.exp(b)
                        se = final_model.bse.loc[row, col_idx]
                        z_val = final_model.tvalues.loc[row, col_idx]
                        p = final_model.pvalues.loc[row, col_idx]
                        bp = f"<span class='sig'>{self.fmt(p, True)}</span>" if p < 0.05 else self.fmt(p, True)
                        out += f"<tr><td style='text-align:left;'>{row}</td><td>{self.fmt(b)}</td><td>{self.fmt(odds)}</td><td>{self.fmt(se)}</td><td>{self.fmt(z_val)}</td><td>{bp}</td></tr>"
                    out += "</table>"

            elif "Ordinal" in reg_type:
                if Y.nunique() < 3:
                    raise ValueError("Ordinal Logistic Regression requires the Dependent Variable to have 3 or more ordered categories. For exactly 2 categories, use 'Logistic Regression (Binary Y)' instead.")

                y_cat = Y.astype('category')
                categories = list(y_cat.cat.categories)

                # OrderedModel's parameterization requires NO constant (explicit or implicit) --
                # adding one would make the thresholds unidentifiable (statsmodels docs). This is
                # the one regression branch in this app that must NOT call sm.add_constant().
                X_ord = data[all_ivs]
                from statsmodels.miscmodels.ordinal_model import OrderedModel  # deferred import
                _om = OrderedModel(y_cat, X_ord, distr='logit')
                model = _om.fit(method='bfgs', disp=0, maxiter=2000, gtol=1e-8)
                final_model = model
                _n_ord = len(y_cat)
                _cnt = y_cat.value_counts().reindex(categories).values.astype(float)
                _ll0_ord = float(np.sum(_cnt * np.log(_cnt / _n_ord)))
                _lr_ord = 2 * (model.llf - _ll0_ord)
                _lr_p_ord = float(stats.chi2.sf(_lr_ord, len(all_ivs)))

                n_thresholds = len(categories) - 1
                out += "<table class='apa'><tr><th>Metric</th><th>Value</th></tr>"
                out += f"<tr><td>N</td><td>{_n_ord}</td></tr>"
                out += f"<tr><td>Log-Likelihood (null, thresholds only)</td><td>{self.fmt(_ll0_ord)}</td></tr>"
                out += f"<tr><td>Log-Likelihood (fitted)</td><td>{self.fmt(final_model.llf)}</td></tr>"
                out += f"<tr><td>Model &chi;&sup2; (df = {len(all_ivs)})</td><td>{self.fmt(_lr_ord)}, {self.apa_p(_lr_p_ord)}</td></tr>"
                out += f"<tr><td>AIC</td><td>{self.fmt(final_model.aic)}</td></tr>"
                out += f"<tr><td>Category Order (low → high)</td><td>{' &lt; '.join(str(c) for c in categories)}</td></tr>"
                out += "</table>"
                out += (
                    f"<div style='background:#FFFBEB; border-left:4px solid #D97706; padding:8px 12px; margin:10px 0; "
                    f"font-size:13px; color:#78350F;'>⚠ <b>Category order matters:</b> this model assumes the "
                    f"category order shown above (alphabetical/sorted by default) reflects the TRUE low-to-high "
                    f"ordering of your outcome. If your categories are coded as text (e.g. \"Low\", \"Medium\", "
                    f"\"High\"), verify this sorts correctly -- if not, recode the variable numerically first "
                    f"(Data Management → Recode) so 1 = lowest, 2 = next, etc.</div>"
                )

                out += "<h2>Coefficients (Proportional Odds)</h2><table class='apa'><tr><th>Predictor</th><th>Log-Odds (B)</th><th>Odds Ratio (exp(B))</th><th>Std.Error</th><th>z-value</th><th>Sig. (p)</th></tr>"
                for row in all_ivs:
                    b = final_model.params[row]
                    odds = np.exp(b)
                    se = final_model.bse[row]
                    z_val = final_model.tvalues[row]
                    p = final_model.pvalues[row]
                    bp = f"<span class='sig'>{self.fmt(p, True)}</span>" if p < 0.05 else self.fmt(p, True)
                    out += f"<tr><td style='text-align:left;'>{row}</td><td>{self.fmt(b)}</td><td>{self.fmt(odds)}</td><td>{self.fmt(se)}</td><td>{self.fmt(z_val)}</td><td>{bp}</td></tr>"
                out += "</table>"

                out += "<h3>Threshold (Cutpoint) Parameters</h3><table class='apa'><tr><th>Threshold</th><th>Value</th><th>SE</th></tr>"
                # statsmodels stores the first cut-point and log-increments; convert to the usual cut-points (as R's polr)
                _pv = np.asarray(final_model.params, dtype=float)
                _k = len(all_ivs)
                def _cuts(pv):
                    th = pv[_k:]
                    return np.concatenate([[th[0]], th[0] + np.cumsum(np.exp(th[1:]))])
                _cv = _cuts(_pv)
                _J = _sem_num_jac(lambda v: _cuts(v), _pv)
                _cse = np.sqrt(np.clip(np.diag(_J @ np.asarray(final_model.cov_params()) @ _J.T), 0, None))
                for i in range(min(n_thresholds, len(_cv))):
                    out += f"<tr><td style='text-align:left;'>{categories[i]} | {categories[i+1]}</td><td>{self.fmt(_cv[i])}</td><td>{self.fmt(_cse[i])}</td></tr>"
                out += "</table>"
                out += (
                    "<div class='interpret'><i>Note.</i> <b>Interpretation:</b> This is a proportional-odds model: "
                    "each predictor's effect on the odds of being in a higher vs. lower category is assumed constant "
                    "across all category thresholds. The Odds Ratio (exp(B)) represents the change in odds of being "
                    "in a higher category for a 1-unit increase in the predictor. This implementation does not test "
                    "the proportional-odds (parallel lines) assumption itself -- if predictors plausibly affect "
                    "different thresholds differently, treat results with caution.</div>"
                )

            elif "Logistic" in reg_type:
                if Y.nunique() != 2:
                    raise ValueError("Logistic regression requires the Dependent Variable to be Binary (exactly 2 unique values).")

                # Event coding as in R / SPSS: the higher (second sorted) value is modelled, i.e. P(Y = level 2),
                # independent of the order in which the values appear in the data.
                _logit_levels = sorted(Y.unique())
                y_mapped = (Y == _logit_levels[1]).astype(int)
                X2 = libs.sm.add_constant(data[all_ivs])
                final_model = libs.sm.Logit(y_mapped, X2).fit(disp=0)

                _n_lg  = len(y_mapped)
                _ll0_lg = final_model.llnull
                _llm_lg = final_model.llf
                _cs_lg  = 1.0 - np.exp((2.0 / _n_lg) * (_ll0_lg - _llm_lg))
                _nk_lg  = _cs_lg / (1.0 - np.exp(2.0 * _ll0_lg / _n_lg))

                # ── Hosmer-Lemeshow goodness-of-fit test ───────────────────────
                # Widely reported in SPSS logistic output; H₀: model fits well (p > .05)
                _hl_stat, _hl_p = np.nan, np.nan
                try:
                    _probs_hl = final_model.predict(X2)
                    _n_grp = 10
                    _df_hl  = pd.DataFrame({'prob': _probs_hl, 'obs': y_mapped.values})
                    _df_hl['decile'] = pd.qcut(_df_hl['prob'], _n_grp, labels=False, duplicates='drop')
                    _hl_obs  = _df_hl.groupby('decile')['obs'].sum()
                    _hl_exp  = _df_hl.groupby('decile')['prob'].sum()
                    _hl_n_grp = _df_hl.groupby('decile')['obs'].count()
                    _hl_stat = float(np.sum(
                        (_hl_obs - _hl_exp)**2 / (_hl_exp * (1 - _hl_exp / _hl_n_grp) + 1e-10)
                    ))
                    _hl_df_val = len(_hl_obs) - 2
                    _hl_p = float(stats.chi2.sf(_hl_stat, _hl_df_val))
                except Exception as _hl_e:
                    import sys as _s; print(f"[PsyStat] Hosmer-Lemeshow failed: {_hl_e}", file=_s.stderr)

                # ── Model fit summary table ────────────────────────────────────
                out += "<table class='apa'><tr><th>Metric</th><th>Value</th></tr>"
                out += f"<tr><td>N</td><td>{_n_lg}</td></tr>"
                out += f"<tr><td>Outcome modelled</td><td>P({dv} = {_logit_levels[1]}); reference category: {dv} = {_logit_levels[0]}</td></tr>"
                out += f"<tr><td>Log-Likelihood (null model, −2LL₀)</td><td>{self.fmt(-2*_ll0_lg)}</td></tr>"
                out += f"<tr><td>Log-Likelihood (fitted model, −2LL)</td><td>{self.fmt(-2*_llm_lg)}</td></tr>"
                out += f"<tr><td>Model χ² (df = {len(all_ivs)})</td><td>{self.fmt(-2*(_ll0_lg-_llm_lg))}, {self.apa_p(final_model.llr_pvalue)}</td></tr>"
                out += f"<tr><td>Pseudo R² — McFadden</td><td>{self.fmt(final_model.prsquared)}</td></tr>"
                out += f"<tr><td>Pseudo R² — Cox &amp; Snell <i>(SPSS default)</i></td><td>{self.fmt(_cs_lg)}</td></tr>"
                out += f"<tr><td>Pseudo R² — Nagelkerke <i>(SPSS default)</i></td><td>{self.fmt(_nk_lg)}</td></tr>"
                if not np.isnan(_hl_p):
                    _hl_ok = _hl_p > .05
                    _hl_icon = "Good fit" if _hl_ok else "Poor fit"
                    _hl_col  = "#334155" if _hl_ok else "#B85450"
                    out += (f"<tr><td>Hosmer-Lemeshow χ²</td>"
                            f"<td>{self.fmt(_hl_stat)}, {self.apa_p(_hl_p)} "
                            f"<span style='color:{_hl_col};font-weight:bold;'>{_hl_icon}</span>"
                            f"<br><small>p &gt; .05 indicates adequate model fit</small></td></tr>")
                out += "</table>"
                out += ("<div style='background:#F8F7F5; border-left:2px solid #C5C2BE; padding:8px 12px; "
                        "margin:10px 0; font-size:12px; color:#1B5E3B;'>"
                        "<i>Note on R²:</i> SPSS reports Cox &amp; Snell and Nagelkerke by default. "
                        "McFadden values of 0.20–0.40 indicate excellent fit despite appearing lower. "
                        "Nagelkerke R² is rescaled to a 0–1 range and is most comparable to OLS R².</div>")

                # ── Coefficients table with 95% CI for OR ─────────────────────
                out += ("<h2>Coefficients</h2>"
                        "<table class='apa'><tr><th>Predictor</th><th>B (Log-Odds)</th>"
                        "<th>SE</th><th>Wald χ²</th><th>p</th>"
                        "<th>OR (exp B)</th><th>95% CI for OR</th></tr>")
                ci_logit = final_model.conf_int()  # CI on log-odds scale
                for col in final_model.params.index:
                    b    = final_model.params[col]
                    se   = final_model.bse[col]
                    z_val = final_model.tvalues[col]
                    wald = z_val**2
                    p    = final_model.pvalues[col]
                    odds = np.exp(b)
                    try:
                        or_lo = np.exp(ci_logit.loc[col, 0])
                        or_hi = np.exp(ci_logit.loc[col, 1])
                        or_ci = f"[{self.fmt(or_lo)}, {self.fmt(or_hi)}]"
                    except Exception:
                        or_ci = "—"
                    bp = f"<span class='sig'>{self.fmt(p, True)}</span>" if p < 0.05 else self.fmt(p, True)
                    out += (f"<tr><td style='text-align:left;'><b>{col}</b></td>"
                            f"<td>{self.fmt(b)}</td><td>{self.fmt(se)}</td>"
                            f"<td>{self.fmt(wald)}</td><td>{bp}</td>"
                            f"<td><b>{self.fmt(odds)}</b></td><td style='font-size:12px;'>{or_ci}</td></tr>")
                out += ("</table>"
                        "<div class='interpret'><i>Note.</i> OR = Odds Ratio (exp(B)). "
                        "OR &gt; 1 = higher predictor value increases odds of outcome. "
                        "95% CI for OR excludes 1.0 when p &lt; .05. "
                        "Wald χ² = (B/SE)². Hosmer-Lemeshow test (p &gt; .05) indicates adequate model fit.</div>")

                # ── Classification table (SPSS default output) ────────────────
                try:
                    _probs_ct = final_model.predict(X2)
                    _pred_ct  = (_probs_ct >= 0.5).astype(int)
                    _ct = pd.crosstab(y_mapped, _pred_ct,
                                      rownames=['Observed'], colnames=['Predicted'])
                    _cats = sorted(y_mapped.unique())
                    _cat0, _cat1 = _logit_levels[0], _logit_levels[1]
                    # Overall accuracy
                    _acc = (_pred_ct == y_mapped.values).mean()
                    out += (f"<h2>Classification Table (Cut-off = 0.5)</h2>"
                            f"<table class='apa'><tr><th>Observed</th>"
                            f"<th>Predicted: {_cat0}</th><th>Predicted: {_cat1}</th>"
                            f"<th>% Correct</th></tr>")
                    for _obs_cat, _obs_val in [(0, _cat0), (1, _cat1)]:
                        _n_obs_total = (y_mapped == _obs_cat).sum()
                        _n_correct   = int(_ct.loc[_obs_cat, _obs_cat]) if _obs_cat in _ct.index and _obs_cat in _ct.columns else 0
                        _n_wrong     = _n_obs_total - _n_correct
                        _pct_correct = 100 * _n_correct / _n_obs_total if _n_obs_total > 0 else np.nan
                        out += (f"<tr><td>{_obs_val}</td>"
                                f"<td>{'<b>' if _obs_cat==0 else ''}{_n_correct if _obs_cat==0 else _n_wrong}{'</b>' if _obs_cat==0 else ''}</td>"
                                f"<td>{'<b>' if _obs_cat==1 else ''}{_n_correct if _obs_cat==1 else _n_wrong}{'</b>' if _obs_cat==1 else ''}</td>"
                                f"<td>{_pct_correct:.1f}%</td></tr>")
                    out += f"<tr style='background:#EFF3F8;'><td><b>Overall %</b></td><td colspan='2'></td><td><b>{_acc*100:.1f}%</b></td></tr>"
                    out += "</table>"
                except Exception:
                    pass

                # ── ROC curve + AUC ───────────────────────────────────────────
                if MATPLOTLIB_AVAILABLE:
                    try:
                        from sklearn.metrics import roc_curve, roc_auc_score
                        _probs_roc = final_model.predict(X2)
                        _auc = roc_auc_score(y_mapped, _probs_roc)
                        _fpr, _tpr, _ = roc_curve(y_mapped, _probs_roc)
                        _fig_roc = Figure(figsize=(6.5, 5.5))
                        _ax_roc = _fig_roc.add_subplot(111)
                        _bg2 = '#1F2937' if self.is_dark_mode else '#FFFFFF'
                        _fg2 = '#E5E7EB' if self.is_dark_mode else '#111827'
                        _ax_roc.set_facecolor('#374151' if self.is_dark_mode else '#F9FAFB')
                        _fig_roc.patch.set_facecolor(_bg2)
                        for sp in _ax_roc.spines.values(): sp.set_edgecolor('#4B5563' if self.is_dark_mode else '#D1D5DB')
                        _ax_roc.tick_params(colors=_fg2)
                        _ax_roc.plot(_fpr, _tpr, color='#334155', lw=2.0,
                                     label=f'ROC curve (AUC = {_auc:.3f})')
                        _ax_roc.plot([0,1],[0,1], color='#9CA3AF', lw=1.5, linestyle='--',
                                     label='Chance (AUC = 0.500)')
                        _ax_roc.fill_between(_fpr, _tpr, alpha=0.08, color='#334155')
                        _ax_roc.set_xlabel('False Positive Rate (1 − Specificity)', color=_fg2, fontsize=11)
                        _ax_roc.set_ylabel('True Positive Rate (Sensitivity)', color=_fg2, fontsize=11)
                        _ax_roc.set_title('ROC Curve — Binary Logistic Regression\n'
                                          f'AUC = {_auc:.3f}  '
                                          f'({"Excellent" if _auc>=.90 else "Good" if _auc>=.80 else "Fair" if _auc>=.70 else "Poor"})',
                                          color=_fg2, fontsize=10, fontweight='bold')
                        _ax_roc.legend(facecolor=_bg2, edgecolor='#4B5563',
                                       labelcolor=_fg2, fontsize=9)
                        _ax_roc.set_xlim([0, 1]); _ax_roc.set_ylim([0, 1.02])
                        _fig_roc.tight_layout()
                        _chart_roc = self.make_zoomable_chart(_fig_roc)
                        # Store ROC chart — added as Tab 3 "Diagnostics" after Results
                        _logit_roc_chart = _chart_roc
                        out += (f"<div style='background:#EFF3F8;border-left:2px solid #334155;"
                                f"padding:8px 12px;margin:10px 0;font-size:13px;'>"
                                f"<b>AUC = {_auc:.3f}</b> — "
                                f"{'Excellent (≥ .90)' if _auc>=.90 else 'Good (.80–.89)' if _auc>=.80 else 'Fair (.70–.79)' if _auc>=.70 else 'Poor (< .70)'} "
                                f"discrimination. AUC = .50 = chance; .70–.80 = acceptable; ≥ .90 = excellent "
                                f"(Hosmer &amp; Lemeshow, 2000). See the Diagnostics tab for the ROC plot.</div>")
                    except ImportError:
                        out += ("<div style='background:#FEF3C7;border-left:4px solid #D97706;"
                                "padding:8px 12px;margin:8px 0;font-size:13px;'>"
                                "ℹ ROC curve / AUC requires scikit-learn: <code>pip install scikit-learn</code></div>")

            elif "Polynomial" in reg_type:
                X_poly = data[all_ivs].copy()
                for col in all_ivs:
                    X_poly[f"{col}^2"] = X_poly[col] ** 2
                
                X2 = libs.sm.add_constant(X_poly)
                final_model = libs.sm.OLS(Y, X2).fit()
                
                out += "<table class='apa'><tr><th>Model</th><th>R²</th><th>Adj. R²</th><th>F-value</th><th>Sig. F Change</th></tr>"
                out += f"<tr><td>Polynomial Model (Degree 2)</td><td>{self.fmt(final_model.rsquared)}</td><td>{self.fmt(final_model.rsquared_adj)}</td><td>{self.fmt(final_model.fvalue)}</td><td>{self.fmt(final_model.f_pvalue, True)}</td></tr>"
                out += "</table>"
                
                out += "<h2>Coefficients</h2><table class='apa'><tr><th>Predictor</th><th>Unstandardized B</th><th>Std.Error</th><th>t-value</th><th>Sig. (p)</th></tr>"
                for col in final_model.params.index:
                    b, se, t_val, p = final_model.params[col], final_model.bse[col], final_model.tvalues[col], final_model.pvalues[col]
                    bp = f"<span class='sig'>{self.fmt(p, True)}</span>" if p < 0.05 else self.fmt(p, True)
                    out += f"<tr><td style='text-align:left;'>{col}</td><td>{self.fmt(b)}</td><td>{self.fmt(se)}</td><td>{self.fmt(t_val)}</td><td>{bp}</td></tr>"
                out += "</table>"
                out += self.build_apa_writeup("Regression", {
                    "dv": dv, "r2": final_model.rsquared, "f_val": final_model.fvalue,
                    "df1": int(final_model.df_model), "df2": int(final_model.df_resid),
                    "p": final_model.f_pvalue,
                })

            elif "Ridge" in reg_type or "Lasso" in reg_type:
                if not SKLEARN_AVAILABLE: raise ImportError("scikit-learn is required for Ridge/Lasso.")
                QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
                try:
                    _lazy_load_sklearn()
                finally:
                    QApplication.restoreOverrideCursor()
                
                _alpha_en = 0.0 if "Ridge" in reg_type else 1.0
                _Xv, _yv = data[all_ivs].to_numpy(dtype=float), Y.to_numpy(dtype=float)
                _cv = _glmnet_cv(_Xv, _yv, _alpha_en)
                _Xs, _yc, _mx, _sx, _my = _glmnet_std(_Xv, _yv)
                _n_pen = len(_yv)

                def _fit_at(lam):
                    bs = _glmnet_beta(_Xs, _yc, lam, _alpha_en)
                    bo = bs / _sx
                    return bs, bo, _my - float(bo @ _mx)
                _bs_min, _bo_min, _ic_min = _fit_at(_cv['lam_min'])
                _bs_1se, _bo_1se, _ic_1se = _fit_at(_cv['lam_1se'])
                _res_min = _yv - (_ic_min + _Xv @ _bo_min)
                r2 = 1 - float(np.sum(_res_min ** 2) / np.sum((_yv - _yv.mean()) ** 2))
                _nz_min, _nz_1se = int(np.sum(_bs_min != 0)), int(np.sum(_bs_1se != 0))
                _ols = np.linalg.lstsq(np.column_stack([np.ones(_n_pen), _Xv]), _yv, rcond=None)[0]

                out += "<table class='apa'><tr><th>Metric</th><th>Value</th></tr>"
                out += f"<tr><td>N</td><td>{_n_pen}</td></tr>"
                out += f"<tr><td>Penalty</td><td>{'Ridge (L2), glmnet alpha = 0' if _alpha_en == 0 else 'Lasso (L1), glmnet alpha = 1'}</td></tr>"
                out += f"<tr><td>&lambda; selected by 10-fold cross-validation: &lambda;<sub>min</sub> / &lambda;<sub>1se</sub></td><td>{_cv['lam_min']:.4f} / {_cv['lam_1se']:.4f}</td></tr>"
                out += f"<tr><td>CV mean squared error at &lambda;<sub>min</sub> (SE)</td><td>{self.fmt(_cv['cvm'][_cv['imin']])} ({self.fmt(_cv['cvse'][_cv['imin']])})</td></tr>"
                out += f"<tr><td>R&sup2; at &lambda;<sub>min</sub> (training data)</td><td>{self.fmt(r2)}</td></tr>"
                out += f"<tr><td>Non-zero coefficients at &lambda;<sub>min</sub> / &lambda;<sub>1se</sub></td><td>{_nz_min} / {_nz_1se}</td></tr>"
                out += "</table>"

                out += ("<h2>Penalized Coefficients</h2><table class='apa'><tr><th>Predictor</th><th>&lambda;<sub>min</sub>: B (original scale)</th>"
                        "<th>&lambda;<sub>min</sub>: standardised &beta;</th><th>&lambda;<sub>1se</sub>: B (original scale)</th>"
                        "<th>&lambda;<sub>1se</sub>: standardised &beta;</th><th>OLS B (for reference)</th></tr>")
                out += (f"<tr><td style='text-align:left;'>Constant (Intercept)</td><td>{self.fmt(_ic_min)}</td><td>—</td>"
                        f"<td>{self.fmt(_ic_1se)}</td><td>—</td><td>{self.fmt(_ols[0])}</td></tr>")
                for i, col in enumerate(all_ivs):
                    out += (f"<tr><td style='text-align:left;'>{col}</td><td>{self.fmt(_bo_min[i])}</td><td>{self.fmt(_bs_min[i])}</td>"
                            f"<td>{self.fmt(_bo_1se[i])}</td><td>{self.fmt(_bs_1se[i])}</td><td>{self.fmt(_ols[i+1])}</td></tr>")
                out += ("</table><div class='interpret'><i>Note.</i> Predictors are standardised internally (population SD) and the penalty "
                        "&lambda; is chosen by 10-fold cross-validation (seeded, so results are reproducible); the objective is "
                        "glmnet's: 1/(2n)&middot;RSS + &lambda;&middot;penalty, so coefficients agree with R's <code>glmnet</code> at the same &lambda;. "
                        "&lambda;<sub>1se</sub> is the most regularised model within one standard error of the CV minimum. "
                        "Penalised estimates are biased by design; no standard errors, CIs or p-values are reported (they are not "
                        "valid for lasso/ridge estimates without post-selection methods).</div>")
            
            if "Linear" not in reg_type:
                # Non-linear models: emit a single Results tab (Tab 1 of ≤3)
                t_main = ResultView(); t_main.setHtml(out)
                self.reg_tabs.addTab(t_main, f"📊 Results ({timestamp})")
                # For logistic regression: add ROC / Diagnostics as Tab 2 (if built)
                if "Logistic" in reg_type and MATPLOTLIB_AVAILABLE:
                    try:
                        _chart_roc_tab = _logit_roc_chart
                        self.reg_tabs.addTab(_chart_roc_tab, f"📈 Diagnostics — ROC ({timestamp})")
                    except NameError:
                        pass   # ROC was not built (sklearn absent)

            self.reg_tabs.setCurrentIndex(self.reg_tabs.count() - 1)
        except Exception as e:
            self.reg_tabs.addTab(_make_err_tab(e), "⚠ Error")
