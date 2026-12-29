"""The Cfa module: settings, computation and results."""

import numpy as np
import pandas as pd
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (QApplication, QComboBox, QFormLayout, QGroupBox, QLabel, QMessageBox,
    QPushButton, QSizePolicy, QTextEdit, QVBoxLayout, QWidget)

from psystat_lib.ui.cfa_reports import CfaReportMixin
from psystat_lib.ui.result_page import ResultPage
from psystat_lib import libs
from psystat_lib.background import _cancellable
from psystat_lib.engines.sem import _cfa_standardize, _sem_run, _sem_update_table
from psystat_lib.helpers import _assert_variation, calc_cronbach_alpha
from psystat_lib.libs import _lazy_load_sem, SEM_AVAILABLE
from psystat_lib.widgets import _make_err_tab, _mono_font


class CfaMixin(CfaReportMixin):
    def init_cfa_tab(self):
        cw = QWidget(); cl = QVBoxLayout(cw)
        cl.setAlignment(Qt.AlignmentFlag.AlignTop)
        _lazy_load_sem()  # trigger semopy availability check
        if not SEM_AVAILABLE:
            lbl = QLabel("Missing module: semopy")
            lbl.setWordWrap(True); lbl.setMinimumWidth(10)
            cl.addWidget(lbl)
            tab, self.cfa_tabs = self.create_split_module(cw, bank=self.build_bank_panel())
            self.tabs.addWidget(tab); return

        self.add_info_box(cl, "<b>Confirmatory Factor Analysis (CFA):</b> Tests whether your data fits a pre-specified theoretical measurement model. You must declare exactly which items belong to which latent variables.")

        lbl_ex = QLabel("Example Syntax (Do not edit):")
        lbl_ex.setWordWrap(True); lbl_ex.setMinimumWidth(10)
        cl.addWidget(lbl_ex)

        ex_box = QTextEdit()
        ex_box.setReadOnly(True)
        ex_box.setStyleSheet("background-color: #F3F4F6; color: #4B5563; font-family: Consolas, Menlo, 'DejaVu Sans Mono', monospace;")
        if self.is_dark_mode: ex_box.setStyleSheet("background-color: #1F2937; color: #9CA3AF; font-family: Consolas, Menlo, 'DejaVu Sans Mono', monospace;")
        ex_box.setPlainText("# factor =~ its items\nAnxiety =~ item1 + item2 + item3\nDepression =~ item4 + item5 + item6")
        # Size the box to fit its actual 3-line example exactly, rather than letting a
        # generic QTextEdit expand and eat space the syntax editor below needs more.
        fm = ex_box.fontMetrics()
        line_count = ex_box.toPlainText().count('\n') + 1
        fitted_height = int(fm.lineSpacing() * line_count + 18)  # small padding for margins/scrollbar headroom
        ex_box.setFixedHeight(fitted_height)
        ex_box.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        ex_box.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        cl.addWidget(ex_box)

        lbl_syn = QLabel("Your Lavaan Syntax:")
        lbl_syn.setWordWrap(True); lbl_syn.setMinimumWidth(10)
        cl.addWidget(lbl_syn)

        self.cfa_syntax = QTextEdit()
        self.cfa_syntax.setFont(_mono_font(12))
        self.cfa_syntax.setMinimumHeight(150)
        cl.addWidget(self.cfa_syntax)

        # Missing-data estimator selector (Fix 6)
        _md_grp = QGroupBox("Estimator, Data Metric && Missing Data")
        _md_grp.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        _md_lay = QFormLayout(_md_grp)
        _md_lay.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)

        self.cfa_estimator_combo = QComboBox()
        self.cfa_estimator_combo.addItems([
            "ML — Maximum Likelihood (normal-theory SE)",
            "MLR — ML with robust (sandwich) SE & scaled \u03c7\u00b2",
            "WLSMV — for ordinal items (Likert, yes/no)",
        ])
        self.cfa_estimator_combo.setToolTip(
            "ML: standard errors and \u03c7\u00b2 assume multivariate normality.\n\n"
            "MLR: same ML estimates, but Huber-White sandwich standard errors and a Yuan-Bentler\n"
            "scaled \u03c7\u00b2 (with scaled and robust CFI / TLI / RMSEA). Use when the data show marked multivariate\n"
            "non-normality (skew / kurtosis). Uses the Yuan-Bentler (Mplus variant) scaled test, as lavaan does.\n\n"
            "WLSMV: treats every item as ordinal. The model is fitted to polychoric correlations with diagonally weighted\n"
            "least squares, robust standard errors and a mean- and variance-adjusted \u03c7\u00b2 (lavaan: ordered = TRUE).\n"
            "Recommended for items with 2 to 5 response options."
        )
        _md_lay.addRow("Estimator:", self.cfa_estimator_combo)

        self.cfa_metric_combo = QComboBox()
        self.cfa_metric_combo.addItems([
            "Standardised — variables z-scored before fitting",
            "Raw data — estimates in the original scale of the instrument",
        ])
        self.cfa_metric_combo.setToolTip(
            "Standardised: variables are z-scored before fitting (fit statistics are unchanged; the first loading of each\n"
            "factor is still fixed to 1, so Estimate is not Std.all). To match lavaan on raw data choose Raw data.\n"
            "Raw data: the model is fitted to the data as entered; unstandardised estimates are in the\n"
            "instrument's own units (first loading of each factor fixed to 1, as in lavaan).\n"
            "Std.lv and Std.all are always reported alongside, computed from the model-implied covariances."
        )
        _md_lay.addRow("Data metric:", self.cfa_metric_combo)

        self.cfa_missing_combo = QComboBox()
        self.cfa_missing_combo.addItems([
            "Listwise deletion — drop rows with any missing (lavaan default)",
            "FIML — Full Information ML (uses all N; same as lavaan missing = 'fiml')",
        ])
        self.cfa_missing_combo.setToolTip(
            "Listwise: drops any row with a missing value on model variables; gives \u03c7\u00b2, CFI, TLI, RMSEA, SRMR.\n"
            "FIML: uses every observation (including partial data) for the parameter estimates and SEs.\n"
            "FIML works with both ML and MLR and gives all fit indices (lavaan-equivalent)."
        )
        _md_lay.addRow("Missing data method:", self.cfa_missing_combo)
        cl.addWidget(_md_grp)

        _mg_grp = QGroupBox("Compare Groups (Measurement Invariance)")
        _mg_grp.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        _mg_lay = QFormLayout(_mg_grp)
        _mg_lay.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.cfa_group = QComboBox()
        self.enable_drag_drop_combo(self.cfa_group)
        self.cfa_group.setToolTip(
            "Leave empty for an ordinary CFA. With a grouping variable (for example gender or country), the model is fitted\n"
            "in all groups at once with increasing equality constraints: configural, metric (equal loadings), scalar\n"
            "(also equal intercepts) and strict (also equal residual variances)."
        )
        _mg_lay.addRow("Grouping variable (optional):", self.cfa_group)
        cl.addWidget(_mg_grp)

        def _match_controls(_index=None):
            ordinal = self.cfa_estimator_combo.currentIndex() == 2
            for combo in (self.cfa_metric_combo, self.cfa_missing_combo, self.cfa_group):
                combo.setEnabled(not ordinal)            # WLSMV: polychoric correlations of complete cases, one group
        self.cfa_estimator_combo.currentIndexChanged.connect(_match_controls)

        btn = QPushButton("▶ Run CFA")
        self._btn_run_cfa = btn
        btn.clicked.connect(self.run_cfa)
        btn.setStyleSheet("margin-top: 15px;")
        cl.addWidget(btn)

        tab, self.cfa_tabs = self.create_split_module(cw)
        self.tabs.addWidget(tab)

    @_cancellable
    def run_cfa(self):
        if not SEM_AVAILABLE or self.df is None: return
        self._lock_run_btn('_btn_run_cfa', 'Running…')
        QTimer.singleShot(50, lambda: self._unlock_run_btn('_btn_run_cfa', '▶ Run CFA'))
        syn = self.cfa_syntax.toPlainText().strip()
        if not syn: return
        # Lazy-load semopy on first run (shows wait cursor during import)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            if not _lazy_load_sem():
                QApplication.restoreOverrideCursor()
                QMessageBox.critical(self, "Module Missing", "semopy could not be loaded.")
                return
        finally:
            QApplication.restoreOverrideCursor()

        import re
        syn = re.sub(r'(?<![~<>=!])=(?![~<>=])', '=~', syn)

        # Non-blocking indicator — semopy model fitting can be slow on large datasets
        self.statusBar().showMessage("⏳ Running CFA (semopy fitting) — please wait…", 0)
        QApplication.processEvents()

        try:
            # ── Parse syntax to identify ONLY variables actually named in the model ──
            # This prevents the bug where ALL numeric columns were used and participants
            # missing on unrelated columns were incorrectly dropped.
            lat_vars = []
            obs_vars_in_model = []
            indicators = set()
            for line in syn.split('\n'):
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                if '=~' in line:
                    lhs, rhs = line.split('=~', 1)
                    lat_name = lhs.strip()
                    if lat_name and lat_name not in lat_vars:
                        lat_vars.append(lat_name)
                    # Parse RHS indicators: split on + and strip comments/whitespace
                    for token in re.split(r'[+,]', rhs):
                        token = re.sub(r'#.*', '', token).strip()
                        indicators.add(token)
                        if token and token not in obs_vars_in_model and token not in lat_vars:
                            obs_vars_in_model.append(token)
                elif '~' in line and '=~' not in line:
                    # Regression paths (Y ~ X): collect both sides
                    lhs, rhs = line.split('~', 1)
                    for side in [lhs, rhs]:
                        for token in re.split(r'[+,]', side):
                            token = re.sub(r'#.*', '', token).strip()
                            if token and token not in obs_vars_in_model and token not in lat_vars:
                                obs_vars_in_model.append(token)

            # Only keep columns that actually exist in the dataset (observed, not latent)
            cols_to_use = [c for c in obs_vars_in_model if c in self.df.columns]
            if not cols_to_use:
                # Fallback: use all numeric (old behaviour) if parsing found nothing
                cols_to_use = self.df.select_dtypes(include=[np.number]).columns.tolist()

            total_n = len(self.df)
            model_df = self.df[cols_to_use]
            clean_df = model_df.dropna()
            _assert_variation(clean_df, list(clean_df.columns), min_n=4, what='the CFA')
            clean_n = len(clean_df)

            if clean_df.empty:
                raise ValueError("No complete cases found for the variables named in your CFA model.")

            # Build missing-data transparency note BEFORE fitting
            missing_note = self.build_missing_data_note(self.df, cols_to_use, clean_n)

            # ── Estimator / metric / missing-data choices ─────────────────────────
            ordinal = self.cfa_estimator_combo.currentIndex() == 2
            group_var = "" if ordinal else self.cfa_group.currentText()
            if ordinal or group_var:
                others = [c for c in obs_vars_in_model if c in self.df.columns and c not in indicators]
                if others:
                    raise ValueError(f"{', '.join(others)}: {'WLSMV' if ordinal else 'the comparison of groups'} works for measurement "
                                     "models, in which every observed variable is an indicator of a factor (=~).")
            if ordinal:
                self._run_cfa_ordinal(syn, clean_df, cols_to_use, lat_vars, missing_note)
                return
            if group_var:
                self._run_cfa_groups(syn, cols_to_use, group_var)
                return
            use_mlr  = self.cfa_estimator_combo.currentIndex() == 1
            want_raw = self.cfa_metric_combo.currentIndex() == 1
            want_fiml = 'FIML' in self.cfa_missing_combo.currentText()
            n_any = len(model_df.dropna(how='all'))
            has_missing = clean_n < n_any
            # lavaan equivalence:  FIML  <->  cfa(..., missing = "fiml")   (mean structure, observed information)
            #                      Listwise <-> cfa(...) on the complete cases (no mean structure)
            use_fiml = bool(want_fiml)

            # Data metric.  Raw: the model is fitted to the data as entered (lavaan default).  z-scored: every
            # variable is standardised (available-case mean / SD) before fitting.  Std.lv / Std.all are always
            # computed from the model-implied covariances, so both metrics give identical standardised solutions.
            def _prep(df_):
                df_ = df_.astype(float)
                if want_raw:
                    return df_
                zs = df_.std(ddof=1).replace(0, 1)
                return (df_ - df_.mean()) / zs

            num_df = _prep(model_df.dropna(how='all')) if use_fiml else _prep(clean_df)

            # semopy is used ONLY to parse the lavaan syntax and to supply start values; every number that is
            # reported (estimates, SE, chi-square, fit indices, information criteria) comes from PsyStat's own
            # lavaan-equivalent ML / MLR / FIML engine (see _sem_run).
            start_df = _prep(clean_df) if clean_n >= max(len(cols_to_use) + 3, 10) else num_df.fillna(num_df.mean())
            model = libs.Model(syn)
            self._compute("Finding start values…", model.fit, start_df, tol=1e-10)
            ins0 = model.inspect()
            _obs_list = list(model.vars['observed'])
            _lat_set  = set(model.vars['latent'])

            res = self._compute("Estimating the model…", _sem_run, ins0, _obs_list, num_df[_obs_list].values,
                           estimator='MLR' if use_mlr else 'ML', fiml=use_fiml)
            fit_info = res['fit']
            ins = _sem_update_table(ins0, res, _obs_list)
            std_ins = pd.DataFrame()
            stats = pd.DataFrame([{'chi2': fit_info['chisq'], 'DoF': fit_info['df']}])
            fiml_used = use_fiml
            fiml_failed = False
            robust_info, robust_err = None, None
            try:
                _std_all_df, _std_lv_df = _cfa_standardize(ins, _obs_list, _lat_set)
            except Exception:
                _std_all_df, _std_lv_df = None, None
            conv_warn = ''
            if fit_info.get('gmax', 0) > 1e-5:
                conv_warn = (f"<div style='background:#FEF3C7; border-left:4px solid #D97706; padding:10px 14px; margin:12px 0; "
                             f"font-size:13px; color:#78350F;'><b>&#9888; Convergence:</b> the largest gradient element at the solution is "
                             f"{fit_info['gmax']:.2e}; interpret the estimates with caution (check for Heywood cases or a "
                             f"mis-specified model).</div>")

            # Prepend method note
            if use_mlr:
                _est_txt = ("<b>Estimator: MLR</b> (ML estimates; Huber-White sandwich SE with observed information; "
                            "Yuan-Bentler scaled &chi;&sup2;, Mplus variant)")
            else:
                _est_txt = (f"<b>Estimator: ML</b> (normal-theory SE, {fit_info['information']} information)")
            if use_fiml:
                _miss_txt = (f"<b>Missing data: FIML</b> - all {len(num_df)} observations with at least one observed value "
                             f"contributed ({fit_info['npatterns']} missing-data pattern(s); equivalent to lavaan "
                             f"<code>missing = 'fiml'</code>).")
            else:
                _miss_txt = (f"<b>Missing data: listwise deletion</b> ({total_n - clean_n} rows excluded)"
                             if total_n != clean_n else "<b>Missing data:</b> none on the model variables.")
            method_note = (
                f"<div style='background:#F8F7F5; border-left:2px solid #C5C2BE; padding:8px 12px; "
                f"margin:10px 0; font-size:13px; color:#1B5E3B;'>"
                f"<b>Analysis Note:</b> "
                f"Variables in model: <b>{', '.join(cols_to_use)}</b> &nbsp;|&nbsp; "
                f"Total N in dataset: <b>{total_n}</b> &nbsp;|&nbsp; "
                f"Complete cases (model variables): <b>{clean_n}</b> &nbsp;|&nbsp; "
                + _est_txt + " &nbsp;|&nbsp; "
                + f"<b>Metric: {'raw (original scale)' if want_raw else 'z-scored'}</b> &nbsp;|&nbsp; "
                + _miss_txt
                + "</div>"
            )
            if not use_fiml:
                method_note += missing_note
            method_note += conv_warn

            html = self.generate_sem_html_report(
                model, stats, ins, std_ins, int(fit_info['N']), data_df=num_df,
                estimator_label=("Maximum Likelihood, robust (MLR: sandwich SE + Yuan-Bentler scaled \u03c7\u00b2)"
                                 if use_mlr else "Maximum Likelihood (ML)"),
                metric_raw=want_raw, robust_info=None, fit_unavailable=False,
                std_all_df=_std_all_df, std_lv_df=_std_lv_df, fit_info=fit_info)
            html = method_note + html

            if _std_all_df is None:
                _std_all_df = ins.assign(**{'Est. Std': np.nan})
            html += self._cfa_reliability_html(_std_all_df, lat_vars, num_df)

            # Appending Hu & Bentler 1999 Interpretation Guide for CFA Fit
            html += "<div class='interpret' style='margin-top:15px; border-top: 1px dashed #9CA3AF; padding-top: 10px;'><i>Note.</i> <b>Model Fit Interpretation Guidelines (Hu & Bentler, 1999):</b><br>"
            html += "<b>Excellent Fit:</b> CFI &ge; .95, TLI &ge; .95, RMSEA &le; .06, SRMR &le; .08.<br>"
            html += "<b>Acceptable Fit:</b> CFI/TLI &ge; .90, RMSEA &le; .08, SRMR &le; .10.<br>"
            html += "<b>Comparison to R (lavaan):</b> estimates, SEs, &chi;&sup2; and fit indices are computed with lavaan's formulas and should agree to ~4 decimals when the same estimator, missing-data method and (raw) data metric are used.</div>"

            page = ResultPage(self.cfa_tabs, "CFA")
            page.add("Results", html)

            # Modification Indices as their own clearly-labeled, easy-to-find tab
            # rather than buried at the bottom of the main results -- this is the
            # "what should I add to improve fit?" diagnostic researchers look for.
            mi_html = self.get_apa_css() + self.generate_standardized_residuals_html(
                model, resid=(res['h1Sig'], res['Sig_hat'], _obs_list))
            page.add("Residual Correlations", mi_html)
            self.statusBar().clearMessage()
        except Exception as e:
            self.statusBar().clearMessage()
            self.cfa_tabs.addTab(_make_err_tab(e), "⚠ Error")

    def _cfa_reliability_html(self, std, lat_vars, num_df):
        """Alpha, omega and AVE per factor. std: parameter table with the fully standardised estimates in 'Est. Std'."""
        html = "<h2>Construct Reliability and Validity</h2>"
        html += ("<table class='apa'><tr>"
                 "<th>Latent Construct</th>"
                 "<th>Cronbach's &alpha;</th>"
                 "<th>McDonald's &omega; (= CR)</th>"
                 "<th>Average Variance Extracted (AVE)</th>"
                 "</tr>")

        for lat in lat_vars:
            try:
                rows = std[
                    ((std['lval'] == lat) & (std['op'] == '=~')) |
                    ((std['rval'] == lat) & (std['op'] == '~'))
                ]
                std_loadings = pd.to_numeric(rows['Est. Std'], errors='coerce').dropna().values

                if len(std_loadings) > 0:
                    sum_lam      = np.sum(std_loadings)
                    sum_lam2     = np.sum(std_loadings ** 2)
                    error_vars   = 1 - (std_loadings ** 2)
                    sum_errors   = np.sum(error_vars)

                    cr  = (sum_lam ** 2) / ((sum_lam ** 2) + sum_errors) if (sum_lam ** 2 + sum_errors) > 0 else np.nan
                    ave = sum_lam2 / (sum_lam2 + sum_errors) if (sum_lam2 + sum_errors) > 0 else np.nan

                    # Cronbach's alpha from raw item scores
                    item_names  = rows['rval'].tolist() + rows['lval'].tolist()
                    valid_items = [i for i in item_names if i in num_df.columns and i != lat]
                    alpha       = calc_cronbach_alpha(num_df[valid_items].dropna()) if len(valid_items) > 1 else np.nan

                    omega_cell = (f"<span style='font-weight:900; color:#047857; font-size:16px;'>"
                                  f"{self.fmt(cr)}</span>")
                    html += (f"<tr><td>{lat}</td><td>{self.fmt(alpha)}</td>"
                             f"<td>{omega_cell}</td><td>{self.fmt(ave)}</td></tr>")
                else:
                    html += f"<tr><td>{lat}</td><td>-</td><td>-</td><td>-</td></tr>"
            except Exception:
                html += f"<tr><td>{lat}</td><td>-</td><td>-</td><td>-</td></tr>"

        html += "</table><div class='interpret'><i>Note.</i> <b>Guidelines (Fornell & Larcker, 1981):</b> Excellent construct validity is established when AVE ≥ 0.50 and CR ≥ 0.70. <b>CR (Composite Reliability) is computed identically to McDonald's ω (total)</b> from standardized factor loadings (ω = (Σλ)² / [(Σλ)² + Σθ]; McDonald, 1999) -- the two terms are used interchangeably in the SEM/CFA literature.</div>"
        return html
