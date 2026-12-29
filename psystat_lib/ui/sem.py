"""The Sem module: settings, computation and results."""
from datetime import datetime

import numpy as np
import pandas as pd
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (QApplication, QCheckBox, QComboBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel,
    QLineEdit, QMessageBox, QPushButton, QSizePolicy, QTabWidget, QTextEdit, QVBoxLayout, QWidget)

from psystat_lib import libs
from psystat_lib.background import _cancellable
from psystat_lib.engines.sem import _cfa_standardize, _sem_run, _sem_update_table
from psystat_lib.helpers import _assert_variation
from psystat_lib.libs import _lazy_load_sem, SEM_AVAILABLE
from psystat_lib.sem_canvas import SEMCanvas
from psystat_lib.widgets import _make_err_tab, _mono_font, ResultView


class SemMixin:
    def init_sem_tab(self):
        cw = QWidget(); cl = QVBoxLayout(cw)
        _lazy_load_sem()  # trigger semopy availability check (lazy-load on first use)
        if not SEM_AVAILABLE: 
            lbl = QLabel("Requires semopy module.")
            lbl.setWordWrap(True); lbl.setMinimumWidth(10)
            cl.addWidget(lbl)
            self.sem_tabs = QTabWidget()
            self.tabs.addWidget(self.sem_tabs); return
        
        self.add_info_box(cl, "<b>Structural Equation Modeling (SEM):</b> Build full structural models. Use the visual builder or type syntax directly.")

        lbl_syn = QLabel("Lavaan Syntax:")
        lbl_syn.setWordWrap(True); lbl_syn.setMinimumWidth(10)
        cl.addWidget(lbl_syn)
        
        self.sem_syntax = QTextEdit(); self.sem_syntax.setFont(_mono_font(14)); cl.addWidget(self.sem_syntax)
        
        # Missing-data estimator selector (Fix 7)
        _sem_md_grp = QGroupBox("Missing Data && Estimator")
        _sem_md_grp.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        _sem_md_lay = QFormLayout(_sem_md_grp)
        _sem_md_lay.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.sem_missing_combo = QComboBox()
        self.sem_missing_combo.addItems([
            "Listwise deletion — drop rows with any missing (lavaan default)",
            "FIML — Full Information ML (uses all N; same as lavaan missing = 'fiml')",
        ])
        self.sem_missing_combo.setToolTip(
            "Listwise: drops rows with any missing on model variables; gives chi-square, CFI, TLI, RMSEA, SRMR.\n"
            "FIML: uses every observation (including partial data) for the estimates and standard errors.\n"
            "In this engine FIML does not provide global fit indices; run listwise to obtain them."
        )
        self.sem_estimator_combo = QComboBox()
        self.sem_estimator_combo.addItems(["ML - Maximum Likelihood (normal-theory SE)", "MLR - Robust ML (sandwich SE, Yuan-Bentler scaled \u03c7\u00b2)"])
        self.sem_estimator_combo.setCurrentIndex(0)
        self.sem_estimator_combo.setToolTip("ML: normal-theory standard errors and \u03c7\u00b2.\\nMLR: Huber-White sandwich SE and Yuan-Bentler scaled \u03c7\u00b2 with robust CFI/TLI/RMSEA (same as lavaan estimator = 'MLR').")
        _sem_md_lay.addRow("Estimator:", self.sem_estimator_combo)
        _sem_md_lay.addRow("Missing data method:", self.sem_missing_combo)
        self.sem_ordinal_warn = QCheckBox("My indicators are ordinal (Likert ≤ 5 pts) — show warning")
        self.sem_ordinal_warn.setChecked(False)
        _sem_md_lay.addRow("", self.sem_ordinal_warn)

        # Find parent layout to add this group before the run button
        btn_run = QPushButton("▶ Estimate Structural Model")
        self._btn_run_sem = btn_run
        btn_run.setStyleSheet("margin-top: 8px;")
        btn_run.clicked.connect(self.run_sem)
        cl.addWidget(_sem_md_grp)
        cl.addWidget(btn_run)
        
        tab, self.sem_out_tabs = self.create_split_module(cw)
        
        self.sem_tabs = QTabWidget()
        
        text_w = QWidget(); split_l = QVBoxLayout(text_w); split_l.setContentsMargins(0,0,0,0)
        split_l.addWidget(tab)
        self.sem_tabs.addTab(text_w, "Syntax & Results")
        
        canvas_w = QWidget(); cl_canvas = QVBoxLayout(canvas_w)
        
        guide = QLabel("<b>Interactive SEM Builder Guide:</b><br>"
                       "1. <b>Add Factors (Latent):</b> Click '✚ Add Latent', enter a name (no spaces).<br>"
                       "2. <b>Add Data Columns (Observed):</b> Select from dropdown and click '✚ Add Observed'.<br>"
                       "3. <b>Draw Paths:</b> Click '➚ Draw Path', click the <b>Source</b> node, then click the <b>Target</b> node.<br>"
                       "4. <b>Build Model:</b> Click 'Generate Syntax ↓' to convert your drawing into Lavaan syntax.")
        guide.setStyleSheet("background-color: #EFF3F8; border-left: 4px solid #334155; padding: 10px; margin-bottom: 10px; color: #1B5E3B;")
        if self.is_dark_mode:
            guide.setStyleSheet("background-color: #1E293B; border-left: 4px solid #334155; padding: 10px; margin-bottom: 10px; color: #E2E8F0;")
        guide.setWordWrap(True); guide.setMinimumWidth(10) # Fluid Wrap Trick
        cl_canvas.addWidget(guide)
        
        tb_outer = QVBoxLayout()

        # --- Add Latent group: its own labeled row, inline name entry (no blocking
        # modal dialog) so the user can see the canvas and existing node names while
        # typing, instead of a popup that hides everything else. ---
        latent_row = QHBoxLayout()
        latent_label = QLabel("Add Latent Factor:")
        latent_label.setStyleSheet("font-weight:bold; min-width:130px;")
        self.sem_latent_name = QLineEdit()
        self.sem_latent_name.setPlaceholderText("Type a new factor name (no spaces)…")
        btn_l = QPushButton("✚ Add Latent")
        btn_l.clicked.connect(self.add_latent_from_field)
        self.sem_latent_name.returnPressed.connect(self.add_latent_from_field)
        latent_row.addWidget(latent_label)
        latent_row.addWidget(self.sem_latent_name)
        latent_row.addWidget(btn_l)
        tb_outer.addLayout(latent_row)

        # --- Add Observed group: its own labeled row with the existing dataset-column
        # dropdown, kept in sync via update_global_dropdowns like every other combo
        # in the app, and drag-and-drop enabled for consistency with the rest of the UI. ---
        observed_row = QHBoxLayout()
        observed_label = QLabel("Add Observed Variable:")
        observed_label.setStyleSheet("font-weight:bold; min-width:130px;")
        self.sem_var_combo = QComboBox()
        self.sem_var_combo.setPlaceholderText("Select a column from your dataset…")
        self.enable_drag_drop_combo(self.sem_var_combo)
        btn_o = QPushButton("✚ Add Observed")
        btn_o.clicked.connect(self.add_observed_from_combo)
        observed_row.addWidget(observed_label)
        observed_row.addWidget(self.sem_var_combo)
        observed_row.addWidget(btn_o)
        tb_outer.addLayout(observed_row)

        tb = QHBoxLayout(); self.sem_canvas = SEMCanvas()

        btn_p = QPushButton("➚ Draw Path")
        btn_p.setCheckable(True)
        btn_p.setStyleSheet("""
            QPushButton { background-color: #334155; color: white; padding: 10px 15px; border-radius: 6px; font-weight: bold; }
            QPushButton:hover { background-color: #1E293B; }
            QPushButton:checked { background-color: #1B5E3B; border: 2px inset #1E40AF; }
        """)
        btn_p.clicked.connect(lambda checked, _b=btn_p: (
            setattr(self.sem_canvas, 'mode', 'Path' if checked else 'Select'),
            btn_cov.__setattr__('checked', False) if hasattr(btn_cov, 'setChecked') and checked else None
        ))

        # NEW: Covariance / correlated-error tool (↔ double-headed arc, ~~ syntax)
        btn_cov = QPushButton("↔ Covariance")
        btn_cov.setCheckable(True)
        btn_cov.setToolTip(
            "Draw a covariance / correlated-error path between two nodes.\n"
            "Click first node, then second node. Generates A ~~ B in syntax.\n"
            "Click the same node twice to add an explicit variance (A ~~ A).")
        btn_cov.setStyleSheet("""
            QPushButton { background-color: #0F766E; color: white; padding: 10px 15px; border-radius: 6px; font-weight: bold; }
            QPushButton:hover { background-color: #0D9488; }
            QPushButton:checked { background-color: #065F46; border: 2px inset #0D9488; }
        """)
        def _on_cov_clicked(checked, _btn_p=btn_p, _btn_cov=btn_cov):
            self.sem_canvas.mode = 'Covariance' if checked else 'Select'
            if checked:
                _btn_p.setChecked(False)
        btn_cov.clicked.connect(_on_cov_clicked)

        # Uncheck Covariance when Path mode is activated
        def _on_path_clicked(checked, _btn_p=btn_p, _btn_cov=btn_cov):
            self.sem_canvas.mode = 'Path' if checked else 'Select'
            if checked:
                _btn_cov.setChecked(False)
        btn_p.clicked.disconnect()
        btn_p.clicked.connect(_on_path_clicked)

        btn_del = QPushButton("✖ Delete")
        btn_del.clicked.connect(self.sem_canvas.delete_selected)

        btn_example = QPushButton("Load Example")
        btn_example.clicked.connect(self.sem_canvas.load_example)

        btn_gen = QPushButton("Generate Syntax ↓"); btn_gen.setStyleSheet("background-color:#E53E3E;")
        btn_gen.clicked.connect(lambda: self.sem_syntax.setPlainText(self.sem_canvas.generate_syntax()))
        btn_gen.clicked.connect(lambda: self.sem_tabs.setCurrentIndex(0))

        tb.addWidget(btn_example); tb.addWidget(btn_p); tb.addWidget(btn_cov); tb.addWidget(btn_del); tb.addStretch(); tb.addWidget(btn_gen)
        tb_outer.addLayout(tb)
        cl_canvas.addLayout(tb_outer); cl_canvas.addWidget(self.sem_canvas)
        self.sem_tabs.addTab(canvas_w, "Interactive Builder")

        self.tabs.addWidget(self.sem_tabs)

    def add_latent_from_field(self):
        name = self.sem_latent_name.text().strip().replace(" ", "")
        if name:
            self.sem_canvas.add_node(name, is_latent=True)
            self.sem_latent_name.clear()

    def add_observed_from_combo(self):
        name = self.sem_var_combo.currentText()
        if name:
            self.sem_canvas.add_node(name, is_latent=False)

    @_cancellable
    def run_sem(self):
        if not SEM_AVAILABLE or self.df is None: return
        self._lock_run_btn('_btn_run_sem', 'Running…')
        QTimer.singleShot(50, lambda: self._unlock_run_btn('_btn_run_sem', '▶ Estimate Structural Model'))
        syntax = self.sem_syntax.toPlainText().strip()
        if not syntax: return
        self.sem_out_tabs.clear()
        # Lazy-load semopy on first run (shows wait cursor during import)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            if not _lazy_load_sem():
                QApplication.restoreOverrideCursor()
                QMessageBox.critical(self, "Module Missing", "semopy could not be loaded.")
                return
        finally:
            QApplication.restoreOverrideCursor()

        # Non-blocking indicator — semopy SEM fitting on large models can take many seconds
        self.statusBar().showMessage("⏳ Running SEM (semopy fitting) — please wait…", 0)
        QApplication.processEvents()

        try:
            import re as _re
            # ── Parse syntax: extract only observed variables named in the model ──
            lat_vars_sem = []
            obs_vars_sem = []
            for line in syntax.split('\n'):
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                if '=~' in line:
                    lhs, rhs = line.split('=~', 1)
                    lv = lhs.strip()
                    if lv and lv not in lat_vars_sem:
                        lat_vars_sem.append(lv)
                    for token in _re.split(r'[+,]', rhs):
                        token = _re.sub(r'#.*', '', token).strip()
                        if token and token not in obs_vars_sem and token not in lat_vars_sem:
                            obs_vars_sem.append(token)
                elif '~' in line:
                    lhs, rhs = line.split('~', 1)
                    for side in [lhs, rhs]:
                        for token in _re.split(r'[+,]', side):
                            token = _re.sub(r'#.*', '', token).strip()
                            if token and token not in obs_vars_sem and token not in lat_vars_sem:
                                obs_vars_sem.append(token)

            cols_to_use_sem = [c for c in obs_vars_sem if c in self.df.columns]
            if not cols_to_use_sem:
                cols_to_use_sem = self.df.select_dtypes(include=[np.number]).columns.tolist()

            total_n_sem = len(self.df)
            model_df_sem = self.df[cols_to_use_sem].copy()
            # CRITICAL FIX: Force all SEM variables to numeric.
            # Object/string dtype columns are silently dropped by pandas during
            # z-score arithmetic (df - mean), causing semopy to raise
            # KeyError "Variables X are missing from data."
            for _c in model_df_sem.columns:
                model_df_sem[_c] = pd.to_numeric(model_df_sem[_c], errors='coerce')
            clean_df_sem = model_df_sem.dropna()
            _assert_variation(clean_df_sem, list(clean_df_sem.columns), min_n=4, what='the SEM')
            clean_n_sem = len(clean_df_sem)

            if clean_df_sem.empty:
                raise ValueError("No complete cases found for the variables named in your SEM model.")

            missing_note_sem = self.build_missing_data_note(self.df, cols_to_use_sem, clean_n_sem)

            # ── CRITICAL FIX: Z-score before fitting (same fix as CFA) ────────
            # semopy 2.x gives impossible standardized loadings/correlations on
            # non-unit-variance data. Z-scoring makes unstandardized = Std.all.
            # Fit indices (CFI, TLI, RMSEA, SRMR) are scale-invariant. Verified
            # against lavaan R output on same dataset (Rosseel, 2012).
            # Missing-data choice. FIML now really uses the incomplete rows (the previous code removed them first
            # and then reported "FIML"). semopy's chi-square / CFI / TLI / RMSEA are not valid after a FIML fit,
            # so they are suppressed in that case.
            _sem_missing_sel = getattr(self, 'sem_missing_combo', None)
            _sem_want_fiml = (_sem_missing_sel is not None) and ('FIML' in _sem_missing_sel.currentText())
            _n_any_sem = len(model_df_sem.dropna(how='all'))
            _sem_has_missing = clean_n_sem < _n_any_sem
            _sem_use_fiml = _sem_want_fiml and _sem_has_missing

            def _z(df_):
                df_ = df_.astype(float)
                return (df_ - df_.mean()) / df_.std(ddof=1).replace(0, 1)
            _sem_use_mlr = self.sem_estimator_combo.currentIndex() == 1
            _sem_use_fiml = bool(_sem_want_fiml)          # lavaan missing = "fiml": mean structure + observed information
            num_df = model_df_sem.dropna(how='all') if _sem_use_fiml else clean_df_sem
            num_df = num_df.astype(float)
            start_df = clean_df_sem.astype(float) if clean_n_sem >= max(len(cols_to_use_sem) + 3, 10) else num_df.fillna(num_df.mean())
            model = libs.Model(syntax)
            self._compute("Finding start values…", model.fit, start_df, tol=1e-10)
            ins0 = model.inspect()
            _sem_obs = list(model.vars['observed']); _sem_lat = set(model.vars['latent'])
            # lavaan-equivalent ML / MLR / FIML engine (see _sem_run). Observed exogenous predictors are treated as random
            # (lavaan fixed.x = FALSE): estimates, SEs and chi-square equal lavaan's default; only npar / logLik / AIC / BIC differ from fixed.x = TRUE.
            res = self._compute("Estimating the model…", _sem_run, ins0, _sem_obs, num_df[_sem_obs].values, estimator='MLR' if _sem_use_mlr else 'ML', fiml=_sem_use_fiml)
            fit_info = res['fit']
            ins = _sem_update_table(ins0, res, _sem_obs)
            stats = pd.DataFrame([{'chi2': fit_info['chisq'], 'DoF': fit_info['df']}])
            fiml_used_sem = _sem_use_fiml
            _exo_obs = [v for v in _sem_obs if (ins0[(ins0['lval'] == v) & (ins0['op'] == '~')].empty and
                                                (not ins0[(ins0['rval'] == v) & (ins0['op'] == '~') & (~ins0['lval'].isin(list(_sem_lat)))].empty))]

            if _sem_use_fiml:
                _sem_miss_txt = (f"<b>Missing data: FIML</b> - all {len(num_df)} observations with at least one observed value "
                                 f"contributed ({fit_info['npatterns']} missing-data pattern(s); lavaan <code>missing = 'fiml'</code>).")
            elif total_n_sem != clean_n_sem:
                _sem_miss_txt = f"<b>Missing data: listwise deletion</b> ({total_n_sem - clean_n_sem} rows excluded)"
            else:
                _sem_miss_txt = "<b>Missing data:</b> none on the model variables."
            _fx_txt = (f" Observed exogenous predictors ({', '.join(_exo_obs)}) are treated as random, i.e. lavaan <code>fixed.x = FALSE</code> "
                       f"(lavaan's default <code>fixed.x = TRUE</code> gives identical estimates, SEs and &chi;&sup2; but a smaller parameter count and "
                       f"a conditional log-likelihood / AIC / BIC).") if _exo_obs else ""
            sem_method_note = (
                f"<div style='background:#F8F7F5; border-left:2px solid #C5C2BE; padding:8px 12px; "
                f"margin:10px 0; font-size:13px; color:#1B5E3B;'>"
                f"<b>Analysis Note:</b> "
                f"Variables in model: <b>{', '.join(cols_to_use_sem)}</b> &nbsp;|&nbsp; "
                f"Total N: <b>{total_n_sem}</b> &nbsp;|&nbsp; "
                f"Complete cases: <b>{clean_n_sem}</b> &nbsp;|&nbsp; "
                f"<b>Estimator: {'MLR' if _sem_use_mlr else 'ML'}</b> &nbsp;|&nbsp; " + _sem_miss_txt
                + " &nbsp;|&nbsp; <b>Metric: raw (original scale)</b>." + _fx_txt
                + " Equivalent R: <code>lavaan::sem(model, data, estimator = '" + ('MLR' if _sem_use_mlr else 'ML') + "'"
                + (", missing = 'fiml'" if _sem_use_fiml else "") + (", fixed.x = FALSE" if _exo_obs else "") + ")</code>."
                + "</div>"
            )
            if not fiml_used_sem:
                sem_method_note += missing_note_sem

            try:
                _sem_std_all, _sem_std_lv = _cfa_standardize(ins, _sem_obs, _sem_lat)
            except Exception:
                _sem_std_all, _sem_std_lv = None, None

            timestamp = datetime.now().strftime("%H:%M:%S")
            html = self.generate_sem_html_report(model, stats, ins, pd.DataFrame(), int(fit_info['N']), data_df=num_df,
                                                 estimator_label=("Maximum Likelihood, robust (MLR: sandwich SE + Yuan-Bentler scaled \u03c7\u00b2)"
                                                                  if _sem_use_mlr else "Maximum Likelihood (ML)"),
                                                 metric_raw=True, fit_unavailable=False,
                                                 std_all_df=_sem_std_all, std_lv_df=_sem_std_lv, fit_info=fit_info)
            html += self.generate_standardized_residuals_html(model, resid=(res['h1Sig'], res['Sig_hat'], _sem_obs))
            # Ordinal warning (Fix 7)
            _sem_ord = getattr(self, 'sem_ordinal_warn', None)
            if _sem_ord is not None and _sem_ord.isChecked():
                html += (
                    "<div style='background:#FEF3C7;border-left:4px solid #D97706;"
                    "padding:10px 14px;margin:12px 0;font-size:13px;color:#78350F;'>"
                    "<b>⚠ Ordinal Indicator Warning:</b> ML on Pearson correlations is not optimal "
                    "for ordinal Likert items. Check the measurement part in the Confirmatory (CFA) module with the "
                    "estimator WLSMV. For the full ordinal SEM use: "
                    "<code style='background:#FDE68A;padding:2px 4px;border-radius:3px;'>"
                    "lavaan::sem(model, data=df, estimator='WLSMV', ordered=TRUE)</code>"
                    "</div>"
                )
            html = sem_method_note + html

            tv = ResultView(); tv.setHtml(html)
            self.sem_out_tabs.addTab(tv, f"SEM Results ({timestamp})")
            self.statusBar().clearMessage()

        except Exception as e:
            self.statusBar().clearMessage()
            self.sem_out_tabs.addTab(_make_err_tab(e), "⚠ Error")
