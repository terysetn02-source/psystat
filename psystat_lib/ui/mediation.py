"""The Mediation module: settings, computation and results."""
from datetime import datetime

import numpy as np
import pandas as pd
import scipy.stats as stats
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (QAbstractItemView, QComboBox, QFormLayout, QGroupBox, QLabel, QListWidget, QMessageBox,
    QPushButton, QSpinBox, QSplitter, QVBoxLayout, QWidget)

from psystat_lib import libs
from psystat_lib.background import _cancellable
from psystat_lib.engines.mediation import _bootstrap_indirect
from psystat_lib.helpers import _assert_variation
from psystat_lib.libs import _lazy_load_statsmodels, Figure, MATPLOTLIB_AVAILABLE
from psystat_lib.widgets import _make_err_tab, ResultView


class MediationMixin:
    def init_mediation_tab(self):
        cw = QWidget()
        cl = QVBoxLayout(cw)
        cl.setAlignment(Qt.AlignmentFlag.AlignTop)

        self.add_info_box(cl, (
            "<b>Mediation Analysis (Hayes, 2017 Model 4):</b> Tests whether the effect of one or more "
            "Independent Variables (X) on a Dependent Variable (Y) operates indirectly through a Mediator (M). "
            "Reports paths a (X→M), b (M→Y), c (total), and c′ (direct), plus the indirect effect (a×b) "
            "with percentile bootstrap CI and Sobel test. Covariates are entered as controls in all three "
            "regression equations. Multiple IVs each get their own independent mediation chain."
        ))

        # ── Single-select via ComboBox ─────────────────────────────────────────
        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.med_m = QComboBox()
        self.med_y = QComboBox()
        self.enable_drag_drop_combo(self.med_m)
        self.enable_drag_drop_combo(self.med_y)
        form.addRow(QLabel("Mediator (M):"), self.med_m)
        form.addRow(QLabel("Dependent Variable (Y):"), self.med_y)
        cl.addLayout(form)

        # ── Multi-select list for IVs ──────────────────────────────────────────
        self.med_ivs = QListWidget()
        self.med_ivs.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.med_ivs.setMinimumHeight(100)
        self.med_ivs.setMaximumHeight(130)
        self.setup_list_selection(cl, "Independent Variable(s) — X (select one or more):", self.med_ivs, "IVs")

        # ── Multi-select list for Covariates (optional) ────────────────────────
        self.med_covs = QListWidget()
        self.med_covs.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.med_covs.setMinimumHeight(80)
        self.med_covs.setMaximumHeight(110)
        self.setup_list_selection(cl, "Covariates — optional controls (entered in all equations):", self.med_covs, "Covariates")

        opt_g = QGroupBox("Indirect Effect Significance Test")
        opt_l = QFormLayout(opt_g)
        opt_l.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.med_n_boot = QSpinBox()
        self.med_n_boot.setRange(500, 10000)
        self.med_n_boot.setSingleStep(500)
        self.med_n_boot.setValue(2000)
        opt_l.addRow("Bootstrap Resamples:", self.med_n_boot)
        self.med_ci_level = QComboBox()
        self.med_ci_level.addItems(["95% CI", "90% CI", "99% CI"])
        opt_l.addRow("Confidence Level:", self.med_ci_level)
        cl.addWidget(opt_g)

        btn = QPushButton("▶ Run Mediation Analysis")
        self._btn_run_med = btn
        btn.setStyleSheet("margin-top: 10px;")
        btn.clicked.connect(self.run_mediation)
        cl.addWidget(btn)
        cl.addStretch()

        tab, self.med_tabs = self.create_split_module(cw, bank=self.build_bank_panel())
        self.tabs.addWidget(tab)

    def _mediation_fit_paths(self, data, x, m, y, covariates=None):
        """
        Fits the three OLS regressions for simple mediation (Hayes, 2017 Model 4)
        with optional covariates. Covariates enter as controls in all three equations.
          Equation 1 (path a): M ~ X [+ covariates]
          Equation 2 (paths b, c'): Y ~ X + M [+ covariates]
          Equation 3 (path c): Y ~ X [+ covariates]
        """
        covs = list(covariates) if covariates else []
        a_preds  = [x] + covs
        bc_preds = [x, m] + covs
        c_preds  = [x] + covs

        model_a  = libs.sm.OLS(data[m], libs.sm.add_constant(data[a_preds])).fit()
        model_bc = libs.sm.OLS(data[y], libs.sm.add_constant(data[bc_preds])).fit()
        model_c  = libs.sm.OLS(data[y], libs.sm.add_constant(data[c_preds])).fit()

        return {
            'a': model_a.params[x],        'a_se': model_a.bse[x],        'a_p': model_a.pvalues[x],
            'b': model_bc.params[m],        'b_se': model_bc.bse[m],       'b_p': model_bc.pvalues[m],
            'cprime': model_bc.params[x],   'cprime_se': model_bc.bse[x],  'cprime_p': model_bc.pvalues[x],
            'c': model_c.params[x],         'c_se': model_c.bse[x],        'c_p': model_c.pvalues[x],
            'model_a': model_a, 'model_bc': model_bc, 'model_c': model_c,
        }

    @_cancellable
    def run_mediation(self):
        self._lock_run_btn('_btn_run_med', 'Running…')
        QTimer.singleShot(50, lambda: self._unlock_run_btn('_btn_run_med', '▶ Run Mediation Analysis'))
        if self.df is None: return
        # statsmodels is lazy-loaded; without this the first analysis run in a session crashed with
        # "'NoneType' object has no attribute 'OLS'" when Mediation was opened before any other OLS module.
        if not _lazy_load_statsmodels():
            QMessageBox.critical(self, "Module Missing", "statsmodels could not be loaded.")
            return

        # Collect variables from the new multi-select UI
        ivs  = [item.text() for item in self.med_ivs.selectedItems()]
        covs = [item.text() for item in self.med_covs.selectedItems()]
        m    = self.med_m.currentText()
        y    = self.med_y.currentText()

        if not ivs:
            QMessageBox.warning(self, "Missing Variables", "Please select at least one Independent Variable (X).")
            return
        if not m or not y:
            QMessageBox.warning(self, "Missing Variables", "Please select both a Mediator (M) and Dependent Variable (Y).")
            return
        conflict = set(ivs) & {m, y}
        if conflict:
            QMessageBox.warning(self, "Invalid Selection", f"Variable(s) {conflict} appear in both X and M/Y roles.")
            return
        if m == y:
            QMessageBox.warning(self, "Invalid Selection", "Mediator and Dependent Variable must be different.")
            return

        ci_pct    = {"95% CI": 95, "90% CI": 90, "99% CI": 99}.get(self.med_ci_level.currentText(), 95)
        alpha_tail = (100 - ci_pct) / 2
        n_boot    = self.med_n_boot.value()
        timestamp = datetime.now().strftime("%H:%M:%S")

        all_vars  = list(dict.fromkeys(ivs + [m, y] + covs))
        total_n_med = len(self.df[all_vars])

        # ── Freeze the Run button so the user can't double-submit ────────────
        _run_btn_med = None
        try:
            import inspect as _ins
            frame = _ins.currentframe()
            # Walk the call stack to find a "btn" local in the caller; simpler:
            # find the Run button by scanning the controls widget's children.
            for _w in self.findChildren(QPushButton):
                if "Run" in _w.text() and "Mediation" in self.tabs.currentWidget().objectName() if self.tabs.currentWidget() else False:
                    _run_btn_med = _w
                    break
        except Exception:
            pass

        try:
            data = self.df[all_vars].dropna()
            _assert_variation(data, all_vars, min_n=len(all_vars) + 3, what='the mediation analysis')
            if len(data) < 10:
                raise ValueError("Not enough complete observations (need at least 10).")
            dropped_n_med = total_n_med - len(data)

            # ── Build overall header / method note ────────────────────────────
            cov_str = f" | Covariates: <b>{', '.join(covs)}</b>" if covs else " | No covariates."
            out = self.get_apa_css() + self.apa_banner() + (
                f"<h2>Mediation Analysis: X → {m} → {y}</h2>"
                f"<div style='background:#F8F7F5; border-left:2px solid #C5C2BE; padding:8px 12px; "
                f"margin:10px 0; font-size:13px; color:#1B5E3B;'>"
                f"<b>Analysis Note:</b> "
                f"Independent Variable(s): <b>{', '.join(ivs)}</b> &nbsp;|&nbsp; "
                f"Mediator: <b>{m}</b> &nbsp;|&nbsp; Dependent Variable: <b>{y}</b>{cov_str}<br>"
                f"Total N: <b>{total_n_med}</b> &nbsp;|&nbsp; Complete cases (listwise): <b>{len(data)}</b>"
                + (f" &nbsp;|&nbsp; <b>{dropped_n_med} excluded</b> due to missing data." if dropped_n_med > 0 else "")
                + f" &nbsp;|&nbsp; Bootstrap resamples: <b>{n_boot}</b> &nbsp;|&nbsp; CI: <b>{ci_pct}%</b><br>"
                f"Method: OLS (Hayes, 2017 Model 4) with percentile bootstrap. "
                f"{'Each IV tested in its own mediation chain.' if len(ivs) > 1 else ''}"
                + "</div>"
            )
            out += self.build_missing_data_note(self.df, all_vars, len(data))
            out += self.build_sample_size_warning(len(data), "mediation")

            # ENHANCEMENT: explicit bootstrap reliability warning for small N
            if len(data) < 50:
                out += (
                    f"<div style='background:#FEF9F0; border-left:2px solid #C89A4A; padding:8px 12px; "
                    f"margin:8px 0; font-size:13px;'>"
                    f"⚠ <b>Small Sample Bootstrap Warning:</b> N = {len(data)} is below the recommended "
                    f"minimum of N ≥ 50 (Fritz &amp; MacKinnon, 2007) for stable bootstrap confidence intervals. "
                    f"Bootstrap CIs may be wide and unstable. Interpret indirect effect results with caution "
                    f"and consider collecting more data.</div>"
                )
            elif len(data) < 100:
                out += (
                    f"<div style='background:#FFFBEB; border-left:3px solid #D97706; padding:6px 12px; "
                    f"margin:8px 0; font-size:12px;'>"
                    f"ℹ N = {len(data)}: Bootstrap CIs are functional but moderate sample. "
                    f"Fritz &amp; MacKinnon (2007) recommend N ≥ 100–200 for reliable mediation inference.</div>"
                )

            # ── Run one mediation chain per IV ─────────────────────────────────
            rng = np.random.default_rng(42)  # Fixed seed for reproducibility
            n_rows = len(data)
            all_results = {}

            for x in ivs:
                res = self._mediation_fit_paths(data, x, m, y, covariates=covs)
                a, b, cprime, c = res['a'], res['b'], res['cprime'], res['c']
                indirect = a * b

                boot_indirect = self._compute(f"Bootstrapping the indirect effect of {x}…", _bootstrap_indirect,
                                              data[[x, m] + covs + [y]].to_numpy(dtype=float), n_boot, rng, progress=True)
                boot_indirect = boot_indirect[~np.isnan(boot_indirect)]
                boot_n_used = len(boot_indirect)
                if boot_n_used > 50:
                    ci_lo, ci_hi = np.percentile(boot_indirect, [alpha_tail, 100 - alpha_tail])
                else:
                    ci_lo, ci_hi = np.nan, np.nan

                # Sobel
                sobel_se = np.sqrt(b**2 * res['a_se']**2 + a**2 * res['b_se']**2)
                sobel_z  = indirect / sobel_se if sobel_se > 0 else np.nan
                sobel_p  = 2 * (1 - stats.norm.cdf(abs(sobel_z))) if not np.isnan(sobel_z) else np.nan

                all_results[x] = dict(
                    res=res, a=a, b=b, c=c, cprime=cprime, indirect=indirect,
                    ci_lo=ci_lo, ci_hi=ci_hi, boot_n_used=boot_n_used,
                    sobel_z=sobel_z, sobel_p=sobel_p, boot_indirect=boot_indirect
                )

                # ── Section header for this X ──────────────────────────────────
                header = f"<h2>IV: {x} → {m} → {y}</h2>" if len(ivs) > 1 else f"<h2>Path Coefficients</h2>"
                out += header
                out += ("<table class='apa'><tr><th>Path</th><th>Description</th>"
                        "<th>B</th><th>SE</th><th>p-value</th></tr>")
                out += (f"<tr><td><b>a</b></td><td style='text-align:left;'>{x} → {m}"
                        + (f" (controlling for {', '.join(covs)})" if covs else "")
                        + f"</td><td>{self.fmt(a)}</td><td>{self.fmt(res['a_se'])}</td><td>{self.apa_p(res['a_p'])}</td></tr>")
                out += (f"<tr><td><b>b</b></td><td style='text-align:left;'>{m} → {y} (controlling for {x}"
                        + (f", {', '.join(covs)}" if covs else "")
                        + f")</td><td>{self.fmt(b)}</td><td>{self.fmt(res['b_se'])}</td><td>{self.apa_p(res['b_p'])}</td></tr>")
                out += (f"<tr><td><b>c</b></td><td style='text-align:left;'>{x} → {y} (total, no mediator"
                        + (f", controlling for {', '.join(covs)}" if covs else "")
                        + f")</td><td>{self.fmt(c)}</td><td>{self.fmt(res['c_se'])}</td><td>{self.apa_p(res['c_p'])}</td></tr>")
                out += (f"<tr><td><b>c′</b></td><td style='text-align:left;'>{x} → {y} (direct, controlling for {m}"
                        + (f", {', '.join(covs)}" if covs else "")
                        + f")</td><td>{self.fmt(cprime)}</td><td>{self.fmt(res['cprime_se'])}</td><td>{self.apa_p(res['cprime_p'])}</td></tr>")

                # Covariate rows from model_bc
                if covs:
                    for cov in covs:
                        try:
                            cov_b  = res['model_bc'].params[cov]
                            cov_se = res['model_bc'].bse[cov]
                            cov_p  = res['model_bc'].pvalues[cov]
                            out += (f"<tr><td style='color:#6B7280;'>cov</td>"
                                    f"<td style='text-align:left; color:#6B7280;'>{cov} → {y} (covariate)</td>"
                                    f"<td style='color:#6B7280;'>{self.fmt(cov_b)}</td>"
                                    f"<td style='color:#6B7280;'>{self.fmt(cov_se)}</td>"
                                    f"<td style='color:#6B7280;'>{self.apa_p(cov_p)}</td></tr>")
                        except Exception:
                            pass
                out += "</table>"

                # ── Variance explained (R²) for every regression equation ─────────────────
                _ma, _mbc, _mc = res['model_a'], res['model_bc'], res['model_c']
                _cv = (" + " + " + ".join(covs)) if covs else ""
                def _r2_row(eq, outcome, preds, mdl):
                    return (f"<tr><td style='text-align:left;'>{eq}</td><td>{outcome}</td>"
                            f"<td style='text-align:left;'>{preds}</td>"
                            f"<td><b>{self.fmt(mdl.rsquared)}</b></td><td>{self.fmt(mdl.rsquared_adj)}</td>"
                            f"<td>{self.fmt(mdl.fvalue)}</td>"
                            f"<td>{int(mdl.df_model)}, {int(mdl.df_resid)}</td>"
                            f"<td>{self.apa_p(mdl.f_pvalue)}</td></tr>")
                out += ("<h3>Variance Explained (R²)</h3><table class='apa'><tr><th>Equation</th><th>Outcome</th>"
                        "<th>Predictors</th><th>R²</th><th>Adj. R²</th><th>F</th><th>df</th><th>p</th></tr>")
                out += _r2_row("Path a", m, f"{x}{_cv}", _ma)
                out += _r2_row("Paths b, c′", y, f"{x} + {m}{_cv}", _mbc)
                out += _r2_row("Path c (total)", y, f"{x}{_cv}", _mc)
                _dr2 = float(_mbc.rsquared - _mc.rsquared)
                _fchg = (_dr2 / max(1.0 - _mbc.rsquared, 1e-12)) * _mbc.df_resid   # 1 df: F-change = t² of path b
                out += (f"<tr><td style='text-align:left;'>ΔR² (adding {m})</td><td>{y}</td>"
                        f"<td style='text-align:left;'>{m} beyond {x}{_cv}</td>"
                        f"<td><b>{self.fmt(_dr2)}</b></td><td>—</td><td>{self.fmt(_fchg)}</td>"
                        f"<td>1, {int(_mbc.df_resid)}</td><td>{self.apa_p(res['b_p'])}</td></tr>")
                out += "</table>"
                out += (f"<div class='interpret'><i>Note.</i> R² is the proportion of variance in the outcome explained by the "
                        f"predictors of each equation: {x}{_cv} account for {_ma.rsquared * 100:.1f}% of the variance in "
                        f"{m}, and {x} and {m}{_cv} together account for {_mbc.rsquared * 100:.1f}% of the variance in {y} "
                        f"(adjusted R² = {_mbc.rsquared_adj:.3f}). ΔR² is the additional variance in {y} explained by {m} after "
                        f"controlling for {x}{_cv}; its F-test is equivalent to the test of path b.</div>")

                sig_indirect = (not np.isnan(ci_lo)) and (ci_lo > 0 or ci_hi < 0)
                box_color = "#334155" if sig_indirect else "#ABAAA6"
                ci_str = f"[{self.fmt(ci_lo)}, {self.fmt(ci_hi)}]" if not np.isnan(ci_lo) else "N/A"
                out += "<div style='display:flex; gap:16px; margin:16px 0;'>"
                out += (f"<div style='flex:1; background:#ECFDF5; border:2px solid {box_color}; "
                        f"border-radius:10px; padding:14px; text-align:center;'>"
                        f"<div style='font-size:12px; color:#047857; font-weight:bold;'>INDIRECT EFFECT (a × b)</div>"
                        f"<div style='font-size:26px; font-weight:900; color:#047857;'>{self.fmt(indirect)}</div>"
                        f"<div style='font-size:13px; color:#047857;'>{ci_pct}% Bootstrap CI: {ci_str}"
                        f"{'<br><b>✓ Excludes zero → significant</b>' if sig_indirect else '<br><i>Includes zero → not significant</i>'}"
                        f"</div></div>")
                out += (f"<div style='flex:1; background:#EFF3F8; border:1px solid #334155; "
                        f"border-radius:10px; padding:14px; text-align:center;'>"
                        f"<div style='font-size:12px; color:#1E293B; font-weight:bold;'>SOBEL TEST (SECONDARY)</div>"
                        f"<div style='font-size:26px; font-weight:900; color:#1E293B;'>z = {self.fmt(sobel_z)}</div>"
                        f"<div style='font-size:13px; color:#1E293B;'>{self.apa_p(sobel_p)}</div></div>")
                out += "</div>"

                concl = ("The bootstrap CI <b>excludes zero</b>, indicating a statistically significant indirect effect."
                         if sig_indirect else
                         "The bootstrap CI <b>includes zero</b>, indicating the indirect effect is not statistically significant.")
                out += (f"<div class='interpret'><i>Note.</i> {concl} "
                        f"Bootstrapping (Preacher &amp; Hayes, 2004) is preferred over the Sobel test because it "
                        f"does not assume normality of the sampling distribution. Sobel is reported as a supplementary check."
                        f"{'<br><b>Covariates</b> were entered as controls in all three regression equations (a, b+c′, c), following Hayes (2017).' if covs else ''}"
                        f"</div>")
                out += (
                    "<div style='background:#EFF6FF;border-left:4px solid #3B82F6;"
                    "padding:10px 14px;margin:8px 0;font-size:13px;color:#1E3A5F;'>"
                    "<b>ℹ Parallel vs. Serial Mediation:</b> PsyStat tests each mediator independently "
                    "(parallel mediation: X→Mᵢ→Y). If your theory posits a <b>serial chain</b> "
                    "(X→M₁→M₂→Y), use Hayes PROCESS Model 6 or lavaan:<br>"
                    "<code style='background:#DBEAFE;padding:2px 6px;border-radius:3px;font-size:12px;'>"
                    "lavaan: M2~a2*M1+a1*X; Y~b2*M2+b1*M1+cp*X; indirect:=a1*a2*b2"
                    "</code></div>"
                )

                apa_d = {
                    "x": x, "m": m, "y": y, "a": a, "a_p": res['a_p'], "b": b, "b_p": res['b_p'],
                    "c": c, "c_p": res['c_p'], "cprime": cprime, "cprime_p": res['cprime_p'],
                    "indirect": indirect, "ci_lo": ci_lo, "ci_hi": ci_hi,
                    "r2_m": float(_ma.rsquared), "r2_y": float(_mbc.rsquared), "ci_pct": ci_pct,
                }
                out += self.build_apa_writeup("Mediation", apa_d)

                if len(ivs) > 1:
                    out += "<hr style='margin:24px 0; border-color:#D1D5DB;'>"

            self.statusBar().clearMessage()

            # ── Tab 1 of 3: Results (all IVs in one scrollable panel) ─────────
            tv = ResultView(); tv.setHtml(out)
            self.med_tabs.addTab(tv, f"📊 Results ({timestamp})")

            # ── Tabs 2 & 3: Path Diagrams and Bootstrap distributions ─────────
            # Multiple IVs → compose all diagrams into one QSplitter per tab so
            # the tab count stays at 3 regardless of how many IVs were selected.
            if MATPLOTLIB_AVAILABLE:
                # ── Tab 2 of 3: Path Diagrams (one per IV stacked vertically) ─
                try:
                    diag_widgets = []
                    for _x_key, _rd in all_results.items():
                        _diag = self.build_mediation_path_diagram(_x_key, m, y, _rd['res'], _rd['indirect'])
                        if _diag:
                            diag_widgets.append((_x_key, _diag))
                    if diag_widgets:
                        if len(diag_widgets) == 1:
                            self.med_tabs.addTab(diag_widgets[0][1], f"🔍 Path Diagram ({timestamp})")
                        else:
                            _diag_splitter = QSplitter(Qt.Orientation.Vertical)
                            for _lbl, _dw in diag_widgets:
                                _lbl_w = QWidget()
                                _lbl_l = QVBoxLayout(_lbl_w)
                                _lbl_l.setContentsMargins(0, 0, 0, 0)
                                _hdr = QLabel(f"<b>IV: {_lbl}</b>")
                                _hdr.setStyleSheet("padding:4px 8px; font-size:13px;")
                                _lbl_l.addWidget(_hdr)
                                _lbl_l.addWidget(_dw)
                                _diag_splitter.addWidget(_lbl_w)
                            _diag_splitter.setSizes([300] * len(diag_widgets))
                            self.med_tabs.addTab(_diag_splitter, f"🔍 Path Diagrams ({timestamp})")
                except Exception:
                    pass

                # ── Tab 3 of 3: Bootstrap Distributions (one per IV, stacked) ─
                try:
                    boot_widgets = []
                    for _x_key, _rd in all_results.items():
                        if len(_rd.get('boot_indirect', [])) > 50:
                            _hist = self.build_mediation_bootstrap_hist(
                                _rd['boot_indirect'], _rd['ci_lo'], _rd['ci_hi'], _rd['indirect'])
                            if _hist:
                                boot_widgets.append((_x_key, _hist))
                    if boot_widgets:
                        if len(boot_widgets) == 1:
                            self.med_tabs.addTab(boot_widgets[0][1], f"📊 Bootstrap ({timestamp})")
                        else:
                            _boot_splitter = QSplitter(Qt.Orientation.Vertical)
                            for _lbl, _bw in boot_widgets:
                                _lbl_w2 = QWidget()
                                _lbl_l2 = QVBoxLayout(_lbl_w2)
                                _lbl_l2.setContentsMargins(0, 0, 0, 0)
                                _hdr2 = QLabel(f"<b>IV: {_lbl}</b>")
                                _hdr2.setStyleSheet("padding:4px 8px; font-size:13px;")
                                _lbl_l2.addWidget(_hdr2)
                                _lbl_l2.addWidget(_bw)
                                _boot_splitter.addWidget(_lbl_w2)
                            _boot_splitter.setSizes([300] * len(boot_widgets))
                            self.med_tabs.addTab(_boot_splitter, f"📊 Bootstrap Distributions ({timestamp})")
                except Exception:
                    pass

            self.med_tabs.setCurrentIndex(self.med_tabs.count() - 1)
        except Exception as e:
            self.med_tabs.addTab(_make_err_tab(e), "⚠ Error")

    def build_mediation_path_diagram(self, x_name, m_name, y_name, res, indirect):
        """
        Renders a publication-ready triangular mediation path diagram (X bottom-left,
        Y bottom-right, M top-center) with the a, b, and c' coefficients printed
        directly on their arrows, as is standard in mediation figures (Hayes, 2017).
        """
        from matplotlib.patches import FancyArrowPatch

        a, a_p = res['a'], res['a_p']
        b, b_p = res['b'], res['b_p']
        cprime, cprime_p = res['cprime'], res['cprime_p']
        is_dark = self.is_dark_mode

        def sig_stars(p):
            if pd.isna(p): return ""
            if p < 0.001: return "***"
            if p < 0.01: return "**"
            if p < 0.05: return "*"
            return ""

        fig = Figure(figsize=(8, 6))
        ax = fig.add_subplot(111)
        if is_dark:
            fig.patch.set_facecolor('#1F2937'); ax.set_facecolor('#1F2937')

        pos = {'X': np.array([0.0, 0.0]), 'M': np.array([0.5, 0.9]), 'Y': np.array([1.0, 0.0])}
        labels = {'X': x_name, 'M': m_name, 'Y': y_name}

        box_fc = '#2A3A5C' if is_dark else '#EFF3F8'
        text_c = 'white' if is_dark else '#1E1B4B'
        box_style = dict(boxstyle="round,pad=0.5", fc=box_fc, ec='#334155', lw=2)
        for node, (px, py) in pos.items():
            ax.text(px, py, labels[node], ha='center', va='center', fontsize=12, fontweight='bold',
                    color=text_c, bbox=box_style, zorder=5)

        def draw_path(p1, p2, label, weight, p_val, color, shrink=42, label_offset=(0, 0)):
            arrow = FancyArrowPatch(p1, p2, arrowstyle='-|>', mutation_scale=22, lw=2.2,
                                     color=color, shrinkA=shrink, shrinkB=shrink, zorder=2)
            ax.add_patch(arrow)
            mid = ((p1[0] + p2[0]) / 2 + label_offset[0], (p1[1] + p2[1]) / 2 + label_offset[1])
            ax.text(mid[0], mid[1], f"{label} = {self.fmt(weight)}{sig_stars(p_val)}",
                    ha='center', va='center', fontsize=10.5, fontweight='bold', color=color,
                    bbox=dict(boxstyle='round,pad=0.2', fc=('#111827' if is_dark else 'white'),
                              ec=color, alpha=0.95, lw=0.8), zorder=6)

        draw_path(pos['X'], pos['M'], 'a', a, a_p, color='#334155' if is_dark else '#334155', label_offset=(-0.07, 0))
        draw_path(pos['M'], pos['Y'], 'b', b, b_p, color='#334155' if is_dark else '#334155', label_offset=(0.07, 0))
        draw_path(pos['X'], pos['Y'], "c'", cprime, cprime_p, color='#334155', shrink=48, label_offset=(0, 0.07))

        ax.set_xlim(-0.35, 1.35)
        ax.set_ylim(-0.25, 1.2)
        ax.axis('off')
        ax.set_title(f"Mediation Path Diagram\nIndirect effect (a × b) = {self.fmt(indirect)}",
                     fontweight='bold', fontsize=13, color=text_c)
        fig.tight_layout(pad=1.5)

        chart = self.make_zoomable_chart(fig)
        wrapper = QWidget()
        wl = QVBoxLayout(wrapper)
        wl.setContentsMargins(0, 0, 0, 4)
        wl.setSpacing(4)
        wl.addWidget(chart, stretch=1)
        note = QLabel("* p &lt; .05, ** p &lt; .01, *** p &lt; .001. &nbsp; c′ = direct effect of X on Y controlling for M. &nbsp; Use the toolbar above to zoom, pan, or save the diagram.")
        note.setObjectName("InfoLabel")
        note.setWordWrap(True)
        wl.addWidget(note)
        return wrapper

    def build_mediation_bootstrap_hist(self, boot_indirect, ci_lo, ci_hi, point_estimate):
        """Histogram of the bootstrap sampling distribution of the indirect effect (a*b)."""
        is_dark = self.is_dark_mode
        fig = Figure(figsize=(7, 4))
        ax = fig.add_subplot(111)
        if is_dark:
            fig.patch.set_facecolor('#1F2937'); ax.set_facecolor('#1F2937')
        text_c = 'white' if is_dark else 'black'

        ax.hist(boot_indirect, bins=40, color='#334155', alpha=0.75, edgecolor='none')
        ax.axvline(point_estimate, color='#059669', linewidth=2.2, label=f'Point estimate = {self.fmt(point_estimate)}')
        if not np.isnan(ci_lo):
            ax.axvline(ci_lo, color='#B85450', linewidth=1.6, linestyle='--', label=f'CI bounds [{self.fmt(ci_lo)}, {self.fmt(ci_hi)}]')
            ax.axvline(ci_hi, color='#B85450', linewidth=1.6, linestyle='--')
        ax.axvline(0, color=text_c, linewidth=1.0, linestyle=':')
        ax.set_xlabel("Bootstrapped Indirect Effect (a × b)", color=text_c)
        ax.set_ylabel("Frequency", color=text_c)
        ax.tick_params(colors=text_c)
        ax.set_title("Bootstrap Sampling Distribution of the Indirect Effect", fontweight='bold', color=text_c, fontsize=12, pad=10)
        legend = ax.legend(facecolor='#374151' if is_dark else 'white', labelcolor=text_c, fontsize=9)
        for spine in ['top', 'right']:
            ax.spines[spine].set_visible(False)
        fig.tight_layout(pad=1.5)

        chart = self.make_zoomable_chart(fig)
        wrapper = QWidget()
        wl = QVBoxLayout(wrapper)
        wl.addWidget(chart)
        return wrapper
