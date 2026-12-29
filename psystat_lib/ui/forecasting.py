"""The Forecasting module: settings, computation and results."""
from datetime import datetime

import numpy as np
import pandas as pd
import scipy.stats as stats
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (QAbstractItemView, QComboBox, QFormLayout, QLabel, QListWidget, QMessageBox, QPushButton,
    QSpinBox, QStackedWidget, QVBoxLayout, QWidget)

from psystat_lib import libs
from psystat_lib.background import _cancellable
from psystat_lib.engines.forecasting import _ets_aan_fit
from psystat_lib.engines.sem import _cfa_standardize, _sem_run, _sem_update_table
from psystat_lib.libs import _lazy_load_statsmodels, Figure, MATPLOTLIB_AVAILABLE, SEM_AVAILABLE
from psystat_lib.widgets import _make_err_tab, ResultView


class ForecastingMixin:
    def init_forecast_tab(self):
        cw = QWidget()
        cl = QVBoxLayout(cw)
        cl.setAlignment(Qt.AlignmentFlag.AlignTop)
        cl.setSpacing(5) 
        
        self.add_info_box(cl, "<b>Forecasting & Growth Curves:</b> Predict future values or extract longitudinal growth trajectories.")

        self.fore_method_combo = QComboBox()
        self.fore_method_combo.addItems([
            "Exponential Smoothing (Single Series)",
            "Latent Growth Curve Modeling (LGCM)"
        ])
        
        lbl_method = QLabel("Method:")
        lbl_method.setWordWrap(True); lbl_method.setMinimumWidth(10)
        cl.addWidget(lbl_method)
        cl.addWidget(self.fore_method_combo)
        
        self.fore_stack = QStackedWidget()
        
        # 1. ES Widget
        w_es = QWidget(); l_es = QFormLayout(w_es)
        l_es.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        l_es.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        l_es.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        l_es.setContentsMargins(0, 0, 0, 0)
        l_es.setSpacing(8)
        self.fore_t = QComboBox()
        self.fore_y = QComboBox()
        self.fore_steps = QSpinBox(); self.fore_steps.setRange(1, 100); self.fore_steps.setValue(10)
        l_es.addRow("Time/Date Variable:", self.fore_t)
        l_es.addRow("Target Variable:", self.fore_y)
        l_es.addRow("Periods to Forecast:", self.fore_steps)
        
        # 2. LGCM Widget
        w_lgcm = QWidget(); l_lgcm = QVBoxLayout(w_lgcm)
        l_lgcm.setContentsMargins(0,0,0,0)
        self.lgcm_vars = QListWidget(); self.lgcm_vars.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.lgcm_vars.setMinimumHeight(120)
        self.setup_list_selection(l_lgcm, "Select Repeated Measures (T1, T2, T3... in order):", self.lgcm_vars, "LGCM Measures")
        
        self.fore_stack.addWidget(w_es)
        self.fore_stack.addWidget(w_lgcm)
        
        self.fore_method_combo.currentIndexChanged.connect(self.fore_stack.setCurrentIndex)
        cl.addWidget(self.fore_stack)

        btn = QPushButton("▶ Run Model")
        self._btn_run_forecast = btn
        btn.setStyleSheet("margin-top: 15px;")
        btn.clicked.connect(self.run_forecast)
        cl.addWidget(btn)
        cl.addStretch()
        
        tab, self.fore_tabs = self.create_split_module(cw)
        self.tabs.addWidget(tab)

    @_cancellable
    def run_forecast(self):
        self._lock_run_btn('_btn_run_forecast', 'Running…')
        QTimer.singleShot(50, lambda: self._unlock_run_btn('_btn_run_forecast', '▶ Run Model'))
        if self.df is None: return
        if not _lazy_load_statsmodels():
            QMessageBox.critical(self, "Missing Library",
                "statsmodels is required for forecasting.\n"
                "Install with: pip install statsmodels")
            return
        
        if self.fore_method_combo.currentText() == "Latent Growth Curve Modeling (LGCM)":
            self.run_lgcm()
            return
            
        t_var = self.fore_t.currentText()
        y_var = self.fore_y.currentText()
        steps = self.fore_steps.value()
        if not y_var: return
        
        try:
            data = self.df[y_var].dropna().values.astype(float)
            if np.nanstd(data) == 0: raise ValueError('The series is constant, so no trend model can be fitted.')
            if len(data) < 10:
                raise ValueError("At least 10 observations are needed to fit a Holt linear-trend model.")
            # Holt's linear trend as an innovations state-space model ETS(A,A,N) -- the same model as R's forecast::ets(y, "AAN"),
            # estimated by exact maximum likelihood (so AIC / AICc / BIC are proper likelihood-based criteria).
            from statsmodels.stats.diagnostic import acorr_ljungbox
            fit = _ets_aan_fit(data)
            _alpha, _beta = fit['alpha'], fit['beta']          # beta as reported by R's forecast::ets (beta = alpha * beta*)
            _beta_star = _beta / _alpha if _alpha > 0 else float('nan')   # Holt's original trend smoothing parameter
            _pn = {'initial_level': fit['l0'], 'initial_trend': fit['b0']}
            _n = len(data)
            _res = np.asarray(fit['resid'], dtype=float)
            _sig2 = float(np.sum(_res ** 2) / (_n - 4))      # residual variance as forecast::ets (n - number of parameters)
            _fc_mean = np.array([fit['level'] + h * fit['trend'] for h in range(1, steps + 1)], dtype=float)
            _zc = stats.norm.ppf(0.975)
            _se = np.array([np.sqrt(_sig2 * (1 + sum((_alpha + j * _beta) ** 2 for j in range(1, h)))) for h in range(1, steps + 1)])
            forecast = _fc_mean
            _lo, _hi = _fc_mean - _zc * _se, _fc_mean + _zc * _se
            _fit_vals = np.asarray(fit['fitted'], dtype=float)
            _err = data - _fit_vals
            _rmse = float(np.sqrt(np.mean(_err ** 2))); _mae = float(np.mean(np.abs(_err)))
            _mape = float(100 * np.mean(np.abs(_err / data))) if np.all(data != 0) else float('nan')
            _mase = float(np.mean(np.abs(_err)) / np.mean(np.abs(np.diff(data))))
            _lag = int(min(10, _n // 5)) or 1
            _lb = acorr_ljungbox(_res, lags=[_lag], return_df=True)
            _lbp = float(_lb['lb_pvalue'].iloc[0]); _lbs = float(_lb['lb_stat'].iloc[0])

            timestamp = datetime.now().strftime("%H:%M:%S")
            out = self.get_apa_css() + self.apa_banner() + "<h2>Holt Linear-Trend Exponential Smoothing &mdash; ETS(A,A,N)</h2>"
            out += "<table class='apa'><tr><th>Metric</th><th>Value</th></tr>"
            out += f"<tr><td style='text-align:left;'>N (observations)</td><td>{_n}</td></tr>"
            out += f"<tr><td style='text-align:left;'>Smoothing Level (&alpha;)</td><td>{self.fmt(_alpha)}</td></tr>"
            out += f"<tr><td style='text-align:left;'>Smoothing Trend (&beta; = &alpha;&middot;&beta;*, as R <code>ets</code>)</td><td>{self.fmt(_beta)}</td></tr>"
            out += f"<tr><td style='text-align:left;'>Smoothing Trend (&beta;*, Holt)</td><td>{self.fmt(_beta_star)}</td></tr>"
            out += f"<tr><td style='text-align:left;'>Initial level / trend</td><td>{self.fmt(_pn['initial_level'])} / {self.fmt(_pn['initial_trend'])}</td></tr>"
            out += f"<tr><td style='text-align:left;'>Log-likelihood</td><td>{self.fmt(fit['llf'])}</td></tr>"
            out += f"<tr><td style='text-align:left;'>AIC / AICc / BIC</td><td>{self.fmt(fit['aic'])} / {self.fmt(fit['aicc'])} / {self.fmt(fit['bic'])}</td></tr>"
            out += f"<tr><td style='text-align:left;'>RMSE / MAE / MAPE (%) / MASE</td><td>{self.fmt(_rmse)} / {self.fmt(_mae)} / {self.fmt(_mape)} / {self.fmt(_mase)}</td></tr>"
            out += f"<tr><td style='text-align:left;'>Ljung-Box test on residuals (lag {_lag})</td><td>Q = {self.fmt(_lbs)}, {self.apa_p(_lbp)}</td></tr>"
            out += "</table>"
            out += "<h3>Forecast</h3><table class='apa'><tr><th>Step</th><th>Forecast</th><th>95% Prediction Interval</th></tr>"
            for h in range(steps):
                out += f"<tr><td>{h + 1}</td><td>{self.fmt(_fc_mean[h])}</td><td>[{self.fmt(_lo[h])}, {self.fmt(_hi[h])}]</td></tr>"
            out += "</table>"
            out += ("<div class='interpret'><i>Note.</i> Holt's linear-trend method fitted as the innovations state-space model ETS(A,A,N) by maximum likelihood, "
                    "i.e. the same model as R's <code>forecast::ets(y, model = 'AAN', damped = FALSE)</code>. The (&alpha;, &beta;) search is global within the same admissible region as <code>ets</code> (initial states profiled out), so estimates agree with R whenever R's optimiser reaches the optimum; <code>ets</code> sometimes stops at a slightly worse local optimum. "
                    "AIC/AICc/BIC are likelihood-based and comparable only across models fitted to the same series by the same method (R's <code>ets</code> reports a "
                    "criterion on a different scale). Prediction intervals assume normal innovations; a significant Ljung-Box test indicates remaining "
                    "autocorrelation, so the model (e.g. seasonality or ARIMA terms) should be revised. MASE &lt; 1 means the model beats the naive one-step forecast.</div>")
            
            tv = ResultView(); tv.setHtml(out)
            self.fore_tabs.addTab(tv, f"Forecast Stats ({timestamp})")
            
            if MATPLOTLIB_AVAILABLE:
                fig = Figure(figsize=(8,4))
                ax = fig.add_subplot(111)
                if self.is_dark_mode:
                    fig.patch.set_facecolor('#1F2937'); ax.set_facecolor('#374151'); ax.xaxis.label.set_color('white'); ax.yaxis.label.set_color('white'); ax.title.set_color('white'); ax.tick_params(colors='white')
                
                hist_x = np.arange(len(data))
                fore_x = np.arange(len(data), len(data) + steps)
                
                ax.plot(hist_x, data, label="Historical Data", color='#CBD5E1' if self.is_dark_mode else 'black')
                ax.plot(fore_x, forecast, label="Forecast", color='#B85450', linestyle='--', marker='o', markersize=4)
                ax.fill_between(fore_x, _lo, _hi, color='#B85450', alpha=0.18, label="95% prediction interval")
                ax.set_title(f"Forecast of {y_var} ({steps} periods)")
                ax.legend(facecolor='#374151' if self.is_dark_mode else 'white', labelcolor='white' if self.is_dark_mode else 'black')
                fig.tight_layout(pad=1.5)
                chart = self.make_zoomable_chart(fig)
                self.fore_tabs.addTab(chart, f"Forecast Plot ({timestamp})")

            self.fore_tabs.setCurrentIndex(self.fore_tabs.count() - 1)
        except Exception as e:
            self.fore_tabs.addTab(_make_err_tab(e), "⚠ Error")

    @_cancellable
    def run_lgcm(self):
        if self.df is None: return
        if not SEM_AVAILABLE:
            QMessageBox.critical(self, "Error", "semopy is required for LGCM.")
            return
            
        vars = [item.text() for item in self.lgcm_vars.selectedItems()]
        if not vars:
            vars = [self.lgcm_vars.item(i).text() for i in range(self.lgcm_vars.count())]
        if len(vars) < 3:
            QMessageBox.warning(self, "Warning", "Select at least 3 repeated measures for LGCM.")
            return
            
        try:
            data_all = self.df[vars].astype(float).dropna(how='all')
            if data_all.empty:
                raise ValueError("Dataset is empty after dropping missing values.")
            data = data_all.dropna()
            i_parts = [f"1*{v}" for v in vars]
            s_parts = [f"{idx}*{v}" for idx, v in enumerate(vars)]
            syn = f"i =~ {' + '.join(i_parts)}\ns =~ {' + '.join(s_parts)}"

            # Linear latent growth model fitted like lavaan::growth(..., estimator = "MLR", missing = "fiml"): latent means free,
            # observed intercepts fixed at 0, residual variances free; all cases with at least one observed wave are used (FIML).
            start_df = data if len(data) >= len(vars) + 3 else data_all.fillna(data_all.mean())
            model = libs.Model(syn)
            self._compute("Finding start values…", model.fit, start_df, tol=1e-10)
            ins0 = model.inspect()
            _obs = list(model.vars['observed']); _lat = set(model.vars['latent'])
            res = self._compute("Estimating the model…", _sem_run, ins0, _obs, data_all[_obs].values, estimator='MLR', fiml=True, latent_means=True)
            fit_info = res['fit']
            ins = _sem_update_table(ins0, res, _obs)
            try:
                _sa, _sl = _cfa_standardize(ins, _obs, _lat)
            except Exception:
                _sa, _sl = None, None
            stats_dummy = pd.DataFrame([{'chi2': fit_info['chisq'], 'DoF': fit_info['df']}])
            html = self.generate_sem_html_report(model, stats_dummy, ins, pd.DataFrame(), int(fit_info['N']), data_df=data_all,
                                                 estimator_label="Maximum Likelihood, robust (MLR: sandwich SE + Yuan-Bentler scaled \u03c7\u00b2), FIML",
                                                 metric_raw=True, std_all_df=_sa, std_lv_df=_sl, fit_info=fit_info)
            html += ("<div class='interpret'><i>Note.</i> Linear growth model: intercept factor loadings fixed to 1, slope loadings fixed to 0, 1, 2, ... "
                     "(time scores = wave index; equally spaced waves assumed). Equivalent to <code>lavaan::growth(model, estimator = 'MLR', missing = 'fiml')</code>.</div>")
            html += self.generate_standardized_residuals_html(model, resid=(res['h1Sig'], res['Sig_hat'], _obs))
            
            timestamp = datetime.now().strftime("%H:%M:%S")
            tv = ResultView(); tv.setHtml(html)
            self.fore_tabs.addTab(tv, f"LGCM Results ({timestamp})")
            
            if MATPLOTLIB_AVAILABLE:
                fig = Figure(figsize=(7, 5))
                ax = fig.add_subplot(111)
                if self.is_dark_mode:
                    fig.patch.set_facecolor('#1F2937'); ax.set_facecolor('#374151')
                    ax.xaxis.label.set_color('white'); ax.yaxis.label.set_color('white')
                    ax.title.set_color('white'); ax.tick_params(colors='white')
                
                # Robust extraction of Intercepts for Plotting
                int_i_row = ins[(ins['lval'] == 'i') & (ins['op'] == '~1')]
                int_s_row = ins[(ins['lval'] == 's') & (ins['op'] == '~1')]
                
                int_i = int_i_row['Estimate'].values[0] if not int_i_row.empty else 0
                int_s = int_s_row['Estimate'].values[0] if not int_s_row.empty else 0
                
                time_pts = np.arange(len(vars))
                implied = int_i + time_pts * int_s
                obs = data_all.mean().values
                
                ax.plot(time_pts, obs, 'o-', color='#334155', label="Observed Means", linewidth=2, markersize=8)
                ax.plot(time_pts, implied, 's--', color='#B85450', label="Implied Growth Trajectory", linewidth=2.5)
                
                ax.set_xticks(time_pts)
                ax.set_xticklabels(vars)
                ax.set_ylabel("Score / Mean")
                ax.set_title("Latent Growth Curve Trajectory", fontweight="bold", pad=10)
                ax.legend(facecolor='#374151' if self.is_dark_mode else 'white', labelcolor='white' if self.is_dark_mode else 'black')
                
                fig.tight_layout(pad=1.5)
                chart = self.make_zoomable_chart(fig)
                self.fore_tabs.addTab(chart, f"Growth Plot ({timestamp})")

            self.fore_tabs.setCurrentIndex(self.fore_tabs.count() - 2)
            
        except Exception as e:
            self.fore_tabs.addTab(_make_err_tab(e), "⚠ Error")
