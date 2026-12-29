"""Result tables for CFA, SEM and growth curves."""
import numpy as np
import pandas as pd


class SemReportMixin:
    def calculate_srmr(self, model, num_df):
        try:
            sigma_res = model.calc_sigma()
            Sigma = np.array(sigma_res[0]) if isinstance(sigma_res, tuple) else np.array(sigma_res)
            
            if hasattr(model, 'mx_cov') and model.mx_cov is not None:
                S = np.array(model.mx_cov)
            else:
                return np.nan, "Sample covariance matrix 'mx_cov' not found in model."
            
            if S.shape != Sigma.shape:
                return np.nan, f"Shape mismatch: Empirical S {S.shape} vs Implied Sigma {Sigma.shape}"
            
            diff = S - Sigma
            std_devs = np.sqrt(np.diag(S))
            std_devs[std_devs == 0] = 1e-9 
            std_matrix = np.outer(std_devs, std_devs)
            std_res = diff / std_matrix
            
            tril_idx = np.tril_indices_from(std_res)
            tril_res = std_res[tril_idx]
            srmr = np.sqrt(np.mean(tril_res ** 2))
            
            return srmr, ""
        except Exception as e:
            return np.nan, f"SRMR Engine Error: {str(e)}"

    def generate_sem_html_report(self, model, stats, ins, std_ins, num_obs, data_df=None, estimator_label=None,
                                 metric_raw=False, robust_info=None, fit_unavailable=False, std_all_df=None, std_lv_df=None,
                                 fit_info=None, fit_html=None):
        # ── calc_stats returns a DataFrame with one row (index='Value')
        # and named columns: DoF, chi2, chi2 p-value, CFI, TLI, RMSEA, AIC, BIC …
        # Access via stats[col].values[0] or stats.loc['Value', col]
        def get_val(col_list, default=np.nan):
            for c in col_list:
                if c in stats.columns:
                    try: return float(stats[c].values[0])
                    except: pass
            return default

        chi2   = get_val(['chi2'])
        dof    = get_val(['DoF'])
        pval   = get_val(['chi2 p-value'])
        chi2_b = get_val(['chi2 Baseline'])
        dof_b  = get_val(['DoF Baseline'])
        cfi    = get_val(['CFI'])
        tli    = get_val(['TLI'])
        rmsea  = get_val(['RMSEA'])
        aic    = get_val(['AIC'])
        bic    = get_val(['BIC'])
        loglik = get_val(['LogLik', 'loglik'])
        gfi    = get_val(['GFI'])
        agfi   = get_val(['AGFI'])
        nfi    = get_val(['NFI'])

        # Baseline p-value (not in semopy output — compute from chi2 distribution)
        if pd.isna(get_val(['chi2 Baseline p-value'])) and not pd.isna(chi2_b) and not pd.isna(dof_b) and dof_b > 0:
            try:
                from scipy import stats as _sps
                pval_b = float(_sps.chi2.sf(chi2_b, dof_b))
            except Exception: pval_b = np.nan
        else:
            pval_b = get_val(['chi2 Baseline p-value'])

        # SRMR (not in semopy calc_stats — compute manually)
        srmr = get_val(['SRMR', 'srmr'])
        if not pd.isna(cfi):
            cfi = min(cfi, 1.0)      # CFI is bounded at 1 (lavaan convention)
        if pd.isna(srmr) and not fit_unavailable and fit_info is None:
            _srmr_df = data_df if data_df is not None else self.df.select_dtypes(include=[np.number])
            srmr, _ = self.calculate_srmr(model, _srmr_df.dropna())

        opt_method = getattr(model, 'opt_method', 'NLMINB').upper() if hasattr(model, 'opt_method') else 'ML'

        # ── Fit index benchmarks (Hu & Bentler, 1999; Kline, 2016) ────────────
        def _fit_row(label, val, good_thresh, direction='high', note=''):
            if pd.isna(val): return f"<tr><td style='text-align:left;'>{label}</td><td>—</td><td>—</td></tr>"
            ok   = (val >= good_thresh) if direction == 'high' else (val <= good_thresh)
            warn = (val >= good_thresh * 0.95) if direction == 'high' else (val <= good_thresh * 1.33)
            if ok:   col, icon = '#334155', 'OK'
            elif warn: col, icon = '#C89A4A', '~'
            else:    col, icon = '#B85450', '!'
            return (f"<tr><td style='text-align:left;'><b>{label}</b></td>"
                    f"<td>{self.fmt(val)}</td>"
                    f"<td style='color:{col};font-weight:bold;'>{icon} {note}</td></tr>")

        out = self.get_apa_css() + self.apa_banner()
        # Heywood case check: negative (or zero) variance estimates make the solution inadmissible (lavaan warns likewise)
        try:
            _vrows = ins[(ins['op'] == '~~') & (ins['lval'] == ins['rval'])]
            _neg = [str(r['lval']) for _, r in _vrows.iterrows() if pd.notna(r['Estimate']) and float(r['Estimate']) <= 0]
            if _neg:
                out += ("<div style='background:#FDF4F4;border-left:4px solid #B85450;padding:10px 14px;margin:10px 0;"
                        "font-size:13px;color:#7F1D1D;'><b>⚠ Inadmissible solution (Heywood case):</b> the estimated variance of "
                        f"<b>{', '.join(_neg)}</b> is zero or negative. Standardised estimates involving "
                        f"{'this variable' if len(_neg) == 1 else 'these variables'} are undefined (shown as –), and the solution "
                        "should not be interpreted as is. Common remedies: check the model specification, fix the variance to a small "
                        "positive value or 0 (e.g. a fixed slope in a growth model), or collect more data.</div>")
        except Exception:
            pass
        if fit_html is not None:
            out += fit_html
        elif fit_info is not None:
            out += self._cfa_fit_html(fit_info, metric_raw, estimator_label, num_obs)
        else:
            out += "<h2>Model Information</h2><table class='apa'><tr><th>Property</th><th>Value</th></tr>"
            _est_lbl = estimator_label or "Maximum Likelihood (ML)"
            out += f"<tr><td>Estimator</td><td>{_est_lbl}{'' if metric_raw else ' on z-scored data'}</td></tr>"
            out += f"<tr><td>Data metric</td><td>{'Raw data - unstandardised estimates in the original scale of the instrument' if metric_raw else 'z-scored data - variables standardised before fitting (Std.lv / Std.all unchanged)'}</td></tr>"
            if robust_info is not None:
                out += "<tr><td>Standard errors</td><td>Robust Huber-White sandwich (MLR)</td></tr>"
                out += (f"<tr><td>Test statistic</td><td>Satorra-Bentler scaled &chi;&sup2; "
                        f"(scaling factor c = {robust_info['c']:.3f}; unscaled &chi;&sup2; = {robust_info['T']:.3f})</td></tr>")
            out += f"<tr><td>Optimization</td><td>{opt_method}</td></tr>"
            out += f"<tr><td>Observations</td><td>{num_obs}</td></tr>"
            out += f"<tr><td>Free Parameters</td><td>{len(ins)}</td></tr>"
            out += "</table>"

            # ── Fit Indices ────────────────────────────────────────────────────────
            out += ("<h2>Model Fit Indices</h2>"
                    "<table class='apa'><tr><th>Index</th><th>Value</th><th>Benchmark (Hu & Bentler, 1999)</th></tr>")
            # χ² — should be NON-significant for good fit
            if fit_unavailable:
                out += ("<tr><td colspan='3' style='text-align:left;color:#B45309;'><b>Global fit indices (&chi;&sup2;, CFI, TLI, RMSEA, SRMR) "
                        "are not reported for FIML estimates in this engine.</b> Re-run with listwise deletion to obtain them.</td></tr>")
            _sfx = " (scaled)" if robust_info is not None else ""
            if not pd.isna(chi2) and not pd.isna(pval):
                chi2_flag = '✅ p &gt; .05 (good fit)' if pval > .05 else '⚠  p &lt; .05 (sensitive to large N)'
                chi2_col  = '#334155' if pval > .05 else '#C89A4A'
                out += (f"<tr><td><b>{'Scaled ' if robust_info is not None else ''}χ²(df = {int(dof) if not pd.isna(dof) else '?'})</b></td>"
                        f"<td>{self.fmt(chi2)}, {self.apa_p(pval)}</td>"
                        f"<td style='color:{chi2_col};'>{chi2_flag}</td></tr>")
            if not fit_unavailable and not pd.isna(chi2_b):
                out += f"<tr><td>Baseline {'scaled ' if robust_info is not None else ''}χ²(df={int(dof_b) if not pd.isna(dof_b) else '?'})</td><td>{self.fmt(chi2_b)}</td><td></td></tr>"
            if not fit_unavailable:
                out += _fit_row('CFI' + _sfx, cfi, 0.95, 'high', '≥ .95 excellent; ≥ .90 acceptable')
            if not fit_unavailable:
                out += _fit_row('TLI' + _sfx, tli, 0.95, 'high', '≥ .95 excellent; ≥ .90 acceptable')
            if not fit_unavailable:
                out += _fit_row('NFI' + _sfx, nfi, 0.95, 'high', '≥ .95 (biased in small samples)')
                out += _fit_row('GFI',   gfi,   0.95, 'high', '≥ .95 (less recommended; normal-theory)')
                out += _fit_row('RMSEA' + _sfx, rmsea, 0.06, 'low',  '≤ .06 excellent; ≤ .08 acceptable')
                out += _fit_row('SRMR',  srmr,  0.08, 'low',  '≤ .08 acceptable; ≤ .05 excellent')
                out += f"<tr><td>AIC</td><td>{self.fmt(aic)}</td><td>Lower = better (for model comparison; normal-theory)</td></tr>"
                out += f"<tr><td>BIC</td><td>{self.fmt(bic)}</td><td>Lower = better; penalises complexity (normal-theory)</td></tr>"
            if not fit_unavailable and not pd.isna(loglik):
                out += f"<tr><td>Log-Likelihood</td><td>{self.fmt(loglik)}</td><td></td></tr>"
            out += ("</table><div style='font-size:12px;color:#6B7280;margin:4px 0 12px 0;'>"
                    + ("<i>Note.</i> The model was fitted to the raw data, so unstandardised estimates are in the original "
                       "scale of the instrument (the first indicator of each factor is fixed to 1). Std.lv and Std.all are computed from "
                       "the model-implied covariances. " if metric_raw else
                       "<i>Note.</i> Estimates are on z-scored (standardised) data, so unstandardised "
                       "estimates equal fully-standardised (Std.all) values (equivalent to lavaan std.all). ")
                    + ("Robust (MLR) results: standard errors are Huber-White sandwich estimates and the scaled &chi;&sup2;, CFI, TLI, NFI and RMSEA "
                       "use the Satorra-Bentler correction (Satorra &amp; Bentler, 1994); this is asymptotically equivalent to the Yuan-Bentler "
                       "statistic used by lavaan / Mplus MLR, but finite-sample values can differ slightly. GFI, AIC, BIC and the log-likelihood remain "
                       "normal-theory. " if robust_info is not None else "")
                    + "χ² is sensitive to N — with N &gt; 200, CFI, RMSEA, and SRMR are the primary "
                    "indices (Hu &amp; Bentler, 1999; Kline, 2016).</div>")
        
        # ── Build standardized estimate lookup ────────────────────────────────
        # Three possible sources, tried in order of accuracy:
        #   1. semopy inspect(std_est=True) → 'Est. Std' column (Std.all)
        #      This is the fully-standardized solution (both LV and observed
        #      variances set to 1), equivalent to lavaan's std.all.
        #   2. semopy inspect(std_est='lv') if available → Std.lv
        #      Standardizes only latent variances; observed metric preserved.
        #   3. Fallback: manually compute both from unstandardized estimates
        #      using model parameter matrices (Sigma, implied covariances).

        # Model-implied Std.lv / Std.all supplied by the caller (lavaan conventions) take priority;
        # otherwise fall back to semopy's native standardisation.
        if std_all_df is not None and std_lv_df is not None:
            ins_all, ins_lv = std_all_df, std_lv_df
            has_stdall = has_stdlv = True
        else:
            try:
                ins_lv = model.inspect(std_est='lv')
                has_stdlv = 'Est. Std' in ins_lv.columns
            except Exception:
                ins_lv = pd.DataFrame()
                has_stdlv = False
            try:
                ins_all = model.inspect(std_est=True)
                has_stdall = 'Est. Std' in ins_all.columns
            except Exception:
                ins_all = pd.DataFrame()
                has_stdall = False

        # semopy writes a factor loading as "indicator ~ factor"; present it as "factor =~ indicator"
        # so that loadings appear under "Latent Variables" instead of "Regressions".
        try:
            _indic = set(model.vars.get('indicator', [])); _lats = set(model.vars.get('latent', []))
        except Exception:
            _indic, _lats = set(), set()
        def _norm_ops(df_):
            if df_ is None or len(df_) == 0 or not _indic:
                return df_
            df_ = df_.copy()
            m_ = (df_['op'] == '~') & df_['lval'].isin(_indic) & df_['rval'].isin(_lats)
            if m_.any():
                lv_, rv_ = df_.loc[m_, 'lval'].copy(), df_.loc[m_, 'rval'].copy()
                df_.loc[m_, 'lval'], df_.loc[m_, 'rval'], df_.loc[m_, 'op'] = rv_, lv_, '=~'
            return df_
        ins = _norm_ops(ins)
        ins_all = _norm_ops(ins_all)
        ins_lv = _norm_ops(ins_lv)

        # If native std_est not available, compute manually from model matrices
        if not has_stdall:
            try:
                # Get implied covariance matrix (Sigma) from the fitted model
                obs_vars = [c for c in data_df.columns if c in ins['rval'].values or c in ins['lval'].values]
                sigma = pd.DataFrame(model.calculate_sigma()[0],
                                     index=obs_vars[:model.calculate_sigma()[0].shape[0]],
                                     columns=obs_vars[:model.calculate_sigma()[0].shape[0]])
                # Build per-row Std.all: β_std = β_unst * (SD_x / SD_y)
                # where SD is taken from the diagonal of Sigma for observed,
                # or from the latent variance estimates for latent variables.
                lv_var = {}
                for _, r in ins[ins['op'] == '~~'].iterrows():
                    if r['lval'] == r['rval']:
                        lv_var[r['lval']] = float(r['Estimate'])

                def _sd(name):
                    if name in sigma.columns:
                        v = sigma.loc[name, name]
                        return float(np.sqrt(v)) if v > 0 else 1.0
                    return float(np.sqrt(lv_var.get(name, 1.0))) if lv_var.get(name, 1.0) > 0 else 1.0

                std_all_map = {}
                std_lv_map  = {}
                for _, r in ins.iterrows():
                    key = (r['lval'], r['op'], r['rval'])
                    b   = float(r['Estimate'])
                    sd_x = _sd(r['rval'])
                    sd_y = _sd(r['lval'])
                    sd_lv_y = float(np.sqrt(lv_var.get(r['lval'], sd_y**2)))
                    std_all_map[key] = b * sd_x / sd_y  if sd_y != 0 else np.nan
                    std_lv_map[key]  = b * sd_x / sd_lv_y if sd_lv_y != 0 else np.nan
                has_stdall = True
                has_stdlv  = True
            except Exception:
                std_all_map = {}
                std_lv_map  = {}

        def _get_std(row, which='all'):
            lval, op, rval = row['lval'], row['op'], row['rval']
            # Native path
            if which == 'all' and has_stdall and not ins_all.empty:
                m = ins_all[(ins_all['lval'] == lval) & (ins_all['op'] == op) & (ins_all['rval'] == rval)]
                if not m.empty: return self.fmt(m['Est. Std'].values[0])
            if which == 'lv' and has_stdlv and not ins_lv.empty:
                m = ins_lv[(ins_lv['lval'] == lval) & (ins_lv['op'] == op) & (ins_lv['rval'] == rval)]
                if not m.empty: return self.fmt(m['Est. Std'].values[0])
            # Fallback computed maps
            key = (lval, op, rval)
            if which == 'all' and key in std_all_map: return self.fmt(std_all_map[key])
            if which == 'lv'  and key in std_lv_map:  return self.fmt(std_lv_map[key])
            # std_ins from z-score fallback (legacy)
            if not std_ins.empty:
                m = std_ins[(std_ins['lval'] == lval) & (std_ins['op'] == op) & (std_ins['rval'] == rval)]
                if not m.empty: return self.fmt(m['Estimate'].values[0])
            return "-"

        show_std = has_stdall or has_stdlv or not std_ins.empty

        out += "<h2>Parameter Estimates</h2>"
        out += ("<div style='background:#F8F7F5; border-left:2px solid #C5C2BE; padding:8px 12px; "
                "margin:0 0 10px 0; font-size:12px; color:#1B5E3B;'>"
                "<b>Estimate</b> = unstandardized (raw metric). &nbsp;"
                "<b>Std.lv</b> = standardized for latent variables only (latent SD = 1; observed metric preserved). &nbsp;"
                "<b>Std.all</b> = fully standardized (all SD = 1; comparable to a correlation). &nbsp;"
                "SE, z, and p apply to the unstandardized estimate."
                "</div>")

        def render_param_table(title, op, condition=None):
            subset = ins[ins['op'] == op].copy()
            if condition: subset = subset[condition(subset)]
            if subset.empty: return ""

            html = f"<h3>{title}</h3><table class='apa'>"
            if show_std:
                html += ("<tr>"
                         "<th>LHS</th><th>op</th><th>RHS</th>"
                         "<th>Estimate</th><th>Std.Err</th><th>z-value</th><th>P(&gt;|z|)</th>"
                         "<th style='border-left:2px solid #CBD5E1;'>Std.lv</th>"
                         "<th>Std.all</th>"
                         "</tr>")
            else:
                html += ("<tr><th>LHS</th><th>op</th><th>RHS</th>"
                         "<th>Estimate</th><th>Std.Err</th><th>z-value</th><th>P(&gt;|z|)</th></tr>")

            for _, row in subset.iterrows():
                lval = row['lval']
                rval = row['rval']
                est  = self.fmt(row['Estimate'])
                se   = self.fmt(row.get('Std. Err', np.nan))
                z    = self.fmt(row.get('z-value', np.nan))
                p    = row.get('p-value', np.nan)
                p_str = (f"<span class='sig'>{self.fmt(p, True)}</span>"
                         if not pd.isna(p) and isinstance(p, (int, float)) and p < 0.05
                         else self.fmt(p, True))

                # Highlight large standardized loadings (≥ .50) in Latent Variables table
                is_loading = (op == '=~')

                if show_std:
                    stdlv_raw  = _get_std(row, 'lv')
                    stdall_raw = _get_std(row, 'all')

                    def _hl(val_str):
                        """Bold if numeric and ≥ .50 (conventional salient loading threshold)."""
                        try:
                            if is_loading and abs(float(val_str)) >= 0.50:
                                return f"<b>{val_str}</b>"
                        except (ValueError, TypeError):
                            pass
                        return val_str

                    html += (f"<tr>"
                             f"<td style='text-align:left;'><b>{lval}</b></td>"
                             f"<td>{op}</td>"
                             f"<td style='text-align:left;'>{rval}</td>"
                             f"<td>{est}</td><td>{se}</td><td>{z}</td><td>{p_str}</td>"
                             f"<td style='border-left:2px solid #CBD5E1;'>{_hl(stdlv_raw)}</td>"
                             f"<td>{_hl(stdall_raw)}</td>"
                             f"</tr>")
                else:
                    html += (f"<tr>"
                             f"<td style='text-align:left;'><b>{lval}</b></td>"
                             f"<td>{op}</td>"
                             f"<td style='text-align:left;'>{rval}</td>"
                             f"<td>{est}</td><td>{se}</td><td>{z}</td><td>{p_str}</td>"
                             f"</tr>")

            html += "</table>"
            return html

        out += render_param_table("Latent Variables (Factor Loadings)", "=~")
        out += render_param_table("Regressions", "~")
        out += render_param_table("Covariances", "~~", lambda df: df['lval'] != df['rval'])
        out += render_param_table("Intercepts", "~1")
        out += render_param_table("Variances", "~~", lambda df: df['lval'] == df['rval'])

        return out

    def _cfa_fit_html(self, F, metric_raw, estimator_label, num_obs):
        """lavaan-style model information + fit table (standard | scaled | robust columns)."""
        f = self.fmt
        rob = F.get('robust', False)
        def pv(x):
            return self.apa_p(x) if x is not None and not pd.isna(x) else '—'
        out = "<h2>Model Information</h2><table class='apa'><tr><th>Property</th><th>Value</th></tr>"
        out += f"<tr><td>Estimator</td><td>{estimator_label or 'Maximum Likelihood (ML)'}{'' if metric_raw else ' on z-scored data'}</td></tr>"
        out += ("<tr><td>Data metric</td><td>" + ("Raw data - unstandardised estimates in the original scale of the instrument"
                if metric_raw else "z-scored data - every variable standardised before fitting (Std.lv / Std.all are identical to the raw-data solution)") + "</td></tr>")
        out += f"<tr><td>Standard errors</td><td>{'Robust Huber-White sandwich' if rob else 'Normal-theory (inverse information)'}; {F['information']} information</td></tr>"
        if rob:
            out += (f"<tr><td>Test statistic</td><td>Yuan-Bentler scaled &chi;&sup2; (Mplus variant; scaling factor = {F['scaling_factor']:.3f}; "
                    f"unscaled &chi;&sup2; = {F['chisq']:.3f})</td></tr>")
        out += "<tr><td>Missing data</td><td>" + (f"FIML ({F['npatterns']} missing-data pattern(s))" if F['fiml'] else "Listwise deletion / complete data") + "</td></tr>"
        out += f"<tr><td>Mean structure</td><td>{'Yes (intercepts estimated)' if F['meanstructure'] else 'No (covariance structure only)'}</td></tr>"
        out += "<tr><td>Optimization</td><td>ML (BFGS + Newton polish on the exact likelihood)</td></tr>"
        out += f"<tr><td>Observations</td><td>{int(F['N'])}</td></tr>"
        out += f"<tr><td>Free Parameters</td><td>{int(F['npar'])}</td></tr></table>"

        def band(val, good, direction):
            if pd.isna(val): return '—'
            ok = val >= good if direction == 'high' else val <= good
            warn = val >= good * 0.95 if direction == 'high' else val <= good * 1.33
            col, ic = ('#334155', 'OK') if ok else (('#C89A4A', '~') if warn else ('#B85450', '!'))
            return f"<span style='color:{col};font-weight:bold;'>{ic}</span>"
        cols = ['Standard'] + (['Scaled', 'Robust'] if rob else [])
        out += "<h2>Model Fit Indices</h2><table class='apa'><tr><th>Index</th>" + ''.join(f"<th>{c}</th>" for c in cols) + "<th>Benchmark (Hu &amp; Bentler, 1999)</th></tr>"
        def row(label, vals, bench=''):
            return f"<tr><td style='text-align:left;'><b>{label}</b></td>" + ''.join(f"<td>{v}</td>" for v in vals) + f"<td>{bench}</td></tr>"
        n = len(cols)
        pad = lambda lst: lst + ['—'] * (n - len(lst))
        out += row(f"&chi;&sup2;(df = {int(F['df'])})", pad([f(F['chisq'])] + ([f(F['chisq_scaled'])] if rob else [])))
        out += row("p-value", pad([pv(F['pvalue'])] + ([pv(F['pvalue_scaled'])] if rob else [])),
                   '&#10003; p &gt; .05' if (F['pvalue_scaled'] if rob else F['pvalue']) > .05 else 'p &lt; .05 (sensitive to large N)')
        if rob:
            out += row("Scaling correction factor", pad(['—', f(F['scaling_factor'])]))
        out += row(f"Baseline &chi;&sup2;(df = {int(F['baseline_df'])})", pad([f(F['baseline_chisq'])] + ([f(F['baseline_chisq_scaled'])] if rob else [])))
        prim = 'robust' if rob else None
        def pr(key):
            return F[key + '_robust'] if rob else F[key]
        out += row("CFI", pad([f(F['cfi'])] + ([f(F['cfi_scaled']), f(F['cfi_robust'])] if rob else [])), band(pr('cfi'), .95, 'high') + ' &ge; .95 excellent; &ge; .90 acceptable')
        out += row("TLI", pad([f(F['tli'])] + ([f(F['tli_scaled']), f(F['tli_robust'])] if rob else [])), band(pr('tli'), .95, 'high') + ' &ge; .95 excellent; &ge; .90 acceptable')
        out += row("RMSEA", pad([f(F['rmsea'])] + ([f(F['rmsea_scaled']), f(F['rmsea_robust'])] if rob else [])), band(pr('rmsea'), .06, 'low') + ' &le; .06 excellent; &le; .08 acceptable')
        def ci(lo, up): return f"[{f(lo)}, {f(up)}]"
        out += row("RMSEA 90% CI", pad([ci(F['rmsea_ci_lower'], F['rmsea_ci_upper'])] + ([ci(F['rmsea_ci_lower_scaled'], F['rmsea_ci_upper_scaled']),
                   ci(F['rmsea_ci_lower_robust'], F['rmsea_ci_upper_robust'])] if rob else [])))
        out += row("SRMR", pad([f(F['srmr'])]), band(F['srmr'], .08, 'low') + ' &le; .08 acceptable; &le; .05 excellent')
        out += row("NFI / GFI / AGFI", pad([f"{f(F['nfi'])} / {f(F['gfi'])} / {f(F['agfi'])}"]), 'GFI/AGFI less recommended')
        out += row("Log-likelihood (H0)", pad([f(F['logl'])]))
        out += row("Log-likelihood (H1, unrestricted)", pad([f(F['unrestricted_logl'])]))
        out += row("AIC", pad([f(F['aic'])]), 'Lower = better')
        out += row("BIC", pad([f(F['bic'])]), 'Lower = better')
        out += row("Sample-size adjusted BIC", pad([f(F['sabic'])]), 'Lower = better')
        out += "</table>"
        out += ("<div style='font-size:12px;color:#6B7280;margin:4px 0 12px 0;'><i>Note.</i> All values are computed with the same formulas as R's "
                "<code>lavaan</code> (estimator " + ("MLR" if rob else "ML") + (", <code>missing = 'fiml'</code>" if F['fiml'] else "") +
                "). " + ("Robust CFI/TLI/RMSEA follow Brosseau-Liard &amp; Savalei (2014)" + (" with the FIML correction of Zhang &amp; Savalei (2023)" if F['fiml'] else "") + ". " if rob else "") +
                "SRMR is the Bentler version" + (" including the mean residuals (lavaan default with a mean structure)" if F['meanstructure'] else "") +
                ". Log-likelihood, AIC and BIC are normal-theory and count the intercepts as parameters when a mean structure is fitted. "
                "With N &gt; 200, CFI, RMSEA and SRMR are the primary indices (Hu &amp; Bentler, 1999; Kline, 2016).</div>")
        return out

    def generate_standardized_residuals_html(self, model, resid=None):
        out = "<h2>📐 Local Fit: Residual Correlations</h2>"
        out += ("<div style='background:#F8F7F5; border-left:2px solid #C5C2BE; padding:10px 14px; "
                "margin:8px 0; font-size:13px; color:#1B5E3B; line-height:1.5;'>"
                "Residual correlations are the differences between the observed and the model-implied correlations, "
                "r<sub>obs</sub> &minus; r<sub>model</sub> (identical to lavaan <code>residuals(fit, type = \"cor\")</code>). "
                "Absolute values above <b>.10</b> indicate pairs of variables whose association the model does not reproduce well "
                "(Kline, 2016; McDonald &amp; Ho, 2002) &mdash; candidates for a cross-loading, a residual covariance or a missing path, "
                "to be added only when theoretically justified. These are <i>not</i> modification indices (score tests); for those use "
                "lavaan <code>modindices(fit, sort = TRUE)</code>. The largest residuals are listed below.</div>")

        try:
            if resid is not None:
                S, Sigma = np.asarray(resid[0]), np.asarray(resid[1])
            else:
                sigma_res = model.calc_sigma()
                Sigma = np.array(sigma_res[0]) if isinstance(sigma_res, tuple) else np.array(sigma_res)
                S = np.array(model.mx_cov)
            # cov2cor(S) - cov2cor(Sigma_hat), as lavaan's "cor" residuals (cor.bollen)
            _ds = np.sqrt(np.clip(np.diag(S), 1e-300, None))
            _dm = np.sqrt(np.clip(np.diag(Sigma), 1e-300, None))
            std_res = S / np.outer(_ds, _ds) - Sigma / np.outer(_dm, _dm)

            var_names = []

            # NOTE: calc_sigma() returns (Sigma, (m, c)) where (m, c) are AUXILIARY
            # MATRICES used internally for gradient computations -- NOT variable names
            # (confirmed against semopy's own source: semopy.com/docs/model.html). The
            # second element of that tuple can never be used as a name list, so that
            # possibility is intentionally not attempted here (a previous version of
            # this code incorrectly tried sigma_res[1], which silently always failed
            # and fell through to the methods below -- harmless, but worth removing).

            # Method 1: Extract from model.vars dict
            if resid is not None:
                var_names = list(resid[2])
            elif hasattr(model, 'vars') and isinstance(model.vars, dict) and 'observed' in model.vars:
                var_names = list(model.vars['observed'])
                
            # Method 2: Check mx_cov columns
            if (not var_names or len(var_names) != len(std_res)) and hasattr(model, 'mx_cov') and hasattr(model.mx_cov, 'columns'):
                var_names = model.mx_cov.columns.tolist()
                
            # Method 3: Check model.observed directly
            if (not var_names or len(var_names) != len(std_res)) and hasattr(model, 'observed'):
                var_names = list(model.observed)
            
            # Method 4: Fallback if all mapping fails
            is_generic = False
            if not var_names or len(var_names) != len(std_res):
                var_names = [f"Item_{i+1}" for i in range(len(std_res))]
                is_generic = True

            if len(var_names) == len(std_res):
                res_records = []
                for i in range(len(var_names)):
                    for j in range(i + 1, len(var_names)):
                        val = std_res[i, j]
                        if not np.isnan(val):
                            res_records.append({
                                'Var 1': var_names[i],
                                'Var 2': var_names[j],
                                'Residual': val,
                                'Abs_Residual': abs(val)
                            })

                if res_records:
                    if is_generic:
                        out += f"<p class='warn' style='font-size:12px; margin-bottom:10px;'>Note: Could not perfectly map variable names from the model environment. Displaying generic structural labels.</p>"

                    res_df = pd.DataFrame(res_records).sort_values(by='Abs_Residual', ascending=False).head(15)
                    n_large = int((pd.DataFrame(res_records)['Abs_Residual'] > 0.10).sum())
                    if n_large == 0:
                        out += ("<p style='color:#334155; font-weight:bold;'><i>No residual correlation exceeds |.10|: the model "
                                "reproduces all observed associations well (good local fit).</i></p>")
                    else:
                        out += (f"<p style='color:#B85450; font-weight:bold;'><i>{n_large} residual correlation(s) exceed |.10|, "
                                "indicating local misfit for those pairs.</i></p>")
                    out += "<table class='apa'><tr><th>Variable 1</th><th>Variable 2</th><th>Residual correlation</th><th>Interpretation</th></tr>"
                    for _, row in res_df.iterrows():
                        val = row['Residual']
                        is_sig = abs(val) > 0.10
                        color = "#B85450" if is_sig else "#6B7280"
                        rec = (("Model under-predicts this association" if val > 0 else "Model over-predicts this association")
                               + " (|r| > .10): local misfit" if is_sig else "Acceptable (|r| ≤ .10)")
                        out += f"<tr><td style='text-align:left;'><b>{row['Var 1']}</b></td><td style='text-align:left;'><b>{row['Var 2']}</b></td><td style='color:{color}; font-weight:bold;'>{self.fmt(val)}</td><td>{rec}</td></tr>"
                    out += "</table>"
                else:
                    out += "<p style='color:#6B7280;'><i>No off-diagonal residuals could be computed (the model may have only one observed variable per factor, leaving no covariance pairs to evaluate).</i></p>"
            else:
                out += "<p class='warn'>Residuals computed, but could not map variable names to the matrix.</p>"
        except Exception as e:
            out += f"<p class='warn'>Could not calculate residuals: {str(e)}</p>"
            
        return out
