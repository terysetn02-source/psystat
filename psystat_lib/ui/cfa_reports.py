"""CFA for ordinal items (WLSMV) and for several groups (measurement invariance): computation and results."""
import numpy as np
import pandas as pd
from scipy import stats as sps

from psystat_lib import libs
from psystat_lib.engines.invariance import EQUAL, fit_invariance
from psystat_lib.engines.ordinal import fit_wlsmv
from psystat_lib.engines.sem import _cfa_standardize
from psystat_lib.ui.html import box, note, table, warn
from psystat_lib.ui.result_page import ResultPage

MAX_CATEGORIES = 10
CHEN = {"cfi": -0.010, "rmsea": 0.015}             # Chen (2007): largest change that still supports the stricter level


def supported_level(results):
    """The strictest level whose changes in CFI and RMSEA stay within Chen's (2007) limits at every step up to it."""
    best = results[0]["level"]
    for before, after in zip(results, results[1:]):
        d_cfi, d_rmsea = change(before, after)
        if not (d_cfi >= CHEN["cfi"] - 5e-7 and d_rmsea <= CHEN["rmsea"] + 5e-7):
            break
        best = after["level"]
    return best


def change(before, after):
    key = "_scaled" if "cfi_scaled" in after["fit"] else ""
    return tuple(after["fit"][k + key] - before["fit"][k + key] for k in ("cfi", "rmsea"))


class CfaReportMixin:
    # ── Ordinal items ─────────────────────────────────────────────────────────
    def _run_cfa_ordinal(self, syntax, data, items, factors, missing_note):
        many = [c for c in items if data[c].nunique() > MAX_CATEGORIES]
        if many:
            raise ValueError(f"{', '.join(many)}: more than {MAX_CATEGORIES} different values. WLSMV is meant for ordinal items with "
                             "a few response options. Use MLR for continuous variables.")
        z = data.astype(float)
        z = (z - z.mean()) / z.std(ddof=1)
        model = libs.Model(syntax)
        self._compute("Finding start values…", model.fit, z, tol=1e-10)
        observed = list(model.vars["observed"])
        res = self._compute("Estimating the polychoric correlations and the model…", fit_wlsmv, model.inspect(), observed,
                            data[observed].to_numpy(float))
        F, params = res["fit"], res["table"]
        std_all, std_lv = _cfa_standardize(params, observed, set(model.vars["latent"]))

        out = self.get_apa_css() + box(
            f"<b>Analysis Note:</b> Variables in model: <b>{', '.join(items)}</b> &nbsp;|&nbsp; Total N in dataset: <b>{len(self.df)}</b> "
            f"&nbsp;|&nbsp; Complete cases analysed: <b>{F['N']}</b> &nbsp;|&nbsp; <b>Estimator: WLSMV</b>, all items treated as ordinal")
        out += missing_note
        counts = np.array([np.bincount(np.unique(data[c], return_inverse=True)[1]).min() for c in observed])
        if np.any(counts < 5):
            rare = [c for c, k in zip(observed, counts) if k < 5]
            out += warn(f"<b>Rare answers:</b> {', '.join(rare)} {'has' if len(rare) == 1 else 'have'} a response option chosen by fewer "
                         "than 5 people. Polychoric correlations are then unstable; consider merging that option with its neighbour.")
        if F["N"] < 200:
            out += warn(f"<b>Small sample:</b> N = {F['N']}. WLSMV standard errors and tests are trustworthy from about 200 cases "
                         "(Flora &amp; Curran, 2004).")
        if F["gmax"] > 1e-5:
            out += warn("<b>Convergence:</b> the solution is not fully converged. Interpret the estimates with caution.")
        html = out + self.generate_sem_html_report(
            model, pd.DataFrame([{"chi2": F["chisq"], "DoF": F["df"]}]), params, pd.DataFrame(), F["N"], data_df=z,
            metric_raw=True, std_all_df=std_all, std_lv_df=std_lv, fit_info=F, fit_html=self._wlsmv_fit_html(F))
        html += self._cfa_reliability_html(std_all, factors, data)
        html += note("&omega; and AVE come from the ordinal model, so they describe the continuous responses assumed to underlie the "
                      "answers, not the sum score. Cronbach's &alpha; is computed from the answers themselves.")
        f, p = self.fmt, self.apa_p
        html += self.build_apa_writeup("Text", {"text": (
            f"A confirmatory factor analysis with {len(factors)} factor{'s' if len(factors) != 1 else ''} was fitted to {len(observed)} ordinal "
            f"items (N = {F['N']}) with the WLSMV estimator (polychoric correlations, delta parameterisation). "
            f"Model fit was &chi;&sup2;({F['df']}) = {f(F['chisq_scaled'])}, {p(F['pvalue_scaled'])}, CFI = {f(F['cfi_scaled'])}, "
            f"TLI = {f(F['tli_scaled'])}, RMSEA = {f(F['rmsea_scaled'])}, 90% CI [{f(F['rmsea_ci_lower_scaled'])}, "
            f"{f(F['rmsea_ci_upper_scaled'])}], SRMR = {f(F['srmr'])} (scaled statistics).")})

        page = ResultPage(self.cfa_tabs, "CFA, ordinal")
        page.add("Results", html)
        page.add("Residual Correlations", self.get_apa_css() + self.generate_standardized_residuals_html(
            model, resid=(res["R"], res["Sigma"], observed)))
        k = max(len(lev) for lev in res["levels"])
        rows = []
        for item, lev in zip(observed, res["levels"]):
            cuts = [t for t in res["thresholds"] if t["item"] == item]
            rows.append([item] + [f"{f(t['estimate'])} ({f(t['se'])})" for t in cuts] + ["–"] * (k - 1 - len(cuts)))
        R = pd.DataFrame(res["R"], observed, observed)
        page.add("Thresholds & Polychoric Correlations", self.get_apa_css()
                 + "<h2>Thresholds</h2>" + table(["Item"] + [f"&tau;<sub>{i + 1}</sub> (SE)" for i in range(k - 1)], rows)
                 + note("A threshold is the point on the underlying normal scale (mean 0, SD 1) where people move from one response "
                         "option to the next.")
                 + "<h2>Polychoric Correlations</h2>"
                 + table(["Item"] + observed, [[a] + [f(R.loc[a, b]) if j < i else ("1" if i == j else "")
                                                       for j, b in enumerate(observed)] for i, a in enumerate(observed)]))
        self.statusBar().clearMessage()

    def _wlsmv_fit_html(self, F):
        f, p = self.fmt, self.apa_p
        out = "<h2>Model Information</h2>" + table(["Property", "Value"], [
            ["Estimator", "WLSMV: diagonally weighted least squares on polychoric correlations"],
            ["Standard errors", "Robust"],
            ["Test statistic", f"Mean- and variance-adjusted (scaling factor = {F['scaling_factor']:.3f}, shift = {F['shift']:.3f})"],
            ["Parameterisation", "Delta: the response underlying each item has variance 1"],
            ["Observations", F["N"]], ["Free parameters (with thresholds)", F["npar"]]])

        def ci(end):
            return f"[{f(F['rmsea_ci_lower' + end])}, {f(F['rmsea_ci_upper' + end])}]"
        rows = [[f"<b>&chi;&sup2; (df = {F['df']})</b>", f(F["chisq"]), f(F["chisq_scaled"]), ""],
                ["<b>p-value</b>", "–", p(F["pvalue_scaled"]), "p &gt; .05 (sensitive to large N)"],
                [f"<b>Baseline &chi;&sup2; (df = {F['baseline_df']})</b>", f(F["baseline_chisq"]), f(F["baseline_chisq_scaled"]), ""],
                ["<b>CFI</b>", f(F["cfi"]), f(F["cfi_scaled"]), "&ge; .95 excellent; &ge; .90 acceptable"],
                ["<b>TLI</b>", f(F["tli"]), f(F["tli_scaled"]), "&ge; .95 excellent; &ge; .90 acceptable"],
                ["<b>RMSEA</b>", f(F["rmsea"]), f(F["rmsea_scaled"]), "&le; .06 excellent; &le; .08 acceptable"],
                ["<b>RMSEA 90% CI</b>", ci(""), ci("_scaled"), ""],
                ["<b>SRMR</b>", f(F["srmr"]), "", "&le; .08 acceptable; &le; .05 excellent"]]
        out += "<h2>Model Fit Indices</h2>" + table(["Index", "Standard", "Scaled", "Benchmark (Hu &amp; Bentler, 1999)"], rows)
        return out + note(
            "Report the <b>scaled</b> column. The values follow R's <code>lavaan</code> with <code>ordered = TRUE</code>. The benchmarks "
            "were developed for maximum likelihood; with ordinal items CFI and RMSEA tend to look better than they would there "
            "(Xia &amp; Yang, 2019), so also judge SRMR and the residual correlations. The robust CFI, TLI and RMSEA that newer lavaan "
            "versions add, and AIC and BIC, are not available for this estimator here.")

    # ── Groups ────────────────────────────────────────────────────────────────
    def _run_cfa_groups(self, syntax, items, group_var):
        if group_var in items:
            raise ValueError(f"'{group_var}' cannot be the grouping variable and an indicator at the same time.")
        robust = self.cfa_estimator_combo.currentIndex() == 1
        fiml = "FIML" in self.cfa_missing_combo.currentText()
        raw = self.cfa_metric_combo.currentIndex() == 1
        d = self.df[items + [group_var]].dropna(subset=[group_var])
        d = d[d[items].notna().any(axis=1)] if fiml else d.dropna()
        names = sorted(d[group_var].unique(), key=lambda v: (isinstance(v, str), v))
        size = d[group_var].value_counts()
        small = [f"{g} (n = {size[g]})" for g in names if size[g] <= len(items) + 1]          # fewer cases than such a model needs
        names = [g for g in names if size[g] > len(items) + 1]
        d = d[d[group_var].isin(names)]
        if len(names) < 2 and small:
            raise ValueError(f"'{group_var}' needs at least two groups with more than {len(items) + 1} cases. Too small: {', '.join(small)}.")
        if len(names) < 2:
            raise ValueError(f"'{group_var}' needs at least two groups with data; {len(names)} found.")
        if len(names) > 10:
            raise ValueError(f"'{group_var}' has {len(names)} different values. Choose a variable with 2 to 10 groups.")
        sizes = [int((d[group_var] == g).sum()) for g in names]
        for g in names:
            flat = [c for c in items if d.loc[d[group_var] == g, c].nunique() < 2]
            if flat:
                raise ValueError(f"{', '.join(flat)}: everyone in the group '{g}' has the same value, so the model cannot be estimated there.")
        X = d[items].astype(float)
        z = (X - X.mean()) / X.std(ddof=1)                      # one scale for all groups, so that they stay comparable
        used = X if raw else z
        model = libs.Model(syntax)
        self._compute("Finding start values…", model.fit, used.fillna(used.mean()), tol=1e-10)
        observed = list(model.vars["observed"])
        groups = [used.loc[d[group_var] == g, observed].to_numpy(float) for g in names]
        results = self._compute("Comparing the groups…", fit_invariance, model.inspect(), observed, groups,
                                estimator="MLR" if robust else "ML", fiml=fiml)
        labels = [str(int(g)) if isinstance(g, (float, np.floating)) and float(g).is_integer() else str(g) for g in names]
        self._invariance_page(results, labels, sizes, observed, group_var, robust, fiml, raw, len(self.df), small)
        self.statusBar().clearMessage()

    def _invariance_page(self, results, labels, sizes, observed, group_var, robust, fiml, raw, total, small):
        f, p, end = self.fmt, self.apa_p, "_scaled" if robust else ""
        level = supported_level(results)
        N = sum(sizes)
        out = self.get_apa_css() + self.apa_banner() + "<h2>Measurement Invariance</h2>" + box(
            f"<b>Analysis Note:</b> Groups in <b>{group_var}</b>: "
            + ", ".join(f"<b>{g}</b> (n = {n})" for g, n in zip(labels, sizes))
            + f" &nbsp;|&nbsp; Total N in dataset: <b>{total}</b>, analysed: <b>{N}</b> &nbsp;|&nbsp; <b>Estimator: {'MLR' if robust else 'ML'}</b>"
            f" &nbsp;|&nbsp; Missing data: <b>{'FIML' if fiml else 'listwise deletion'}</b>"
            f" &nbsp;|&nbsp; Metric: <b>{'raw' if raw else 'z-scored over all groups together'}</b>")
        if small:
            out += warn(f"<b>Left out:</b> {', '.join(small)}. There are too few cases for a model with {len(observed)} indicators.")
        if min(sizes) < 100:
            out += warn("<b>Small groups:</b> with fewer than about 100 people in a group, the tests have little power to detect "
                         "that the groups differ.")
        if max(r["fit"]["gmax"] for r in results) > 1e-5:
            out += warn("<b>Convergence:</b> at least one model is not fully converged. Interpret the table with caution.")
        for r in results:
            bad = sorted({f"{q['lhs']} in {labels[q['group']]}" for q in r["parameters"]
                          if q["op"] == "~~" and q["lhs"] == q["rhs"] and q["est"] <= 0})
            if bad:
                out += warn(f"<b>Negative variance</b> in the {r['level']} model: {', '.join(bad)}. This solution is not admissible.")
        rows, tests = [], []
        for k, r in enumerate(results):
            F = r["fit"]
            rows.append([f"<b>{r['level'].capitalize()}</b>", f(F["chisq" + end]), F["df"], p(F["pvalue" + end]), f(F["cfi" + end]),
                         f(F["tli" + end]), f(F["rmsea" + end]), f"[{f(F['rmsea_ci_lower' + end])}, {f(F['rmsea_ci_upper' + end])}]",
                         f(F["srmr"]), f(F["aic"]), f(F["bic"])])
            if k:
                d_chi, d_df, d_p = r["test"]
                d_cfi, d_rmsea = change(results[k - 1], r)
                fine = d_cfi >= CHEN["cfi"] - 5e-7 and d_rmsea <= CHEN["rmsea"] + 5e-7
                tests.append([f"<b>{r['level'].capitalize()}</b> vs. {results[k - 1]['level']}", f(d_chi) if np.isfinite(d_chi) else "–", d_df,
                              p(d_p) if np.isfinite(d_p) else "–", f(d_cfi), f(d_rmsea), f(F["srmr"] - results[k - 1]["fit"]["srmr"]),
                              "<b>supported</b>" if fine else "not supported"])
        out += table(["Model", "&chi;&sup2;", "df", "p", "CFI", "TLI", "RMSEA", "90% CI", "SRMR", "AIC", "BIC"], rows)
        out += "<h3>Change From the Model Before</h3>" + table(
            ["Comparison", "&Delta;&chi;&sup2;", "&Delta;df", "p", "&Delta;CFI", "&Delta;RMSEA", "&Delta;SRMR", "Equality"], tests)
        out += note(
            "Configural: same factors and items in every group. Metric: also equal loadings. Scalar: also equal intercepts. Strict: also equal "
            "residual variances. Equality counts as supported when CFI drops by at most .010 and RMSEA rises by at most .015 "
            "(Chen, 2007; Cheung &amp; Rensvold, 2002). The &chi;&sup2; difference test is stricter and reacts to small differences in "
            "large samples." + (" &chi;&sup2;, CFI, TLI and RMSEA are the scaled values, and the difference test follows Satorra and Bentler (2001); "
                                "a dash means that this test is not defined for these data." if robust else ""))
        meaning = {"configural": "The factor structure may be shared, but the loadings differ. Relations and means of the factors should not be compared across groups.",
                   "metric": "Relations of the factors with other variables can be compared across groups. Factor means and scale scores should not.",
                   "scalar": "Relations and means of the factors can be compared across groups.",
                   "strict": "Factor means can be compared across groups, and so can observed scale scores."}
        weak = results[0]["fit"]["cfi" + end] < .90 or results[0]["fit"]["rmsea" + end] > .08
        if weak:
            out += warn("<b>The configural model does not fit well</b> (CFI below .90 or RMSEA above .08). Improve the model first; "
                         "the comparison of the levels says little when the basic structure does not hold.")
        out += f"<h3>What This Allows</h3><p><b>{level.capitalize()} invariance is supported.</b> {meaning[level]}</p>"

        scalar = next(r for r in results if r["level"] == "scalar")
        latent = [q for q in scalar["parameters"] if q["op"] == "~1" and q["lhs"] not in observed]
        rows = []
        for q in latent:
            if q["group"]:
                z = q["est"] / q["se"] if q["se"] > 0 else np.nan
                rows.append([q["lhs"], labels[q["group"]], f(q["est"]), f(q["se"]), f(z), p(2 * sps.norm.sf(abs(z))), f(q["std"])])
        out += f"<h3>Factor Means Compared With {labels[0]}</h3>" + table(["Factor", "Group", "Difference", "SE", "z", "p", "In SD units"], rows)
        out += note(f"From the scalar model. The means of {labels[0]} are fixed at 0, so each value is the difference from that group."
                     + ("" if level in ("scalar", "strict") else " <b>Scalar invariance is not supported, so do not interpret these differences.</b>"))
        F0 = results[0]["fit"]
        steps = "; ".join(f"{r['level']}: &Delta;CFI = {f(change(b, r)[0])}, &Delta;RMSEA = {f(change(b, r)[1])}" for b, r in zip(results, results[1:]))
        out += self.build_apa_writeup("Text", {"text": (
            f"Measurement invariance across {group_var} ({', '.join(f'{g}, n = {n}' for g, n in zip(labels, sizes))}) was tested with "
            f"multi-group confirmatory factor analysis ({'robust ' if robust else ''}maximum likelihood). The configural model fitted with "
            f"&chi;&sup2;({F0['df']}) = {f(F0['chisq' + end])}, {p(F0['pvalue' + end])}, CFI = {f(F0['cfi' + end])}, RMSEA = {f(F0['rmsea' + end])}, "
            f"SRMR = {f(F0['srmr'])}. Changes when constraints were added were {steps}. By the criteria of Chen (2007), {level} invariance "
            f"was supported.")})

        page = ResultPage(self.cfa_tabs, "Invariance")
        page.add("Invariance", out)
        page.add("Loadings by Group", self.get_apa_css() + self._group_loadings_html(results[0], labels))
        for r in results:
            page.add(f"{r['level'].capitalize()} Estimates", self.get_apa_css() + self._group_parameters_html(r, labels), collapsed=True)

    def _group_loadings_html(self, result, labels):
        """Standardised loadings of the configural model side by side: where do the groups differ?"""
        cells = {}
        for q in result["parameters"]:
            if q["op"] == "=~":
                cells.setdefault((q["lhs"], q["rhs"]), {})[q["group"]] = q["std"]
        rows = [[f"{fac} &rarr; {item}"] + [self.fmt(v[g]) for g in range(len(labels))] + [self.fmt(max(v.values()) - min(v.values()))]
                for (fac, item), v in cells.items()]
        return ("<h2>Standardised Loadings by Group (Configural Model)</h2>" + table(["Loading"] + labels + ["Largest difference"], rows)
                + note("Items with a large difference are the first place to look when metric invariance is not supported."))

    def _group_parameters_html(self, result, labels):
        out = f"<h2>{result['level'].capitalize()} Model</h2>" + note(f"Equal across groups: {EQUAL[result['level']]}. Equal values are marked &#61;.")
        for g, label in enumerate(labels):
            rows = []
            for q in result["parameters"]:
                if q["group"] != g:
                    continue
                z = q["est"] / q["se"] if q["se"] > 0 else np.nan
                rows.append([f"{q['lhs']} {q['op']} {q['rhs']}", self.fmt(q["est"]) + (" &#61;" if q["equal"] else ""),
                             self.fmt(q["se"]) if np.isfinite(q["se"]) else "fixed", self.fmt(z) if np.isfinite(z) else "–",
                             self.apa_p(2 * sps.norm.sf(abs(z))) if np.isfinite(z) else "–", self.fmt(q["std"])])
            out += f"<h3>{label}</h3>" + table(["Parameter", "Estimate", "SE", "z", "p", "Std.all"], rows)
        return out
