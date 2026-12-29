"""Formatting of numbers, tables, notes and write-ups in the results."""
import numpy as np
import pandas as pd
import scipy.stats as stats

from psystat_lib import libs
from psystat_lib.engines.group_tests import _r_wilcox_paired


class OutputMixin:
    def build_group_descriptives_table(self, data, dvs, group_col):
        """
        Builds a Mean/SD/N descriptive statistics table broken down by group, for
        one or more dependent variables. Used by ANOVA, MANOVA, and Repeated
        Measures results so the reader can see the actual group differences behind
        the F-test, not just the test statistic -- the standard "Descriptive
        Statistics" table every published ANOVA results section includes.
        """
        try:
            groups = sorted(data[group_col].dropna().unique(), key=lambda x: str(x))
        except Exception:
            groups = list(data[group_col].dropna().unique())

        out = "<h2>Descriptive Statistics</h2><table class='apa'><tr><th>Dependent Variable</th><th>" + str(group_col) + "</th><th>N</th><th>Mean</th><th>SD</th></tr>"
        for dv in dvs:
            for i, g in enumerate(groups):
                sub = data[data[group_col] == g][dv].dropna()
                label = f"<b>{dv}</b>" if i == 0 else ""
                out += f"<tr><td style='text-align:left;'>{label}</td><td style='text-align:left;'>{g}</td><td>{len(sub)}</td><td>{self.fmt(sub.mean())}</td><td>{self.fmt(sub.std())}</td></tr>"
            total = data[dv].dropna()
            out += f"<tr><td style='text-align:left;'></td><td style='text-align:left;'><i>Total</i></td><td>{len(total)}</td><td>{self.fmt(total.mean())}</td><td>{self.fmt(total.std())}</td></tr>"
        out += "</table>"
        return out

    def build_repeated_measures_descriptives_table(self, data, measures):
        """
        Builds a Mean/SD/N descriptive statistics table for repeated-measures data,
        one row per timepoint/condition column (rather than per group, since
        repeated measures has no grouping variable -- every subject contributes to
        every row).
        """
        out = "<h2>Descriptive Statistics</h2><table class='apa'><tr><th>Timepoint / Condition</th><th>N</th><th>Mean</th><th>SD</th><th>Min</th><th>Max</th></tr>"
        for m in measures:
            d = data[m].dropna()
            out += f"<tr><td style='text-align:left;'><b>{m}</b></td><td>{len(d)}</td><td>{self.fmt(d.mean())}</td><td>{self.fmt(d.std())}</td><td>{self.fmt(d.min())}</td><td>{self.fmt(d.max())}</td></tr>"
        out += "</table>"
        return out

    def build_pairwise_corrected_table(self, data, measures, paired=True, nonparametric=False, correction='bonferroni'):
        """
        Runs every pairwise comparison among 3+ `measures` columns in `data` and
        applies a multiple-comparisons correction (Bonferroni or Benjamini-Hochberg
        FDR) to the resulting p-values, returning an HTML table. Used as the
        standard post-hoc step after a significant omnibus RM-ANOVA/Friedman test,
        since running k(k-1)/2 uncorrected tests inflates the family-wise Type I
        error rate well past the nominal alpha.
        `paired=True` assumes the same subjects across columns (t-test/Wilcoxon on
        differences); `nonparametric=True` uses Wilcoxon signed-rank instead of a
        paired t-test.
        """
        from itertools import combinations
        pairs = list(combinations(measures, 2))
        if not pairs:
            return "<p style='color:#6B7280;'><i>Not enough conditions for pairwise comparisons.</i></p>"

        raw_pvals = []
        rows_data = []
        for m1, m2 in pairs:
            sub = data[[m1, m2]].dropna()
            if len(sub) < 3:
                raw_pvals.append(np.nan)
                rows_data.append((m1, m2, np.nan, np.nan, len(sub)))
                continue
            try:
                if nonparametric:
                    stat, p = _r_wilcox_paired(sub[m1], sub[m2])
                    stat_name = "W"
                elif paired:
                    stat, p = stats.ttest_rel(sub[m1], sub[m2])
                    stat_name = "t"
                else:
                    stat, p = stats.ttest_ind(sub[m1], sub[m2])
                    stat_name = "t"
                raw_pvals.append(p)
                rows_data.append((m1, m2, stat, p, len(sub)))
            except Exception:
                raw_pvals.append(np.nan)
                rows_data.append((m1, m2, np.nan, np.nan, len(sub)))

        valid_mask = [not pd.isna(p) for p in raw_pvals]
        valid_pvals = [p for p, ok in zip(raw_pvals, valid_mask) if ok]
        corrected_pvals = [np.nan] * len(raw_pvals)
        if valid_pvals:
            try:
                _, p_corr, _, _ = libs.multipletests(valid_pvals, alpha=0.05, method='bonferroni' if correction == 'bonferroni' else 'fdr_bh')
                it = iter(p_corr)
                corrected_pvals = [next(it) if ok else np.nan for ok in valid_mask]
            except Exception as _pcorr_e:
                import sys as _s; print(f"[PsyStat] p-correction failed: {_pcorr_e}", file=_s.stderr)

        method_label = "Bonferroni" if correction == 'bonferroni' else "Benjamini-Hochberg FDR"
        out = f"<table class='apa'><tr><th>Comparison</th><th>Statistic ({'W' if nonparametric else 't'})</th><th>Raw p</th><th>{method_label}-Corrected p</th><th>N</th></tr>"
        for (m1, m2, stat, p, n), p_corr in zip(rows_data, corrected_pvals):
            if pd.isna(p):
                out += f"<tr><td style='text-align:left;'>{m1} vs {m2}</td><td colspan='3' style='color:#9CA3AF;'>Not enough data</td><td>{n}</td></tr>"
                continue
            sig_corr = (not pd.isna(p_corr)) and p_corr < 0.05
            p_corr_str = f"<span class='sig'>{self.apa_p(p_corr)}</span>" if sig_corr else self.apa_p(p_corr)
            out += f"<tr><td style='text-align:left;'>{m1} vs {m2}</td><td>{self.fmt(stat)}</td><td>{self.apa_p(p)}</td><td>{p_corr_str}</td><td>{n}</td></tr>"
        out += "</table>"
        out += (
            f"<p style='font-size:12.5px; color:#6B7280;'><i>{method_label} correction controls the "
            f"family-wise error rate across these {len(pairs)} comparisons. Use the corrected p-value column "
            f"to judge significance, not the raw p-value.</i></p>"
        )
        return out

    def fmt(self, val, is_p=False):
        if pd.isna(val) or val is None or val == '-': return "-"
        if is_p and isinstance(val, (int, float)) and val < 0.001: return "&lt; .001"
        try:
            txt = f"{float(val):.{self.decimals}f}"
            if txt.startswith("-") and float(txt) == 0.0:
                txt = txt[1:]          # no "-0.000" for values that round to zero
            if is_p and txt.startswith("0."):
                txt = txt[1:]          # APA 7: no leading zero for p (a value that cannot exceed 1): .032
            return txt
        except Exception: return str(val)

    def apa_p(self, p):
        """APA-style p-value string for inline prose, e.g. 'p < .001' or 'p = .032'."""
        try:
            p = float(p)
        except (TypeError, ValueError):
            return "p = n/a"
        if pd.isna(p): return "p = n/a"
        if p < 0.001: return "p &lt; .001"
        return f"p = {self.fmt(p, True)}"

    def build_apa_writeup(self, kind, d):
        """
        Generates a distinct green 'APA Journal Write-Up' block: ready-to-paste prose
        following APA 7th-edition reporting conventions. `kind` selects the template;
        `d` is a dict of the values that template needs (each generator below documents
        what it expects). Unknown kinds or missing keys degrade gracefully -- this never
        raises, so a write-up failure can't break the surrounding analysis output.
        """
        try:
            text = self._apa_writeup_text(kind, d)
        except Exception:
            text = None
        if not text:
            return ""
        return (
            "<div style='margin-top:18px; background:#EFF3F8; border:1px solid #334155; "
            "border-radius:10px; padding:16px 18px;'>"
            "<div style='font-weight:900; color:#047857; font-size:13px; letter-spacing:0.5px; "
            "margin-bottom:8px;'>📄 APA JOURNAL WRITE-UP</div>"
            f"<div style='color:#064E3B; font-size:14.5px; line-height:1.7;'>{text}</div>"
            "</div>"
        )

    def _apa_writeup_text(self, kind, d):
        f, p = self.fmt, self.apa_p

        if kind == "Text":                       # d: {text}
            return d["text"]

        if kind == "Descriptives":
            # d: {var, n, mean, sd, skew, kurt, shapiro_p}
            txt = (f"For the variable <i>{d['var']}</i>, the mean was M = {f(d['mean'])} "
                   f"(SD = {f(d['sd'])}, N = {d['n']}).")
            if d.get('shapiro_p') is not None:
                normal = "did not significantly deviate" if (pd.notna(d['shapiro_p']) and d['shapiro_p'] >= 0.05) else "significantly deviated"
                txt += (f" A Shapiro-Wilk test indicated the distribution {normal} from normality, "
                        f"{p(d['shapiro_p'])}.")
            return txt

        if kind == "Correlation":
            # d: {method, var1, var2, r, p, n}
            direction = "positive" if d['r'] >= 0 else "negative"
            strength = "negligible" if abs(d['r']) < 0.10 else "small" if abs(d['r']) < 0.30 else "medium" if abs(d['r']) < 0.50 else "large"
            sig = "a statistically significant" if (pd.notna(d['p']) and d['p'] < 0.05) else "no statistically significant"
            symbol = {'spearman': 'r<sub>s</sub>', 'kendall': 'τ<sub>b</sub>'}.get(str(d['method']).lower(), 'r')
            covs = d.get('covs') or []
            if symbol.startswith('τ'):
                strength, df_txt = "", ""        # Cohen's benchmarks are for r, and tau has no degrees of freedom
            else:
                df_txt = f"({d['n'] - 2 - len(covs)})"
            strength += " " if strength else ""
            return (f"A {d['method']} {'partial ' if covs else ''}correlation revealed {sig} {strength}{direction} relationship between "
                    f"<i>{d['var1']}</i> and <i>{d['var2']}</i>{', controlling for ' + ', '.join(covs) if covs else ''}, {symbol}{df_txt} = {f(d['r'])}, {p(d['p'])}.")

        if kind == "Reliability":
            # d: {k, alpha, omega}
            txt = f"The {d['k']}-item scale demonstrated "
            parts = []
            if pd.notna(d.get('alpha')):
                parts.append(f"acceptable internal consistency (Cronbach's α = {f(d['alpha'])})" if d['alpha'] >= 0.70 else f"internal consistency below conventional thresholds (Cronbach's α = {f(d['alpha'])})")
            if pd.notna(d.get('omega')):
                parts.append(f"McDonald's ω = {f(d['omega'])}")
            txt += " and ".join(parts) + "."
            return txt

        if kind == "TTest":
            # d: {dv, iv, design, stat_name, stat, df_val, p, d_val, g1_name, g1_mean, g1_sd, g2_name, g2_mean, g2_sd, welch_used (optional)}
            sig = "a statistically significant" if (pd.notna(d['p']) and d['p'] < 0.05) else "no statistically significant"
            _dfv = d.get('df_val')
            df_part = ("" if _dfv is None else (f"({int(round(_dfv))})" if abs(_dfv - round(_dfv)) < 1e-9 else f"({_dfv:.2f})"))
            welch_phrase = " (using Welch's correction for unequal variances)" if d.get('welch_used') else ""
            if d.get('np_test'):
                return (f"A {d['np_test']} indicated {sig} difference in <i>{d['dv']}</i> between "
                        f"{d['g1_name']} (<i>M</i> = {f(d['g1_mean'])}, <i>SD</i> = {f(d['g1_sd'])}) and {d['g2_name']} "
                        f"(<i>M</i> = {f(d['g2_mean'])}, <i>SD</i> = {f(d['g2_sd'])}), {d['stat_name']} = {f(d['stat'])}, "
                        f"{p(d['p'])}, <i>r</i><sub>rb</sub> = {f(d['d_val'])}.")
            art = "An" if str(d['design']).startswith(("a", "e", "i", "o", "u")) else "A"
            dlabel = "<i>d</i><sub>z</sub>" if d['design'] == "paired-samples" else "<i>d</i>"
            return (f"{art} {d['design']} <i>t</i>-test{welch_phrase} showed {sig} difference in <i>{d['dv']}</i> between "
                    f"{d['g1_name']} (<i>M</i> = {f(d['g1_mean'])}, <i>SD</i> = {f(d['g1_sd'])}) and {d['g2_name']} "
                    f"(<i>M</i> = {f(d['g2_mean'])}, <i>SD</i> = {f(d['g2_sd'])}), <i>t</i>{df_part} = {f(d['stat'])}, "
                    f"{p(d['p'])}, {dlabel} = {f(d['d_val'])}.")

        if kind == "ANOVA":
            # d: {dv, iv_term, f_val, df1, df2, p, eta2}
            sig = "a statistically significant" if (pd.notna(d['p']) and d['p'] < 0.05) else "no statistically significant"
            covs, others = d.get('covs') or [], d.get('others') or []
            test = "An ANCOVA" if covs else "A factorial ANOVA" if others else "A one-way ANOVA"
            effect = "main effect" if others else "effect"
            ctrl = f", controlling for <i>{'</i> and <i>'.join(covs)}</i>" if covs else ""
            return (f"{test} showed {sig} {effect} of <i>{d['iv_term']}</i> on <i>{d['dv']}</i>{ctrl}, "
                    f"F({d['df1']}, {d['df2']}) = {f(d['f_val'])}, {p(d['p'])}, partial η² = {f(d['eta2'])}.")

        if kind == "Regression":
            # d: {dv, r2, f_val, df1, df2, p}
            sig = "significantly predicted" if (pd.notna(d['p']) and d['p'] < 0.05) else "did not significantly predict"
            return (f"The regression model {sig} <i>{d['dv']}</i>, R² = {f(d['r2'])}, "
                    f"F({d['df1']}, {d['df2']}) = {f(d['f_val'])}, {p(d['p'])}.")

        if kind == "Mediation":
            # d: {x, m, y, a, a_p, b, b_p, c, c_p, cprime, cprime_p, indirect, ci_lo, ci_hi, [ci_pct, r2_m, r2_y]}
            _sig = lambda pv: pd.notna(pv) and pv < 0.05
            ci_lvl = d.get('ci_pct', 95)
            ind_sig = (pd.notna(d['ci_lo']) and pd.notna(d['ci_hi']) and (d['ci_lo'] > 0 or d['ci_hi'] < 0))
            # Typology of Zhao, Lynch & Chen (2010)
            if not ind_sig:
                mediation_type = "no" if not _sig(d['cprime_p']) else "no (direct-only)"
            elif _sig(d['cprime_p']):
                same = (d['indirect'] * d['cprime']) > 0
                mediation_type = ("complementary partial" if same else
                                  "competitive (inconsistent, i.e. suppression) partial")
            else:
                mediation_type = "indirect-only (full)"
            a_verb = "significantly predicted" if _sig(d['a_p']) else "did not significantly predict"
            b_verb = "significantly predicted" if _sig(d['b_p']) else "did not significantly predict"
            txt = (f"<i>{d['x']}</i> {a_verb} <i>{d['m']}</i>, a = {f(d['a'])}, {p(d['a_p'])}"
                   + (f" (R\u00b2 = {d['r2_m']:.2f})" if 'r2_m' in d else "")
                   + f", and <i>{d['m']}</i> {b_verb} <i>{d['y']}</i> controlling for <i>{d['x']}</i>, "
                   f"b = {f(d['b'])}, {p(d['b_p'])}"
                   + (f" (R\u00b2 = {d['r2_y']:.2f} for the full outcome model)" if 'r2_y' in d else "")
                   + f". The indirect effect of <i>{d['x']}</i> on <i>{d['y']}</i> through "
                   f"<i>{d['m']}</i> was ab = {f(d['indirect'])}, {ci_lvl}% CI [{f(d['ci_lo'])}, {f(d['ci_hi'])}]"
                   f"{' (excludes zero, indicating a significant indirect effect)' if ind_sig else ' (includes zero, indicating a non-significant indirect effect)'}. "
                   f"The direct effect controlling for the mediator was c' = {f(d['cprime'])}, {p(d['cprime_p'])}, "
                   f"consistent with {mediation_type} mediation.")
            return txt

        return None

    def set_decimals(self, val):
        self.decimals = val

    def build_missing_data_note(self, original_df, var_list, clean_n):
        """
        Generates a small transparency note reporting how many rows were dropped
        via listwise deletion before an analysis ran, plus a per-variable missing
        count so the user can see whether missingness is concentrated in one
        variable (a flag for non-random missingness) rather than spread evenly.
        Returns an empty string if there was no missing data (nothing to report),
        so it never adds visual noise to a complete dataset's output.
        `var_list` should be the exact columns used as analysis input (before
        .dropna() was applied) -- pass original_df[var_list] for the comparison.
        """
        try:
            total_n = len(original_df)
            if total_n == 0 or clean_n == total_n:
                return ""
            n_dropped = total_n - clean_n
            pct_dropped = (n_dropped / total_n) * 100

            per_var_html = ""
            if len(var_list) > 1:
                miss_counts = original_df[var_list].isna().sum()
                miss_counts = miss_counts[miss_counts > 0].sort_values(ascending=False)
                if len(miss_counts) > 0:
                    rows = "".join(
                        f"<tr><td style='text-align:left;'>{v}</td><td>{int(c)}</td><td>{c/total_n*100:.1f}%</td></tr>"
                        for v, c in miss_counts.items()
                    )
                    per_var_html = (
                        "<table class='apa' style='margin-top:8px; font-size:12.5px;'>"
                        "<tr><th>Variable</th><th>Missing (n)</th><th>Missing (%)</th></tr>"
                        f"{rows}</table>"
                    )

            severity_color = "#D97706" if pct_dropped >= 10 else "#6B7280"
            severity_note = (
                " This is a substantial proportion — consider whether the data are missing completely at "
                "random (MCAR); if not, listwise deletion (used here) can bias estimates, and an imputation "
                "method may be more appropriate."
                if pct_dropped >= 10 else ""
            )

            return (
                f"<div style='background:#FFFBEB; border-left:4px solid {severity_color}; "
                f"padding:8px 12px; margin:10px 0; font-size:13px; color:#78350F;'>"
                f"⚠ <b>Listwise deletion:</b> {n_dropped} of {total_n} rows ({pct_dropped:.1f}%) were excluded "
                f"due to missing data on the variables used in this analysis (N analyzed = {clean_n})."
                f"{severity_note}{per_var_html}</div>"
            )
        except Exception:
            return ""

    def build_sample_size_warning(self, n, test_kind):
        """
        Generates a small advisory (not blocking) note when N falls below commonly-
        cited minimums for stable estimation of a given test. These are heuristic
        floors from the methods literature, not hard statistical requirements --
        the analysis still runs and is still valid to report; the note exists so
        published-paper reviewers' first question ("was this adequately powered?")
        is answered proactively rather than discovered after submission. Returns ""
        when N is adequate, so it never adds noise to well-powered analyses.
        """
        thresholds = {
            "ttest":       (30, "Independent/Paired t-tests are commonly recommended to have N ≥ 30 per group for the Central Limit Theorem to support approximate normality of the sampling distribution (Field, 2013)."),
            "anova":       (20, "One-way ANOVA designs are commonly recommended to have N ≥ 20 per group to keep Type I error rates stable under mild violations of normality (Field, 2013)."),
            "correlation": (30, "Correlation coefficients are commonly recommended to have N ≥ 30 for the sampling distribution of r to approximate normality and for the estimate to stabilize (Schönbrodt & Perugini, 2013)."),
            "regression":  (None, "Regression models are commonly recommended to have at least N ≥ 10–20 observations per predictor to avoid overfitting and unstable coefficient estimates (Green, 1991)."),
            "mediation":   (100, "Bootstrapped mediation analyses are commonly recommended to have N ≥ 100 for the indirect-effect confidence interval to be reasonably precise (Fritz & MacKinnon, 2007)."),
            "factor":      (None, "Factor analyses are commonly recommended to have N ≥ 5–10 observations per item, or N ≥ 200 in absolute terms, for stable factor loadings (Comrey & Lee, 1992)."),
        }
        if test_kind not in thresholds:
            return ""
        min_n, citation = thresholds[test_kind]
        if min_n is None or n >= min_n:
            return ""
        return (
            f"<div style='background:#FDF4F4; border-left:2px solid #B85450; padding:8px 12px; "
            f"margin:10px 0; font-size:13px; color:#7F1D1D;'>"
            f"⚠ <b>Small sample size:</b> N = {n} is below the commonly recommended minimum of {min_n} for this test. "
            f"{citation} Results are still reported below, but treat p-values and effect sizes with caution, "
            f"and consider running an a-priori power analysis in the <b>Power Analysis</b> tab before collecting more data.</div>"
        )
