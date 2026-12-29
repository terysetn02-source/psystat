"""Tests and effect sizes for comparing groups and repeated measures."""
import numpy as np
import pandas as pd
import scipy.stats as stats

from psystat_lib.helpers import _sorted_levels


def _lilliefors_norm(x):
    """Lilliefors (Kolmogorov-Smirnov) normality test; D and p identical to R's nortest::lillie.test
    (Dallal & Wilkinson, 1986 approximation, which Monte-Carlo checks show is accurate to ~0.005 for n >= 5)."""
    x = np.sort(np.asarray(x, dtype=float)[np.isfinite(np.asarray(x, dtype=float))])
    n = len(x)
    if n < 5:
        raise ValueError("sample size must be greater than 4")
    p = stats.norm.cdf((x - x.mean()) / x.std(ddof=1))
    i = np.arange(1, n + 1)
    K = float(max(np.max(i / n - p), np.max(p - (i - 1) / n)))
    if n <= 100:
        Kd, nd = K, n
    else:
        Kd, nd = K * (n / 100.0) ** 0.49, 100
    pv = np.exp(-7.01256 * Kd ** 2 * (nd + 2.78019) + 2.99587 * Kd * np.sqrt(nd + 2.78019) - 0.122119
                + 0.974598 / np.sqrt(nd) + 1.67997 / nd)
    if pv > 0.1:
        KK = (np.sqrt(n) - 0.01 + 0.85 / np.sqrt(n)) * K
        if KK <= 0.302:
            pv = 1.0
        elif KK <= 0.5:
            pv = 2.76773 - 19.828315 * KK + 80.709644 * KK ** 2 - 138.55152 * KK ** 3 + 81.218052 * KK ** 4
        elif KK <= 0.9:
            pv = -4.901232 + 40.662806 * KK - 97.490286 * KK ** 2 + 94.029866 * KK ** 3 - 32.355711 * KK ** 4
        elif KK <= 1.31:
            pv = 6.198765 - 19.558097 * KK + 23.186922 * KK ** 2 - 12.234627 * KK ** 3 + 2.423045 * KK ** 4
        else:
            pv = 0.0
    return K, float(pv)


def _r_wilcox_two_sample(x, y):
    """Mann-Whitney U test as R's wilcox.test(x, y): exact p when both n < 50 and there are no ties,
    otherwise the normal approximation with tie and continuity corrections. Returns (U, p)."""
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    ties = len(np.unique(np.concatenate([x, y]))) < len(x) + len(y)
    exact = (len(x) < 50 and len(y) < 50 and not ties)
    try:
        r = stats.mannwhitneyu(x, y, alternative='two-sided', method='exact' if exact else 'asymptotic', use_continuity=True)
    except TypeError:
        r = stats.mannwhitneyu(x, y, alternative='two-sided', use_continuity=True)
    return float(r.statistic), float(r.pvalue)


def _r_wilcox_paired(x, y):
    """Wilcoxon signed-rank test as R's wilcox.test(x, y, paired = TRUE): zero differences dropped, exact p when n < 50
    and there are no ties/zeros, otherwise the normal approximation WITH continuity correction. Returns (V, p)."""
    d = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    nz = d[d != 0]
    ties = len(np.unique(np.abs(nz))) < len(nz)
    exact = (len(nz) < 50 and len(nz) == len(d) and not ties)
    try:
        r = stats.wilcoxon(d, alternative='two-sided', zero_method='wilcox', correction=True,
                           method='exact' if exact else 'approx')
    except TypeError:
        r = stats.wilcoxon(d, alternative='two-sided', zero_method='wilcox', correction=True,
                           mode='exact' if exact else 'approx')
    # R reports V = sum of the ranks of the POSITIVE differences (scipy returns the smaller of the two rank sums)
    nzd = d[d != 0]
    V = float(stats.rankdata(np.abs(nzd))[nzd > 0].sum()) if len(nzd) else 0.0
    return V, float(r.pvalue)


def _signed_rank_rb(x, y):
    """Matched-pairs rank-biserial correlation (Kerby, 2014): (T+ - T-) / (T+ + T-), zero differences dropped."""
    d = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    rk = stats.rankdata(np.abs(d))
    tp, tm = rk[d > 0].sum(), rk[d < 0].sum()
    return float((tp - tm) / (tp + tm))


def _d_ci_nct(d, n_eff_ncp_factor, df, level=0.95):
    """Confidence interval for a standardised mean difference by inverting the non-central t distribution
    (as R's effectsize::cohens_d / hedges_g). ncp = d * n_eff_ncp_factor, t = ncp."""
    from scipy.optimize import brentq
    t = d * n_eff_ncp_factor
    a = (1 - level) / 2
    f_lo = lambda nc: stats.nct.cdf(t, df, nc) - (1 - a)
    f_hi = lambda nc: stats.nct.cdf(t, df, nc) - a
    for span in (6.0, 10.0, 20.0):
        try:
            lo = brentq(f_lo, t - span, t + span)
            hi = brentq(f_hi, t - span, t + span)
            break
        except Exception:
            lo = hi = np.nan
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return np.nan, np.nan
    return lo / n_eff_ncp_factor, hi / n_eff_ncp_factor


def _welch_anova(groups):
    """Welch's heteroscedastic one-way ANOVA, identical to R's oneway.test(var.equal = FALSE). Returns F, df1, df2, p."""
    g = [np.asarray(x, dtype=float) for x in groups]
    k = len(g)
    n = np.array([len(x) for x in g], dtype=float)
    m = np.array([x.mean() for x in g])
    v = np.array([x.var(ddof=1) for x in g])
    wgt = n / v
    sw = wgt.sum()
    mw = (wgt * m).sum() / sw
    tmp = (((1 - wgt / sw) ** 2) / (n - 1)).sum() / (k ** 2 - 1)
    F = (wgt * (m - mw) ** 2).sum() / ((k - 1) * (1 + 2 * (k - 2) * tmp))
    df2 = 1.0 / (3 * tmp)
    return float(F), k - 1, float(df2), float(stats.f.sf(F, k - 1, df2))


def _tukey_hsd(y, groups, level=0.95):
    """Tukey HSD for all pairs of a one-way layout, identical to R's TukeyHSD(aov(y ~ g)) (Tukey-Kramer for unequal n).
    Full precision (statsmodels' summary table is rounded to 4 decimals). diff = mean(group2) - mean(group1)."""
    import itertools
    y = np.asarray(y, dtype=float); g = np.asarray(groups)
    lev = _sorted_levels(g)
    k = len(lev); N = len(y)
    means = {l: y[g == l].mean() for l in lev}
    ns = {l: int((g == l).sum()) for l in lev}
    dfe = N - k
    mse = sum(((y[g == l] - means[l]) ** 2).sum() for l in lev) / dfe
    qcrit = stats.studentized_range.ppf(level, k, dfe)
    out = []
    for a, b in itertools.combinations(lev, 2):
        diff = means[b] - means[a]
        se = np.sqrt(mse / 2.0 * (1.0 / ns[a] + 1.0 / ns[b]))
        q = abs(diff) / se
        p = float(stats.studentized_range.sf(q, k, dfe))
        out.append({'group1': a, 'group2': b, 'diff': float(diff), 'se': float(se * np.sqrt(2)), 't': float(diff / (se * np.sqrt(2))),
                    'p': min(p, 1.0), 'lo': float(diff - qcrit * se), 'hi': float(diff + qcrit * se), 'df': dfe})
    return out


def _games_howell(y, groups, level=0.95):
    """Games-Howell pairwise comparisons (unequal variances): Welch SE and Welch-Satterthwaite df per pair, p-values and CIs from
    the studentized range distribution (as rstatix::games_howell_test / PMCMRplus). diff = mean(group2) - mean(group1).
    Hedges' g uses the pooled SD of the two groups."""
    import itertools
    y = np.asarray(y, dtype=float); g = np.asarray(groups)
    lev = _sorted_levels(g)
    k = len(lev)
    out = []
    for a, b in itertools.combinations(lev, 2):
        xa, xb = y[g == a], y[g == b]
        na, nb = len(xa), len(xb)
        va, vb = xa.var(ddof=1) / na, xb.var(ddof=1) / nb
        diff = xb.mean() - xa.mean()
        se = np.sqrt(va + vb)
        df = (va + vb) ** 2 / (va ** 2 / (na - 1) + vb ** 2 / (nb - 1))
        t = diff / se
        p = float(stats.studentized_range.sf(abs(t) * np.sqrt(2), k, df))
        qc = stats.studentized_range.ppf(level, k, df) / np.sqrt(2)
        sp = np.sqrt(((na - 1) * xa.var(ddof=1) + (nb - 1) * xb.var(ddof=1)) / (na + nb - 2))
        gH = (diff / sp) * (1 - 3 / (4 * (na + nb) - 9)) if sp > 0 else np.nan
        out.append({'group1': a, 'group2': b, 'diff': float(diff), 'se': float(se), 't': float(t), 'df': float(df),
                    'p': min(p, 1.0), 'lo': float(diff - qc * se), 'hi': float(diff + qc * se), 'hedges_g': float(gH)})
    return out


def _emm_means(model, data, factor, factors, covs, level=0.95):
    """Estimated marginal (adjusted) means of `factor` as R's emmeans(model, ~factor): covariates at their means, other factors
    averaged with equal weights. Returns list of dicts (level, emmean, se, lo, hi)."""
    import itertools
    from patsy import dmatrix
    rhs = model.model.formula.split('~', 1)[1]
    lv = {f: _sorted_levels(data[f]) for f in factors}
    others = [f for f in factors if f != factor]
    cm = {c: float(data[c].mean()) for c in covs}
    cols_needed = list(factors) + list(covs)
    V = np.asarray(model.cov_params()); beta = np.asarray(model.params)
    tc = stats.t.ppf(0.5 + level / 2, model.df_resid)
    out = []
    for l in lv[factor]:
        rows = []
        for combo in itertools.product(*[lv[o] for o in others]):
            r = {factor: l}; r.update(dict(zip(others, combo))); r.update(cm); rows.append(r)
        newdf = pd.DataFrame(rows)
        stacked = pd.concat([data[cols_needed], newdf[cols_needed]], ignore_index=True)
        X = np.asarray(dmatrix(rhs, stacked, return_type='dataframe'))[len(data):]
        L = X.mean(axis=0)
        est = float(L @ beta); se = float(np.sqrt(L @ V @ L))
        out.append({'level': l, 'emmean': est, 'se': se, 'lo': est - tc * se, 'hi': est + tc * se})
    return out


def _emm_pairwise_tukey(model, data, factor, factors, covs):
    """Model-based pairwise comparisons of the marginal (adjusted) means of `factor`, Tukey-adjusted, equivalent to
    R's emmeans(model, ~factor) |> pairs(): covariates held at their means, other factors averaged with equal weights,
    model MSE and residual df. Returns a list of dicts with group1, group2, diff (group2 - group1), se, t, p, lo, hi."""
    import itertools
    from patsy import dmatrix
    rhs = model.model.formula.split('~', 1)[1]
    lv = {f: sorted(data[f].unique()) for f in factors}
    others = [f for f in factors if f != factor]
    cm = {c: float(data[c].mean()) for c in covs}
    L = {}
    cols_needed = list(factors) + list(covs)
    for l in lv[factor]:
        rows = []
        for combo in itertools.product(*[lv[o] for o in others]):
            r = {factor: l}
            r.update(dict(zip(others, combo)))
            r.update(cm)
            rows.append(r)
        newdf = pd.DataFrame(rows)
        stacked = pd.concat([data[cols_needed], newdf[cols_needed]], ignore_index=True)
        X = np.asarray(dmatrix(rhs, stacked, return_type='dataframe'))[len(data):]
        L[l] = X.mean(axis=0)
    V = np.asarray(model.cov_params())
    beta = np.asarray(model.params)
    k, dfr = len(lv[factor]), float(model.df_resid)
    qcrit = stats.studentized_range.ppf(0.95, k, dfr)
    out = []
    for a, b in itertools.combinations(lv[factor], 2):
        c = L[b] - L[a]
        diff = float(c @ beta)
        se = float(np.sqrt(c @ V @ c))
        t = diff / se
        p = float(stats.studentized_range.sf(abs(t) * np.sqrt(2), k, dfr))
        out.append({'group1': a, 'group2': b, 'diff': diff, 'se': se, 't': t, 'p': p,
                    'lo': diff - qcrit / np.sqrt(2) * se, 'hi': diff + qcrit / np.sqrt(2) * se})
    return out
