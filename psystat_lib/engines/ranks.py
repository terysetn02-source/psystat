"""Correlations (Pearson, Spearman, Kendall; full and partial) and Dunn's test. Plain numbers in, plain numbers out."""
import itertools

import numpy as np
from scipy import stats


def correlation(x, y, method="pearson", covariates=None):
    """(r, p) without missing values, two-tailed. method: 'pearson', 'spearman' or 'kendall' (tau-b).

    With covariates (n x k), the partial correlation: the correlation of what is left of x and y after regressing both on
    the covariates (after ranking everything, for Spearman), tested on n - 2 - k degrees of freedom, as in ppcor (Kim, 2015).
    Kendall's p is exact for n < 50 without ties and a normal approximation otherwise, as in R's cor.test."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    n = len(x)
    if covariates is None:
        if method == "pearson":
            r, p = stats.pearsonr(x, y)
        elif method == "spearman":
            r, p = stats.spearmanr(x, y)
        else:
            ties = len(np.unique(x)) < n or len(np.unique(y)) < n
            r, p = stats.kendalltau(x, y, method="exact" if n < 50 and not ties else "asymptotic")
        return float(r), float(p)
    if method == "kendall":
        raise ValueError("Partial correlations are available for Pearson and Spearman only.")
    z = np.asarray(covariates, dtype=float).reshape(n, -1)
    if method == "spearman":
        x, y, z = stats.rankdata(x), stats.rankdata(y), stats.rankdata(z, axis=0)
    df = n - 2 - z.shape[1]
    if df < 1:
        return np.nan, np.nan
    design = np.column_stack([np.ones(n), z])
    ex, ey = (v - design @ np.linalg.lstsq(design, v, rcond=None)[0] for v in (x, y))
    # Nothing left once the covariates are taken out: the variable is a combination of them
    if ex @ ex < 1e-12 * np.sum((x - x.mean()) ** 2) or ey @ ey < 1e-12 * np.sum((y - y.mean()) ** 2):
        return np.nan, np.nan
    r = float(np.clip(ex @ ey / np.sqrt((ex @ ex) * (ey @ ey)), -1, 1))
    if abs(r) == 1:
        return r, 0.0
    return r, float(2 * stats.t.sf(abs(r) * np.sqrt(df / (1 - r * r)), df))


def correlation_ci(r, n, method="pearson", n_covariates=0, level=0.95):
    """Confidence interval on Fisher's z scale. The standard errors for Spearman and Kendall follow Bonett and Wright (2000);
    each covariate costs one case."""
    m = n - n_covariates
    if not np.isfinite(r) or m < (5 if method == "kendall" else 4):
        return np.nan, np.nan
    variance = {"pearson": lambda: 1 / (m - 3), "spearman": lambda: (1 + r * r / 2) / (m - 3), "kendall": lambda: 0.437 / (m - 4)}[method]()
    z, half = np.arctanh(np.clip(r, -0.9999, 0.9999)), stats.norm.ppf(0.5 + level / 2) * np.sqrt(variance)
    return float(np.tanh(z - half)), float(np.tanh(z + half))


def dunn_test(groups):
    """Dunn's (1964) pairwise comparisons after a Kruskal-Wallis test, on the ranks of all cases together, with tie correction.

    groups: {label: values}. Returns rows (label 1, label 2, mean rank 1, mean rank 2, z, p, Holm-adjusted p); p is two-tailed."""
    labels = list(groups)
    values = [np.asarray(groups[g], dtype=float) for g in labels]
    ranks = stats.rankdata(np.concatenate(values))
    n_all = len(ranks)
    counts = np.unique(ranks, return_counts=True)[1]
    variance = n_all * (n_all + 1) / 12 - np.sum(counts ** 3 - counts) / (12 * (n_all - 1))
    parts = np.split(ranks, np.cumsum([len(v) for v in values])[:-1])
    rows = []
    for a, b in itertools.combinations(range(len(labels)), 2):
        ma, mb = parts[a].mean(), parts[b].mean()
        z = (ma - mb) / np.sqrt(variance * (1 / len(parts[a]) + 1 / len(parts[b])))
        rows.append((labels[a], labels[b], float(ma), float(mb), float(z), float(2 * stats.norm.sf(abs(z)))))
    adjusted = holm([r[-1] for r in rows])
    return [r + (p,) for r, p in zip(rows, adjusted)]


def holm(p_values):
    """Holm's step-down adjusted p-values, in the original order."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    stepped = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty(len(p))
    out[order] = np.minimum(stepped, 1.0)
    return [float(v) for v in out]
