"""Multiple imputation by chained equations (van Buuren & Groothuis-Oudshoorn, 2011) and Rubin's rules, following R's mice."""
import numpy as np
import pandas as pd
from scipy import stats


def _design(frame, categorical):
    """Predictor matrix: numbers as they are, categories as indicators."""
    parts = [np.ones((len(frame), 1))]
    for c in frame.columns:
        if c in categorical:
            levels = np.unique(frame[c].to_numpy())
            parts.append((frame[c].to_numpy()[:, None] == levels[None, 1:]).astype(float))
        else:
            parts.append(frame[c].to_numpy(float)[:, None])
    return np.hstack(parts)


def _draw_regression(y, X, rng):
    """One draw of the regression parameters from their posterior; returns the estimate, the draw and the residual SD."""
    S = X.T @ X
    V = np.linalg.pinv(S + np.diag(np.diag(S)) * 1e-5)
    beta = V @ X.T @ y
    resid = y - X @ beta
    df = max(len(y) - X.shape[1], 1)
    sigma = np.sqrt(resid @ resid / rng.chisquare(df))
    val, vec = np.linalg.eigh((V + V.T) / 2)
    return beta, beta + vec @ (np.sqrt(np.clip(val, 0, None)) * rng.standard_normal(len(beta))) * sigma, sigma


def _impute_numeric(y, seen, X, method, rng, donors=5):
    beta, drawn, sigma = _draw_regression(y[seen], X[seen], rng)
    target = X[~seen] @ drawn
    if method == "norm":
        return target + sigma * rng.standard_normal(len(target))
    pool, values = X[seen] @ beta, y[seen]                            # predictive mean matching, type 1
    k = min(donors, len(values))
    near = np.argpartition(np.abs(pool[None, :] - target[:, None]) + 1e-12 * rng.random((len(target), len(pool))), k - 1, axis=1)[:, :k]
    return values[near[np.arange(len(target)), rng.integers(0, k, len(target))]]


def _impute_category(y, seen, X, rng):
    from sklearn.linear_model import LogisticRegression
    rows = np.flatnonzero(seen)
    for _ in range(20):                                                # a bootstrap sample stands for the parameter draw
        pick = rng.choice(rows, len(rows))
        if len(np.unique(y[pick])) == len(np.unique(y[rows])):
            break
    if len(np.unique(y[pick])) < 2:
        return rng.choice(y[rows], int((~seen).sum()))
    M = X[:, 1:]
    centre, spread = M[pick].mean(axis=0), M[pick].std(axis=0)
    M = (M - centre) / np.where(spread > 0, spread, 1)
    model = LogisticRegression(C=100.0, max_iter=500).fit(M[pick], y[pick])
    cum = np.cumsum(model.predict_proba(M[~seen]), axis=1)
    return model.classes_[np.minimum((rng.random((len(cum), 1)) > cum).sum(axis=1), len(model.classes_) - 1)]


def impute(data, m=20, iterations=10, method="pmm", categorical=(), seed=1, progress_cb=None):
    """Return (list of m completed DataFrames, chain means as {variable: array(iterations, m)})."""
    data = data.copy()
    categorical = set(categorical)
    for c in data.columns:
        if c not in categorical:
            data[c] = data[c].astype(float)
    seen = {c: data[c].notna().to_numpy() for c in data.columns}
    todo = [c for c in data.columns if not seen[c].all()]
    for c in todo:
        if not seen[c].any():
            raise ValueError(f"'{c}' has no observed values, so it cannot be imputed.")
    chains = {c: np.zeros((iterations, m)) for c in todo if c not in categorical}
    done = []
    for i in range(m):
        rng = np.random.default_rng([seed, i])
        full = data.copy()
        for c in todo:
            full.loc[~seen[c], c] = rng.choice(data.loc[seen[c], c].to_numpy(), int((~seen[c]).sum()))
        for it in range(iterations):
            for c in todo:
                X = _design(full.drop(columns=c), categorical)
                y = full[c].to_numpy()
                new = _impute_category(y, seen[c], X, rng) if c in categorical else _impute_numeric(y.astype(float), seen[c], X, method, rng)
                full.loc[~seen[c], c] = new
                if c in chains:
                    chains[c][it, i] = np.mean(np.asarray(new, float))
        done.append(full)
        if progress_cb is not None:
            progress_cb(i + 1, m)
    return done, chains


def pool(estimates, variances, df_complete):
    """Rubin's rules with the small-sample degrees of freedom of Barnard and Rubin (1999), per parameter."""
    Q, U = np.asarray(estimates, float), np.asarray(variances, float)
    m = len(Q)
    est, within, between = Q.mean(axis=0), U.mean(axis=0), Q.var(axis=0, ddof=1)
    total = within + (1 + 1 / m) * between
    lam = (1 + 1 / m) * between / total
    riv = (1 + 1 / m) * between / within
    with np.errstate(divide="ignore"):
        old = (m - 1) / np.maximum(lam, 1e-8) ** 2
    if np.isfinite(df_complete):
        obs = (df_complete + 1) / (df_complete + 3) * df_complete * (1 - lam)
        df = old * obs / (old + obs)
    else:
        df = old
    se = np.sqrt(total)
    t = est / se
    half = stats.t.ppf(0.975, df) * se
    return pd.DataFrame({"estimate": est, "se": se, "t": t, "df": df, "p": 2 * stats.t.sf(np.abs(t), df), "lower": est - half, "upper": est + half,
                         "riv": riv, "lambda": lam, "fmi": (riv + 2 / (df + 3)) / (riv + 1)})


def pooled_wald(estimates, covariances, df_complete):
    """Joint test that all given parameters are zero (D1; Li, Raghunathan & Rubin, 1991), with Reiter's (2007) small-sample df."""
    Q, U = np.asarray(estimates, float), np.asarray(covariances, float)
    m, k = Q.shape
    q, W, B = Q.mean(axis=0), U.mean(axis=0), np.atleast_2d(np.cov(Q.T, ddof=1))
    Wi = np.linalg.inv(W)
    r = (1 + 1 / m) * np.trace(B @ Wi) / k
    F = float(q @ Wi @ q / (k * (1 + r)))
    t = k * (m - 1)
    if t <= 4:
        v = t * (1 + 1 / k) * (1 + 1 / r) ** 2 / 2
    elif np.isfinite(df_complete):
        a, s = r * t / (t - 2), (df_complete + 1) / (df_complete + 3) * df_complete
        c0, c1, c2 = 1 / (t - 4), s - 2 * (1 + a), s - 4 * (1 + a)
        z = (1 / c2 + c0 * (a ** 2 * c1 / ((1 + a) ** 2 * c2)) + c0 * (8 * a ** 2 * c1 / ((1 + a) * c2 ** 2) + 4 * a ** 2 / ((1 + a) * c2))
             + c0 * (4 * a ** 2 / (c2 * c1) + 16 * a ** 2 * c1 / c2 ** 3) + c0 * (8 * a ** 2 / c2 ** 2))
        v = 4 + 1 / z
    else:
        v = 4 + (t - 4) * (1 + (1 - 2 / t) / r) ** 2
    return F, k, float(v), float(stats.f.sf(F, k, v)), float(r)


def pooled_r2(r2, n):
    """R squared pooled on Fisher's z scale (Harel, 2009) with a 95% confidence interval."""
    z = np.arctanh(np.sqrt(np.asarray(r2, float)))
    m = len(z)
    total = 1 / (n - 3) + (1 + 1 / m) * z.var(ddof=1)
    ends = z.mean() + np.array([0, -1.959964, 1.959964]) * np.sqrt(total)
    return tuple(float(np.tanh(max(e, 0)) ** 2) for e in ends)
