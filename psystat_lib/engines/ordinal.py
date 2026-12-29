"""CFA for ordinal indicators: polychoric correlations and diagonally weighted least squares with robust standard errors and
the scaled-and-shifted test statistic (WLSMV), equivalent to lavaan with ordered = TRUE and the delta parameterisation.

Thresholds and correlations are estimated in two steps (Olsson, 1979), their asymptotic covariance follows Muthén (1984), and
the test statistic Asparouhov and Muthén (2010)."""
import numpy as np
from scipy import stats
from scipy.optimize import minimize_scalar, least_squares

from psystat_lib.engines.sem import _MLSEM, _sem_fit_cfi_tli, _sem_rmsea, _sem_rmsea_ci, _sem_spec

_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(48)
_BIG = 12.0                                   # stands for infinity in the outer categories


def _bvn_cdf(h, k, rho):
    """P(X <= h, Y <= k) for a standard bivariate normal with correlation rho (Drezner & Wesolowsky, 1990)."""
    top = np.arcsin(rho)
    angle = top * (_NODES + 1) / 2
    s, c2 = np.sin(angle), np.cos(angle) ** 2
    h, k = np.asarray(h, float)[..., None], np.asarray(k, float)[..., None]
    f = np.exp(-(h * h + k * k - 2 * h * k * s) / (2 * c2))
    return (stats.norm.cdf(h) * stats.norm.cdf(k))[..., 0] + (f @ _WEIGHTS) * top / (4 * np.pi)


def _bvn_pdf(h, k, rho):
    q = 1 - rho * rho
    return np.exp(-(h * h + k * k - 2 * rho * h * k) / (2 * q)) / (2 * np.pi * np.sqrt(q))


def _cells(grid):
    """Rectangle values from a function evaluated on the grid of category bounds."""
    return grid[1:, 1:] - grid[:-1, 1:] - grid[1:, :-1] + grid[:-1, :-1]


def _thresholds(codes, k):
    """Normal scores of the cumulative proportions, with the outer bounds added."""
    cum = np.cumsum(np.bincount(codes, minlength=k))[:-1] / len(codes)
    return np.concatenate([[-_BIG], stats.norm.ppf(cum), [_BIG]])


def _polychoric(a, b, ta, tb):
    """Maximum likelihood correlation of two ordinal variables, given their thresholds."""
    table = np.zeros((len(ta) - 1, len(tb) - 1))
    np.add.at(table, (a, b), 1.0)
    if table.shape == (2, 2) and np.any(table == 0):              # as lavaan: half a case, margins kept
        i, j = np.argwhere(table == 0)[0]
        table[i, j] += .5
        table[1 - i, 1 - j] += .5
        table[i, 1 - j] -= .5
        table[1 - i, j] -= .5
    H, K = np.meshgrid(ta, tb, indexing="ij")

    def loss(z):
        p = np.clip(_cells(_bvn_cdf(H, K, np.tanh(z))), 1e-14, None)
        return -np.sum(table * np.log(p))
    best = minimize_scalar(loss, bounds=(-3.5, 3.5), method="bounded", options={"xatol": 1e-11})
    return float(np.tanh(best.x))


def polychoric_moments(data):
    """Thresholds, polychoric correlations and N times their asymptotic covariance matrix.

    data: 2-D array without missing values. Returns a dict; the moments are ordered [all thresholds, correlations], with the
    correlations of the pairs (i, j), i > j, column by column."""
    data = np.asarray(data, float)
    n, p = data.shape
    levels, codes, tau = [], [], []
    for j in range(p):
        lev, cod = np.unique(data[:, j], return_inverse=True)
        if len(lev) < 2:
            raise ValueError("Every ordinal indicator needs at least two categories in the data.")
        levels.append(lev)
        codes.append(cod.ravel())
        tau.append(_thresholds(codes[-1], len(lev)))
    start = np.concatenate([[0], np.cumsum([len(t) - 2 for t in tau])]).astype(int)
    n_tau = start[-1]
    pairs = [(i, j) for j in range(p) for i in range(j + 1, p)]
    R = np.eye(p)
    score = np.zeros((n, n_tau + len(pairs)))
    A = np.zeros((score.shape[1],) * 2)

    for j in range(p):
        t, c = tau[j], codes[j]
        prob = np.diff(stats.norm.cdf(t))
        dens = stats.norm.pdf(t)
        for a in range(len(t) - 2):
            score[:, start[j] + a] = np.where(c == a, dens[a + 1] / prob[a], np.where(c == a + 1, -dens[a + 1] / prob[a + 1], 0))
        s = slice(start[j], start[j + 1])
        A[s, s] = score[:, s].T @ score[:, s]

    for q, (i, j) in enumerate(pairs):
        ti, tj, ci, cj = tau[i], tau[j], codes[i], codes[j]
        r = _polychoric(ci, cj, ti, tj)
        R[i, j] = R[j, i] = r
        H, K = np.meshgrid(ti, tj, indexing="ij")
        prob = np.clip(_cells(_bvn_cdf(H, K, r)), 1e-14, None)
        row = n_tau + q
        sr = (_cells(_bvn_pdf(H, K, r)) / prob)[ci, cj]
        score[:, row] = sr
        A[row, row] = sr @ sr
        root = np.sqrt(1 - r * r)
        for t, u, c, d, k, P in ((ti, tj, ci, cj, i, prob), (tj, ti, cj, ci, j, prob.T)):
            slope = stats.norm.pdf(t)[1:-1, None] * np.diff(stats.norm.cdf((u[None, :] - r * t[1:-1, None]) / root), axis=1)
            for a in range(len(t) - 2):
                g = np.where(c == a, slope[a, d] / P[a, d], np.where(c == a + 1, -slope[a, d] / P[np.minimum(a + 1, P.shape[0] - 1), d], 0))
                A[row, start[k] + a] = sr @ g
    Ainv = np.linalg.inv(A)
    gamma = n * Ainv @ (score.T @ score) @ Ainv.T
    return {"n": n, "levels": levels, "thresholds": [t[1:-1] for t in tau], "R": R, "pairs": pairs, "gamma": gamma, "n_tau": n_tau}


def _scaled_shifted(T, U, G, df):
    """Mean- and variance-adjusted statistic T* = a T + b (Asparouhov & Muthén, 2010)."""
    UG = U @ G
    t1, t2 = np.trace(UG), np.sum(UG * UG.T)
    a = np.sqrt(df / t2)
    return float(a * T + df - a * t1), float(1 / a), float(df - a * t1)


def fit_wlsmv(ins, observed, data):
    """Fit the measurement model in `ins` (semopy's parameter table) to ordinal data without missing values."""
    data = np.asarray(data, float)
    p = len(observed)
    m = polychoric_moments(data)
    n, R, pairs = m["n"], m["R"], m["pairs"]
    r = np.array([R[i, j] for i, j in pairs])
    G = m["gamma"][m["n_tau"]:, m["n_tau"]:]
    w = 1 / np.diag(G)

    # residual variances are not parameters: each latent response has variance 1
    spec = _sem_spec(ins, observed)
    obs = set(spec["obs_idx"])
    keep = [k for k, (typ, i, j) in enumerate(spec["free"]) if not (typ == "O" and i == j and i in obs)]
    spec["free"] = [spec["free"][k] for k in keep]
    spec["free_rows"] = [spec["free_rows"][k] for k in keep]
    for i in obs:
        spec["O0"][i, i] = 0
    model = _MLSEM(spec, np.zeros((2, p)), meanstructure=False)
    low = [k for k, (a, b) in enumerate(model.pairs) if a != b]

    def moments(th):
        return model.moments(th)[1][model._ii, model._jj][low]

    def delta(th):
        return model.delta(th)[low]
    order = {pr: k for k, pr in enumerate(pairs)}
    perm = [order[model.pairs[k]] for k in low]
    r, w, G = r[perm], w[perm], G[np.ix_(perm, perm)]

    start = np.array([float(ins.iloc[k]["Estimate"]) for k in spec["free_rows"]])
    q, df = len(start), len(r) - len(start)
    if df < 0:
        raise ValueError(f"The model has more parameters ({q}) than there are correlations ({len(r)}); it is not identified.")
    sw = np.sqrt(w)
    res = least_squares(lambda th: sw * (moments(th) - r), start, jac=lambda th: sw[:, None] * delta(th),
                        method="lm" if df >= 0 else "trf", xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=5000)
    th = res.x
    D = delta(th)
    WD = w[:, None] * D
    bread = np.linalg.inv(D.T @ WD)
    vcov = bread @ WD.T @ G @ WD @ bread / (n - 1)
    se = np.sqrt(np.diag(vcov))
    resid = r - moments(th)
    T = float((n - 1) * np.sum(w * resid ** 2))
    Tb = float((n - 1) * np.sum(w * r ** 2))
    dfb = len(r)
    U = np.diag(w) - WD @ bread @ WD.T
    chi = stats.chi2.sf
    fit = {"N": n, "npar": q + m["n_tau"], "df": df, "chisq": T, "pvalue": float(chi(T, df)) if df else np.nan,
           "baseline_chisq": Tb, "baseline_df": dfb, "srmr": float(np.sqrt(np.sum(resid ** 2) / (dfb + p))),
           "gmax": float(np.max(np.abs(res.grad))) / max(1.0, np.sum(w))}
    Ts, scale, shift = _scaled_shifted(T, U, G, df) if df else (0.0, np.nan, 0.0)
    Tbs, bscale, _ = _scaled_shifted(Tb, np.diag(w), G, dfb)
    fit.update(chisq_scaled=Ts, pvalue_scaled=float(chi(Ts, df)) if df else np.nan, scaling_factor=scale, shift=shift,
               baseline_chisq_scaled=Tbs, baseline_scaling_factor=bscale)
    for end, x, xb in (("", T, Tb), ("_scaled", Ts, Tbs)):
        fit["cfi" + end], fit["tli" + end] = _sem_fit_cfi_tli(x, df, xb, dfb)
        fit["rmsea" + end] = _sem_rmsea(x, df, n - 1)
        fit["rmsea_ci_lower" + end], fit["rmsea_ci_upper" + end] = _sem_rmsea_ci(x, df, n - 1)

    table = ins.copy().reset_index(drop=True)
    for c, k in enumerate(spec["free_rows"]):
        z = th[c] / se[c]
        table.loc[k, ["Estimate", "Std. Err", "z-value", "p-value"]] = [th[c], se[c], z, 2 * stats.norm.sf(abs(z))]
    implied = model.moments(th)[1]
    for k, row in table.iterrows():                                # residual variance = 1 - explained variance
        if row["op"] == "~~" and row["lval"] == row["rval"] and row["lval"] in observed:
            a = list(observed).index(row["lval"])
            table.loc[k, ["Estimate", "Std. Err", "z-value", "p-value"]] = [1 - implied[a, a], np.nan, np.nan, np.nan]
    Sigma = implied.copy()
    np.fill_diagonal(Sigma, 1.0)
    tau_se = np.sqrt(np.diag(m["gamma"])[:m["n_tau"]] / (n - 1))
    rows, at = [], 0
    for v, t in zip(observed, m["thresholds"]):
        for c, value in enumerate(t):
            rows.append({"item": v, "threshold": c + 1, "estimate": float(value), "se": float(tau_se[at])})
            at += 1
    return {"table": table, "fit": fit, "R": R, "Sigma": Sigma, "thresholds": rows, "levels": m["levels"]}
