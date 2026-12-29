"""Linear mixed-effects models with one grouping factor, equivalent to R's lme4 (estimates) and lmerTest (Satterthwaite tests).

The deviance is profiled as in Bates et al. (2015): the random-effects covariance is sigma^2 * L L', and only the elements theta
of the lower-triangular L are optimised."""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize


class _Model:
    def __init__(self, y, X, Z, groups, reml):
        self.n, self.p = X.shape
        self.q, self.reml = Z.shape[1], reml
        codes, self.levels = pd.factorize(groups)
        self.k = len(self.levels)
        self.scale = np.sqrt(np.mean(Z ** 2, axis=0))               # keeps theta near 1 whatever the unit of a slope
        Zs = Z / self.scale

        def crossed(M):
            out = np.zeros((self.k,) + (self.q, M.shape[1]))
            np.add.at(out, codes, Zs[:, :, None] * M[:, None, :])
            return out
        self.ZZ, self.ZX, self.Zy = crossed(Zs), crossed(X), crossed(y[:, None])
        self.XX, self.Xy, self.yy = X.T @ X, X.T @ y, float(y @ y)
        self.tril = np.tril_indices(self.q)
        self.codes, self.Zs, self.X, self.y = codes, Zs, X, y

    def factor(self, theta):
        L = np.zeros((self.q, self.q))
        L[self.tril] = theta
        return L

    def solve(self, theta):
        """Everything that depends on theta alone: log determinants, beta, penalised residual sum of squares."""
        L = self.factor(theta)
        M = L.T @ self.ZZ @ L + np.eye(self.q)
        C = np.linalg.cholesky(M)
        RZX = np.linalg.solve(C, L.T @ self.ZX)
        cu = np.linalg.solve(C, L.T @ self.Zy)[..., 0]
        XVX = self.XX - np.einsum("gij,gik->jk", RZX, RZX)
        rhs = self.Xy - np.einsum("gij,gi->j", RZX, cu)
        R = np.linalg.cholesky(XVX)
        beta = np.linalg.solve(XVX, rhs)
        rss = self.yy - float(np.sum(cu ** 2)) - float(beta @ rhs)
        log_z = 2 * float(np.sum(np.log(np.diagonal(C, axis1=1, axis2=2))))
        return log_z, 2 * float(np.sum(np.log(np.diag(R)))), beta, rss, XVX, L, C, cu, RZX

    def deviance(self, theta, sigma=None):
        log_z, log_x, _b, rss = self.solve(theta)[:4]
        d = self.n - self.p if self.reml else self.n
        s2 = rss / d if sigma is None else sigma ** 2
        return log_z + (log_x if self.reml else 0.0) + d * np.log(2 * np.pi * s2) + rss / s2

    def fit(self):
        if self.q == 0:
            return np.zeros(0)
        start = np.eye(self.q)[self.tril]
        bounds = [(0, None) if a == b else (None, None) for a, b in zip(*self.tril)]
        best = None
        for factor in (1.0, 0.3, 2.0):
            r = minimize(self.deviance, start * factor, method="L-BFGS-B", bounds=bounds, options={"ftol": 1e-15, "gtol": 1e-9, "maxiter": 2000})
            if best is None or r.fun < best.fun:
                best = r
        theta = best.x
        for _ in range(3):                                            # differences of the deviance limit L-BFGS-B; refine
            r = minimize(lambda t: self.deviance(np.where([b[0] == 0 for b in bounds], np.abs(t), t)), theta,
                         method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-12, "maxiter": 4000,
                                                        "initial_simplex": np.vstack([theta] + [theta + 1e-3 * e for e in np.eye(len(theta))])})
            theta = np.where([b[0] == 0 for b in bounds], np.abs(r.x), r.x)
        return theta

    def covariance(self, theta, sigma):
        return sigma ** 2 * np.linalg.inv(self.solve(theta)[4])


def _gradient(f, x):
    """Central differences with one Richardson step; f may return an array."""
    out = []
    for i in range(len(x)):
        h = 1e-3 * max(abs(x[i]), 0.1)
        e = np.zeros(len(x))
        e[i] = h
        d1 = (f(x + e) - f(x - e)) / (2 * h)
        d2 = (f(x + e / 2) - f(x - e / 2)) / h
        out.append((4 * d2 - d1) / 3)
    return np.array(out)


def fit_lmm(y, X, Z, groups, names, random_names, reml=True, terms=None):
    """Fit y = X b + Z u + e with u varying over `groups`.

    terms: {name: contrast matrix on b} for joint (Type III) F tests. Returns a dict with tables ready to report."""
    y, X, Z = np.asarray(y, float), np.asarray(X, float), np.asarray(Z, float)
    if np.linalg.matrix_rank(X) < X.shape[1]:
        raise ValueError("The fixed effects are linearly dependent. Remove a predictor that repeats the information in the others.")
    m = _Model(y, X, Z, groups, reml)
    if m.k < 2:
        raise ValueError("The grouping variable needs at least two groups.")
    if m.k * m.q >= m.n:
        raise ValueError(f"There are {m.k * m.q} random effects for {m.n} observations. The random effects cannot be told apart "
                         "from the residuals: use fewer random slopes, or a grouping variable with several rows per group.")
    theta = m.fit()
    _lz, _lx, beta, rss, _XVX, L, C, cu, RZX = m.solve(theta)
    dof = m.n - m.p if reml else m.n
    sigma = float(np.sqrt(rss / dof))
    V = m.covariance(theta, sigma)
    par = np.append(theta, sigma)
    joint = lambda v: m.deviance(v[:-1], v[-1])
    H = _gradient(lambda v: _gradient(joint, v), par)
    val, vec = np.linalg.eigh((H + H.T) / 2)
    ok = val > 1e-8 * max(val.max(), 1)
    A = 2 * (vec[:, ok] / val[ok]) @ vec[:, ok].T
    dV = _gradient(lambda v: m.covariance(v[:-1], v[-1]), par)

    def df_of(c):
        g = np.array([c @ d @ c for d in dV])
        return float(2 * (c @ V @ c) ** 2 / (g @ A @ g))

    coef = []
    for i, name in enumerate(names):
        e = np.eye(m.p)[i]
        se, df = float(np.sqrt(V[i, i])), df_of(e)
        t = beta[i] / se
        half = stats.t.ppf(0.975, df) * se
        coef.append({"term": name, "estimate": float(beta[i]), "se": se, "df": df, "t": float(t), "p": float(2 * stats.t.sf(abs(t), df)),
                     "lower": float(beta[i] - half), "upper": float(beta[i] + half)})
    tests = []
    for name, K in (terms or {}).items():
        val, vec = np.linalg.eigh(K @ V @ K.T)
        rank = int(np.sum(val > 1e-10 * val.max()))
        val, vec = val[-rank:], vec[:, -rank:]
        rows = vec.T @ K
        F = float(np.mean((rows @ beta) ** 2 / val))
        nu = np.array([df_of(r) for r in rows])
        if rank == 1:
            ddf = nu[0]
        elif np.all(np.abs(nu - nu[0]) < 1e-8):
            ddf = nu.mean()
        else:                                                       # Fai and Cornelius (1996)
            E = np.sum(nu[nu > 2] / (nu[nu > 2] - 2))
            ddf = 2 * E / (E - rank) if E > rank else 0.0
        tests.append({"term": name, "F": F, "df1": rank, "df2": float(ddf), "p": float(stats.f.sf(F, rank, ddf)) if ddf > 0 else np.nan})

    unscale = L / m.scale[:, None]
    G = sigma ** 2 * unscale @ unscale.T
    sd = np.sqrt(np.diag(G))
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = G / np.outer(sd, sd)
    dev = m.deviance(theta)
    npar = m.p + len(theta) + 1
    fixed_var = float(np.var(X @ beta, ddof=1))
    random_var = float(np.mean(np.einsum("ij,jk,ik->i", Z, G, Z)))
    total = fixed_var + random_var + sigma ** 2
    b_scaled = np.linalg.solve(np.swapaxes(C, 1, 2), (cu - np.einsum("gij,j->gi", RZX, beta))[..., None])[..., 0]
    u = b_scaled @ unscale.T
    fitted = X @ beta + np.einsum("ij,ij->i", Z, u[m.codes])
    plain = _Model(y, X, np.zeros((m.n, 1)) + 1.0, np.asarray(groups), reml)
    dev0 = plain.deviance(np.zeros(1))
    return {"coef": coef, "tests": tests, "G": G, "sd": sd, "corr": corr, "sigma": sigma, "random_names": list(random_names),
            "loglik": -dev / 2, "aic": dev + 2 * npar, "bic": dev + npar * np.log(m.n), "npar": npar, "n": m.n, "groups": m.k,
            "sizes": np.bincount(m.codes), "icc": float(G[0, 0] / (G[0, 0] + sigma ** 2)) if m.q == 1 else None,
            "r2_marginal": fixed_var / total, "r2_conditional": (fixed_var + random_var) / total, "random_lrt": max(dev0 - dev, 0.0),
            "random_df": len(theta), "singular": bool(np.min(np.linalg.eigvalsh(L @ L.T)) < 1e-8), "levels": list(m.levels), "ranef": u,
            "fitted": fitted, "residuals": y - fitted, "reml": reml}
