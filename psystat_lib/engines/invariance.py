"""Multi-group CFA and measurement invariance with ML, MLR or FIML, equivalent to lavaan's cfa(..., group = , group.equal = )."""
import numpy as np
from scipy import stats
from scipy.optimize import minimize

from psystat_lib.engines.sem import _MLSEM, _sem_fit_cfi_tli, _sem_num_jac, _sem_rmsea, _sem_rmsea_ci, _sem_spec, _sem_srmr

LEVELS = ["configural", "metric", "scalar", "strict"]
EQUAL = {"configural": "nothing", "metric": "loadings", "scalar": "loadings and intercepts",
         "strict": "loadings, intercepts and residual variances"}


class _Groups:
    """The models of all groups, tied together by equality constraints: theta_g = theta[index_g], with fixed values where
    the index is -1."""

    def __init__(self, ins, observed, data, level):
        self.level = LEVELS.index(level)
        self.models, self.index, keys = [], [], {}
        for g, X in enumerate(data):
            spec = _sem_spec(ins, observed)
            obs = set(spec["obs_idx"])
            latent = [i for i in range(len(spec["names"])) if i not in obs]
            spec["alpha_idx"] = list(spec["obs_idx"]) + latent
            spec["row_of"] = list(spec["free_rows"])
            index = []
            for typ, i, j in spec["free"]:
                shared = (typ == "A" and self.level >= 1) or (typ == "O" and i == j and i in obs and self.level >= 3)
                index.append(keys.setdefault((typ, i, j, 0 if shared else g), len(keys)))
            for i in spec["obs_idx"]:
                index.append(keys.setdefault(("intercept", i, 0, 0 if self.level >= 2 else g), len(keys)))
            for i in latent:                                 # latent means: 0 in the first group, free elsewhere from scalar on
                index.append(keys.setdefault(("mean", i, 0, g), len(keys)) if self.level >= 2 and g > 0 else -1)
            self.models.append(_MLSEM(spec, X, meanstructure=True))
            self.index.append(np.array(index))
        self.keys, self.q = keys, len(keys)
        self.N = sum(m.n for m in self.models)

    def local(self, th, g):
        idx = self.index[g]
        return np.where(idx >= 0, th[np.maximum(idx, 0)], 0.0)

    def pull(self, g, matrix):
        """Sum the columns of a group's derivative matrix that belong to the same shared parameter."""
        out = np.zeros((matrix.shape[0], self.q))
        for c, k in enumerate(self.index[g]):
            if k >= 0:
                out[:, k] += matrix[:, c]
        return out

    def loglik(self, th):
        return sum(m.loglik(self.local(th, g)) for g, m in enumerate(self.models))

    def grad(self, th):
        return sum(self.pull(g, m.grad(self.local(th, g))[None, :])[0] for g, m in enumerate(self.models))

    def start(self, ins):
        th = np.zeros(self.q)
        for (typ, i, j, _g), k in self.keys.items():
            spec = self.models[0].spec
            if typ in "AO":
                row = spec["row_of"][spec["free"].index((typ, i, j))]
                th[k] = float(ins.iloc[row]["Estimate"])
            elif typ == "intercept":
                th[k] = np.nanmean(self.models[_g].X[:, spec["obs_idx"].index(i)])
        return th

    def fit(self, th):
        def f(t):
            try:
                v = -self.loglik(t) / self.N
            except np.linalg.LinAlgError:
                return 1e12
            return v if np.isfinite(v) else 1e12

        def g(t):
            v = -self.grad(t) / self.N
            return v if np.all(np.isfinite(v)) else np.zeros_like(t)
        th = minimize(f, th, jac=g, method="BFGS", options={"gtol": 1e-7, "maxiter": 3000}).x
        for _ in range(30):                                      # Newton steps to full precision
            gr = g(th)
            if np.max(np.abs(gr)) < 1e-10:
                break
            H = _sem_num_jac(g, th)
            try:
                step = np.linalg.solve((H + H.T) / 2, gr)
            except np.linalg.LinAlgError:
                break
            size, f0 = 1.0, f(th)
            while size > 1e-5 and f(th - size * step) > f0 + 1e-14:
                size /= 2
            if size <= 1e-5:
                break
            th = th - size * step
        return th, float(np.max(np.abs(g(th))))


def _fit_level(ins, observed, data, level, robust, fiml, saturated, start=None):
    G = _Groups(ins, observed, data, level)
    N, n_groups, p = G.N, len(data), len(observed)
    th, gmax = G.fit(G.start(ins))
    ll0 = G.loglik(th)
    ll1 = sum(m.loglik_moments(mu, S) for m, (mu, S) in zip(G.models, saturated))
    T = max(2 * (ll1 - ll0), 0.0)
    pstar = n_groups * (p + p * (p + 1) // 2)
    df = pstar - G.q
    observed_info = robust or fiml

    base_ll, base_trace, base_q = 0.0, 0.0, 2 * p * n_groups
    E, B0 = np.zeros((G.q, G.q)), np.zeros((G.q, G.q))
    tr_h1, srmr = 0.0, 0.0
    for g, m in enumerate(G.models):
        local, w = G.local(th, g), m.n / N
        mu, Sig = m.moments(local)
        D = G.pull(g, m.delta(local))
        if not observed_info:
            E += w * D.T @ m.info_h1_expected(mu, Sig) @ D
        S0 = m.scores_h1(mu, Sig)
        B0 += D.T @ (S0.T @ S0) @ D / N
        h1mu, h1S = saturated[g]
        srmr += w * _sem_srmr(h1mu, h1S, mu, Sig, True)[0]
        var = np.nanvar(m.X, axis=0)
        bmu, bS = np.nanmean(m.X, axis=0), np.diag(var)
        base_ll += m.loglik_moments(bmu, bS)
        if robust:
            S1 = m.scores_h1(h1mu, h1S)
            A1 = m.info_h1_observed(h1mu, h1S) if observed_info else m.info_h1_expected(h1mu, h1S)
            tr = float(np.sum(S1.T @ S1 / m.n * np.linalg.inv(A1).T))
            tr_h1 += tr
            Db = np.zeros((m.d, 2 * p))
            Db[:p, :p] = np.eye(p)
            for a in range(p):
                Db[p + m.pidx[(a, a)], p + a] = 1
            Sb = m.scores_h1(bmu, bS) @ Db
            Ab = Db.T @ m.info_h1_observed(bmu, bS) @ Db
            base_trace += tr - float(np.sum(Sb.T @ Sb / m.n * np.linalg.inv(Ab).T))
    if observed_info:
        H = -_sem_num_jac(G.grad, th) / N
        E = (H + H.T) / 2
    Einv = np.linalg.inv(E)
    vcov = (Einv @ B0 @ Einv if robust else Einv) / N
    se = np.sqrt(np.clip(np.diag(vcov), 0, None))

    Tb, dfb = max(2 * (ll1 - base_ll), 0.0), pstar - base_q
    root = np.sqrt(n_groups)                                      # Steiger's (1998) RMSEA for several groups, as lavaan
    fit = {"level": level, "N": N, "npar": G.q, "df": df, "chisq": T, "pvalue": float(stats.chi2.sf(T, df)), "srmr": srmr,
           "logl": ll0, "aic": -2 * ll0 + 2 * G.q, "bic": -2 * ll0 + G.q * np.log(N), "gmax": gmax,
           "baseline_chisq": Tb, "baseline_df": dfb, "rmsea": _sem_rmsea(T, df, N) * root}
    fit["cfi"], fit["tli"] = _sem_fit_cfi_tli(T, df, Tb, dfb)
    fit["rmsea_ci_lower"], fit["rmsea_ci_upper"] = (v * root for v in _sem_rmsea_ci(T, df, N))
    if robust:
        trace = tr_h1 - float(np.sum(B0 * Einv.T))
        c, cb = trace / df, base_trace / dfb
        Ts, Tbs = T / c, Tb / cb
        fit.update(scaling_factor=c, chisq_scaled=Ts, pvalue_scaled=float(stats.chi2.sf(Ts, df)),
                   rmsea_scaled=_sem_rmsea(T, trace, N) * root)
        fit["cfi_scaled"], fit["tli_scaled"] = _sem_fit_cfi_tli(Ts, df, Tbs, dfb)
        fit["rmsea_ci_lower_scaled"], fit["rmsea_ci_upper_scaled"] = (v * root for v in _sem_rmsea_ci(T, trace, N))
    return {"fit": fit, "groups": G, "theta": th, "se": se}


def _parameters(result):
    """One row per parameter and group: op is '=~', '~~', '~1'."""
    G, rows = result["groups"], []
    for g, m in enumerate(G.models):
        spec, local = m.spec, G.local(result["theta"], g)
        names, latent = spec["names"], [i for i in range(len(spec["names"])) if i not in set(spec["obs_idx"])]
        A, O, M = m._AOM(local)
        sd = np.sqrt(np.clip(np.diag(M @ O @ M.T), 0, None))
        se = np.where(G.index[g] >= 0, result["se"][np.maximum(G.index[g], 0)], np.nan)
        position = {key: c for c, key in enumerate(spec["free"])}
        tied = [sum(np.any(ix == k) for ix in G.index) > 1 if k >= 0 else False for k in G.index[g]]

        def add(lhs, op, rhs, est, c, std):
            rows.append({"group": g, "lhs": lhs, "op": op, "rhs": rhs, "est": float(est), "se": float(se[c]) if c is not None else np.nan,
                         "std": float(std), "equal": bool(tied[c]) if c is not None else False})
        for f in latent:
            for i in spec["obs_idx"]:
                if A[i, f] != 0 or ("A", i, f) in position:
                    add(names[f], "=~", names[i], A[i, f], position.get(("A", i, f)), A[i, f] * sd[f] / sd[i])
        for i in range(len(names)):
            for j in range(i + 1):
                c = position.get(("O", i, j), position.get(("O", j, i)))
                if c is not None:
                    both = i in spec["obs_idx"] and j in spec["obs_idx"] and i != j
                    d = np.sqrt(O[i, i] * O[j, j]) if both else sd[i] * sd[j]
                    add(names[j], "~~", names[i], O[i, j], c, O[i, j] / d if d > 0 else np.nan)
        for k, i in enumerate(spec["alpha_idx"]):
            c = m.ns + k
            add(names[i], "~1", "", local[c], c if G.index[g][c] >= 0 else None, local[c] / sd[i] if sd[i] > 0 else np.nan)
    return rows


def compare(strict, loose, robust):
    """Likelihood-ratio test of two nested levels; scaled as in Satorra and Bentler (2001) for robust estimation."""
    ddf = strict["df"] - loose["df"]
    diff = strict["chisq"] - loose["chisq"]
    if robust:
        c = (strict["df"] * strict["scaling_factor"] - loose["df"] * loose["scaling_factor"]) / ddf
        if c <= 0:
            return np.nan, ddf, np.nan                           # the scaled difference is not defined
        diff /= c
    return float(diff), ddf, float(stats.chi2.sf(diff, ddf))


def fit_invariance(ins, observed, data, estimator="ML", fiml=False, levels=LEVELS):
    """Fit the levels of measurement invariance.

    ins: semopy parameter table with start values; data: one array per group with the columns of `observed`.
    Returns one dict per level with fit, parameters and the test against the level before."""
    robust = estimator.upper() == "MLR"
    spec = _sem_spec(ins, observed)
    saturated = [_MLSEM(spec, X, meanstructure=True).saturated() for X in data]
    out = []
    for level in levels:
        res = _fit_level(ins, observed, data, level, robust, fiml, saturated)
        item = {"level": level, "fit": res["fit"], "parameters": _parameters(res)}
        if out:
            item["test"] = compare(res["fit"], out[-1]["fit"], robust)
        out.append(item)
    return out
