"""ML, MLR and FIML estimation for CFA, SEM and growth curves, equivalent to lavaan."""
import numpy as np
import pandas as pd


# CFA: raw-metric standardisation (model-implied, lavaan-style) and MLR
#      (Huber-White sandwich SE + Satorra-Bentler scaled chi-square and fit indices)
# Both work from the parameter table returned by semopy (RAM representation):
#   y = A y + e,  Cov(e) = O   =>   Sigma_all = (I - A)^-1 O (I - A)^-T
def _cfa_ram_setup(ins, observed):
    """Rebuild the RAM matrices A (paths/loadings) and O (variances/covariances) from semopy's table."""
    names = list(observed)
    for _, r in ins.iterrows():
        if r['op'] in ('~', '~~'):
            for v in (r['lval'], r['rval']):
                if v not in names:
                    names.append(v)
    idx = {v: i for i, v in enumerate(names)}
    V = len(names)
    A = np.zeros((V, V))
    O = np.zeros((V, V))
    se = pd.to_numeric(ins['Std. Err'], errors='coerce').to_numpy(dtype=float)
    specs = []                      # (row position, 'A'|'O', i, j, is_free)
    for k in range(len(ins)):
        r = ins.iloc[k]
        i, j = idx.get(r['lval']), idx.get(r['rval'])
        if r['op'] == '~':
            A[i, j] = float(r['Estimate'])
            specs.append((k, 'A', i, j, bool(np.isfinite(se[k]))))
        elif r['op'] == '~~':
            O[i, j] = O[j, i] = float(r['Estimate'])
            specs.append((k, 'O', i, j, bool(np.isfinite(se[k]))))
    return names, idx, A, O, specs


def _cfa_sigma_all(A, O):
    M = np.linalg.inv(np.eye(A.shape[0]) - A)
    S = M @ O @ M.T
    return (S + S.T) / 2.0


# LAVAAN-EQUIVALENT ML / MLR / FIML ENGINE
#   Own estimation layer for CFA (semopy is used only to parse the model syntax and for start values).
#   Mirrors lavaan 0.6-x:  ML, MLR (Huber-White sandwich + Yuan-Bentler "Mplus variant" scaled test),
#   FIML for incomplete data, observed information (Hessian), robust CFI / TLI / RMSEA (incl. the
#   FIML-corrected versions of Zhang & Savalei), SRMR, log-likelihood, AIC, BIC and sample-size adjusted BIC.
_SEM_LOG2PI = float(np.log(2.0 * np.pi))
_SEM_DUP_CACHE = {}


def _sem_pairs(p):
    """Lower-triangle index pairs (i >= j), column-major (the vech order used everywhere below)."""
    return [(i, j) for j in range(p) for i in range(j, p)]


def _sem_dup(k):
    """Duplication matrix D (k^2 x k(k+1)/2): vec(S) = D vech(S) for symmetric S."""
    if k in _SEM_DUP_CACHE:
        return _SEM_DUP_CACHE[k]
    pr = _sem_pairs(k)
    D = np.zeros((k * k, len(pr)))
    for c, (i, j) in enumerate(pr):
        D[i + j * k, c] = 1.0
        D[j + i * k, c] = 1.0
    _SEM_DUP_CACHE[k] = D
    return D


def _sem_num_jac(fun, x, rel=1e-6):
    """Central-difference Jacobian of a vector function."""
    x = np.asarray(x, dtype=float)
    f0 = np.atleast_1d(fun(x))
    J = np.zeros((f0.size, x.size))
    for c in range(x.size):
        h = rel * max(1.0, abs(x[c]))
        xp, xm = x.copy(), x.copy()
        xp[c] += h
        xm[c] -= h
        J[:, c] = (np.atleast_1d(fun(xp)) - np.atleast_1d(fun(xm))) / (2.0 * h)
    return J


def _sem_augment_exo(ins, observed, X):
    """lavaan fixed.x = FALSE: observed exogenous variables (regression predictors that are never outcomes or indicators) get FREE
    variances and covariances.  semopy omits these from its parameter table (it fixes them to the sample values), so they are added
    here with the sample values as start values.  Returns the augmented table (a copy)."""
    ins = ins.copy().reset_index(drop=True)
    reg = ins[ins['op'] == '~']
    outcomes = set(reg['lval'])
    preds = set(reg['rval'])
    obs = list(observed)
    exo = [v for v in obs if v in preds and v not in outcomes]
    if not exo:
        return ins
    Xd = pd.DataFrame(np.asarray(X, dtype=float), columns=obs)
    have = set()
    for _, r in ins[ins['op'] == '~~'].iterrows():
        have.add((r['lval'], r['rval']))
        have.add((r['rval'], r['lval']))
    rows = []
    for i, a in enumerate(exo):
        if (a, a) not in have:
            rows.append({'lval': a, 'op': '~~', 'rval': a, 'Estimate': float(Xd[a].var(ddof=0)), 'Std. Err': 1.0, 'z-value': np.nan, 'p-value': np.nan})
        for b in exo[i + 1:]:
            if (a, b) not in have:
                cov = float(Xd[[a, b]].dropna().cov(ddof=0).iloc[0, 1])
                rows.append({'lval': a, 'op': '~~', 'rval': b, 'Estimate': cov, 'Std. Err': 1.0, 'z-value': np.nan, 'p-value': np.nan})
    if rows:
        ins = pd.concat([ins, pd.DataFrame(rows)], ignore_index=True)
    return ins


def _sem_spec(ins, observed, latent_means=False):
    """Model structure from semopy's parameter table: RAM matrices + list of free parameters.

    A parameter is free when semopy reports a finite standard error for it (fixed values show '-')."""
    names, idx, A0, O0, specs = _cfa_ram_setup(ins, observed)
    free = [(typ, i, j) for (_k, typ, i, j, fr) in specs if fr]
    free_rows = [k for (k, _typ, _i, _j, fr) in specs if fr]
    obs_idx = [idx[v] for v in observed]
    # free intercepts: the observed variables (CFA) or, for growth models, the latent variables (observed intercepts fixed at 0)
    alpha_idx = [i for i, nm in enumerate(names) if nm not in set(observed)] if latent_means else list(obs_idx)
    return {'names': names, 'idx': idx, 'A0': A0, 'O0': O0, 'free': free, 'free_rows': free_rows,
            'obs_idx': obs_idx, 'observed': list(observed), 'alpha_idx': alpha_idx}


def _sem_baseline_spec(observed):
    """Independence model: p free variances (+ p free intercepts added by the engine), no covariances."""
    p = len(observed)
    names = list(observed)
    return {'names': names, 'idx': {v: i for i, v in enumerate(names)}, 'A0': np.zeros((p, p)),
            'O0': np.zeros((p, p)), 'free': [('O', i, i) for i in range(p)], 'free_rows': list(range(p)),
            'obs_idx': list(range(p)), 'observed': names, 'alpha_idx': list(range(p))}


class _MLSEM:
    """Multivariate-normal (FIML) likelihood of a RAM model, with analytic gradient and Jacobian."""

    def __init__(self, spec, X, meanstructure=True):
        self.spec = spec
        X = np.asarray(X, dtype=float)
        self.X = X
        self.n, self.p = X.shape
        miss = np.isnan(X)
        self.complete = not miss.any()
        self.ms = bool(meanstructure) or not self.complete      # incomplete data always needs the mean structure
        groups = {}
        for r in range(self.n):
            groups.setdefault(tuple(np.flatnonzero(~miss[r])), []).append(r)
        self.patterns = []
        for key, rows in groups.items():
            o = np.array(key, dtype=int)
            if o.size == 0:
                continue
            rows = np.array(rows, dtype=int)
            Xo = X[np.ix_(rows, o)]
            m = Xo.mean(axis=0)
            Z = Xo - m
            self.patterns.append({'o': o, 'rows': rows, 'n': len(rows), 'm': m, 'S': Z.T @ Z / len(rows), 'Xo': Xo})
        self.pairs = _sem_pairs(self.p)
        self.pstar = len(self.pairs)
        self.pidx = {pr: k for k, pr in enumerate(self.pairs)}
        self.ns = len(spec['free'])
        self.na = len(spec['alpha_idx']) if self.ms else 0
        self.q = self.ns + self.na
        self.d = (self.p if self.ms else 0) + self.pstar            # dimension of the saturated (h1) parameter space
        self._ii = np.array([a for a, _ in self.pairs])
        self._jj = np.array([b for _, b in self.pairs])
        self.xbar = np.nanmean(X, axis=0)

    # ── model-implied moments ───────────────────────────────────────────────────
    def _AOM(self, th):
        sp = self.spec
        A, O = sp['A0'].copy(), sp['O0'].copy()
        for val, (typ, i, j) in zip(th[:self.ns], sp['free']):
            if typ == 'A':
                A[i, j] = val
            else:
                O[i, j] = O[j, i] = val
        M = np.linalg.inv(np.eye(A.shape[0]) - A)
        return A, O, M

    def moments(self, th):
        sp = self.spec
        A, O, M = self._AOM(th)
        Sf = M @ O @ M.T
        oi = sp['obs_idx']
        Sig = Sf[np.ix_(oi, oi)]
        Sig = (Sig + Sig.T) / 2.0
        mu = None
        if self.ms:
            alpha = np.zeros(A.shape[0])
            alpha[sp['alpha_idx']] = th[self.ns:]
            mu = (M @ alpha)[oi]
        return mu, Sig

    def delta(self, th):
        """Jacobian of the h1-space moment vector [mu ; vech(Sigma)] (mu only with a mean structure)."""
        sp = self.spec
        A, O, M = self._AOM(th)
        oi = sp['obs_idx']
        nall = A.shape[0]
        alpha = np.zeros(nall)
        if self.ms:
            alpha[sp['alpha_idx']] = th[self.ns:]
        muf = M @ alpha
        off = self.p if self.ms else 0
        Dm = np.zeros((self.d, self.q))
        MO = M @ O
        for c, (typ, i, j) in enumerate(sp['free']):
            if typ == 'A':
                D = np.outer(M[:, i], M[j, :])
                dS = D @ MO.T
                dS = dS + dS.T
                if self.ms:
                    Dm[:self.p, c] = (M[:, i] * muf[j])[oi]
            else:
                if i == j:
                    dS = np.outer(M[:, i], M[:, i])
                else:
                    dS = np.outer(M[:, i], M[:, j]) + np.outer(M[:, j], M[:, i])
            dSo = dS[np.ix_(oi, oi)]
            Dm[off:, c] = dSo[self._ii, self._jj]
        if self.ms:
            for r, ai in enumerate(sp['alpha_idx']):
                Dm[:self.p, self.ns + r] = M[oi, ai]
        return Dm

    # ── likelihood pieces in the saturated (h1) parameter space ────────────────
    def _chol_inv(self, S):
        try:
            L = np.linalg.cholesky(S)
        except np.linalg.LinAlgError:
            return None, None
        Li = np.linalg.inv(L)
        return Li.T @ Li, 2.0 * np.log(np.diag(L)).sum()

    def loglik_moments(self, mu, Sig):
        ll = 0.0
        for g in self.patterns:
            o = g['o']
            Sinv, ld = self._chol_inv(Sig[np.ix_(o, o)])
            if Sinv is None:
                return -np.inf
            mo = g['m'] if mu is None else mu[o]
            dd = g['m'] - mo
            W = g['S'] + np.outer(dd, dd)
            ll += -0.5 * g['n'] * (o.size * _SEM_LOG2PI + ld + np.sum(Sinv * W))
        return float(ll)

    def grad_h1(self, mu, Sig):
        """Gradient of the TOTAL log-likelihood w.r.t. [mu ; vech(Sigma)] (unconstrained, off-diagonals weighted 2)."""
        gm = np.zeros(self.p)
        G = np.zeros((self.p, self.p))
        for g in self.patterns:
            o = g['o']
            Sinv, _ = self._chol_inv(Sig[np.ix_(o, o)])
            if Sinv is None:
                return None
            mo = g['m'] if mu is None else mu[o]
            dd = g['m'] - mo
            W = g['S'] + np.outer(dd, dd)
            gm[o] += g['n'] * (Sinv @ dd)
            G[np.ix_(o, o)] += 0.5 * g['n'] * (Sinv @ W @ Sinv - Sinv)
        gs = G[self._ii, self._jj] * np.where(self._ii == self._jj, 1.0, 2.0)
        return np.concatenate([gm, gs]) if self.ms else gs

    def loglik(self, th):
        mu, Sig = self.moments(th)
        return self.loglik_moments(mu, Sig)

    def grad(self, th):
        mu, Sig = self.moments(th)
        g1 = self.grad_h1(mu, Sig)
        if g1 is None:
            return np.full(self.q, np.nan)
        return self.delta(th).T @ g1

    # ── saturated model ────────────────────────────────────────────────────────
    def saturated(self):
        """ML estimates of the unrestricted mean vector and covariance matrix (EM + Newton polish for incomplete data)."""
        p, N = self.p, self.n
        if self.complete:
            Z = self.X - self.xbar
            return self.xbar.copy(), Z.T @ Z / N
        mu = self.xbar.copy()
        var = np.nanvar(self.X, axis=0)
        Sig = np.diag(np.where(var > 0, var, 1.0))
        ll_old = -np.inf
        for _ in range(20000):
            T1 = np.zeros(p)
            T2 = np.zeros((p, p))
            for g in self.patterns:
                o = g['o']
                m = np.setdiff1d(np.arange(p), o)
                Xh = np.zeros((g['n'], p))
                Xh[:, o] = g['Xo']
                C = np.zeros((p, p))
                if m.size:
                    Soo = Sig[np.ix_(o, o)]
                    Smo = Sig[np.ix_(m, o)]
                    Bm = Smo @ np.linalg.inv(Soo)
                    Xh[:, m] = mu[m] + (g['Xo'] - mu[o]) @ Bm.T
                    C[np.ix_(m, m)] = Sig[np.ix_(m, m)] - Bm @ Smo.T
                T1 += Xh.sum(axis=0)
                T2 += Xh.T @ Xh + g['n'] * C
            mu = T1 / N
            Sig = T2 / N - np.outer(mu, mu)
            Sig = (Sig + Sig.T) / 2.0
            ll = self.loglik_moments(mu, Sig)
            if abs(ll - ll_old) < 1e-12:
                break
            ll_old = ll
        # Newton polish on the saturated parameters (makes the H1 solution as exact as lavaan's)
        pr = self.pairs

        def unpack(eta):
            m_ = eta[:p]
            S_ = np.zeros((p, p))
            S_[self._ii, self._jj] = eta[p:]
            S_[self._jj, self._ii] = eta[p:]
            return m_, S_

        eta = np.concatenate([mu, Sig[self._ii, self._jj]])
        saved = self.ms
        self.ms = True
        try:
            gfun = lambda e: self.grad_h1(*unpack(e))
            for _ in range(8):
                gr = gfun(eta)
                if gr is None or np.max(np.abs(gr)) / N < 1e-11:
                    break
                H = -_sem_num_jac(gfun, eta)
                H = (H + H.T) / 2.0
                try:
                    step = np.linalg.solve(H, gr)
                except np.linalg.LinAlgError:
                    break
                ll0 = self.loglik_moments(*unpack(eta))
                t, ok = 1.0, False
                while t > 1e-4:
                    e2 = eta + t * step
                    ll1 = self.loglik_moments(*unpack(e2))
                    if np.isfinite(ll1) and ll1 >= ll0 - 1e-12:
                        ok = True
                        break
                    t /= 2.0
                if not ok:
                    break
                eta = e2
        finally:
            self.ms = saved
        mu, Sig = unpack(eta)
        return mu, Sig

    # ── information matrices and casewise scores ───────────────────────────────
    def scores_h1(self, mu, Sig):
        """Casewise scores (n x d) of the log-likelihood w.r.t. the saturated parameters at (mu, Sig)."""
        S = np.zeros((self.n, self.d))
        off = self.p if self.ms else 0
        mu_use = self.xbar if mu is None else mu
        for g in self.patterns:
            o, rows = g['o'], g['rows']
            Sinv, _ = self._chol_inv(Sig[np.ix_(o, o)])
            U = (g['Xo'] - mu_use[o]) @ Sinv
            if self.ms:
                S[np.ix_(rows, o)] = U
            for ia in range(o.size):
                for ib in range(ia + 1):
                    val = 0.5 * (U[:, ia] * U[:, ib] - Sinv[ia, ib])
                    S[rows, off + self.pidx[(o[ia], o[ib])]] = val * (1.0 if ia == ib else 2.0)
        return S

    def info_h1_expected(self, mu, Sig):
        """Expected information of the saturated model (per observation), pattern-weighted for incomplete data."""
        A1 = np.zeros((self.d, self.d))
        off = self.p if self.ms else 0
        for g in self.patterns:
            o = g['o']
            w = g['n'] / self.n
            Sinv, _ = self._chol_inv(Sig[np.ix_(o, o)])
            if self.ms:
                A1[np.ix_(o, o)] += w * Sinv
            Dk = _sem_dup(o.size)
            Ic = 0.5 * Dk.T @ np.kron(Sinv, Sinv) @ Dk
            prk = _sem_pairs(o.size)
            gi = np.array([off + self.pidx[(o[a], o[b])] for a, b in prk])
            A1[np.ix_(gi, gi)] += w * Ic
        return A1

    def info_h1_observed(self, mu, Sig):
        """Observed information of the saturated model at (mu, Sig): -(1/N) d(gradient)/d(eta)."""
        p = self.p

        def unpack(eta):
            m_ = eta[:p] if self.ms else None
            S_ = np.zeros((p, p))
            off = p if self.ms else 0
            S_[self._ii, self._jj] = eta[off:]
            S_[self._jj, self._ii] = eta[off:]
            return m_, S_

        eta = np.concatenate([mu, Sig[self._ii, self._jj]]) if self.ms else Sig[self._ii, self._jj]
        H = -_sem_num_jac(lambda e: self.grad_h1(*unpack(e)), eta) / self.n
        return (H + H.T) / 2.0

    def info_obs(self, th):
        """Observed information (Hessian of -loglik / N) at th."""
        H = -_sem_num_jac(self.grad, th) / self.n
        return (H + H.T) / 2.0

    def info_exp(self, th):
        mu, Sig = self.moments(th)
        A1 = self.info_h1_expected(mu, Sig)
        Dm = self.delta(th)
        return Dm.T @ A1 @ Dm

    # ── maximum likelihood estimation ──────────────────────────────────────────
    def fit(self, th0, maxit=60):
        from scipy.optimize import minimize
        N = self.n

        def f(th):
            try:
                v = -self.loglik(th) / N
            except Exception:
                return 1e12
            return v if np.isfinite(v) else 1e12

        def g(th):
            try:
                v = -self.grad(th) / N
            except Exception:
                return np.zeros_like(th)
            return v if np.all(np.isfinite(v)) else np.zeros_like(th)

        th = np.asarray(th0, dtype=float).copy()
        try:
            res = minimize(f, th, jac=g, method='BFGS', options={'gtol': 1e-8, 'maxiter': 3000})
            if np.isfinite(res.fun) and res.fun < f(th):
                th = res.x
        except Exception:
            pass
        for _ in range(maxit):                                   # Newton polish with the observed information
            gr = g(th)
            if np.max(np.abs(gr)) < 1e-10:
                break
            H = _sem_num_jac(g, th)
            H = (H + H.T) / 2.0
            try:
                step = np.linalg.solve(H, gr)
            except np.linalg.LinAlgError:
                break
            f0 = f(th)
            t, ok = 1.0, False
            while t > 1e-5:
                if f(th - t * step) <= f0 + 1e-14:
                    ok = True
                    break
                t /= 2.0
            if not ok:
                break
            th = th - t * step
        return th, float(np.max(np.abs(g(th))))


def _sem_yb_parts(model, th, h1mu, h1Sig, information):
    """Pieces of the Yuan-Bentler (Mplus variant) scaled test and of the sandwich covariance (lavaan algorithm)."""
    N = model.n
    mu, Sig = model.moments(th)
    Dm = model.delta(th)
    E = model.info_obs(th) if information == 'observed' else model.info_exp(th)
    Einv = np.linalg.inv(E)
    S0 = model.scores_h1(mu, Sig)                       # structured scores (model-implied moments)
    B0 = Dm.T @ (S0.T @ S0 / N) @ Dm
    S1 = model.scores_h1(h1mu if model.ms else None, h1Sig)   # unstructured scores (saturated estimates)
    B1 = S1.T @ S1 / N
    # lavaan: h1 information of the same type as the model information (observed -> observed h1 Hessian)
    A1 = model.info_h1_observed(h1mu, h1Sig) if information == 'observed' else model.info_h1_expected(h1mu, h1Sig)
    tr_h1 = float(np.sum(B1 * np.linalg.inv(A1).T))
    tr_h0 = float(np.sum(B0 * Einv.T))
    return {'E': E, 'Einv': Einv, 'B0': B0, 'Delta': Dm, 'trace': tr_h1 - tr_h0, 'tr_h1': tr_h1, 'tr_h0': tr_h0,
            'vcov_sandwich': Einv @ B0 @ Einv / N, 'vcov_model': Einv / N}


def _sem_rmsea_ci(X2, df, N, c_hat=1.0, level=0.90):
    from scipy import stats as _st
    from scipy.optimize import brentq
    if not (np.isfinite(X2) and np.isfinite(df) and df > 0):
        return 0.0, 0.0
    upper_perc, lower_perc = 1 - (1 - level) / 2, (1 - level) / 2
    lo_f = lambda lam: _st.ncx2.cdf(X2, df, lam) - upper_perc
    up_f = lambda lam: _st.ncx2.cdf(X2, df, lam) - lower_perc
    if df < 1 or lo_f(0) < 0:
        lo = 0.0
    else:
        try:
            lo = float(np.sqrt(c_hat * brentq(lo_f, 0, X2) / (N * df)))
        except Exception:
            lo = np.nan
    N_r = max(N, X2 * 4)
    if df < 1 or up_f(N_r) > 0 or up_f(0) < 0:
        up = 0.0
    else:
        try:
            up = float(np.sqrt(c_hat * brentq(up_f, 0, N_r) / (N * df)))
        except Exception:
            up = np.nan
    return lo, up


def _sem_fit_cfi_tli(X2, df, X2n, dfn, c=None, cn=None):
    """lavaan's lav_fit_cfi / lav_fit_tli (with the robust c.hat correction when both c and cn are given and != 1)."""
    use_c = (c is not None and cn is not None and df > 0 and c != 1 and cn != 1)
    if use_c:
        a, b = max(X2 - c * df, 0.0), max(X2 - c * df, X2n - cn * dfn, 0.0)
        t1, t2 = (X2 - c * df) * dfn, (X2n - cn * dfn) * df
    else:
        a, b = max(X2 - df, 0.0), max(X2 - df, X2n - dfn, 0.0)
        t1, t2 = (X2 - df) * dfn, (X2n - dfn) * df
    cfi = 1.0 if (abs(a) < 1e-12 and abs(b) < 1e-12) else 1.0 - a / b
    tli = (1.0 - t1 / t2) if (df > 0 and abs(t2) > 0) else 1.0
    return float(cfi), float(tli)


def _sem_rmsea(X2, df, N, c_hat=1.0):
    return float(np.sqrt(max((X2 / N) / df - c_hat / N, 0.0))) if df > 0 else 0.0


def _sem_sample_moments(X):
    """Sample means / covariances as lavaan reports them: ML covariance for complete data, available-case means and
    pairwise-complete ML covariances for incomplete data."""
    X = np.asarray(X, dtype=float)
    p = X.shape[1]
    mu = np.nanmean(X, axis=0)
    S = np.zeros((p, p))
    for i in range(p):
        for j in range(i + 1):
            ok = ~np.isnan(X[:, i]) & ~np.isnan(X[:, j])
            xi = X[ok, i] - X[ok, i].mean()
            xj = X[ok, j] - X[ok, j].mean()
            S[i, j] = S[j, i] = float((xi * xj).sum() / ok.sum())
    return mu, S


def _sem_srmr(h1mu, h1Sig, mu, Sig, meanstructure):
    """lavaan's srmr (Bentler): standardised covariance residuals (and mean residuals with a mean structure)."""
    sd = np.sqrt(np.diag(h1Sig))
    p = len(sd)
    R = (h1Sig - Sig) / np.outer(sd, sd)
    tri = np.tril_indices(p)
    ss_cov = float(np.sum(R[tri] ** 2))
    n_cov = len(tri[0])
    srmr_nomean = float(np.sqrt(ss_cov / n_cov))
    if meanstructure and mu is not None:
        rm = (h1mu - mu) / sd
        return float(np.sqrt((ss_cov + float(np.sum(rm ** 2))) / (n_cov + p))), srmr_nomean
    return srmr_nomean, srmr_nomean


def _sem_run(ins, observed, X, estimator='MLR', fiml=True, meanstructure=None, start=None, free_only_check=True, latent_means=False):
    """Fit the model in ``ins`` (semopy parameter table) to the raw data X (NaN = missing) the way lavaan does.

    estimator: 'ML' | 'MLR'.  fiml=True  -> lavaan missing='fiml' (mean structure, observed information, FIML-corrected
    robust indices).  fiml=False -> lavaan default for complete data (no mean structure; MLR still uses observed info).
    Returns a dict with estimates, SEs, fit measures and the saturated / baseline fits.
    """
    from scipy import stats as _st
    X = np.asarray(X, dtype=float)
    N, p = X.shape
    est = estimator.upper()
    robust = (est == 'MLR')
    ms = bool(fiml) if meanstructure is None else bool(meanstructure)
    ins = _sem_augment_exo(ins, observed, X)
    spec = _sem_spec(ins, observed, latent_means=latent_means)
    model = _MLSEM(spec, X, meanstructure=ms)
    ms = model.ms
    fiml_flag = bool(fiml)
    # start values: semopy's estimates for the structural part, sample means for the intercepts
    th0 = np.array([float(ins.iloc[k]['Estimate']) for k in spec['free_rows']])
    if start is not None and len(start) == len(th0):
        th0 = np.asarray(start, dtype=float)
    if ms:
        if latent_means:
            th0 = np.concatenate([th0, np.zeros(model.na)])
            # start the latent means from the (first) observed means so that the optimiser starts near the solution
            th0[len(th0) - model.na:] = np.array([model.xbar[0]] + [0.0] * (model.na - 1)) if model.na else []
        else:
            th0 = np.concatenate([th0, model.xbar])
    th, gmax = model.fit(th0)
    q = model.q
    ll0 = model.loglik(th)
    h1mu, h1Sig = model.saturated()
    h1_model = model
    ll1 = model.loglik_moments(h1mu if ms else None, h1Sig)
    T = max(2.0 * (ll1 - ll0), 0.0)
    pstar = p * (p + 1) // 2 + (p if ms else 0)
    df = pstar - q

    information = 'observed' if (robust or fiml_flag) else 'expected'
    parts = _sem_yb_parts(model, th, h1mu, h1Sig, information)
    vcov = parts['vcov_sandwich'] if robust else parts['vcov_model']
    se = np.sqrt(np.clip(np.diag(vcov), 0, None))
    c = parts['trace'] / df if (robust and df > 0) else 1.0
    if robust and (not np.isfinite(c) or c <= 0):
        c = np.nan
    T_s = T / c if robust else T

    # ── baseline (independence) model ──────────────────────────────────────────
    bspec = _sem_baseline_spec(observed)
    bmodel = _MLSEM(bspec, X, meanstructure=ms)
    mu_b = np.nanmean(X, axis=0)
    var_b = np.array([np.mean((X[~np.isnan(X[:, j]), j] - mu_b[j]) ** 2) for j in range(p)])
    thb = np.concatenate([var_b, mu_b]) if ms else var_b
    llb = bmodel.loglik(thb)
    Tb = max(2.0 * (ll1 - llb), 0.0)
    dfb = pstar - bmodel.q
    cb = np.nan
    pb = None
    if robust:
        pb = _sem_yb_parts(bmodel, thb, h1mu, h1Sig, information)
        cb = pb['trace'] / dfb
    Tb_s = Tb / cb if robust else Tb

    # ── information criteria ────────────────────────────────────────────────────
    aic = -2.0 * ll0 + 2.0 * q
    bic = -2.0 * ll0 + q * np.log(N)
    sabic = -2.0 * ll0 + q * np.log((N + 2.0) / 24.0)

    mu_hat, Sig_hat = model.moments(th)
    srmr, srmr_nomean = _sem_srmr(h1mu, h1Sig, mu_hat, Sig_hat, ms)

    fit = {'N': N, 'npar': q, 'df': df, 'chisq': T, 'pvalue': float(_st.chi2.sf(T, df)) if df > 0 else np.nan,
           'baseline_chisq': Tb, 'baseline_df': dfb, 'baseline_pvalue': float(_st.chi2.sf(Tb, dfb)),
           'logl': ll0, 'unrestricted_logl': ll1, 'aic': aic, 'bic': bic, 'sabic': sabic,
           'srmr': srmr, 'srmr_nomean': srmr_nomean, 'estimator': est, 'fiml': fiml_flag, 'meanstructure': ms,
           'information': information, 'robust': robust, 'npatterns': len(model.patterns), 'gmax': gmax}
    fit['cfi'], fit['tli'] = _sem_fit_cfi_tli(T, df, Tb, dfb)
    fit['rmsea'] = _sem_rmsea(T, df, N)
    fit['rmsea_ci_lower'], fit['rmsea_ci_upper'] = _sem_rmsea_ci(T, df, N)
    fit['rmsea_pvalue'] = float(1 - _st.ncx2.cdf(T, df, N * df * 0.05 ** 2)) if df > 0 else np.nan
    fit['rmsea_notclose_pvalue'] = float(_st.ncx2.cdf(T, df, N * df * 0.08 ** 2)) if df > 0 else np.nan
    # NFI / GFI / AGFI exactly as lavaan: GFI = 1 - d'Vd / o'Vo with o = sample moments (available-case means and
    # pairwise covariances when data are incomplete), est = model-implied moments, V = structured h1 expected information
    fit['nfi'] = (Tb - T) / Tb if Tb > 0 else np.nan
    try:
        smu, sS = _sem_sample_moments(X)
        o_ = np.concatenate([smu, sS[model._ii, model._jj]]) if ms else sS[model._ii, model._jj]
        e_ = np.concatenate([mu_hat, Sig_hat[model._ii, model._jj]]) if ms else Sig_hat[model._ii, model._jj]
        V_ = model.info_h1_expected(mu_hat, Sig_hat)
        d_ = o_ - e_
        fit['gfi'] = float(1.0 - d_ @ V_ @ d_ / (o_ @ V_ @ o_))
        fit['agfi'] = float(1.0 - (len(o_) / df) * (1.0 - fit['gfi'])) if df > 0 else 1.0
    except Exception:
        fit['gfi'] = fit['agfi'] = np.nan

    if robust:
        fit['scaling_factor'] = c
        fit['chisq_scaled'] = T_s
        fit['pvalue_scaled'] = float(_st.chi2.sf(T_s, df)) if df > 0 else np.nan
        fit['baseline_scaling_factor'] = cb
        fit['baseline_chisq_scaled'] = Tb_s
        fit['baseline_pvalue_scaled'] = float(_st.chi2.sf(Tb_s, dfb))
        fit['cfi_scaled'], fit['tli_scaled'] = _sem_fit_cfi_tli(T_s, df, Tb_s, dfb)
        df2 = parts['trace']
        fit['rmsea_scaled'] = _sem_rmsea(T, df2, N)
        fit['rmsea_ci_lower_scaled'], fit['rmsea_ci_upper_scaled'] = _sem_rmsea_ci(T, df2, N)
        fit['rmsea_pvalue_scaled'] = float(1 - _st.ncx2.cdf(T, df2, N * df2 * 0.05 ** 2)) if df2 > 0 else np.nan
        fit['rmsea_notclose_pvalue_scaled'] = float(_st.ncx2.cdf(T, df2, N * df2 * 0.08 ** 2)) if df2 > 0 else np.nan
        if fiml_flag:
            # lavaan's FIML-corrected robust indices (Zhang & Savalei, 2023; lav_fit_fiml_corrected, version V3)
            Wm = model.info_h1_observed(h1mu, h1Sig)
            Wmi = np.linalg.inv(Wm)
            S1 = model.scores_h1(h1mu, h1Sig)
            Jm = S1.T @ S1 / N
            Gam = Wmi @ Jm @ Wmi

            def _complete_stat(mu_m, Sig_m):
                Sinv = np.linalg.inv(Sig_m)
                d = h1mu - mu_m
                F = (np.linalg.slogdet(Sig_m)[1] - np.linalg.slogdet(h1Sig)[1] + np.trace(h1Sig @ Sinv) - p
                     + float(d @ Sinv @ d))
                return N * F

            Sinv_t = np.linalg.inv(h1Sig)
            Wc = np.zeros((model.d, model.d))
            Wc[:p, :p] = Sinv_t
            Dk = _sem_dup(p)
            Wc[p:, p:] = 0.5 * Dk.T @ np.kron(Sinv_t, Sinv_t) @ Dk

            def _c_hat(Dm_, dfx):
                Ei = np.linalg.inv(Dm_.T @ Wm @ Dm_)
                U = Wm - Wm @ Dm_ @ Ei @ Dm_.T @ Wm
                k = float(np.trace(U @ Wmi @ Wc @ Wmi @ U @ Gam))
                return k / dfx

            XX3 = _complete_stat(mu_hat, Sig_hat)
            c3 = _c_hat(parts['Delta'], df)
            mu_b_hat, Sig_b_hat = bmodel.moments(thb)
            XX3n = _complete_stat(mu_b_hat, Sig_b_hat)
            c3n = _c_hat(bmodel.delta(thb), dfb)
            fit['XX3'], fit['c_hat3'], fit['XX3_null'], fit['c_hat3_null'] = XX3, c3, XX3n, c3n
            fit['cfi_robust'], fit['tli_robust'] = _sem_fit_cfi_tli(XX3, df, XX3n, dfb, c3, c3n)
            fit['rmsea_robust'] = _sem_rmsea(XX3, df, N, c3)
            lo, up = _sem_rmsea_ci(XX3 / c3, df, N, c3)
            fit['rmsea_ci_lower_robust'], fit['rmsea_ci_upper_robust'] = lo, up
            fit['rmsea_pvalue_robust'] = float(1 - _st.ncx2.cdf(XX3 / c3, df, N * df / c3 * 0.05 ** 2))
            fit['rmsea_notclose_pvalue_robust'] = float(_st.ncx2.cdf(XX3 / c3, df, N * df / c3 * 0.08 ** 2))
        else:
            fit['cfi_robust'], fit['tli_robust'] = _sem_fit_cfi_tli(T, df, Tb, dfb, c, cb)
            fit['rmsea_robust'] = _sem_rmsea(T, df, N, c)
            lo, up = _sem_rmsea_ci(T_s, df, N, c)
            fit['rmsea_ci_lower_robust'], fit['rmsea_ci_upper_robust'] = lo, up
            fit['rmsea_pvalue_robust'] = float(1 - _st.ncx2.cdf(T_s, df, N * df / c * 0.05 ** 2))
            fit['rmsea_notclose_pvalue_robust'] = float(_st.ncx2.cdf(T_s, df, N * df / c * 0.08 ** 2))

    # ── parameter table pieces ──────────────────────────────────────────────────
    z = np.where(se > 0, th / np.where(se > 0, se, np.nan), np.nan)
    pv = 2 * _st.norm.sf(np.abs(z))
    return {'ins_aug': ins, 'theta': th, 'se': se, 'z': z, 'p': pv, 'vcov': vcov, 'fit': fit, 'spec': spec, 'model': model,
            'h1mu': h1mu, 'h1Sig': h1Sig, 'mu_hat': mu_hat, 'Sig_hat': Sig_hat, 'ns': model.ns, 'ms': ms,
            'information': information, 'parts': parts}


def _sem_update_table(ins, res, observed):
    """Write the engine's estimates / SE / z / p into a copy of semopy's parameter table (and append intercept rows)."""
    ins2 = res.get('ins_aug', ins).copy().reset_index(drop=True)
    ns = res['ns']
    for c, k in enumerate(res['spec']['free_rows']):
        ins2.at[k, 'Estimate'] = float(res['theta'][c])
        ins2.at[k, 'Std. Err'] = float(res['se'][c])
        ins2.at[k, 'z-value'] = float(res['z'][c]) if np.isfinite(res['z'][c]) else '-'
        ins2.at[k, 'p-value'] = float(res['p'][c]) if np.isfinite(res['p'][c]) else '-'
    if res['ms']:
        rows = []
        for r, ai in enumerate(res['spec']['alpha_idx']):
            v = res['spec']['names'][ai]
            c = ns + r
            rows.append({'lval': v, 'op': '~1', 'rval': '1', 'Estimate': float(res['theta'][c]),
                         'Std. Err': float(res['se'][c]), 'z-value': float(res['z'][c]) if np.isfinite(res['z'][c]) else '-',
                         'p-value': float(res['p'][c]) if np.isfinite(res['p'][c]) else '-'})
        ins2 = pd.concat([ins2, pd.DataFrame(rows)], ignore_index=True)
    return ins2


def _cfa_standardize(ins, observed, latents):
    """Model-implied Std.all and Std.lv for every row of the parameter table (lavaan conventions).

    Std.all: every variable scaled by its model-implied SD.  Std.lv: only latent variables scaled.
    Rows of type '~1' (intercepts) are standardised too: Std.all = intercept / SD(y), Std.lv = intercept.
    Returns two DataFrames with columns lval, op, rval, 'Est. Std'."""
    base_ins = ins[ins['op'].isin(['~', '~~'])].reset_index(drop=True)
    names, idx, A, O, specs = _cfa_ram_setup(base_ins, observed)
    Sig = _cfa_sigma_all(A, O)
    _dg = np.diag(Sig)
    # a non-positive model-implied variance (Heywood case) has no SD: its standardised values are undefined (NA, as lavaan)
    sd = np.where(_dg > 0, np.sqrt(np.abs(_dg)), np.nan)
    sdlv = np.array([sd[i] if names[i] in latents else 1.0 for i in range(len(names))])
    endo = np.any(A != 0, axis=1)
    ins = ins.reset_index(drop=True)
    all_vals = np.full(len(ins), np.nan)
    lv_vals = np.full(len(ins), np.nan)
    pos = {(r['lval'], r['op'], r['rval']): k for k, r in ins.iterrows()}
    for k0, typ, i, j, _free in specs:
        r = base_ins.iloc[k0]
        k = pos[(r['lval'], r['op'], r['rval'])]
        est = float(r['Estimate'])
        if typ == 'A':
            all_vals[k] = est * sd[j] / sd[i]
            lv_vals[k] = est * sdlv[j] / sdlv[i]
        else:
            # lavaan: a covariance between two ENDOGENOUS variables is a residual covariance (Theta / Psi) and is
            # standardised by the residual SDs; covariances of exogenous variables use the total SDs.
            if i != j and endo[i] and endo[j]:
                ri = np.sqrt(O[i, i]) if O[i, i] > 0 else np.nan
                rj = np.sqrt(O[j, j]) if O[j, j] > 0 else np.nan
                all_vals[k] = est / (ri * rj)
                lv_vals[k] = est / (sdlv[i] * sdlv[j])
            else:
                all_vals[k] = est / (sd[i] * sd[j])
                lv_vals[k] = est / (sdlv[i] * sdlv[j])
    for k, r in ins.iterrows():
        if r['op'] == '~1' and r['lval'] in idx:
            i = idx[r['lval']]
            est = float(r['Estimate'])
            all_vals[k] = est / sd[i]
            lv_vals[k] = est / sdlv[i]
    base = ins[['lval', 'op', 'rval']].copy().reset_index(drop=True)
    d_all, d_lv = base.copy(), base.copy()
    d_all['Est. Std'] = all_vals
    d_lv['Est. Std'] = lv_vals
    return d_all, d_lv
