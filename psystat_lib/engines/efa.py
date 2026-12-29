"""Exploratory factor analysis, equivalent to psych::fa."""
import numpy as np


# PSYCH-EQUIVALENT EXPLORATORY FACTOR ANALYSIS ENGINE
#   Port of R's psych::fa() / psych::principal() together with GPArotation and stats::varimax / promax, so that
#   loadings, communalities, factor correlations and variance accounted for agree with R.
#   Extraction : minres, uls, ml, pa (principal axis), wls, gls, principal (PCA)
#   Rotation   : none, varimax, quartimax, equamax, promax, oblimin, quartimin, geominQ, bentlerQ
_EFA_EXTRACTIONS = ['minres', 'ml', 'pa', 'uls', 'wls', 'gls', 'principal']
_EFA_ROTATIONS = ['promax', 'oblimin', 'varimax', 'quartimax', 'equamax', 'quartimin', 'geominQ', 'bentlerQ', 'none']
_EFA_ORTHOGONAL = {'varimax', 'quartimax', 'equamax', 'none'}


def _efa_eigh(M):
    """Eigen-decomposition with eigenvalues in decreasing order (like R's eigen())."""
    w, V = np.linalg.eigh((M + M.T) / 2.0)
    o = np.argsort(w)[::-1]
    return w[o], V[:, o]


def _efa_smc(R):
    """Squared multiple correlations (psych::smc), bounded to [0, 1]."""
    d = np.diag(np.linalg.pinv(R))
    s = 1.0 - 1.0 / d
    return np.clip(np.where(np.isfinite(s), s, 1.0), 0.0, 1.0)


# ── rotation criteria (GPArotation) ────────────────────────────────────────────
def _vgq_oblimin(L, gam=0.0):
    k = L.shape[1]
    X = (L ** 2) @ (np.ones((k, k)) - np.eye(k))
    if gam != 0:
        p = L.shape[0]
        X = (np.eye(p) - np.full((p, p), gam / p)) @ X
    return L * X, float(np.sum(L ** 2 * X) / 4.0)


def _vgq_quartimax(L):
    return -L ** 3, float(-np.sum((L ** 2) ** 2) / 4.0)


def _vgq_geomin(L, delta=0.01):
    p, k = L.shape
    L2 = L ** 2 + delta
    pro = np.exp(np.log(L2).sum(axis=1) / k)
    return (2.0 / k) * (L / L2) * pro[:, None], float(pro.sum())


def _vgq_bentler(L):
    L2 = L ** 2
    M = L2.T @ L2
    D = np.diag(np.diag(M))
    Gq = -L * (L2 @ (np.linalg.inv(M) - np.linalg.inv(D)))
    return Gq, float(-(np.linalg.slogdet(M)[1] - np.linalg.slogdet(D)[1]) / 4.0)


def _vgq_cf(L, kappa):
    p, k = L.shape
    N = np.ones((k, k)) - np.eye(k)
    M = np.ones((p, p)) - np.eye(p)
    L2 = L ** 2
    f1 = (1 - kappa) * np.sum(L2 * (L2 @ N)) / 4.0
    f2 = kappa * np.sum(L2 * (M @ L2)) / 4.0
    Gq = (1 - kappa) * L * (L2 @ N) + kappa * L * (M @ L2)
    return Gq, float(f1 + f2)


def _gpa_orth(A, vgq, eps=1e-5, maxit=1000):
    """GPForth (Bernaards & Jennrich, 2005), identical to GPArotation::GPForth with normalize = FALSE."""
    k = A.shape[1]
    T = np.eye(k)
    al = 1.0
    L = A @ T
    Gq, f = vgq(L)
    G = A.T @ Gq
    for _ in range(maxit + 1):
        M = T.T @ G
        S = (M + M.T) / 2.0
        Gp = G - T @ S
        s = np.sqrt(np.sum(Gp ** 2))
        if s < eps:
            break
        al *= 2.0
        for _i in range(11):
            X = T - al * Gp
            U, _d, Vt = np.linalg.svd(X)
            Tt = U @ Vt
            L = A @ Tt
            Gqt, ft = vgq(L)
            if ft < (f - 0.5 * s ** 2 * al):
                break
            al /= 2.0
        T = Tt
        f = ft
        G = A.T @ Gqt
    return A @ T, T


def _gpa_obl(A, vgq, eps=1e-5, maxit=1000):
    """GPFoblq, identical to GPArotation::GPFoblq with normalize = FALSE. Returns pattern loadings, Phi, Th."""
    k = A.shape[1]
    T = np.eye(k)
    al = 1.0
    L = A @ np.linalg.inv(T).T
    Gq, f = vgq(L)
    G = -(L.T @ Gq @ np.linalg.inv(T)).T
    for _ in range(maxit + 1):
        Gp = G - T @ np.diag(np.sum(T * G, axis=0))
        s = np.sqrt(np.sum(Gp ** 2))
        if s < eps:
            break
        al *= 2.0
        for _i in range(11):
            X = T - al * Gp
            v = 1.0 / np.sqrt(np.sum(X ** 2, axis=0))
            Tt = X @ np.diag(v)
            L = A @ np.linalg.inv(Tt).T
            Gqt, ft = vgq(L)
            if f - ft > 0.5 * s ** 2 * al:
                break
            al /= 2.0
        T = Tt
        f = ft
        G = -(L.T @ Gqt @ np.linalg.inv(Tt)).T
    return L, T.T @ T, T


def _r_varimax(x, normalize=True, eps=1e-5):
    """stats::varimax"""
    nc = x.shape[1]
    if nc < 2:
        return x, np.eye(1)
    if normalize:
        sc = np.sqrt(np.sum(x ** 2, axis=1))
        x = x / sc[:, None]
    p = x.shape[0]
    TT = np.eye(nc)
    d = 0.0
    for _ in range(1000):
        z = x @ TT
        B = x.T @ (z ** 3 - z @ np.diag(np.sum(z ** 2, axis=0)) / p)
        U, sv, Vt = np.linalg.svd(B)
        TT = U @ Vt
        dpast = d
        d = float(np.sum(sv))
        if d < dpast * (1 + eps):
            break
    z = x @ TT
    if normalize:
        z = z * sc[:, None]
    return z, TT


def _r_promax(x, m=4):
    """Promax as used inside psych::Promax (varimax with normalisation, then the power target)."""
    z0, rot = _r_varimax(x)
    Q = z0 * np.abs(z0) ** (m - 1)
    U = np.linalg.lstsq(z0, Q, rcond=None)[0]
    d = np.diag(np.linalg.inv(U.T @ U))
    U = U @ np.diag(np.sqrt(d))
    z = z0 @ U
    U = rot @ U
    ui = np.linalg.inv(U)
    return z, ui @ ui.T


def _efa_rotate(L, rotate, fm):
    """Rotation exactly as psych::fa (and psych::principal for fm == 'principal'). Returns loadings, Phi (or None)."""
    nf = L.shape[1]
    if rotate == 'none' or nf < 2:
        return L, None
    if rotate == 'varimax':
        return _r_varimax(L)[0], None
    if rotate == 'quartimax':
        return _gpa_orth(L, _vgq_quartimax)[0], None
    if rotate == 'equamax':
        kappa = nf / (2.0 * L.shape[0])
        return _gpa_orth(L, lambda M: _vgq_cf(M, kappa))[0], None
    if rotate == 'promax':
        if fm == 'principal':                            # psych::principal -> stats::promax, Phi = cov2cor(U^-1 U^-T)
            z, rot = _r_varimax(L)
            Q = z * np.abs(z) ** 3
            U = np.linalg.lstsq(z, Q, rcond=None)[0]
            d = np.diag(np.linalg.inv(U.T @ U))
            U = U @ np.diag(np.sqrt(d))
            zz = z @ U
            U = rot @ U
            ui = np.linalg.inv(U)
            Ph = ui @ ui.T
            sd = np.sqrt(np.diag(Ph))
            return zz, Ph / np.outer(sd, sd)
        h2 = np.sum(L ** 2, axis=1)                      # psych::fa -> kaiser(Promax): Kaiser-normalised
        z, Ph = _r_promax(L / np.sqrt(h2)[:, None])
        return z * np.sqrt(h2)[:, None], Ph
    crit = {'oblimin': _vgq_oblimin, 'quartimin': lambda M: _vgq_oblimin(M, 0.0),
            'geominQ': _vgq_geomin, 'bentlerQ': _vgq_bentler}
    if rotate in crit:
        Lr, Ph, _T = _gpa_obl(L, crit[rotate])
        return Lr, Ph
    raise ValueError(f"Unknown rotation '{rotate}'")


# ── extraction ────────────────────────────────────────────────────────────────
def _efa_lbfgsb(fun, jac, start, upper):
    """optim(method = 'L-BFGS-B', lower = .005, upper, parscale = .01) as psych calls it."""
    from scipy.optimize import minimize
    ps = 0.01
    res = minimize(lambda y: fun(y * ps), np.asarray(start) / ps, jac=lambda y: jac(y * ps) * ps,
                   method='L-BFGS-B', bounds=[(0.005 / ps, upper / ps)] * len(start),
                   options={'maxcor': 5, 'ftol': 1e7 * np.finfo(float).eps, 'gtol': 0.0, 'maxiter': 100, 'maxfun': 15000})
    return res.x * ps


def _efa_extract(R, nf, fm, min_err=0.001, max_iter=50):
    """Unrotated factor solution as psych::fa computes it. Returns dict(loadings, e_values, values, comm)."""
    p = R.shape[0]
    e_values = _efa_eigh(R)[0]
    smc = _efa_smc(R)
    upper = max(float(smc.max()), 1.0)
    start = np.diag(R) - smc
    if nf > 1 and abs(smc.sum() - nf) < 1e-12:
        start = np.full(nf, 0.5)

    def wls_out(psi):
        S = R.copy()
        S[np.diag_indices(p)] = np.diag(S) - psi
        w, V = _efa_eigh(S)
        return V[:, :nf] * np.sqrt(np.clip(w[:nf], 0, None))

    def ml_out(psi):
        sc = 1.0 / np.sqrt(psi)
        w, V = _efa_eigh(R * np.outer(sc, sc))
        return np.sqrt(psi)[:, None] * (V[:, :nf] * np.sqrt(np.clip(w[:nf] - 1, 0, None)))

    if fm == 'pa':
        Rm = R.copy()
        Rm[np.diag_indices(p)] = smc
        comm = float(np.sum(np.diag(Rm)))
        err, i = comm, 1
        while err > min_err:
            w, V = _efa_eigh(Rm)
            L = V[:, :nf] * np.sqrt(w[:nf])
            new = np.sum(L ** 2, axis=1)
            comm1 = float(new.sum())
            Rm[np.diag_indices(p)] = new
            err = abs(comm - comm1)
            comm = comm1
            i += 1
            if i > max_iter:
                err = 0
        return {'loadings': L, 'e_values': e_values, 'values': w, 'comm': new}

    if fm in ('minres', 'uls'):
        def f(psi):
            S = R.copy()
            S[np.diag_indices(p)] = 1.0 - psi
            w, V = _efa_eigh(S)
            w = np.where(w < np.finfo(float).eps, 100 * np.finfo(float).eps, w)
            Lm = V[:, :nf] * np.sqrt(w[:nf])
            res = S - Lm @ Lm.T
            return float(np.sum(res[np.tril_indices(p, -1)] ** 2)) if fm == 'minres' else float(np.sum(res ** 2))

        def g(psi):
            w, V = _efa_eigh(R - np.diag(psi))
            Lm = V[:, :nf] * np.sqrt(np.clip(w[:nf], 0, None))
            return np.diag(Lm @ Lm.T + np.diag(psi) - R)
        psi = _efa_lbfgsb(f, g, np.diag(R) - smc, upper)
        L = wls_out(psi)
    elif fm == 'ml':
        def f(psi):
            sc = 1.0 / np.sqrt(psi)
            e = _efa_eigh(R * np.outer(sc, sc))[0][nf:]
            return -(float(np.sum(np.log(e) - e)) - nf + p)

        def g(psi):
            sc = 1.0 / np.sqrt(psi)
            w, V = _efa_eigh(R * np.outer(sc, sc))
            Lm = np.sqrt(psi)[:, None] * (V[:, :nf] * np.sqrt(np.clip(w[:nf] - 1, 0, None)))
            return np.diag(Lm @ Lm.T + np.diag(psi) - R) / psi ** 2
        psi = _efa_lbfgsb(f, g, start, upper)
        L = ml_out(psi)
    elif fm in ('wls', 'gls'):
        Sinv = np.linalg.inv(R)
        sdinv = np.diag(1.0 / np.diag(Sinv))

        def f(psi):
            S = R.copy()
            S[np.diag_indices(p)] = 1.0 - psi
            w, V = _efa_eigh(S)
            w = np.where(w < np.finfo(float).eps, 100 * np.finfo(float).eps, w)
            Lm = V[:, :nf] * np.sqrt(w[:nf])
            D = S - Lm @ Lm.T
            if fm == 'wls':
                return float(np.sum(sdinv @ (D ** 2) @ sdinv))
            return float(np.sum((Sinv @ D) ** 2))

        def g(psi):                                             # psych uses FAgr.minres2 for both (mirrored exactly)
            sc = 1.0 / np.sqrt(psi)
            w, V = _efa_eigh(R * np.outer(sc, sc))
            Lm = np.sqrt(psi)[:, None] * (V[:, :nf] * np.sqrt(np.clip(w[:nf] - 1, 0, None)))
            return np.diag(Lm @ Lm.T + np.diag(psi) - R) / psi ** 2
        psi = _efa_lbfgsb(f, g, smc, upper)
        L = wls_out(psi)
    else:
        raise ValueError(f"Unknown extraction '{fm}'")
    model = L @ L.T
    S = R.copy()
    S[np.diag_indices(p)] = np.diag(model)
    return {'loadings': L, 'e_values': e_values, 'values': _efa_eigh(S)[0], 'comm': 1.0 - psi}


class _EFAResult:
    """psych::fa()-equivalent result with a factor_analyzer-like interface."""

    def __init__(self, R, nf, fm='minres', rotate='oblimin', n_obs=None, items=None):
        R = np.asarray(R, dtype=float)
        p = R.shape[0]
        if nf < 1 or nf > p:
            raise ValueError("Number of factors must be between 1 and the number of items.")
        self.R, self.nf, self.fm, self.rotate, self.n_obs = R, nf, fm, rotate, n_obs
        self.items = items
        if fm == 'principal':
            w, V = _efa_eigh(R)
            self.e_values = w.copy()
            w2 = np.where(w < np.finfo(float).eps, np.finfo(float).eps, w)
            L = (V * np.sqrt(w2))[:, :nf]
            self.values = w.copy()
        else:
            ex = _efa_extract(R, nf, fm)
            L, self.e_values, self.values = ex['loadings'], ex['e_values'], ex['values']
        L = L.reshape(p, nf)
        s = np.sign(L.sum(axis=0))
        s[s == 0] = 1.0
        L = L * s
        L[L == 0] = 1e-15
        self.unrotated_ = L.copy()
        h2 = np.sum(L ** 2, axis=1)                         # = diag(model); invariant to rotation
        Lr, Phi = _efa_rotate(L, rotate, fm)
        sg = np.sign(Lr.sum(axis=0))
        sg[sg == 0] = 1.0
        Lr = Lr * sg
        if Phi is not None:
            Phi = np.diag(sg) @ Phi @ np.diag(sg)
        if nf > 1:
            ev_rot = np.sum(Lr ** 2, axis=0) if Phi is None else np.diag(Phi @ Lr.T @ Lr)
            order = np.argsort(-ev_rot, kind='stable')
            Lr = Lr[:, order]
            if Phi is not None:
                Phi = Phi[np.ix_(order, order)]
        self.loadings_ = Lr
        self.phi_ = Phi
        self.structure_ = Lr if Phi is None else Lr @ Phi
        self._h2 = h2
        self.oblique = Phi is not None

    def get_communalities(self):
        return self._h2

    def get_uniquenesses(self):
        return 1.0 - self._h2

    def get_factor_variance(self):
        """(SS loadings, proportion of total variance, cumulative proportion) as in psych's Vaccounted."""
        L = self.loadings_
        vx = np.diag(self.phi_ @ L.T @ L) if self.phi_ is not None else np.sum(L ** 2, axis=0)
        vtotal = float(np.sum(self._h2 + (1.0 - self._h2)))
        return vx, vx / vtotal, np.cumsum(vx / vtotal)


def _efa_kmo(R):
    """Kaiser-Meyer-Olkin measure (psych::KMO): overall MSA and per-item MSA from the anti-image correlations."""
    Ri = np.linalg.inv(R)
    Q = -Ri / np.sqrt(np.outer(np.diag(Ri), np.diag(Ri)))
    np.fill_diagonal(Q, 0.0)
    R0 = R.copy()
    np.fill_diagonal(R0, 0.0)
    r2c, q2c = np.sum(R0 ** 2, axis=0), np.sum(Q ** 2, axis=0)
    return float(np.sum(R0 ** 2) / (np.sum(R0 ** 2) + np.sum(Q ** 2))), r2c / (r2c + q2c)


def _efa_bartlett(R, n):
    """Bartlett's test of sphericity (psych::cortest.bartlett)."""
    from scipy import stats as _st
    p = R.shape[0]
    chi = -(n - 1 - (2 * p + 5) / 6.0) * np.linalg.slogdet(R)[1]
    df = p * (p - 1) / 2.0
    return float(chi), float(_st.chi2.sf(chi, df))
