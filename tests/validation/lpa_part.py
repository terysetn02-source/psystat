# ══════════════════════════════════════════════════════════════════════════════
# LATENT PROFILE ANALYSIS ENGINE (Gaussian finite mixtures; mclust covariance structures)
#   EII spherical, equal volume      VII spherical, varying volume
#   EEI diagonal,  equal volume/shape VVI diagonal, varying volume/shape
#   EEE ellipsoidal, equal           VVV ellipsoidal, varying (unconstrained)
# ══════════════════════════════════════════════════════════════════════════════
_LPA_MODELS = ['EII', 'VII', 'EEI', 'VVI', 'EEE', 'VVV']
_LPA_MODEL_LABELS = {
    'EII': 'EII - spherical, equal variance',
    'VII': 'VII - spherical, varying variance',
    'EEI': 'EEI - diagonal, equal across classes',
    'VVI': 'VVI - diagonal, varying across classes',
    'EEE': 'EEE - full, equal across classes',
    'VVV': 'VVV - full, varying across classes (unconstrained)',
}


def _lpa_npar(model, k, p):
    cov = {'EII': 1, 'VII': k, 'EEI': p, 'VVI': k * p, 'EEE': p * (p + 1) // 2, 'VVV': k * p * (p + 1) // 2}[model]
    return k * p + (k - 1) + cov


def _lpa_mstep(Z, R, model):
    n, p = Z.shape
    nk = R.sum(axis=0)
    pro = nk / n
    mu = (R.T @ Z) / nk[:, None]
    W = []
    for j in range(R.shape[1]):
        D = Z - mu[j]
        W.append((D * R[:, j][:, None]).T @ D)
    k = len(W)
    if model == 'VVV':
        sig = [W[j] / nk[j] for j in range(k)]
    elif model == 'EEE':
        S = sum(W) / n
        sig = [S for _ in range(k)]
    elif model == 'VII':
        sig = [np.eye(p) * (np.trace(W[j]) / (p * nk[j])) for j in range(k)]
    elif model == 'EII':
        s2 = sum(np.trace(w) for w in W) / (p * n)
        sig = [np.eye(p) * s2 for _ in range(k)]
    elif model == 'VVI':
        sig = [np.diag(np.diag(W[j]) / nk[j]) for j in range(k)]
    elif model == 'EEI':
        d = sum(np.diag(w) for w in W) / n
        sig = [np.diag(d) for _ in range(k)]
    else:
        raise ValueError(model)
    return pro, mu, sig


def _lpa_estep(Z, pro, mu, sig):
    n, p = Z.shape
    k = len(pro)
    logd = np.empty((n, k))
    for j in range(k):
        try:
            L = np.linalg.cholesky(sig[j])
        except np.linalg.LinAlgError:
            return None, -np.inf
        dev = np.linalg.solve(L, (Z - mu[j]).T)
        logd[:, j] = -0.5 * (p * np.log(2 * np.pi) + 2 * np.log(np.diag(L)).sum() + np.sum(dev ** 2, axis=0)) + np.log(pro[j])
    m = logd.max(axis=1, keepdims=True)
    lse = m[:, 0] + np.log(np.exp(logd - m).sum(axis=1))
    return np.exp(logd - lse[:, None]), float(lse.sum())


def _lpa_em(Z, R0, model, tol=1e-10, maxit=5000):
    """EM from a responsibility matrix R0 (as mclust::me: M-step first). Returns dict or None when the fit is singular."""
    R = R0
    ll_old = -np.inf
    for it in range(1, maxit + 1):
        if R.sum(axis=0).min() < 1e-8:
            return None
        pro, mu, sig = _lpa_mstep(Z, R, model)
        R, ll = _lpa_estep(Z, pro, mu, sig)
        if R is None or not np.isfinite(ll):
            return None
        if abs(ll - ll_old) < tol * (1 + abs(ll)):
            break
        ll_old = ll
    return {'pro': pro, 'mu': mu, 'sig': sig, 'resp': R, 'll': ll, 'iter': it, 'converged': it < maxit}


def _lpa_start_partitions(Z, k, n_starts, seed=0):
    from sklearn.cluster import KMeans
    n = Z.shape[0]
    rng = np.random.default_rng(seed)
    starts = []
    try:   # hierarchical (Ward) start, in the spirit of mclust's model-based hierarchical initialisation
        from scipy.cluster.hierarchy import linkage, fcluster
        lab = fcluster(linkage(Z, 'ward'), k, 'maxclust') - 1
        if len(np.unique(lab)) == k:
            starts.append(np.eye(k)[lab])
    except Exception:
        pass
    for s in range(n_starts):
        if s % 2 == 0:
            lab = KMeans(k, n_init=1, init='k-means++', random_state=seed + s).fit_predict(Z)
        else:
            cen = Z[rng.choice(n, k, replace=False)]
            lab = np.argmin(((Z[:, None, :] - cen[None]) ** 2).sum(axis=2), axis=1)
        if len(np.unique(lab)) == k:
            starts.append(np.eye(k)[lab])
    return starts


def _fit_lpa(Z, k, model='VVV', n_starts=24, eig_floor=1e-3, seed=0):
    """Multi-start EM for one (model, k).  Singular or tiny classes (< p + 1 cases, or a covariance eigenvalue below
    `eig_floor` = 0.001 on z-scored data, i.e. < 0.1% of a variable's variance) are rejected because the mixture likelihood is unbounded there.  Returns dict."""
    Z = np.asarray(Z, dtype=float)
    n, p = Z.shape
    sols = []
    for R0 in _lpa_start_partitions(Z, k, n_starts, seed):
        f = _lpa_em(Z, R0, model)
        if f is None:
            continue
        sz = np.bincount(f['resp'].argmax(axis=1), minlength=k)
        me = min(np.linalg.eigvalsh(s).min() for s in f['sig'])
        f['min_class'] = int(sz.min())
        f['min_eig'] = float(me)
        f['valid'] = bool(f['converged'] and sz.min() >= p + 1 and me >= eig_floor)
        sols.append(f)
    if not sols:
        raise ValueError("The mixture model could not be fitted (all starts were singular).")
    valid = [f for f in sols if f['valid']]
    pool = sorted(valid if valid else sols, key=lambda f: -f['ll'])
    best = pool[0]
    best['n_starts'] = len(sols)
    best['n_valid'] = len(valid)
    best['n_replicated'] = int(sum(abs(f['ll'] - best['ll']) < 1e-4 for f in pool))
    best['degenerate_fallback'] = not valid
    best['model'] = model
    best['k'] = k
    npar = _lpa_npar(model, k, p)
    best['npar'] = npar
    best['aic'] = -2 * best['ll'] + 2 * npar
    best['bic'] = -2 * best['ll'] + npar * np.log(n)
    best['abic'] = -2 * best['ll'] + npar * np.log((n + 2) / 24.0)
    R = best['resp']
    best['entropy'] = float(1 - np.sum(-R * np.log(R + 1e-12)) / (n * np.log(k))) if k > 1 else 1.0
    best['labels'] = R.argmax(axis=1)
    return best
