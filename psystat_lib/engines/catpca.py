"""Categorical principal components by optimal scaling."""
import numpy as np


def _pava_increasing(y, w):
    """Weighted pool-adjacent-violators: least-squares monotone (non-decreasing) fit of y with weights w."""
    y = [float(v) for v in y]; w = [float(v) for v in w]
    vals, wts, cnt = [], [], []
    for yi, wi in zip(y, w):
        vals.append(yi); wts.append(wi); cnt.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            tw = wts[-2] + wts[-1]
            vals[-2] = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / tw
            wts[-2] = tw; cnt[-2] += cnt[-1]
            vals.pop(); wts.pop(); cnt.pop()
    out = []
    for v, c in zip(vals, cnt):
        out.extend([v] * c)
    return np.array(out)


def _catpca(data, levels, k, maxit=2000, tol=1e-10):
    """Categorical PCA by optimal scaling (PRINCALS; Gifi, 1990; Meulman, Van der Kooij & Heiser, 2004).

    data   : DataFrame (complete cases), levels: dict column -> 'Numeric' | 'Ordinal' | 'Nominal'
    Each variable is replaced by a standardised quantification (numeric: the standardised data themselves; ordinal: monotone in the
    category order; nominal: free) so that the first k principal components of the quantified variables explain as much variance as
    possible.  With all variables numeric this is ordinary PCA of the correlation matrix.
    Returns dict(eigenvalues, loadings (m x k), quant (list), cats (list), freqs (list), scores (n x k), Q (n x m), iterations)."""
    cols = list(data.columns)
    n, m = data.shape
    codes, cats, Gz = [], [], []
    for c in cols:
        col = data[c]
        try:
            uniq = sorted(col.unique())
        except TypeError:
            uniq = sorted(col.unique(), key=lambda x: str(x))
        idx = {u: i for i, u in enumerate(uniq)}
        codes.append(np.array([idx[v] for v in col]))
        cats.append(uniq)
    def standardise(v):
        v = v - v.mean()
        sd = np.sqrt(np.mean(v ** 2))
        return v / sd if sd > 0 else v
    Q = np.zeros((n, m))
    numeric_vals = {}
    for j, c in enumerate(cols):
        if levels[c] == 'Numeric':
            numeric_vals[j] = standardise(data[c].to_numpy(dtype=float))
            Q[:, j] = numeric_vals[j]
        else:
            Q[:, j] = standardise(codes[j].astype(float))      # start from the rank scores
    quant = [None] * m
    loss_old = np.inf
    it = 0
    for it in range(1, maxit + 1):
        U, S, Vt = np.linalg.svd(Q / np.sqrt(n), full_matrices=False)
        X = U[:, :k] * np.sqrt(n)                              # object scores, X'X = n I
        A = Q.T @ X / n                                        # component loadings
        loss = float(np.sum((Q - X @ A.T) ** 2) / (n * m))
        for j, c in enumerate(cols):
            if levels[c] == 'Numeric':
                continue
            t = X @ A[j]
            ncat = len(cats[j])
            cnt = np.bincount(codes[j], minlength=ncat).astype(float)
            ym = np.bincount(codes[j], weights=t, minlength=ncat) / np.maximum(cnt, 1)
            if levels[c] == 'Ordinal':
                ym = _pava_increasing(ym, cnt)
            q = ym[codes[j]]
            if np.sqrt(np.mean((q - q.mean()) ** 2)) < 1e-12:   # degenerate (all categories pooled): keep rank scores
                q = codes[j].astype(float)
            Q[:, j] = standardise(q)
        if abs(loss_old - loss) < tol:
            break
        loss_old = loss
    R = Q.T @ Q / n
    w, V = np.linalg.eigh(R)
    o = np.argsort(w)[::-1]
    w, V = w[o], V[:, o]
    L = V[:, :k] * np.sqrt(np.clip(w[:k], 0, None))
    sg = np.sign(L.sum(axis=0)); sg[sg == 0] = 1.0
    L = L * sg
    scores = (Q @ V[:, :k]) * sg / np.sqrt(np.clip(w[:k], 1e-12, None))
    qs, fr = [], []
    for j, c in enumerate(cols):
        ncat = len(cats[j])
        cnt = np.bincount(codes[j], minlength=ncat)
        qv = np.array([Q[codes[j] == ci, j].mean() if cnt[ci] > 0 else np.nan for ci in range(ncat)])
        qs.append(qv); fr.append(cnt)
    return {'eigenvalues': w, 'loadings': L, 'quant': qs, 'cats': cats, 'freqs': fr, 'scores': scores, 'Q': Q, 'iterations': it}
