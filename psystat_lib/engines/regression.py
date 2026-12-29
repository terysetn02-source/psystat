"""Ridge and lasso, equivalent to glmnet."""
import numpy as np


def _glmnet_std(X, y):
    """Centre y and standardise the columns of X with the population SD (ddof = 0), as glmnet does."""
    X = np.asarray(X, dtype=float); y = np.asarray(y, dtype=float)
    mx, sx = X.mean(axis=0), X.std(axis=0, ddof=0)
    sx = np.where(sx > 0, sx, 1.0)
    return (X - mx) / sx, y - y.mean(), mx, sx, y.mean()


def _glmnet_beta(Xs, yc, lam, alpha, beta0=None, tol=1e-12, maxit=100000):
    """Coefficients (standardised scale) minimising 1/(2n)||y - Xb||^2 + lam*(alpha*||b||_1 + (1-alpha)/2*||b||^2),
    i.e. glmnet's gaussian objective (alpha = 1 lasso, alpha = 0 ridge)."""
    n, p = Xs.shape
    sy = float(yc.std(ddof=0)) or 1.0
    l2 = lam * (1 - alpha) / sy          # glmnet standardises y internally, which rescales the L2 part of the penalty by 1/sd(y)
    if alpha == 0:
        return np.linalg.solve(Xs.T @ Xs / n + l2 * np.eye(p), Xs.T @ yc / n)
    b = np.zeros(p) if beta0 is None else beta0.copy()
    r = yc - Xs @ b
    for _ in range(maxit):
        dmax = 0.0
        for j in range(p):
            rho = Xs[:, j] @ r / n + b[j]
            bj = np.sign(rho) * max(abs(rho) - lam * alpha, 0.0) / (1.0 + l2)
            if bj != b[j]:
                r -= Xs[:, j] * (bj - b[j])
                dmax = max(dmax, abs(bj - b[j]))
                b[j] = bj
        if dmax < tol:
            break
    return b


def _glmnet_cv(X, y, alpha, nfolds=10, nlam=100, seed=12345):
    """cv.glmnet-equivalent: lambda grid (log-spaced from lambda_max down by 1e-4 for n > p), k-fold CV on the mean
    squared error, returns lambda.min and lambda.1se together with the grid and CV curves."""
    X = np.asarray(X, dtype=float); y = np.asarray(y, dtype=float)
    n, p = X.shape
    Xs, yc, mx, sx, my = _glmnet_std(X, y)
    amax = max(alpha, 1e-3)
    lam_max = np.max(np.abs(Xs.T @ yc / n)) / amax
    lams = np.exp(np.linspace(np.log(lam_max), np.log(lam_max * (1e-4 if n > p else 1e-2)), nlam))
    rng = np.random.default_rng(seed)
    fold = rng.permutation(np.arange(n) % nfolds)
    err = np.zeros((nfolds, nlam))
    for k in range(nfolds):
        tr, te = fold != k, fold == k
        Xt, yt, mt, st, ymt = _glmnet_std(X[tr], y[tr])
        Xte = (X[te] - mt) / st
        b = None
        for li, lam in enumerate(lams):
            b = _glmnet_beta(Xt, yt, lam, alpha, beta0=b)
            pred = Xte @ b + ymt
            err[k, li] = np.mean((y[te] - pred) ** 2)
    cvm = err.mean(axis=0)
    cvse = err.std(axis=0, ddof=1) / np.sqrt(nfolds)
    imin = int(np.argmin(cvm))
    ok = np.where(cvm <= cvm[imin] + cvse[imin])[0]
    i1se = int(ok[0])                                   # largest lambda within 1 SE of the minimum
    return {'lams': lams, 'cvm': cvm, 'cvse': cvse, 'lam_min': float(lams[imin]), 'lam_1se': float(lams[i1se]),
            'imin': imin, 'i1se': i1se}
