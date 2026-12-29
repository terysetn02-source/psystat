"""Bootstrap and Bayesian bootstrap of an indirect effect."""
import numpy as np


def _bootstrap_indirect(data, n_boot, rng, progress_cb=None):
    """Bootstrap the indirect effect a*b. Columns of data: X, M, covariates..., Y. A resample that cannot be fitted is NaN."""
    n = len(data)
    out = np.full(n_boot, np.nan)
    for i in range(n_boot):
        d = np.column_stack([np.ones(n), data[rng.integers(0, n, n)]])           # 1, X, M, covariates..., Y
        try:
            a = np.linalg.lstsq(np.delete(d[:, :-1], 2, axis=1), d[:, 2], rcond=None)[0][1]
            b = np.linalg.lstsq(d[:, :-1], d[:, -1], rcond=None)[0][2]
        except np.linalg.LinAlgError:
            continue
        out[i] = a * b
        if progress_cb and i % 50 == 0:
            progress_cb(i, n_boot)
    return out


def _bayes_mediation_draws(x, m, y, draws, rng, progress_cb=None):
    """Bayesian bootstrap (Rubin, 1981): Dirichlet(1, ..., 1) case weights give a posterior under a non-informative prior
    (weighted least squares per draw). Returns the draws of a, b and c'."""
    n = len(x)
    xa = np.column_stack([np.ones(n), x])
    xm = np.column_stack([xa, m])
    out = np.zeros((3, draws))
    for i in range(draws):
        w = np.sqrt(rng.dirichlet(np.ones(n)) * n)
        try:
            a = np.linalg.lstsq(xa * w[:, None], m * w, rcond=None)[0][1]
            _, cp, b = np.linalg.lstsq(xm * w[:, None], y * w, rcond=None)[0]
            out[:, i] = a, b, cp
        except np.linalg.LinAlgError:
            pass
        if progress_cb and i % 50 == 0:
            progress_cb(i, draws)
    return out
