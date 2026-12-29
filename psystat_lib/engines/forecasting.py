"""Holt's linear trend (ETS A,A,N) by maximum likelihood."""
import numpy as np


def _ets_aan_recursion(y, alpha, beta, l0, b0):
    n = len(y)
    l, b = l0, b0
    e = np.empty(n)
    for i in range(n):
        f = l + b
        e[i] = y[i] - f
        l = f + alpha * e[i]
        b = b + beta * e[i]
    return e, l, b


def _ets_aan_fit(y, lo=1e-4, hi=0.9999):
    """Holt's linear trend as the innovations state-space model ETS(A,A,N) (Hyndman et al., 2008), estimated by exact maximum
    likelihood, i.e. by minimising the sum of squared one-step errors under the 'usual' admissible region used by R's
    forecast::ets (lo <= beta <= alpha <= hi).  For given (alpha, beta) the errors are linear in the initial level and trend, so
    these are profiled out by least squares; (alpha, beta) are found by a fine grid search followed by local refinement from the
    best grid points, which avoids the local optima / premature stops of the generic optimisers."""
    from scipy.optimize import minimize
    y = np.asarray(y, dtype=float)
    n = len(y)

    def profile(ab):
        a, b = float(ab[0]), float(ab[1])
        e0, _, _ = _ets_aan_recursion(y, a, b, 0.0, 0.0)
        g1, _, _ = _ets_aan_recursion(np.zeros(n), a, b, 1.0, 0.0)
        g2, _, _ = _ets_aan_recursion(np.zeros(n), a, b, 0.0, 1.0)
        G = np.column_stack([g1, g2])                       # e = e0 + G [l0, b0]'   (G holds minus the effect of the states)
        st, *_ = np.linalg.lstsq(G, -e0, rcond=None)
        e = e0 + G @ st
        return float(e @ e), st

    def obj(ab):
        a, b = ab
        if a < lo or a > hi or b < lo or b > a:
            return 1e18
        return profile(ab)[0]

    ga = np.unique(np.concatenate([np.linspace(lo, hi, 25), [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]]))
    cands = []
    for a in ga:
        for b in np.unique(np.concatenate([[lo], np.linspace(lo, a, 12), [a]])):
            if lo <= b <= a:
                cands.append((obj((a, b)), a, b))
    cands.sort()
    best = None
    for _s, a, b in cands[:8]:
        res = minimize(obj, [a, b], method='Nelder-Mead', options={'xatol': 1e-10, 'fatol': 1e-12, 'maxiter': 4000})
        x = np.clip(res.x, [lo, lo], [hi, hi]); x[1] = min(x[1], x[0])
        v = obj(x)
        if best is None or v < best[0]:
            best = (v, x)
        if _s < best[0]:
            best = (_s, np.array([a, b]))
    sse, st = profile(best[1])
    a, b = float(best[1][0]), float(best[1][1])
    e, lN, bN = _ets_aan_recursion(y, a, b, float(st[0]), float(st[1]))
    ll = -0.5 * n * (np.log(2 * np.pi * sse / n) + 1.0)
    k = 5                                                    # alpha, beta, l0, b0, sigma^2
    return {'alpha': a, 'beta': b, 'l0': float(st[0]), 'b0': float(st[1]), 'sse': float(sse), 'resid': e, 'fitted': y - e,
            'level': lN, 'trend': bN, 'llf': float(ll), 'aic': float(-2 * ll + 2 * k),
            'aicc': float(-2 * ll + 2 * k + 2 * k * (k + 1) / (n - k - 1)), 'bic': float(-2 * ll + k * np.log(n))}
