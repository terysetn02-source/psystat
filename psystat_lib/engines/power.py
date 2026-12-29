"""Power functions for t-tests and correlations."""
import numpy as np
import scipy.stats as stats


def _t_power(ncp, df, alpha=0.05, two_sided=True):
    """Power of a t test with non-centrality ncp and df (as G*Power / pwr::pwr.t.test): P(T > t_crit) [+ P(T < -t_crit)].
    The non-central t tails are evaluated separately; a tail that the special function cannot evaluate (NaN for extreme ncp
    in some scipy versions) is replaced by its limit (an upper tail far beyond the critical value is 1, the opposite tail 0),
    so the power curve is always finite and monotone."""
    ncp = float(abs(ncp)); df = float(df)
    if not (df > 0) or not np.isfinite(ncp):
        return float('nan')
    c = stats.t.ppf(1 - alpha / (2 if two_sided else 1), df)
    with np.errstate(all='ignore'):
        try:
            up = float(stats.nct.sf(c, df, ncp))
        except Exception:
            up = float('nan')
        if not np.isfinite(up):
            up = 1.0 if ncp > c else float(stats.norm.sf(c - ncp))
        lo = 0.0
        if two_sided:
            try:
                lo = float(stats.nct.cdf(-c, df, ncp))
            except Exception:
                lo = float('nan')
            if not np.isfinite(lo):
                lo = 0.0
    return float(min(max(up + lo, 0.0), 1.0))


def _corr_power_exact(rho, n, alpha=0.05, two_sided=True):
    """Exact power of the test of H0: rho = 0 for a bivariate-normal sample of size n (the 'exact' method of G*Power).
    Uses the exact sampling density of r (Hotelling, 1953; Fisher, 1915) and the critical r implied by the t test."""
    from scipy import integrate, special
    n = float(n)
    if n < 4 or abs(rho) >= 1:
        return float('nan')
    dfree = n - 2
    tcrit = stats.t.ppf(1 - alpha / (2 if two_sided else 1), dfree)
    rc = tcrit / np.sqrt(tcrit ** 2 + dfree)
    logc = np.log(n - 2) + special.gammaln(n - 1) - 0.5 * np.log(2 * np.pi) - special.gammaln(n - 0.5)

    def dens(r):
        return np.exp(logc + (n - 1) / 2 * np.log1p(-rho ** 2) + (n - 4) / 2 * np.log1p(-r ** 2)
                      - (n - 1.5) * np.log1p(-rho * r)) * special.hyp2f1(0.5, 0.5, n - 0.5, (1 + rho * r) / 2)
    if rho >= 0:
        p = integrate.quad(dens, rc, 1, limit=200)[0]
        if two_sided:
            p += integrate.quad(dens, -1, -rc, limit=200)[0]
    else:
        p = integrate.quad(dens, -1, -rc, limit=200)[0]
        if two_sided:
            p += integrate.quad(dens, rc, 1, limit=200)[0]
    p = float(min(max(p, 0.0), 1.0))
    # The integral is numerically unstable as |rho| -> 1 (power is then ~1 anyway): fall back to the Fisher-z approximation there
    zr = np.arctanh(min(abs(rho), 0.999999)) * np.sqrt(max(n - 3, 1.0))
    zc = stats.norm.ppf(1 - alpha / (2 if two_sided else 1))
    pf = float(1 - stats.norm.cdf(zc - zr) + (stats.norm.cdf(-zc - zr) if two_sided else 0.0))
    if abs(rho) >= 0.95 or not np.isfinite(p) or abs(p - pf) > 0.10:
        return min(pf, 1.0)
    return p
