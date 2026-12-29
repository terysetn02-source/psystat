"""Bayes factors and posteriors."""
import numpy as np


# BAYESIAN REPORTING HELPERS  (APA 7 / van Doorn et al., 2021 reporting guidance)
#   exact posteriors on a grid; Bayes factors; prior specification strings
def _bayes_trapz(y, x):
    f = getattr(np, 'trapezoid', None) or np.trapz
    return f(y, x)


def _bayes_grid_summary(x, dens, level=0.95):
    """Posterior summaries from an (unnormalised) density on a grid.
    Returns mean, median, equal-tailed interval, highest-density interval (shortest interval) and P(x > 0)."""
    x = np.asarray(x, dtype=float)
    d = np.asarray(dens, dtype=float)
    o = np.argsort(x)
    x, d = x[o], d[o]
    d = np.where(np.isfinite(d) & (d > 0), d, 0.0)
    area = _bayes_trapz(d, x)
    d = d / area
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (d[1:] + d[:-1]) * np.diff(x))])
    cdf = cdf / cdf[-1]
    mean = float(_bayes_trapz(x * d, x))
    median = float(np.interp(0.5, cdf, x))
    a = (1 - level) / 2
    eti = (float(np.interp(a, cdf, x)), float(np.interp(1 - a, cdf, x)))
    j = np.searchsorted(cdf, cdf + level)
    ok = j < len(x)
    idx = np.nonzero(ok)[0]
    widths = x[j[ok]] - x[idx]
    k = int(np.argmin(widths))
    hdi = (float(x[idx[k]]), float(x[j[ok][k]]))
    p_pos = float(1.0 - np.interp(0.0, x, cdf))
    return {'mean': mean, 'median': median, 'eti': eti, 'hdi': hdi, 'p_pos': p_pos}


def _bayes_corr(r, n, kappa=1.0):
    """Exact Bayesian inference for a Pearson correlation (Ly, Verhagen & Wagenmakers, 2016).

    Prior: stretched beta, rho ~ 2*Beta(1/kappa, 1/kappa) - 1 on (-1, 1); kappa = 1 is the uniform prior
    (JASP / pingouin default).  Likelihood: exact sampling density of r given rho.
    Returns BF10, BF01 and posterior summaries of rho (mean, median, 95% equal-tailed and HDI credible intervals).
    """
    from scipy.special import gammaln, hyp2f1, betaln
    r = float(np.clip(r, -0.999999, 0.999999))
    n = int(n)
    s = (1 - r * r) / np.sqrt(max(n, 2))
    g = np.concatenate([np.linspace(-1, 1, 6001),
                        np.linspace(max(-1, r - 10 * s), min(1, r + 10 * s), 6001)])
    rho = np.unique(np.clip(g, -0.999999, 0.999999))

    def loglik(p):
        return (np.log(n - 2) + gammaln(n - 1) - 0.5 * np.log(2 * np.pi) - gammaln(n - 0.5)
                + 0.5 * (n - 1) * np.log1p(-p * p) + 0.5 * (n - 4) * np.log1p(-r * r)
                - (n - 1.5) * np.log1p(-p * r) + np.log(hyp2f1(0.5, 0.5, n - 0.5, (1 + p * r) / 2)))
    a = 1.0 / kappa
    u = (rho + 1) / 2
    logprior = (a - 1) * np.log(u) + (a - 1) * np.log1p(-u) - betaln(a, a) - np.log(2.0)
    ll = loglik(rho)
    ll0 = float(loglik(np.array([0.0]))[0])
    _L = ll + logprior - ll0
    _L = np.where(np.isfinite(_L), _L, -np.inf)
    _M = float(np.max(_L))
    with np.errstate(over='ignore'):
        bf10 = float(np.exp(_M) * _bayes_trapz(np.exp(_L - _M), rho))   # log-scale scaling: no overflow for strong correlations
    post = np.exp(ll + logprior - np.max(ll + logprior))
    out = _bayes_grid_summary(rho, post)
    out.update({'bf10': bf10, 'bf01': 1.0 / bf10 if bf10 > 0 else np.inf, 'kappa': kappa})
    return out


def _nct_logpdf_gh(t, df, nc):
    """Log density of the non-central t distribution, log f(t; df, nc), for a vector of non-centrality parameters.

    Uses f(t) = int_0^inf phi(t*s - nc) * s * f_S(s) ds with S = sqrt(chi2_df / df). The log-integrand is concave in s, its mode
    has a closed form, and the integral is evaluated by 96-node Gauss-Hermite quadrature centred on the mode (log-sum-exp), so it
    never overflows. Accurate to ~1e-8 on the log scale for df >= 20 (checked against scipy where scipy is finite)."""
    from scipy.special import gammaln
    t = float(t); nu = float(df)
    lam = np.atleast_1d(np.asarray(nc, dtype=float))
    A = t * t + nu
    m = (t * lam + np.sqrt(t * t * lam * lam + 4.0 * nu * A)) / (2.0 * A)
    x, wq = np.polynomial.hermite.hermgauss(96)
    sig = 1.0 / np.sqrt(A + nu / m ** 2)
    s = m[:, None] + np.sqrt(2.0) * sig[:, None] * x[None, :]
    with np.errstate(all='ignore'):
        h = (-0.5 * np.log(2 * np.pi) - 0.5 * (t * s - lam[:, None]) ** 2 + np.log(s)
             + (nu / 2 - 1) * np.log(nu * s * s) - nu * s * s / 2 - (nu / 2) * np.log(2.0) - gammaln(nu / 2)
             + np.log(2 * nu * s))
    h = np.where(s > 0, h, -np.inf)
    g = h + x[None, :] ** 2 + np.log(wq)[None, :]
    mx = g.max(axis=1)
    return mx + np.log(np.exp(g - mx[:, None]).sum(axis=1)) + np.log(np.sqrt(2.0) * sig)


def _nct_logpdf(t, df, nc):
    """Overflow-safe non-central t log density. scipy >= 1.15 (Boost) raises OverflowError for large non-centrality parameters,
    so for df >= 20 the stable quadrature above is used throughout; for small df scipy is used and any element it cannot
    evaluate falls back to the quadrature."""
    from scipy import stats as _st
    nc = np.atleast_1d(np.asarray(nc, dtype=float))
    if df >= 20:
        return _nct_logpdf_gh(t, df, nc)
    try:
        with np.errstate(all='ignore'):
            out = np.asarray(_st.nct.logpdf(t, df, nc), dtype=float)
    except Exception:
        out = np.full(nc.shape, np.nan)
    bad = ~np.isfinite(out)
    for i in np.nonzero(bad)[0]:
        try:
            with np.errstate(all='ignore'):
                v = float(_st.nct.logpdf(t, df, nc[i]))
        except Exception:
            v = np.nan
        out[i] = v if np.isfinite(v) else float(_nct_logpdf_gh(t, df, nc[i:i + 1])[0])
    return out


def _bayes_t(t, n_eff, df, r=0.707):
    """Bayesian t-test (Rouder et al., 2009): JZS prior delta ~ Cauchy(0, r).
    t = pooled/paired t statistic; n_eff = n1*n2/(n1+n2) (independent) or n (paired / one sample).
    Returns BF10, BF01 and posterior summaries of the standardised effect size delta."""
    from scipy import stats as _st
    t = float(t)
    d_hat = t / np.sqrt(n_eff)
    se = 1.0 / np.sqrt(n_eff)
    g = np.concatenate([np.linspace(-6, 6, 4001),
                        np.linspace(d_hat - 12 * se, d_hat + 12 * se, 4001)])
    delta = np.unique(g)
    ll = _nct_logpdf(t, df, delta * np.sqrt(n_eff))
    ll0 = float(_st.t.logpdf(t, df))
    ll = np.where(np.isfinite(ll), ll, -np.inf)
    logprior = _st.cauchy.logpdf(delta, scale=r)
    _L = ll + logprior - ll0
    _M = float(np.max(_L))
    with np.errstate(over='ignore'):
        bf10 = float(np.exp(_M) * _bayes_trapz(np.exp(_L - _M), delta))   # log-scale scaling: no overflow for very large t
    post = np.exp(ll + logprior - np.max(ll + logprior))
    out = _bayes_grid_summary(delta, post)
    out.update({'bf10': bf10, 'bf01': 1.0 / bf10 if bf10 > 0 else np.inf, 'r': r})
    return out


def _bayes_fmt_bf(x):
    """Bayes factors: fixed decimals in a readable range, scientific notation otherwise."""
    if x is None or not np.isfinite(x):
        return "> 1e308" if (x is not None and np.isposinf(x)) else "\u2014"
    if x >= 1e5 or x < 0.001:
        return f"{x:.2e}"
    if x >= 1000:
        return f"{x:,.0f}"
    return f"{x:.3f}"


def _bayes_narrative(bf10):
    """Plain-language statement of the evidence, expressed on the favoured hypothesis' scale."""
    if bf10 is not None and np.isposinf(bf10):
        return "The data are overwhelmingly more likely under H\u2081 than under H\u2080 (BF\u2081\u2080 > 1e308)."
    if bf10 is None or not np.isfinite(bf10) or bf10 <= 0:
        return ""
    if bf10 >= 1:
        return f"The data are {_bayes_fmt_bf(bf10)} times more likely under H\u2081 than under H\u2080 (BF\u2081\u2080 = {_bayes_fmt_bf(bf10)})."
    bf01 = 1.0 / bf10
    return (f"The data are {_bayes_fmt_bf(bf01)} times more likely under H\u2080 than under H\u2081 "
            f"(BF\u2080\u2081 = 1 / BF\u2081\u2080 = 1 / {_bayes_fmt_bf(bf10)} = {_bayes_fmt_bf(bf01)}).")


def _jzs_bf_lm(R2, n, p, r=0.35355339059327373):
    """Exact JZS Bayes factor (BF10) of a linear model with p predictors versus the intercept-only model
    (Liang et al., 2008: Zellner-Siow mixture of g-priors, g ~ InvGamma(1/2, n r^2 / 2)); equals
    BayesFactor::lmBF(rscaleCont = r). Default r = sqrt(2)/4 (BayesFactor 'medium')."""
    from scipy import integrate, special
    if p <= 0:
        return 1.0
    a = n * r ** 2 / 2.0

    def f(lg):
        g = np.exp(lg)
        lb = 0.5 * (n - 1 - p) * np.log1p(g) - 0.5 * (n - 1) * np.log1p((1 - R2) * g)
        lp = 0.5 * np.log(a) - special.gammaln(0.5) - 1.5 * lg - a / g
        return np.exp(lb + lp + lg)
    return float(integrate.quad(f, -40, 40, limit=500)[0])


def _jzs_bf_anova(groups, y, r=0.5):
    """Exact JZS Bayes factor for a one-way fixed-effects ANOVA (Rouder, Morey, Speckman & Province, 2012);
    equals BayesFactor::anovaBF(rscaleFixed = r), default r = 1/2 ('medium')."""
    from scipy import integrate, special
    y = np.asarray(y, dtype=float)
    lev = sorted(set(groups))
    X = np.column_stack([(np.asarray(groups) == l).astype(float) for l in lev])
    X = X - X.mean(axis=0)
    yc = y - y.mean()
    n = len(y)
    d, V = np.linalg.eigh(X.T @ X)
    d = np.clip(d, 0, None)
    w = (V.T @ (X.T @ yc)) ** 2
    yy = float(yc @ yc)

    def f(lg):
        g = np.exp(lg)
        lb = -0.5 * np.sum(np.log1p(g * d)) + 0.5 * (n - 1) * (np.log(yy) - np.log(yy - np.sum(g * w / (1 + g * d))))
        lp = 0.5 * np.log(r ** 2 / 2) - special.gammaln(0.5) - 1.5 * lg - r ** 2 / (2 * g)
        return np.exp(lb + lp + lg)
    return float(integrate.quad(f, -40, 40, limit=500, points=[-5, 0, 5])[0])
