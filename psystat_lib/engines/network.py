"""Network estimation, centrality, communities, bridge analysis and bootstrap."""
import numpy as np
import scipy.stats as stats
from PyQt6.QtWidgets import QLabel, QSizePolicy


# EXTENDED NETWORK ANALYSIS HELPERS
# Agent A: Centrality Charts
# Agent B: Bridge Analysis


# ── Network plot helpers: community detection, colours, text contrast ──────────
_SNA_POS_COLOR = '#2E9E5B'   # positive partial correlation (green, solid)
_SNA_NEG_COLOR = '#D64541'   # negative partial correlation (red, dashed)
_SNA_COMMUNITY_PALETTE = [   # light/medium tones so dark label text is always readable
    '#8FB8E8', '#F8B96B', '#C9A3D9', '#8FD6CF', '#F2DE7A', '#D2AE92',
    '#9CC4FF', '#FFB6EA', '#B4A7E0', '#D3D3D3', '#7FDCE6', '#E0A87C',
]


def _sna_community_color(idx):
    """Distinct colour per community (palette avoids the edge green/red)."""
    n = len(_SNA_COMMUNITY_PALETTE)
    if idx < n:
        return _SNA_COMMUNITY_PALETTE[idx]
    try:
        import matplotlib
        from matplotlib.colors import to_hex
        return to_hex(matplotlib.colormaps['tab20'](idx % 20))
    except Exception:
        return _SNA_COMMUNITY_PALETTE[idx % n]


def _sna_rel_luminance(hex_color):
    """WCAG relative luminance of a #RRGGBB colour."""
    h = hex_color.lstrip('#')
    chans = []
    for i in (0, 2, 4):
        c = int(h[i:i + 2], 16) / 255.0
        chans.append(c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4)
    return 0.2126 * chans[0] + 0.7152 * chans[1] + 0.0722 * chans[2]


def _sna_text_color(hex_color):
    """Black or white - whichever has the higher WCAG contrast on this colour."""
    try:
        L = _sna_rel_luminance(hex_color)
        return '#000000' if (L + 0.05) / 0.05 >= 1.05 / (L + 0.05) else '#FFFFFF'
    except Exception:
        return '#000000'


def _sna_detect_communities(G, order):
    """Return (membership {node: idx}, communities [[nodes]], modularity).

    Uses greedy modularity on |weight| (modularity needs non-negative weights).
    A graph with no edges is one group, not N singleton 'communities'.
    """
    import networkx as _nx
    nodes = list(G.nodes())
    if not nodes:
        return {}, [], 0.0
    rank = {n: i for i, n in enumerate(order)}
    if G.number_of_edges() == 0:
        return {n: 0 for n in nodes}, [nodes], 0.0
    H = _nx.Graph()
    H.add_nodes_from(nodes)
    for u, v, d in G.edges(data=True):
        w = abs(float(d.get('weight', 1.0)))
        if np.isfinite(w) and w > 0:
            H.add_edge(u, v, weight=w)
    try:
        comms = [sorted(c, key=lambda n: rank.get(n, 0))
                 for c in _nx.algorithms.community.greedy_modularity_communities(H, weight='weight')]
        comms.sort(key=lambda c: rank.get(c[0], 0))
        q = float(_nx.algorithms.community.modularity(H, comms, weight='weight'))
    except Exception:
        comms, q = [nodes], 0.0
    member = {}
    for i, c in enumerate(comms):
        for n in c:
            member[n] = i
    return member, comms, q


# NETWORK ESTIMATION  (Epskamp & Fried, 2018; Epskamp, Borsboom & Fried, 2018)
#   0  EBICglasso  (graphical lasso + extended BIC model selection)
#   1  Partial correlations, edges kept if significant (Bonferroni / Holm / BH-FDR / none)
#   2  Partial correlations, unregularised (|weight| threshold only)
#   3  Zero-order correlation network (|weight| threshold only)
# Correlation input: Pearson, Spearman, or Nonparanormal (rank-based normal scores).
_SNA_METHOD_NAMES = [
    "EBICglasso (recommended)",
    "Partial correlations - significant edges",
    "Partial correlations - unregularised",
    "Correlation network (zero-order)",
]
_SNA_METHOD_TIPS = [
    "EBICglasso: regularised partial correlations (graphical lasso, extended-BIC model selection). Recommended default.",
    "Unregularised partial correlations; an edge is kept only if its (multiple-testing adjusted) p-value is below alpha.",
    "Unregularised partial correlations; edges are filtered only by the minimum |edge weight| threshold.",
    "Zero-order correlation network; edges are filtered only by the minimum |edge weight| threshold.",
]
_SNA_CORR_NAMES = ["Pearson", "Spearman (rank-based)", "Nonparanormal (normal scores)"]
_SNA_ADJ_NAMES = ["Bonferroni", "Holm", "Benjamini-Hochberg (FDR)", "None (uncorrected)"]


def _sna_corr_matrix(X, corr_type):
    """Correlation matrix of an (n x p) array. 0 Pearson, 1 Spearman, 2 Nonparanormal.

    Spearman = Pearson on average ranks. Nonparanormal = Pearson on normal scores of the
    ranks (Gaussian copula / van der Waerden transform; Liu, Lafferty & Wasserman, 2009),
    a common choice for skewed or ordinal (e.g. Likert) data.
    """
    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    if corr_type in (1, 2):
        X = stats.rankdata(X, axis=0)
        if corr_type == 2:
            X = stats.norm.ppf(X / (n + 1.0))
    with np.errstate(all='ignore'):
        R = np.corrcoef(X, rowvar=False)
    return np.atleast_2d(R)


def _sna_adjust_p(p, how):
    """Multiple-testing adjustment. 0 Bonferroni, 1 Holm, 2 Benjamini-Hochberg, 3 none."""
    p = np.asarray(p, dtype=float)
    m = len(p)
    if m == 0 or how == 3:
        return p
    if how == 0:
        return np.minimum(p * m, 1.0)
    order = np.argsort(p)
    ps = p[order]
    if how == 1:
        adj_sorted = np.maximum.accumulate((m - np.arange(m)) * ps)
    else:
        adj_sorted = np.minimum.accumulate((ps * m / (np.arange(m) + 1.0))[::-1])[::-1]
    adj = np.empty(m)
    adj[order] = np.minimum(adj_sorted, 1.0)
    return adj


def _sna_ebic_glasso(R, n, gamma=0.5, nlambda=100, ratio=0.01, lambdas=None):
    """EBICglasso as in qgraph::EBICglasso (Foygel & Drton, 2010).

    Fits the graphical lasso over a log-spaced lambda path (lambda_max = largest absolute
    off-diagonal correlation; lambda_min = ratio * lambda_max) and keeps the model with the
    lowest extended BIC:  EBIC = -2 L + E log(n) + 4 gamma E log(p).
    Returns (partial-correlation matrix with zero diagonal, info dict).
    """
    import warnings as _w
    from sklearn.covariance import graphical_lasso
    R = np.asarray(R, dtype=float)
    p = R.shape[0]
    iu = np.triu_indices(p, 1)
    if lambdas is None:
        lmax = float(np.abs(R[iu]).max()) if len(iu[0]) else 0.0
        if lmax <= 1e-12:
            return np.zeros((p, p)), {'lambda': 0.0, 'ebic': float('nan'), 'n_edges': 0}
        lambdas = np.exp(np.linspace(np.log(lmax), np.log(lmax * ratio), nlambda))
    best = None
    for lam in lambdas:
        try:
            with _w.catch_warnings():
                _w.simplefilter('ignore')
                _, Theta = graphical_lasso(R, alpha=float(lam), max_iter=100, tol=1e-4, enet_tol=1e-4)
        except (FloatingPointError, ValueError, np.linalg.LinAlgError):
            continue
        sign, logdet = np.linalg.slogdet(Theta)
        if sign <= 0 or not np.isfinite(logdet):
            continue
        E = int(np.sum(np.abs(Theta[iu]) > 1e-10))
        loglik = n / 2.0 * (logdet - np.trace(R @ Theta))
        ebic = -2.0 * loglik + E * np.log(n) + 4.0 * gamma * E * np.log(p)
        if best is None or ebic < best[0]:
            best = (ebic, float(lam), Theta, E)
    if best is None:
        raise RuntimeError("EBICglasso could not be fitted (the graphical lasso did not converge). "
                           "Check for duplicated or perfectly collinear variables.")
    ebic, lam, Theta, E = best
    d = np.sqrt(np.abs(np.diag(Theta)))
    W = -Theta / np.outer(d, d)
    W[np.abs(Theta) <= 1e-10] = 0.0
    np.fill_diagonal(W, 0.0)
    W = (W + W.T) / 2.0
    return W, {'lambda': lam, 'ebic': float(ebic), 'n_edges': E}


def _sna_estimate(X, method, corr_type, gamma=0.5, alpha=0.05, adjust=0, nlambda=100, lambdas=None):
    """Estimate a network. Returns (weight matrix with zero diagonal, info dict)."""
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    R = _sna_corr_matrix(X, corr_type)
    if not np.all(np.isfinite(R)):
        raise ValueError("Non-finite correlations (a variable has zero variance).")
    info = {'R': R, 'n': n}
    if method == 0:
        W, i2 = _sna_ebic_glasso(R, n, gamma, nlambda=nlambda, lambdas=lambdas)
        info.update(i2)
        return W, info
    if method == 3:
        W = R.copy()
        np.fill_diagonal(W, 0.0)
        return W, info
    if float(np.linalg.eigvalsh(R).min()) < 1e-8:
        raise np.linalg.LinAlgError("Correlation matrix is singular.")
    P = np.linalg.inv(R)
    d = np.sqrt(np.abs(np.diag(P)))
    pc = -P / np.outer(d, d)
    np.fill_diagonal(pc, 0.0)
    if method == 2:
        return pc, info
    df = n - p
    if df < 1:
        raise ValueError("Significance testing of partial correlations needs more observations than variables.")
    iu = np.triu_indices(p, 1)
    r = np.clip(pc[iu], -0.999999, 0.999999)
    t = r * np.sqrt(df / (1.0 - r ** 2))
    pv = 2.0 * stats.t.sf(np.abs(t), df)
    padj = _sna_adjust_p(pv, adjust)
    W = np.zeros((p, p))
    W[iu] = np.where(padj < alpha, pc[iu], 0.0)
    W = W + W.T
    return W, info


def _sna_centrality_arrays(W):
    """Strength, Closeness, Betweenness for a weight matrix (path length = 1/|weight|, as in qgraph)."""
    import networkx as _nx
    p = W.shape[0]
    G = _nx.Graph()
    G.add_nodes_from(range(p))
    for i, j in zip(*np.nonzero(np.triu(W, 1))):
        G.add_edge(int(i), int(j), weight=float(W[i, j]), dist=1.0 / abs(float(W[i, j])))
    clo = _nx.closeness_centrality(G, distance='dist')
    bet = _nx.betweenness_centrality(G, weight='dist')
    return {
        'Strength': np.abs(W).sum(axis=1),
        'Closeness': np.array([clo[i] for i in range(p)]),
        'Betweenness': np.array([bet[i] for i in range(p)]),
    }


def _sna_bootstrap(X, method, corr_type, gamma, alpha, adjust, threshold, base_lambda, base_W,
                   nboot=100, progress_cb=None, seed=12345):
    """Epskamp, Borsboom & Fried (2018): nonparametric bootstrap (edge-weight accuracy) and
    case-dropping bootstrap (centrality stability, CS-coefficient).

    For EBICglasso each resample is fitted on a narrow lambda window around the lambda chosen
    for the original sample (a speed-up; the full path is used for the main network).
    Returns None if cancelled via progress_cb.
    """
    rng = np.random.default_rng(seed)
    n, p = X.shape
    iu = np.triu_indices(p, 1)
    props = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    lam_win = None
    if method == 0 and base_lambda and base_lambda > 0:
        lam_win = np.geomspace(base_lambda * 2.5, base_lambda / 4.0, 12)

    def fit(Xs):
        try:
            W, _ = _sna_estimate(Xs, method, corr_type, gamma, alpha, adjust, lambdas=lam_win)
        except Exception:
            return None
        if threshold > 0:
            W = np.where(np.abs(W) >= threshold, W, 0.0)
        return W

    total = nboot * (1 + len(props))
    done = 0
    edge_boot, n_failed = [], 0
    for _ in range(nboot):
        W = fit(X[rng.integers(0, n, n)])
        if W is None:
            n_failed += 1
        else:
            edge_boot.append(W[iu])
        done += 1
        if progress_cb and not progress_cb(done, total):
            return None

    base_c = _sna_centrality_arrays(base_W)
    corr = {c: {pr: [] for pr in props} for c in base_c}
    for pr in props:
        m = int(min(n, max(round(n * (1 - pr)), p + 2)))
        for _ in range(nboot):
            W = fit(X[rng.choice(n, size=m, replace=False)])
            if W is None:
                n_failed += 1
            else:
                ca = _sna_centrality_arrays(W)
                for c in base_c:
                    a, b = base_c[c], ca[c]
                    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
                        r = 0.0                      # undefined correlation counts as failure (conservative)
                    else:
                        r = float(np.corrcoef(a, b)[0, 1])
                    corr[c][pr].append(r)
            done += 1
            if progress_cb and not progress_cb(done, total):
                return None

    cs = {}
    for c in base_c:
        ok = [pr for pr in props if len(corr[c][pr]) and np.mean(np.array(corr[c][pr]) >= 0.7) >= 0.95]
        cs[c] = max(ok) if ok else 0.0
    return {'edge_boot': np.array(edge_boot), 'iu': iu, 'props': props, 'corr': corr, 'cs': cs,
            'n_failed': n_failed, 'nboot': nboot}


def _sna_boot_figure(res, variables, W_main, is_dark):
    """Left: bootstrapped 95% intervals of edge weights. Right: centrality stability curves."""
    from matplotlib.figure import Figure
    txt = 'white' if is_dark else '#1E293B'
    bg = '#1F2937' if is_dark else 'white'
    axbg = '#374151' if is_dark else '#F8FAFC'
    iu = res['iu']
    w_all = W_main[iu]
    present = np.nonzero(w_all)[0]
    present = present[np.argsort(-np.abs(w_all[present]))][:30]
    fig = Figure(figsize=(13, max(5.5, 0.28 * len(present) + 2.5)))
    fig.patch.set_facecolor(bg)

    ax1 = fig.add_subplot(1, 2, 1)
    ax1.set_facecolor(axbg)
    eb = res['edge_boot']
    if len(present) and len(eb):
        ys = np.arange(len(present))[::-1]
        for y, k in zip(ys, present):
            lo, hi = np.percentile(eb[:, k], [2.5, 97.5])
            ax1.hlines(y, lo, hi, color='#4A7CA8' if not is_dark else '#93C5FD', linewidth=2.2)
            ax1.plot(w_all[k], y, 'o', color='#1D4ED8' if not is_dark else '#FBBF24', markersize=5, zorder=3)
        ax1.set_yticks(ys)
        ax1.set_yticklabels([f"{variables[iu[0][k]]} \u2013 {variables[iu[1][k]]}" for k in present], fontsize=7.5)
        ax1.axvline(0, color='grey', alpha=0.6, linewidth=0.9)
    else:
        ax1.text(0.5, 0.5, "No edges to display", ha='center', va='center', color=txt, transform=ax1.transAxes)
    ax1.set_title(f"Bootstrapped 95% intervals of edge weights\n(top {len(present)} edges, {len(eb)} resamples)",
                  color=txt, fontsize=10, fontweight='bold')
    ax1.set_xlabel("Edge weight", color=txt)

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.set_facecolor(axbg)
    cols = {'Strength': '#2E75B6', 'Closeness': '#E69F00', 'Betweenness': '#9B59B6'}
    props = res['props']
    for c, series in res['corr'].items():
        mean, lo, hi = [], [], []
        for pr in props:
            a = np.array(series[pr]) if len(series[pr]) else np.array([0.0])
            mean.append(a.mean())
            lo.append(np.percentile(a, 2.5))
            hi.append(np.percentile(a, 97.5))
        ax2.plot(props, mean, '-o', color=cols.get(c, '#888888'), markersize=4, linewidth=1.8,
                 label=f"{c} (CS = {res['cs'][c]:.2f})")
        ax2.fill_between(props, lo, hi, color=cols.get(c, '#888888'), alpha=0.18)
    ax2.axhline(0.7, color='grey', linestyle='--', linewidth=1)
    ax2.set_ylim(-0.1, 1.02)
    ax2.set_title("Centrality stability (case-dropping bootstrap)", color=txt, fontsize=10, fontweight='bold')
    ax2.set_xlabel("Proportion of cases dropped", color=txt)
    ax2.set_ylabel("Mean correlation with original centrality", color=txt)
    leg = ax2.legend(fontsize=8, loc='lower left', facecolor=bg, edgecolor='#4B5563' if is_dark else '#CBD5E1')
    for t in leg.get_texts():
        t.set_color(txt)
    for ax in (ax1, ax2):
        ax.tick_params(colors=txt, labelsize=8)
        for sp in ax.spines.values():
            sp.set_edgecolor('#4B5563' if is_dark else '#CBD5E1')
    fig.set_layout_engine("tight")
    return fig


def _sna_boot_summary_html(res, variables, W_main, method_idx):
    """HTML body: CS-coefficients and edge-weight intervals."""
    esc = __import__('html').escape
    iu = res['iu']
    eb = res['edge_boot']
    out = "<h2>Bootstrap Accuracy &amp; Stability</h2>"
    out += (f"<p><b>Resamples:</b> {res['nboot']} per analysis | <b>Failed fits (skipped):</b> {res['n_failed']}</p>")
    out += "<h3>Centrality Stability (CS-coefficient)</h3><table class='apa'><tr><th>Centrality</th><th>CS-coefficient</th><th>Evaluation</th></tr>"
    for c, v in res['cs'].items():
        ev = "Good (\u2265 0.50)" if v >= 0.5 else ("Acceptable (\u2265 0.25)" if v >= 0.25 else "Unstable - do not interpret")
        out += f"<tr><td style='text-align:left;'>{c}</td><td>{v:.2f}</td><td>{ev}</td></tr>"
    out += ("</table><div class='interpret'><i>Note.</i> The CS-coefficient is the maximum proportion of cases that can be "
            "dropped while, with 95% certainty, the correlation between the original and subset centrality indices stays "
            "\u2265 0.70 (proportions tested in steps of 0.1). It should be above 0.25 and preferably above 0.50 "
            "(Epskamp, Borsboom &amp; Fried, 2018). An undefined correlation (e.g. an empty network) counts as a failure.</div>")
    w_all = W_main[iu]
    present = np.nonzero(w_all)[0]
    present = present[np.argsort(-np.abs(w_all[present]))]
    if len(present) and len(eb):
        out += "<h3>Edge-Weight Accuracy</h3><table class='apa'><tr><th>Edge</th><th>Weight</th><th>95% CI lower</th><th>95% CI upper</th><th>Inclusion (%)</th></tr>"
        for k in present:
            lo, hi = np.percentile(eb[:, k], [2.5, 97.5])
            incl = 100.0 * float(np.mean(eb[:, k] != 0))
            out += (f"<tr><td style='text-align:left;'>{esc(str(variables[iu[0][k]]))} \u2013 {esc(str(variables[iu[1][k]]))}</td>"
                    f"<td>{w_all[k]:.3f}</td><td>{lo:.3f}</td><td>{hi:.3f}</td><td>{incl:.0f}</td></tr>")
        out += "</table>"
        if method_idx in (0, 1):
            out += ("<div class='interpret'><i>Note.</i> Intervals are percentile bootstrap intervals. For regularised or "
                    "thresholded estimates they describe the <b>accuracy</b> of edge weights and should <b>not</b> be read as "
                    "significance tests (a zero inside the interval does not mean the edge is absent). "
                    "<b>Inclusion</b> is the percentage of resamples in which the edge was retained. "
                    "For EBICglasso each resample was fitted on a restricted &lambda; window around the original solution.</div>")
        else:
            out += ("<div class='interpret'><i>Note.</i> Percentile bootstrap intervals of the edge weights. "
                    "Narrow intervals indicate accurate estimates.</div>")
    return out


def _sna_addrow(form, label, widget):
    """Add a labelled control as two full-width rows (label above field). Keeps long labels fully visible in
    narrow side panels, independent of the app-wide form-layout adjustments."""
    if label:
        lb = QLabel(label)
        lb.setWordWrap(True)
        lb.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        form.addRow(lb)
        widget.setAccessibleName(label.strip(" :"))
    form.addRow(widget)


def _sna_draw_centrality_charts(G, strength, bet, clo, is_dark_mode, make_zoomable_chart):
    """Agent A: Strength / Betweenness / Closeness horizontal bar charts."""
    from matplotlib.figure import Figure

    metrics = [
        ("Strength",    strength),
        ("Betweenness", bet),
        ("Closeness",   clo),
    ]

    fig = Figure(figsize=(12, 5))
    fig.suptitle("Centrality Indices", fontsize=13, fontweight='bold',
                 color='white' if is_dark_mode else '#1E293B')

    if is_dark_mode:
        fig.patch.set_facecolor('#1F2937')
    else:
        fig.patch.set_facecolor('white')

    for idx, (title, data_dict) in enumerate(metrics, 1):
        ax = fig.add_subplot(1, 3, idx)
        ax.set_facecolor('#374151' if is_dark_mode else '#F8FAFC')

        text_col = 'white' if is_dark_mode else '#1E293B'

        # Sort descending (top = highest)
        nodes_sorted = sorted(data_dict.keys(), key=lambda n: data_dict.get(n, 0))
        values = [data_dict.get(n, 0) for n in nodes_sorted]

        bars = ax.barh(nodes_sorted, values,
                       color='#6EA8D8', edgecolor='#4A7CA8', linewidth=0.5, height=0.6)

        ax.axvline(0, color='grey', alpha=0.3, linewidth=0.8)
        ax.set_title(title, fontsize=11, fontweight='bold', color=text_col, pad=8)
        ax.tick_params(colors=text_col, labelsize=8)
        for spine in ax.spines.values():
            spine.set_edgecolor('#4B5563' if is_dark_mode else '#CBD5E1')
        ax.xaxis.label.set_color(text_col)
        ax.yaxis.label.set_color(text_col)
        for lbl in ax.get_xticklabels() + ax.get_yticklabels():
            lbl.set_color(text_col)
            lbl.set_fontsize(9 if idx == 1 else 8)

    fig.set_layout_engine("tight", rect=[0, 0, 1, 0.93])
    return make_zoomable_chart(fig)


def _sna_weighted_betweenness(G):
    """Weighted betweenness using distance = 1/|weight| (signed weights would raise)."""
    import networkx as _nx
    D = _nx.Graph()
    D.add_nodes_from(G.nodes())
    for u, v, d in G.edges(data=True):
        D.add_edge(u, v, dist=1.0 / max(abs(d.get('weight', 1.0)), 1e-6))
    return _nx.betweenness_centrality(D, weight='dist', normalized=False)


def _sna_compute_bridge(G, membership=None):
    """
    Agent 4 (fixed): Compute bridge strength and bridge betweenness.
    Falls back gracefully when all nodes land in a single community:
    in that case Bridge Strength = raw weighted degree (so the chart
    always shows meaningful data), and Bridge Betweenness = standard
    betweenness centrality normalised to [0, N-paths].
    """
    import networkx as _nx

    all_nodes = list(G.nodes())
    zero_s = {n: 0.0 for n in all_nodes}
    zero_b = {n: 0.0 for n in all_nodes}

    if G.number_of_nodes() < 2:
        return zero_s, zero_b

    # Raw weighted strength (always computed — used as fallback)
    raw_strength = {}
    for node in all_nodes:
        raw_strength[node] = sum(
            abs(G[node][nb].get('weight', 1.0)) for nb in G[node]
        )

    if G.number_of_edges() == 0:
        return raw_strength, zero_b

    # Use the SAME grouping as the network plot (user subscales, or communities detected on |weight|).
    # (Detection on signed weights fails silently and collapsed everything into one community.)
    try:
        if membership:
            _names = list(dict.fromkeys(membership.get(n) for n in all_nodes))
            communities = [[n for n in all_nodes if membership.get(n) == g] for g in _names]
        else:
            _m, communities, _q = _sna_detect_communities(G, all_nodes)
    except Exception:
        communities = []

    single_community = len(communities) < 2

    if single_community:
        # No inter-community edges — show weighted degree and standard betweenness
        # so the chart is informative rather than blank.
        try:
            bet_raw = _sna_weighted_betweenness(G)
        except Exception:
            bet_raw = zero_b
        return raw_strength, bet_raw

    # Map node -> community index
    node_comm = {}
    for ci, comm in enumerate(communities):
        for node in comm:
            node_comm[node] = ci

    # Bridge Strength: |weight| of edges that cross community boundaries
    bridge_strength = {n: 0.0 for n in all_nodes}
    for u, v, edata in G.edges(data=True):
        if node_comm.get(u, -1) != node_comm.get(v, -2):
            w = abs(edata.get('weight', 1.0))
            bridge_strength[u] = bridge_strength.get(u, 0.0) + w
            bridge_strength[v] = bridge_strength.get(v, 0.0) + w

    # If bridge_strength is all zeros (edges exist but no cross-community ones
    # despite >1 community), fall back to raw strength so chart is not blank.
    if all(v == 0.0 for v in bridge_strength.values()):
        bridge_strength = raw_strength

    # Bridge Betweenness: shortest inter-community paths passing through v
    bridge_bet = {n: 0.0 for n in all_nodes}
    nodes_list = all_nodes
    for i, s in enumerate(nodes_list):
        for t in nodes_list[i + 1:]:
            if node_comm.get(s, -1) == node_comm.get(t, -2):
                continue
            try:
                path = _nx.shortest_path(G, s, t)
                for interior in path[1:-1]:
                    bridge_bet[interior] = bridge_bet.get(interior, 0.0) + 1.0
            except Exception:
                pass

    # If bridge_bet is all zeros fall back to standard betweenness
    if all(v == 0.0 for v in bridge_bet.values()):
        try:
            bridge_bet = _sna_weighted_betweenness(G)
        except Exception:
            pass

    return bridge_strength, bridge_bet


def _sna_draw_bridge_charts(G, bridge_strength, bridge_bet, is_dark_mode, make_zoomable_chart):
    """Agent 4 (fixed): Bridge Strength and Bridge Betweenness horizontal bar charts."""
    from matplotlib.figure import Figure

    panels = [
        ("Bridge Strength",    bridge_strength,  '#E8A87C', '#C4855A'),
        ("Bridge Betweenness", bridge_bet,        '#7EC8C8', '#4A9B9B'),
    ]

    n_nodes = G.number_of_nodes()
    fig_h   = max(4.5, n_nodes * 0.45 + 1.5)  # scale height to number of nodes
    fig = Figure(figsize=(12, fig_h))
    fig.suptitle("Bridge Analysis", fontsize=13, fontweight='bold',
                 color='white' if is_dark_mode else '#1E293B', y=0.98)

    fig.patch.set_facecolor('#1F2937' if is_dark_mode else 'white')
    text_col = 'white' if is_dark_mode else '#1E293B'
    ax_bg    = '#374151' if is_dark_mode else '#F8FAFC'
    sp_col   = '#4B5563' if is_dark_mode else '#CBD5E1'

    for idx, (title, data_dict, bar_col, edge_col) in enumerate(panels, 1):
        ax = fig.add_subplot(1, 2, idx)
        ax.set_facecolor(ax_bg)
        for sp in ax.spines.values():
            sp.set_edgecolor(sp_col)

        if not data_dict:
            ax.text(0.5, 0.5, "No data", ha='center', va='center',
                    color=text_col, transform=ax.transAxes, fontsize=11)
            ax.set_title(title, fontsize=11, fontweight='bold', color=text_col, pad=8)
            continue

        # Sort descending (highest at top)
        nodes_sorted = sorted(data_dict.keys(),
                              key=lambda n: data_dict.get(n, 0.0), reverse=True)
        values = [data_dict.get(n, 0.0) for n in nodes_sorted]

        # Draw bars bottom-to-top so highest stays at top visually with barh
        nodes_plot  = list(reversed(nodes_sorted))
        values_plot = list(reversed(values))

        bars = ax.barh(nodes_plot, values_plot,
                       color=bar_col, edgecolor=edge_col,
                       linewidth=0.6, height=0.6, alpha=0.88)

        # Value labels on bars
        x_max = max(abs(v) for v in values_plot) if values_plot else 1
        for bar, val in zip(bars, values_plot):
            label = f"{val:.3f}" if abs(val) < 10 else f"{val:.1f}"
            x_pos = bar.get_width() + x_max * 0.015
            ax.text(x_pos, bar.get_y() + bar.get_height() / 2,
                    label, va='center', ha='left',
                    color=text_col, fontsize=7.5)

        ax.axvline(0, color='grey', alpha=0.35, linewidth=0.8)
        ax.set_title(title, fontsize=11, fontweight='bold', color=text_col, pad=8)
        ax.tick_params(colors=text_col, labelsize=8.5)
        ax.set_xlim(left=0, right=x_max * 1.22)
        for lbl in ax.get_xticklabels() + ax.get_yticklabels():
            lbl.set_color(text_col)
            lbl.set_fontsize(9)

    fig.set_layout_engine("tight", rect=[0, 0, 1, 0.95], h_pad=1.2, w_pad=2.0)
    return make_zoomable_chart(fig)
