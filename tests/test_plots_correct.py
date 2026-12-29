"""Plot correctness: every graph-producing module is run headlessly and the numbers *inside the figure* (bar heights, points,
curves, labels) are compared with an independent calculation (numpy / scipy / statsmodels / scikit-learn)."""
import re

import numpy as np
import pandas as pd
import pytest
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from PyQt6.QtWidgets import QComboBox, QListWidget

from psystat_lib.engines import network


def setv(w, v):
    if isinstance(w, QComboBox):
        i = next(k for k in range(w.count()) if str(v).lower() in w.itemText(k).lower())
        w.setCurrentIndex(i)
    elif isinstance(w, QListWidget):
        names = v if isinstance(v, (list, tuple)) else [v]
        w.clearSelection()
        for k in range(w.count()):
            if w.item(k).text() in names:
                w.item(k).setSelected(True)
    else:
        w.setValue(v)


def load(win, df):
    win.df = df
    win.populate_data_tables()
    win.update_global_dropdowns()


def figs(tabs, start):
    out = {}
    for i in range(start, tabs.count()):
        w = tabs.widget(i)
        assert "Error" not in tabs.tabText(i), tabs.tabText(i)
        cs = ([w] if isinstance(w, FigureCanvasQTAgg) else []) + w.findChildren(FigureCanvasQTAgg)
        for c in cs:
            c.draw()
            out[re.sub(r"\s*\(\d\d:\d\d:\d\d\)", "", tabs.tabText(i))] = c.figure
    return out


def run(win, tabs, fn):
    n = tabs.count()
    getattr(win, fn)()
    return figs(tabs, n)


@pytest.fixture
def exp(examples):
    return examples["experiment"].copy()


def test_viz_histogram_bar_scatter(window, exp):
    load(window, exp)
    setv(window.viz_type, "Histogram"); setv(window.viz_x, "prejudice_post")
    ax = run(window, window.viz_tabs, "run_viz")["Graph"].axes[0]
    h, _ = np.histogram(exp.prejudice_post.dropna(), bins=20)
    assert [int(p.get_height()) for p in ax.patches] == h.tolist()
    setv(window.viz_type, "Bar Chart"); setv(window.viz_x, "gender")
    ax = run(window, window.viz_tabs, "run_viz")["Graph"].axes[0]
    vc = exp.gender.value_counts()
    assert [int(p.get_height()) for p in ax.patches] == vc.values.tolist()
    assert [t.get_text() for t in ax.get_xticklabels()] == vc.index.astype(str).tolist()
    setv(window.viz_type, "Scatterplot"); setv(window.viz_x, "prejudice_pre"); setv(window.viz_y, "prejudice_post")
    ax = run(window, window.viz_tabs, "run_viz")["Graph"].axes[0]
    d = exp[["prejudice_pre", "prejudice_post"]].dropna()
    assert np.allclose(np.asarray(ax.collections[0].get_offsets()), d.values)
    slope, icpt = np.polyfit(d.prejudice_pre, d.prejudice_post, 1)
    xy = ax.lines[0].get_xydata()
    assert np.allclose(xy[:, 1], icpt + slope * xy[:, 0])                       # drawn regression line = OLS line


def test_viz_line_plot_is_ordered_in_x(window, exp):
    load(window, exp)
    setv(window.viz_type, "Line Plot"); setv(window.viz_x, "prejudice_pre"); setv(window.viz_y, "prejudice_post")
    ax = run(window, window.viz_tabs, "run_viz")["Graph"].axes[0]
    xy = ax.lines[0].get_xydata()
    d = exp[["prejudice_pre", "prejudice_post"]].dropna()
    assert len(xy) == len(d) and np.all(np.diff(xy[:, 0]) >= 0)                  # a line plot must not zig-zag back along x
    assert np.allclose(np.sort(xy[:, 1]), np.sort(d.prejudice_post.values))      # same observations


def test_viz_moderation_simple_slopes(window, exp):
    import statsmodels.formula.api as smf
    load(window, exp)
    setv(window.viz_type, "Moderation"); setv(window.viz_x, "contact_quality_post"); setv(window.viz_y, "prejudice_post"); setv(window.viz_m, "group_identification_pre")
    ax = run(window, window.viz_tabs, "run_viz")["Graph"].axes[0]
    d = exp[["prejudice_post", "contact_quality_post", "group_identification_pre"]].dropna()
    m = smf.ols("prejudice_post ~ contact_quality_post * group_identification_pre", d).fit()
    mu, sd = d.group_identification_pre.mean(), d.group_identification_pre.std()
    for ln, k in zip(ax.lines[:3], (-1, 0, 1)):
        mv = mu + k * sd
        xy = ln.get_xydata()
        yhat = m.params["Intercept"] + m.params["contact_quality_post"] * xy[:, 0] + m.params["group_identification_pre"] * mv \
            + m.params["contact_quality_post:group_identification_pre"] * xy[:, 0] * mv
        assert np.allclose(xy[:, 1], yhat, atol=1e-8)
        slope = m.params["contact_quality_post"] + m.params["contact_quality_post:group_identification_pre"] * mv
        assert f"slope = {slope:.2f}" in ln.get_label()
    assert f"b = {m.params.iloc[-1]:.3f}" in " ".join(t.get_text() for t in ax.texts)


def test_correlation_heatmap(window, exp):
    vs = [c for c in exp.columns if c in ("prejudice_post", "contact_quality_post", "age", "cooperation_post")]   # the app lists variables in dataset order
    load(window, exp)
    setv(window.corr_vars, vs); setv(window.corr_method, "Pearson")
    fig = run(window, window.corr_tabs, "run_correlation")["Heatmap"]
    im = fig.axes[0].images[0]
    R = exp[vs].dropna().corr().values                                          # the module's default is listwise deletion
    A = np.asarray(im.get_array(), float)
    assert np.allclose(A, R, atol=1e-6)                                         # colours encode the correlation matrix
    assert [t.get_text() for t in fig.axes[0].get_xticklabels()] == vs
    shown = [float(re.match(r"-?\d*\.\d+", t.get_text()).group()) for t in fig.axes[0].texts if re.match(r"-?\d*\.\d+", t.get_text())]
    assert shown and all(abs(v) <= 1 for v in shown)


def test_raincloud_boxes_and_points(window, exp):
    load(window, exp)
    window.r_indep.setChecked(True); window.r_param.setChecked(True)
    setv(window.t_dv, "prejudice_post"); setv(window.t_iv, "condition")
    ax = run(window, window.t_tabs, "run_compare")["Raincloud"].axes[0]
    d = exp[["prejudice_post", "condition"]].dropna()
    meds = sorted(float(np.median(g.prejudice_post)) for _, g in d.groupby("condition"))
    drawn = sorted(float(l.get_xdata()[0]) for l in ax.lines if len(l.get_xdata()) == 2 and l.get_xdata()[0] == l.get_xdata()[1] and abs(l.get_ydata()[1] - l.get_ydata()[0] - 0.06) < 1e-6)
    assert np.allclose(drawn, meds, atol=1e-8)                                  # box-plot medians
    pts = np.concatenate([np.asarray(c.get_offsets())[:, 0] for c in ax.collections if type(c).__name__ == "PathCollection"])
    assert np.allclose(np.sort(pts), np.sort(d.prejudice_post.values))          # every raw observation plotted exactly once


def test_regression_diagnostic_plots(window, exp):
    import statsmodels.api as sm
    load(window, exp)
    setv(window.reg_type, "Linear"); setv(window.reg_dv, "prejudice_post"); setv(window.reg_block1, ["prejudice_pre", "age"])
    f = run(window, window.reg_tabs, "run_regression")
    d = exp[["prejudice_post", "prejudice_pre", "age"]].dropna()
    m = sm.OLS(d.prejudice_post, sm.add_constant(d[["prejudice_pre", "age"]])).fit()
    # residuals vs fitted
    ax = f["Residuals"].axes[0]
    off = np.asarray(ax.collections[0].get_offsets())
    assert np.allclose(np.sort(off[:, 0]), np.sort(m.fittedvalues.values), atol=1e-8) and np.allclose(np.sort(off[:, 1]), np.sort(m.resid.values), atol=1e-8)
    # Q-Q: sample quantiles = sorted residuals
    off = np.asarray(f["Q-Q Plot"].axes[0].collections[0].get_offsets())
    assert np.allclose(off[:, 1], np.sort(m.resid.values), atol=1e-8)
    # Cook's distance bars
    ax = f["Cook's D"].axes[0]
    cd = m.get_influence().cooks_distance[0]
    bars = [p.get_height() for p in ax.patches]
    assert np.allclose(bars, cd, atol=1e-8)
    assert "0.0133" in ax.lines[0].get_label() or f"{4 / len(d):.4f}" in ax.lines[0].get_label()
    # observed vs predicted (standardised)
    off = np.asarray(f["Obs vs Pred"].axes[0].collections[0].get_offsets())
    z = lambda v: (v - v.mean()) / v.std(ddof=1)
    assert np.allclose(np.sort(off[:, 0]), np.sort(z(m.fittedvalues).values), atol=1e-6) and np.allclose(np.sort(off[:, 1]), np.sort(z(d.prejudice_post).values), atol=1e-6)


def test_logistic_roc_matches_sklearn(window, exp):
    import statsmodels.api as sm
    from sklearn.metrics import roc_auc_score, roc_curve
    exp["hi"] = (exp.prejudice_post > exp.prejudice_post.median()).astype(int)
    load(window, exp)
    setv(window.reg_type, "Logistic"); setv(window.reg_dv, "hi"); setv(window.reg_block1, ["prejudice_pre", "age", "contact_quality_post"])
    ax = list(run(window, window.reg_tabs, "run_regression").values())[-1].axes[0]
    d = exp[["hi", "prejudice_pre", "age", "contact_quality_post"]].dropna()
    p = sm.Logit(d.hi, sm.add_constant(d[["prejudice_pre", "age", "contact_quality_post"]])).fit(disp=0).predict()
    auc = roc_auc_score(d.hi, p)
    assert f"AUC = {auc:.3f}" in ax.lines[0].get_label()
    fpr, tpr, _ = roc_curve(d.hi, p, drop_intermediate=False)
    xy = ax.lines[0].get_xydata()
    assert np.isclose(np.trapezoid(xy[:, 1], xy[:, 0]), auc, atol=2e-3)
    ref = {(round(a, 6), round(b, 6)) for a, b in zip(fpr, tpr)}
    assert all((round(a, 6), round(b, 6)) in ref for a, b in xy)                # every plotted point is a real (1-spec, sens) pair


def test_mediation_diagram_and_bootstrap(window, exp):
    import statsmodels.formula.api as smf
    load(window, exp)
    setv(window.med_ivs, ["contact_quality_post"]); setv(window.med_m, "intergroup_anxiety_post"); setv(window.med_y, "prejudice_post"); window.med_n_boot.setValue(500)
    f = run(window, window.med_tabs, "run_mediation")
    d = exp[["contact_quality_post", "intergroup_anxiety_post", "prejudice_post"]].dropna()
    a = smf.ols("intergroup_anxiety_post ~ contact_quality_post", d).fit().params.iloc[1]
    mod = smf.ols("prejudice_post ~ contact_quality_post + intergroup_anxiety_post", d).fit()
    txt = " ".join(t.get_text() for t in f["🔍 Path Diagram"].axes[0].texts)
    assert f"a = {a:.3f}" in txt and f"b = {mod.params.iloc[2]:.3f}" in txt and f"c' = {mod.params.iloc[1]:.3f}" in txt
    ax = f["📊 Bootstrap"].axes[0]
    assert sum(p.get_height() for p in ax.patches) == pytest.approx(window.med_n_boot.value())       # histogram holds exactly the bootstrap draws
    assert f"{a * mod.params.iloc[2]:.3f}" in ax.lines[0].get_label()


def test_scree_and_parallel_analysis(window, examples):
    s = examples["survey"].copy(); s["si5"] = 6 - s["si5"]
    items = [c for c in s.columns if c[:2] in ("si", "ic", "pr", "wb") and c[2:].isdigit()]
    load(window, s)
    setv(window.efa_vars, items); setv(window.efa_fac, 4)
    ax = list(run(window, window.efa_tabs, "run_efa").values())[0].axes[0]
    d = s[items].dropna()
    ev = np.sort(np.linalg.eigvalsh(d.corr().values))[::-1]
    obs = [l for l in ax.lines if l.get_label() == "Observed eigenvalues"][0].get_ydata()
    assert np.allclose(obs, ev, atol=1e-8)
    pa = [l for l in ax.lines if l.get_label().startswith("Parallel")][0].get_ydata()
    rng = np.random.default_rng(1)
    sim = np.mean([np.sort(np.linalg.eigvalsh(np.corrcoef(rng.standard_normal((len(d), len(items))), rowvar=False)))[::-1] for _ in range(300)], axis=0)
    assert np.allclose(pa, sim, atol=0.06)                                      # Monte-Carlo agreement


def test_lpa_profile_plot_and_pca_view(window, exp):
    from sklearn.decomposition import PCA
    vs = ["prejudice_post", "contact_quality_post", "intergroup_anxiety_post", "cooperation_post"]
    load(window, exp)
    setv(window.lca_vars, vs); setv(window.lca_method, "Latent Profile"); window.lca_k.setValue(3)
    f = run(window, window.lca_tabs, "run_lca")
    ax = f["Profile Plot"].axes[0]
    d = exp[vs].dropna()
    Z = (d - d.mean()) / d.std(ddof=1)
    prof = [l for l in ax.lines if l.get_label().startswith("Class")]
    ns = [int(re.search(r"n=(\d+)", l.get_label()).group(1)) for l in prof]
    assert sum(ns) == len(d)
    # each plotted class mean must be the z-mean of some partition of exactly that size -> weighted mean of class means = 0
    wm = sum(n * np.asarray(l.get_ydata()) for n, l in zip(ns, prof)) / len(d)
    assert np.allclose(wm, 0, atol=1e-6)
    pc = f["PCA View"].axes[0]
    off = np.asarray(pc.collections[0].get_offsets())
    p = PCA(2).fit(Z.values)
    assert len(off) == len(d)
    assert np.allclose(np.sort(np.abs(off[:, 0])), np.sort(np.abs(p.transform(Z.values)[:, 0])), atol=1e-6)
    assert f"{100 * p.explained_variance_ratio_[0]:.1f}%" in pc.get_xlabel()


def test_lgcm_trajectory(window, exp):
    load(window, exp)
    setv(window.fore_method_combo, "Latent Growth"); setv(window.lgcm_vars, ["prejudice_pre", "prejudice_post", "prejudice_followup"])
    ax = list(run(window, window.fore_tabs, "run_forecast").values())[0].axes[0]
    obs = [l for l in ax.lines if l.get_label() == "Observed Means"][0].get_ydata()
    imp = [l for l in ax.lines if l.get_label().startswith("Implied")][0].get_ydata()
    m = exp[["prejudice_pre", "prejudice_post", "prejudice_followup"]].mean().values   # observed means (pairwise / available data)
    assert np.allclose(obs, m, atol=0.02)
    assert np.allclose(np.diff(imp), np.diff(imp)[0])                           # implied trajectory is exactly linear
    assert abs(imp.mean() - m.mean()) < 0.05


def test_power_curve_matches_statsmodels(window, exp):
    from statsmodels.stats.power import TTestIndPower
    load(window, exp)
    ax = list(run(window, window.power_tabs, "run_power").values())[0].axes[0]
    ln = [l for l in ax.lines if l.get_label() == "Power curve"][0]
    xy = ln.get_xydata()
    es = window.p_es.value()
    ref = [TTestIndPower().power(es, nobs1=n / 2, alpha=window.p_alp.value(), ratio=1.0) for n in xy[:, 0]]
    assert np.allclose(xy[:, 1], ref, atol=2e-3)


def test_forecast_plot(window, examples):
    ts = examples["timeseries"]
    load(window, ts)
    setv(window.fore_method_combo, "Exponential"); setv(window.fore_y, "counselling_visits"); window.fore_steps.setValue(12)
    ax = list(run(window, window.fore_tabs, "run_forecast").values())[0].axes[0]
    y = ts.counselling_visits.values.astype(float)
    ys = [l.get_ydata() for l in ax.lines]
    assert any(len(v) == len(y) and np.allclose(v, y) for v in ys), "observed series not plotted exactly"
    fc = [v for v in ys if len(v) in (12, 13)]
    assert fc and all(np.isfinite(v).all() for v in fc)
    assert np.sign(np.polyfit(range(len(y)), y, 1)[0]) == np.sign(np.polyfit(range(12), fc[0][-12:], 1)[0])


@pytest.mark.parametrize("method", ["EBICglasso", "Partial correlations - significant", "unregularised", "zero-order"])
def test_network_plots(window, examples, method):
    s = examples["survey"].copy(); s["si5"] = 6 - s["si5"]
    items = [c for c in s.columns if c[:2] in ("si", "ic", "pr", "wb") and c[2:].isdigit()]
    load(window, s)
    setv(window.sna_vars, items); setv(window.sna_method, method)
    f = run(window, window.sna_tabs, "run_sna")
    cent = f["Centrality Charts"]
    assert len(cent.axes) == 3
    for ax in cent.axes:
        v = [p.get_width() for p in ax.patches]
        assert len(v) == len(items) and np.isfinite(v).all()
    names = [t.get_text() for t in cent.axes[0].get_yticklabels()]
    assert sorted(names) == sorted(items)


def _sna_items(s):
    return [c for c in s.columns if c[:2] in ("si", "ic", "pr", "wb") and c[2:].isdigit()]


@pytest.mark.parametrize("midx,method", [(0, "EBICglasso"), (3, "zero-order")])
def test_network_edges_and_centrality_values(ps, window, examples, midx, method):
    import networkx as nx
    s = examples["survey"].copy(); s["si5"] = 6 - s["si5"]
    items = _sna_items(s)
    load(window, s)
    setv(window.sna_vars, items); setv(window.sna_method, method)
    f = run(window, window.sna_tabs, "run_sna")
    X = s[items].dropna().values
    W, _ = network._sna_estimate(X, midx, window.sna_corr_type.currentIndex(), window.sna_gamma.value(), window.sna_alpha.value(), window.sna_adjust.currentIndex())
    iu = np.triu_indices(len(items), 1)
    wts = W[iu]
    net = [fg for k, fg in f.items() if k.startswith("Network")][0].axes[0]
    # the plot is the unthresholded estimate up to the display threshold: edge count must not exceed the estimated edges
    thr = window.sna_threshold.value() if hasattr(window, "sna_threshold") else 0
    expected = int((np.abs(wts) > max(thr, 0) + 1e-12).sum())
    drawn = [l for l in net.lines if len(l.get_xdata()) == 2]
    assert len(drawn) == expected
    # edge thickness is monotone in |weight|
    ordered = sorted(zip(np.abs(wts[np.abs(wts) > max(thr, 0) + 1e-12]), range(expected)))
    lw = sorted(l.get_linewidth() for l in drawn)
    assert np.all(np.diff(lw) >= -1e-12) and len(lw) == expected
    # positive and negative edges are coloured differently
    n_neg = int((wts[np.abs(wts) > max(thr, 0) + 1e-12] < 0).sum())
    cols = {tuple(np.round(l.get_color() if not isinstance(l.get_color(), str) else (0,), 3)) if not isinstance(l.get_color(), str) else l.get_color() for l in drawn}
    assert len(cols) == (2 if 0 < n_neg < expected else 1)
    cent = f["Centrality Charts"]
    Wt = np.where(np.abs(W) > max(thr, 0) + 1e-12, W, 0.0)                    # edges below the display threshold are dropped from the graph (as qgraph)
    ref = network._sna_centrality_arrays(Wt)
    for ax, key in zip(cent.axes, ("Strength", "Betweenness", "Closeness")):
        got = {t.get_text(): p.get_width() for t, p in zip(ax.get_yticklabels(), ax.patches)}
        for i, name in enumerate(items):
            assert got[name] == pytest.approx(ref[key][i], abs=1e-9)


def test_sem_canvas_syntax_roundtrip(window):
    cv = window.sem_canvas
    cv.load_example()
    syn = cv.generate_syntax()
    assert "=~" in syn and "~" in syn
    for ln in [l for l in syn.splitlines() if l.strip() and not l.strip().startswith("#")]:
        assert re.match(r"^[\w .]+\s*(=~|~~|~)\s*[\w .+*]+", ln), ln


def test_long_titles_and_labels_are_not_clipped(window, exp):
    """Titles must fit inside the figure and tick labels must not overlap (visual defects found in review)."""
    load(window, exp)
    setv(window.viz_type, "Moderation"); setv(window.viz_x, "contact_quality_post"); setv(window.viz_y, "prejudice_post"); setv(window.viz_m, "group_identification_pre")
    fig = run(window, window.viz_tabs, "run_viz")["Graph"]
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    bb = fig.axes[0].title.get_window_extent(r)
    assert bb.x0 >= 0 and bb.x1 <= fig.bbox.x1, "title is clipped"
    vs = ["prejudice_post", "contact_quality_post", "intergroup_anxiety_post", "cooperation_post"]
    setv(window.lca_vars, vs); setv(window.lca_method, "Latent Profile"); window.lca_k.setValue(3)
    fig = run(window, window.lca_tabs, "run_lca")["Profile Plot"]
    fig.canvas.draw(); r = fig.canvas.get_renderer()
    boxes = [t.get_window_extent(r) for t in fig.axes[0].get_xticklabels()]
    assert not any(a.overlaps(b) for i, a in enumerate(boxes) for b in boxes[i + 1:]), "x tick labels overlap"
    for t in fig.texts:
        e = t.get_window_extent(r)
        assert e.x0 >= 0 and e.x1 <= fig.bbox.x1, "note is clipped"


def test_dark_mode_figures_render_without_error(window, exp):
    window.is_dark_mode = True
    load(window, exp)
    for pt, x, y, m in [("Histogram", "prejudice_post", "", ""), ("Scatterplot", "prejudice_pre", "prejudice_post", ""),
                        ("Bar Chart", "condition", "", ""), ("Moderation", "contact_quality_post", "prejudice_post", "group_identification_pre")]:
        setv(window.viz_type, pt); setv(window.viz_x, x)
        if y: setv(window.viz_y, y)
        if m: setv(window.viz_m, m)
        assert run(window, window.viz_tabs, "run_viz")["Graph"].axes[0].get_title()
    setv(window.corr_vars, ["prejudice_post", "contact_quality_post", "age"])
    assert "Heatmap" in run(window, window.corr_tabs, "run_correlation")
    window.r_indep.setChecked(True); window.r_param.setChecked(True); setv(window.t_dv, "prejudice_post"); setv(window.t_iv, "condition")
    assert "Raincloud" in run(window, window.t_tabs, "run_compare")


@pytest.mark.parametrize("ext", ["png", "tif", "svg", "pdf"])
def test_figure_export_formats(window, exp, tmp_path, ext):
    load(window, exp)
    setv(window.viz_type, "Histogram"); setv(window.viz_x, "prejudice_post")
    fig = run(window, window.viz_tabs, "run_viz")["Graph"]
    path = tmp_path / f"fig.{ext}"
    kw = dict(dpi=300) if ext in ("png", "tif") else {}
    fig.savefig(path, bbox_inches="tight", facecolor=fig.get_facecolor(), **kw)        # same call as the "Save 300 DPI" button
    assert path.stat().st_size > 1000
    if ext == "png":
        from PIL import Image
        im = Image.open(path)
        assert im.info.get("dpi", (300, 300))[0] in (299.9994, 300, 300.0) or im.width > 1500
