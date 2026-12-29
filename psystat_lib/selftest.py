"""Headless check of an installation or a packaged build: psystat.py --selftest"""
import os
import sys

import numpy as np
import pandas as pd
import scipy.stats as stats
from PyQt6.QtWidgets import QApplication

from psystat_lib import libs
from psystat_lib.engines.design import build_design
from psystat_lib.engines.imputation import impute
from psystat_lib.engines.invariance import fit_invariance
from psystat_lib.engines.mixed import fit_lmm
from psystat_lib.engines.ordinal import fit_wlsmv
from psystat_lib.engines.catpca import _catpca
from psystat_lib.engines.efa import _EFAResult
from psystat_lib.engines.forecasting import _ets_aan_fit
from psystat_lib.engines.mixture import _fit_lpa
from psystat_lib.engines.sem import _sem_run
from psystat_lib.libs import (_get_pingouin, _lazy_load_nx, _lazy_load_power, _lazy_load_sem, _lazy_load_sklearn,
    _lazy_load_statsmodels)
from psystat_lib.ui.window import PsyStat
from psystat_lib import APP_VERSION
from psystat_lib import report


def _psystat_selftest(log_path=None):
    """Headless self-test:  psystat.py --selftest [logfile]

    Used by the release workflow to prove that a FROZEN Windows / macOS build can import every lazily loaded
    scientific library, find its bundled documents and example data, run a small computation in each engine and
    construct the main window. Returns 0 when everything passed, 1 otherwise."""
    import io, traceback
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    lines, failures = [], []

    def check(name, fn):
        try:
            if fn() is False:
                raise RuntimeError("loader returned False")
            lines.append(f"OK    {name}")
        except Exception as exc:
            failures.append(name)
            lines.append(f"FAIL  {name}: {type(exc).__name__}: {exc}")
            lines.append(traceback.format_exc(limit=4))

    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(120, 6)), columns=list("abcdef"))
    X["b"] += X["a"]; X["c"] += X["a"]; X["e"] += X["d"]; X["f"] += X["d"]

    lines.append(f"PsyStat {APP_VERSION} self-test | frozen={getattr(sys, 'frozen', False)} | "
                 f"python {sys.version.split()[0]} | {sys.platform}")
    # 1. lazily loaded libraries
    check("load pingouin", lambda: _get_pingouin() is not None)
    for label, fn in (("semopy", _lazy_load_sem), ("networkx", _lazy_load_nx),
                      ("statsmodels", _lazy_load_statsmodels), ("scikit-learn", _lazy_load_sklearn)):
        check(f"load {label}", fn)
    check("load power module", lambda: _lazy_load_power() is not False)
    # 2. bundled documents and example datasets
    def _resources():
        from resources import resource_path, load_example_dataset, get_example_dataset_info
        for rel in ("docs/USER_MANUAL.html", "docs/USER_MANUAL.md", "README.md", "examples/EXAMPLES_GUIDE.md"):
            resource_path(rel)
        for fname in get_example_dataset_info():
            df_ = load_example_dataset(fname)
            assert len(df_) >= 10, fname
    check("bundled documents and example datasets", _resources)
    # 3. one small computation per engine
    check("scipy t-test", lambda: stats.ttest_ind(X["a"], X["d"]))
    check("pingouin correlation + Bayes factor", lambda: (_get_pingouin().corr(X["a"], X["b"]),
                                                          _get_pingouin().bayesfactor_ttest(2.5, 40, 40)))
    check("statsmodels OLS", lambda: libs.sm.OLS(X["b"], libs.sm.add_constant(X[["a"]])).fit())
    check("ETS(A,A,N) smoothing engine", lambda: _ets_aan_fit(X["a"].cumsum().values))
    check("semopy model parser", lambda: libs.calc_stats(_fit_tiny_cfa(X)))

    def _cfa_engine():
        syn = "f1 =~ a + b + c\nf2 =~ d + e + f"
        m_ = libs.Model(syn); m_.fit(X, tol=1e-8); ins_ = m_.inspect(); obs_ = list(m_.vars['observed'])
        r_ = _sem_run(ins_, obs_, X[obs_].values, estimator='MLR', fiml=True)
        assert np.isfinite(r_['fit']['chisq']) and r_['fit']['df'] == 8, r_['fit']['df']
    check("lavaan-equivalent CFA/SEM engine (MLR + FIML)", _cfa_engine)
    def _groups_and_ordinal():
        syn = "f1 =~ a + b + c\nf2 =~ d + e + f"
        m_ = libs.Model(syn); m_.fit(X, tol=1e-8); obs_ = list(m_.vars['observed'])
        half = [X[obs_].values[:60], X[obs_].values[60:]]
        assert [r["fit"]["df"] for r in fit_invariance(m_.inspect(), obs_, half)] == [16, 20, 24, 30]
        assert fit_wlsmv(m_.inspect(), obs_, X[obs_].round().clip(-1, 1).values)["fit"]["df"] == 8
    check("multi-group CFA and WLSMV", _groups_and_ordinal)

    def _mixed():
        d = X.assign(g=np.repeat(list("xyz"), 40))
        design, names, terms = build_design(d, ["b", "g"], ["g"], 2)
        r = fit_lmm(d["a"].values, design, np.ones((120, 1)), np.tile(np.arange(20), 6), names, ["Intercept"], True, terms)
        assert np.isfinite(r["loglik"]) and len(r["coef"]) == 6
    check("mixed models", _mixed)

    def _imputation():
        d = X[["a", "b"]].assign(g=np.where(X["a"] > 0, "x", "y")).astype({"g": object})
        d.loc[::7, "a"] = np.nan
        d.loc[::9, "g"] = None
        assert not any(q.isna().any().any() for q in impute(d, 2, 2, categorical=["g"])[0])
    check("multiple imputation", _imputation)
    check("latent profile mixture engine", lambda: _fit_lpa(X.values, 2, 'VVV', n_starts=6))
    check("psych-equivalent EFA", lambda: _EFAResult(np.corrcoef(X, rowvar=False), 2, 'minres', 'oblimin'))
    check("CATPCA (optimal scaling)", lambda: _catpca(X.round(0).astype(int).clip(-2, 2), {c: 'Ordinal' for c in X.columns}, 2))
    check("scikit-learn graphical lasso", lambda: __import__("sklearn.covariance", fromlist=["graphical_lasso"]).graphical_lasso(
        np.corrcoef(X.values, rowvar=False), alpha=0.1))
    check("scikit-learn KMeans", lambda: libs.KMeans(2, n_init=3, random_state=1).fit(X))
    check("networkx communities", lambda: list(libs.nx.algorithms.community.greedy_modularity_communities(libs.nx.karate_club_graph())))
    def _plot():
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        import matplotlib.backends.backend_qtagg  # noqa: F401  (the backend the app uses)
        fig = Figure(figsize=(3, 2)); fig.add_subplot(111).plot([1, 2, 3]); FigureCanvasAgg(fig).print_png(io.BytesIO())
    check("matplotlib", _plot)
    def _optional_io():
        import openpyxl  # noqa: F401
        for opt in ("xlrd", "pyreadstat"):
            try:
                __import__(opt)
                lines.append(f"OK    optional import {opt}")
            except Exception:
                if getattr(sys, "frozen", False):
                    raise RuntimeError(f"{opt} is missing from the packaged application (needed for .xls / .sav files)")
                lines.append(f"SKIP  optional import {opt} (needed only for .xls / .sav files)")
    check("openpyxl (Excel)", _optional_io)

    def _word_export():
        import tempfile
        QApplication.instance() or QApplication(sys.argv[:1])
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "t.docx")
            report.write_docx(path, [("t", "<table><tr><th>a</th></tr><tr><td>1</td></tr></table>")])
            assert os.path.getsize(path) > 0
    check("Word export", _word_export)
    # 4. the main window
    def _window():
        app_ = QApplication.instance() or QApplication(sys.argv[:1])
        win = PsyStat()
        n_modules = len(win.nav_items)
        assert n_modules >= 20, n_modules
        win.close()
        app_.processEvents()
    check("main window (20 modules)", _window)

    lines.append("RESULT: " + ("ALL CHECKS PASSED" if not failures else f"{len(failures)} FAILED -> " + ", ".join(failures)))
    text = "\n".join(lines)
    print(text)
    if log_path:
        try:
            with open(log_path, "w", encoding="utf-8") as fh:
                fh.write(text + "\n")
        except OSError:
            pass
    return 1 if failures else 0


def _fit_tiny_cfa(df):
    _lazy_load_sem()
    m = libs.Model("F1 =~ a + b + c\nF2 =~ d + e + f")
    m.fit(df)
    return m
