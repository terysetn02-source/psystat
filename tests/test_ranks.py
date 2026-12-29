"""Kendall, partial correlations, their intervals and Dunn's test, against published values and independent identities."""
import os

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from psystat_lib.engines import ranks as pr

REAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "validation", "real")

# Hollander & Wolfe (1973), p. 187: the example of R's ?cor.test
X = [44.4, 45.9, 41.9, 53.3, 44.7, 44.1, 50.7, 45.2, 60.1]
Y = [2.6, 3.1, 2.5, 5.0, 3.6, 4.0, 5.2, 2.8, 3.8]


def test_kendall_matches_r():
    """R: cor.test(x, y, method = "kendall") gives T = 26, tau = 0.4444444, p-value = 0.1194."""
    r, p = pr.correlation(X, Y, "kendall")
    assert r == pytest.approx(0.4444444, abs=1e-7) and p == pytest.approx(0.1194, abs=5e-5)


@pytest.mark.parametrize("method", ["pearson", "spearman"])
def test_partial_correlation_equals_the_regression_test(method):
    """The p of a partial correlation is the p of x in the regression of y on x and the covariates."""
    rng = np.random.default_rng(5)
    z = rng.normal(size=(60, 2))
    x = z @ [0.6, 0.2] + rng.normal(size=60)
    y = z @ [0.5, -0.3] + 0.3 * x + rng.normal(size=60)
    r, p = pr.correlation(x, y, method, z)
    if method == "spearman":
        x, y, z = stats.rankdata(x), stats.rankdata(y), stats.rankdata(z, axis=0)
    import statsmodels.api as sm
    fit = sm.OLS(y, sm.add_constant(np.column_stack([x, z]))).fit()
    assert p == pytest.approx(fit.pvalues[1], rel=1e-8)
    assert r == pytest.approx(fit.tvalues[1] / np.sqrt(fit.tvalues[1] ** 2 + fit.df_resid), rel=1e-8)


def test_partial_correlation_is_undefined_when_nothing_is_left():
    x = np.arange(20.0)
    assert np.isnan(pr.correlation(x, np.sin(x), "pearson", 2 * x + 1)[0])


def test_pearson_interval_matches_scipy():
    r = stats.pearsonr(X, Y)
    ci = r.confidence_interval()
    assert pr.correlation_ci(r.statistic, 9) == pytest.approx((ci.low, ci.high), abs=1e-9)


def test_dunn_for_two_groups_is_kruskal_wallis():
    """With two groups z squared equals the tie-corrected H exactly."""
    a, b = [1, 2, 2, 3, 5, 5], [2, 4, 5, 6, 6, 7, 8]
    row, = pr.dunn_test({"a": a, "b": b})
    h, p = stats.kruskal(a, b)
    assert row[4] ** 2 == pytest.approx(h) and row[5] == pytest.approx(p) and row[6] == row[5]


def test_dunn_matches_r_on_airquality():
    """R: dunn.test(airquality$Ozone, airquality$Month), the example of the dunn.test package."""
    d = pd.read_csv(os.path.join(REAL, "airquality.csv"))[["Ozone"]]
    d["Month"] = np.repeat([5, 6, 7, 8, 9], [31, 30, 31, 31, 30])             # one row per day, 1 May to 30 September
    d = d.dropna()
    z = {(a, b): v for a, b, _, _, v, _, _ in pr.dunn_test({m: g.Ozone for m, g in d.groupby("Month")})}
    expected = {(5, 6): -0.925158, (5, 7): -4.419470, (5, 8): -4.132813, (5, 9): -1.321202, (6, 7): -2.244208,
                (6, 8): -2.038635, (6, 9): 0.002538, (7, 8): 0.286657, (7, 9): 3.217199, (8, 9): 2.922827}
    assert z == pytest.approx(expected, abs=1e-6)


def test_holm():
    """R: p.adjust(c(.01, .04, .03, .005), "holm") gives 0.03 0.06 0.06 0.02."""
    assert pr.holm([.01, .04, .03, .005]) == pytest.approx([.03, .06, .06, .02])


def _text(tabs, name):
    return next(tabs.widget(i).toPlainText() for i in range(tabs.count()) if tabs.tabText(i).startswith(name))


def _pick(box, names):
    box.clearSelection()
    for i in range(box.count()):
        box.item(i).setSelected(box.item(i).text() in names)


def test_partial_correlation_in_the_app(load, dialogs):
    rng = np.random.default_rng(2)
    z = rng.normal(size=80)
    df = pd.DataFrame({"x": z + rng.normal(size=80), "y": z + rng.normal(size=80), "z": z})
    w = load(df)
    _pick(w.corr_vars, ["x", "y"])
    _pick(w.corr_covs, ["z"])
    w.run_correlation()
    text = _text(w.corr_tabs, "Correlation")
    r, p = pr.correlation(df.x, df.y, "pearson", df[["z"]])
    assert "Partial" in text and "controlling for z" in text and f"(77) = {w.fmt(r)}" in text
    assert not dialogs


def test_kendall_in_the_app(load, dialogs):
    w = load(pd.DataFrame({"x": X, "y": Y}))
    _pick(w.corr_vars, ["x", "y"])
    w.corr_method.setCurrentIndex(2)
    w.run_correlation()
    text = _text(w.corr_tabs, "Correlation")
    assert "Kendall" in text and "0.444" in text and ".119" in text and not dialogs


def test_dunn_follows_a_significant_kruskal_wallis(load, dialogs):
    rng = np.random.default_rng(4)
    df = pd.DataFrame({"g": np.repeat(["a", "b", "c"], 20), "y": np.r_[rng.normal(0, 1, 20), rng.normal(0, 1, 20), rng.normal(2, 1, 20)]})
    w = load(df)
    _pick(w.anova_dv, ["y"])
    _pick(w.anova_iv, ["g"])
    w.anova_kw.setChecked(True)
    w.run_anova()
    text = w.anova_tabs.widget(0).toPlainText()
    z = pr.dunn_test({k: v.y.to_numpy() for k, v in df.groupby("g")})[1][4]
    assert "Dunn's Test" in text and f"a vs c\n" in text and w.fmt(z) in text
