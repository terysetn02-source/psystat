"""Ordinal CFA, measurement invariance, mixed models and multiple imputation: the engines against stored results of R (lavaan,
lme4/lmerTest, mice), and the modules that show them. The R scripts are tests/validation/real/ref_*.R."""
import json
import os
import re

import numpy as np
import pandas as pd
import pytest

from psystat_lib import libs
from psystat_lib.engines.design import build_design
from psystat_lib.engines.imputation import impute, pool, pooled_r2, pooled_wald
from psystat_lib.engines.invariance import LEVELS, fit_invariance
from psystat_lib.engines.mixed import fit_lmm
from psystat_lib.engines.ordinal import fit_wlsmv

REAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "validation", "real")
ITEMS = ["A2", "A3", "A4", "A5", "E1", "E2", "E3", "E4"]
TWO_FACTORS = "Agree =~ A2 + A3 + A4 + A5\nExtra =~ E1 + E2 + E3 + E4"
THREE_FACTORS = "visual =~ x1 + x2 + x3\ntextual =~ x4 + x5 + x6\nspeed =~ x7 + x8 + x9"


def csv(name):
    return pd.read_csv(os.path.join(REAL, name))


def ref(name):
    with open(os.path.join(REAL, name), encoding="utf-8") as fh:
        return json.load(fh)


def our_key(k):
    return k.replace("chisq.scaling.factor", "scaling_factor").replace(".", "_")


def start_values(syntax, data):
    assert libs._lazy_load_sem()
    model = libs.Model(syntax)
    model.fit(data)
    return model.inspect(), list(model.vars["observed"])


# ── Engines against R ─────────────────────────────────────────────────────────
@pytest.mark.parametrize("case", ["ord", "binary"])
def test_ordinal_cfa_matches_lavaan(case):
    r = ref("ref_cfa_ordinal_groups.json")[case]
    d = csv("bfi25.csv")[ITEMS].dropna()
    if case == "binary":
        d = (d > 3).astype(float)
    ins, observed = start_values(TWO_FACTORS, (d - d.mean()) / d.std())
    res = fit_wlsmv(ins, observed, d[observed].to_numpy())
    assert res["fit"]["N"] == r["n"]
    checked = 0
    for k, v in r["fit"].items():
        if our_key(k) in res["fit"] and isinstance(v, (int, float)):
            assert res["fit"][our_key(k)] == pytest.approx(v, rel=1e-4, abs=1e-5), k
            checked += 1
    assert checked >= 14
    t, tau = res["table"], {(q["item"], f"t{q['threshold']}"): q for q in res["thresholds"]}
    for q in r["pe"]:
        if q["op"] == "=~":
            row = t[(t.lval == q["rhs"]) & (t.rval == q["lhs"])].iloc[0]
            assert row["Estimate"] == pytest.approx(q["est"], abs=1e-5)
            if q["se"]:
                assert row["Std. Err"] == pytest.approx(q["se"], abs=1e-5)
        elif q["op"] == "|":
            mine = tau[q["lhs"], q["rhs"]]
            assert (mine["estimate"], mine["se"]) == pytest.approx((q["est"], q["se"]), abs=1e-6)


@pytest.mark.parametrize("case", ["ML", "MLR", "FIML"])
def test_invariance_matches_lavaan(case):
    r = ref("ref_cfa_ordinal_groups.json")["mg_" + case]
    d = csv("hs_school.csv")
    if case == "FIML":                                   # the same holes as in the R script
        d.loc[np.arange(2, 301, 11), "x2"] = np.nan
        d.loc[np.arange(4, 301, 17), "x7"] = np.nan
    ins, observed = start_values(THREE_FACTORS, csv("hs_school.csv").drop(columns="school"))
    groups = [d.loc[d.school == g, observed].to_numpy() for g in ("Grant-White", "Pasteur")]
    out = fit_invariance(ins, observed, groups, "ML" if case == "ML" else "MLR", case == "FIML")
    assert [o["level"] for o in out] == LEVELS
    for i, o in enumerate(out):
        checked = 0
        for k, v in r["fits"][o["level"]].items():
            if our_key(k) in o["fit"] and v is not None:
                assert o["fit"][our_key(k)] == pytest.approx(v, rel=3e-5, abs=3e-5), (o["level"], k)
                checked += 1
        assert checked >= 10
        mine = {(q["group"], q["lhs"], q["op"], q["rhs"]): q for q in o["parameters"]}
        for q in r["pe"][o["level"]]:
            m = mine.get((q["group"] - 1, q["lhs"], q["op"], q["rhs"])) or mine[q["group"] - 1, q["rhs"], q["op"], q["lhs"]]
            assert m["est"] == pytest.approx(q["est"], abs=5e-5)
            if q["se"]:
                assert m["se"] == pytest.approx(q["se"], abs=5e-5)
        if i:
            assert o["test"][0] == pytest.approx(r["lrt"][i]["Chisq diff"], abs=1e-3)
            assert o["test"][2] == pytest.approx(r["lrt"][i]["Pr(>Chisq)"], abs=1e-4)


@pytest.mark.parametrize("key, predictors, slopes, reml", [("slope_reml", ["Days"], ["Days"], True), ("slope_ml", ["Days"], ["Days"], False),
                                                           ("intercept", ["Days"], [], True), ("null", [], [], True),
                                                           ("factor", ["Days", "Shift"], [], True)])
def test_mixed_model_matches_lme4(key, predictors, slopes, reml):
    r, s = ref("ref_mixed_mi.json"), csv("sleepstudy.csv")
    q = r[key]
    X, names, terms = build_design(s, predictors, ["Shift"], 2)
    m = fit_lmm(s.Reaction, X, np.column_stack([np.ones(len(s))] + [s[c] for c in slopes]), s.Subject, names, ["Intercept"] + slopes, reml, terms)
    assert (m["loglik"], m["aic"], m["bic"]) == pytest.approx((q["loglik"], q["aic"], q["bic"]), abs=1e-5)
    mine, theirs = sorted(m["coef"], key=lambda c: c["estimate"]), sorted(q["coef"], key=lambda c: c["Estimate"])
    for a, b in zip(mine, theirs):
        assert (a["estimate"], a["se"], a["p"]) == pytest.approx((b["Estimate"], b["Std. Error"], b["Pr(>|t|)"]), rel=1e-3, abs=1e-6)
        assert a["df"] == pytest.approx(b["df"], rel=1e-3)
    for a, b in zip(sorted(m["tests"], key=lambda t: t["F"]), sorted(q["anova"] or [], key=lambda t: t["F value"])):
        assert (a["F"], a["df2"], a["p"]) == pytest.approx((b["F value"], b["DenDF"], b["Pr(>F)"]), rel=1e-3, abs=1e-6)


def test_rubins_rules_match_mice():
    r, long = ref("ref_mixed_mi.json")["pool_lm"], csv("nhanes_imputed.csv")
    import statsmodels.api as sm
    fits = [sm.OLS(g.chl, sm.add_constant(g[["age", "bmi"]])).fit() for _i, g in long.groupby(".imp")]
    E, C = np.array([f.params for f in fits]), np.array([f.cov_params().values for f in fits])
    t = pool(E, [np.diag(c) for c in C], 22)
    for (_i, a), b in zip(t.iterrows(), r["summary"]):
        assert (a["estimate"], a["se"], a["df"], a["p"]) == pytest.approx((b["estimate"], b["std.error"], b["df"], b["p.value"]), rel=1e-6)
    for (_i, a), b in zip(t.iterrows(), r["pooled"]):
        assert (a["riv"], a["lambda"], a["fmi"]) == pytest.approx((b["riv"], b["lambda"], b["fmi"]), rel=1e-6)
    assert pooled_wald(E[:, 1:], C[:, 1:, 1:], 22) == pytest.approx(r["D1"][0], rel=1e-6)
    assert pooled_r2([f.rsquared for f in fits], 25) == pytest.approx(r["r2"][0][:3], abs=1e-5)


# ── Imputation ────────────────────────────────────────────────────────────────
def test_imputation_keeps_observed_values_and_recovers_the_relation():
    rng = np.random.default_rng(4)
    x = rng.normal(size=600)
    d = pd.DataFrame({"x": x, "y": .6 * x + rng.normal(scale=.8, size=600), "g": np.where(x + rng.normal(size=600) > 0, "yes", "no")})
    holed = d.copy()
    holed.loc[rng.random(600) < 1 / (1 + np.exp(-2 * x)) * .6, "y"] = np.nan                    # missing at random, depends on x
    holed.loc[rng.random(600) < .2, "g"] = None
    done, chains = impute(holed, m=10, iterations=5, categorical=["g"], seed=2)
    again, _c = impute(holed, m=10, iterations=5, categorical=["g"], seed=2)
    assert len(done) == 10 and set(chains) == {"y"}
    for a, b in zip(done, again):
        pd.testing.assert_frame_equal(a, b)
        assert not a.isna().any().any()
        seen = holed["y"].notna()
        assert (a.loc[seen, "y"] == holed.loc[seen, "y"]).all()
        assert set(a.loc[~seen, "y"]) <= set(holed["y"].dropna())                               # matching fills in values that occur
    slope = np.mean([np.polyfit(a.x, a.y, 1)[0] for a in done])
    assert slope == pytest.approx(.6, abs=.1)
    assert np.mean([a.y.mean() for a in done]) == pytest.approx(d.y.mean(), abs=.08)
    assert abs(holed.y.mean() - d.y.mean()) > .15                                               # complete cases are biased here


# ── Modules ───────────────────────────────────────────────────────────────────
def choose(widget, names):
    for i in range(widget.count()):
        widget.item(i).setSelected(widget.item(i).text() in names)
    assert {w.text() for w in widget.selectedItems()} == set(names)


def page(tabs):
    text = tabs.widget(tabs.count() - 1)
    assert hasattr(text, "sections"), text.findChildren(type(text))
    return text


def numbers_after(text, label, count):
    at = text.index(label) + len(label)
    return [float(v) for v in re.findall(r"-?\d+\.\d+|-?\d+", text[at:])[:count]]


def test_ordinal_cfa_module_shows_lavaans_fit(window, load):
    r = ref("ref_cfa_ordinal_groups.json")["ord"]["fit"]
    load(csv("bfi25.csv"))
    window.cfa_syntax.setPlainText(TWO_FACTORS)
    window.cfa_estimator_combo.setCurrentIndex(2)
    assert not window.cfa_group.isEnabled() and not window.cfa_missing_combo.isEnabled()
    window.run_cfa()
    p = page(window.cfa_tabs)
    text = p.toPlainText()
    assert numbers_after(text, "\nCFI\n", 2) == pytest.approx([r["cfi"], r["cfi.scaled"]], abs=6e-4)
    assert numbers_after(text, "\nRMSEA\n", 2) == pytest.approx([r["rmsea"], r["rmsea.scaled"]], abs=6e-4)
    assert "Polychoric Correlations" in text and window.cfa_tabs.count() == 1


def test_ordinal_cfa_refuses_continuous_variables(window, load):
    load(csv("hs_school.csv"))
    window.cfa_syntax.setPlainText(THREE_FACTORS)
    window.cfa_estimator_combo.setCurrentIndex(2)
    window.run_cfa()
    assert "Error" in window.cfa_tabs.tabText(0)


def test_invariance_module(window, load):
    r = ref("ref_cfa_ordinal_groups.json")["mg_ML"]["fits"]
    d = csv("hs_school.csv")
    tiny = d.head(4).assign(school="<tiny>")
    load(pd.concat([d, tiny], ignore_index=True))
    window.cfa_syntax.setPlainText(THREE_FACTORS)
    window.cfa_metric_combo.setCurrentIndex(1)
    window.cfa_group.setCurrentText("school")
    window.run_cfa()
    p = page(window.cfa_tabs)
    text = p.toPlainText()
    assert "<tiny> (n = 4)" in text                                                             # left out, and said so
    for level in LEVELS:
        assert numbers_after(text, f"\n{level.capitalize()}\n", 1) == pytest.approx([r[level]["chisq"]], abs=6e-4)
    assert "Metric invariance is supported." in text                                            # the known result for these data
    assert "do not interpret these differences" in text
    assert [t for t, _w in p.sections][:2] == ["Invariance", "Loadings by Group"]


def test_mixed_model_module_wide_data_matches_lmertest(window, load, examples):
    r = ref("ref_mixed_factor.json")
    load(examples["experiment"])
    window.mix_layout.setCurrentIndex(1)
    choose(window.mix_wide, ["prejudice_pre", "prejudice_post", "prejudice_followup"])
    choose(window.mix_fixed, ["condition"])
    window.mix_inter.setCurrentIndex(1)
    window.run_mixed()
    p = page(window.mix_tabs)
    text = p.toPlainText()
    for label, row in zip(["Intercept", "Time [prejudice_post]", "Time [prejudice_followup]", "condition [Control]",
                           "Time [prejudice_post] × condition [Control]", "Time [prejudice_followup] × condition [Control]"], r["coef"]):
        assert numbers_after(text, f"\n{label}\n", 4) == pytest.approx(row[:2] + [round(row[2], 1)] + [row[3]], abs=6e-3)
    tests = text[text.index("Type III"):]
    for label, row in zip(["Time", "condition", "Time × condition"], r["anova"]):
        assert numbers_after(tests, f"\n{label}\n", 3) == pytest.approx([row[0], row[1], round(row[2], 1)], abs=1e-3)
    assert {"Fitted Lines", "Residuals", "Q-Q Plot"} <= {t for t, _w in p.sections}


def test_mixed_model_module_long_data(window, load, dialogs):
    load(csv("sleepstudy.csv"))
    window.run_mixed()
    assert dialogs and not window.mix_tabs.count()                                              # nothing chosen: a message, no result
    window.mix_y.setCurrentText("Reaction")
    window.mix_group.setCurrentText("Subject")
    choose(window.mix_fixed, ["Days"])
    choose(window.mix_slopes, ["Days"])
    window.run_mixed()
    text = page(window.mix_tabs).toPlainText()
    best = max(ref("ref_mixed_mi.json")["slope_reml"]["coef"], key=lambda c: c["t value"] if c["Estimate"] < 100 else 0)
    assert numbers_after(text, "\nDays\n", 2) == pytest.approx([best["Estimate"], best["Std. Error"]], abs=6e-4)


def test_imputation_module_and_saved_file(window, load, examples, monkeypatch, tmp_path):
    d = examples["experiment"].copy()
    rng = np.random.default_rng(3)
    d.loc[rng.random(len(d)) < .1, "condition"] = None
    d.loc[rng.random(len(d)) < .15, "prejudice_pre"] = np.nan
    load(d)
    choose(window.imp_x, ["condition", "prejudice_pre"])
    choose(window.imp_vars, ["age"])
    window.imp_y.setCurrentText("prejudice_post")
    window.imp_m.setValue(5)
    window.run_imputation()
    p = page(window.imp_tabs)
    text = p.toPlainText()
    assert "Pooled Linear Regression: prejudice_post" in text and "condition [Control]" in text
    assert [t for t, _w in p.sections] == ["Results", "Missing Values", "Trace Plot", "Observed & Imputed"]
    out = tmp_path / "imputed.csv"
    monkeypatch.setattr(window, "_ask_save_path", lambda *a, **k: str(out))
    window.imp_save.click()
    saved = pd.read_csv(out)
    assert len(saved) == 6 * len(d) and list(saved.columns[:2]) == [".imp", ".id"]
    assert saved.loc[saved[".imp"] == 0, "prejudice_pre"].isna().sum() == d["prejudice_pre"].isna().sum()
    assert not saved.loc[saved[".imp"] > 0, ["condition", "prejudice_pre"]].isna().any().any()


def test_imputation_logistic_and_nothing_missing(window, load, examples):
    d = examples["experiment"].copy()
    load(d)
    window.imp_analysis.setCurrentIndex(1)
    window.imp_y.setCurrentText("condition_code")
    choose(window.imp_x, ["age"])
    window.imp_m.setValue(3)
    window.run_imputation()
    assert "Error" in window.imp_tabs.tabText(0)                                                # complete data: nothing to impute
    d.loc[::9, "age"] = np.nan
    load(d)
    window.run_imputation()
    assert "Odds ratio" in page(window.imp_tabs).toPlainText()


def test_new_modules_refuse_unsuitable_choices(window, load, examples):
    load(examples["experiment"])
    window.mix_y.setCurrentText("prejudice_post")
    window.mix_group.setCurrentText("participant_id")                                           # every person occurs once
    window.run_mixed()
    assert "Error" in window.mix_tabs.tabText(0)
