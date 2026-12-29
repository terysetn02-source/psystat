"""Results must not depend on row order, and the text around the numbers must describe the analysis that was run."""
import os
import re

import numpy as np
import pandas as pd
import pytest

REAL = os.path.join(os.path.dirname(__file__), "validation", "real")


def _select(lst, names):
    for i in range(lst.count()):
        lst.item(i).setSelected(lst.item(i).text() in names)


def _last(tabs):
    return re.sub(r"\s+", " ", tabs.widget(tabs.count() - 1).toPlainText())


def _first(tabs):
    return re.sub(r"\s+", " ", tabs.widget(0).toPlainText())


# ── compare means ─────────────────────────────────────────────────────────────
def test_t_sign_does_not_depend_on_row_order(load, dialogs, examples):
    df = examples["experiment"]
    out = []
    for d in (df, df.iloc[::-1].reset_index(drop=True)):
        w = load(d)
        while w.t_tabs.count():
            w.t_tabs.removeTab(0)
        w.t_dv.setCurrentText("contact_quality_post")
        w.t_iv.setCurrentText("condition")
        w.run_compare()
        out.append(_first(w.t_tabs))
    assert out[0] == out[1] and "t = 10.932" in out[0]


def _one_sample(w, dv, mu, parametric):
    w.r_one.setChecked(True)
    (w.r_param if parametric else w.r_nonparam).setChecked(True)
    w.t_dv.setCurrentText(dv)
    w.t_mu.setValue(mu)
    w.run_compare()
    return _last(w.t_tabs)


def test_one_sample_t_matches_r(load, dialogs):
    """R: t.test(mtcars$mpg, mu = 20) gives t = 0.08506, df = 31, p = 0.9328, CI of the mean [17.91768, 22.26357]."""
    w = load(pd.read_csv(os.path.join(REAL, "mtcars.csv")))
    t = _one_sample(w, "mpg", 20, True)
    assert "0.085 31 .933 0.091 [-2.082, 2.264]" in t and "did not differ significantly from 20" in t
    assert not w.t_iv.isEnabled()


def test_one_sample_wilcoxon(load, dialogs):
    """Nine distinct differences, two of them negative (ranks 1 and 2): V = 45 - 3 = 42, exact p = 2 * 5 / 2^9."""
    w = load(pd.DataFrame({"x": [9.0, 8.0, 13.5, 14.5, 15.5, 16.5, 17.5, 18.5, 19.5]}))
    t = _one_sample(w, "x", 10, False)
    assert "42.000 .020 0.867" in t


# ── ANOVA write-up ────────────────────────────────────────────────────────────
@pytest.mark.parametrize("ivs,covs,expected", [
    (["condition"], [], "A one-way ANOVA showed a statistically significant effect of condition on contact_quality_post, F"),
    (["condition", "gender"], [], "A factorial ANOVA showed a statistically significant main effect of condition"),
    (["condition"], ["age"], "An ANCOVA showed a statistically significant effect of condition on contact_quality_post, controlling for age"),
])
def test_anova_write_up_names_the_design(load, dialogs, examples, ivs, covs, expected):
    w = load(examples["experiment"])
    _select(w.anova_dv, ["contact_quality_post"])
    _select(w.anova_iv, ivs)
    _select(w.anova_covar, covs)
    w.run_anova()
    assert expected in _first(w.anova_tabs)


# ── item analysis ─────────────────────────────────────────────────────────────
@pytest.fixture()
def answers():
    """Multiple-choice answers to six items with different keys, and the same test already scored 0/1."""
    rng = np.random.default_rng(1)
    ability = rng.normal(size=(200, 1))
    correct = ability + rng.normal(size=(200, 6)) > 0
    keys = list("ACBDAC")
    raw = pd.DataFrame({f"q{j}": [k if ok else rng.choice([o for o in "ABCD" if o != k]) for ok in correct[:, j]]
                        for j, k in enumerate(keys)})
    return raw, keys, pd.DataFrame(correct.astype(int), columns=raw.columns)


def _item_analysis(w, items, key):
    _select(w.item_vars, items)
    w.item_key_input.setText(key)
    w.run_item_analysis()
    return _last(w.ia_tabs)


def _numbers(text):
    return re.findall(r"-?\d*\.\d+", text[text.index("CRONBACH"):text.index("Guidelines")])


def test_key_per_item_equals_prescored_data(load, dialogs, answers):
    raw, keys, scored = answers
    keyed = _item_analysis(load(raw), list(raw), ", ".join(keys).lower())
    reference = _item_analysis(load(scored), list(scored), "")
    assert "Scoring key applied" in keyed and _numbers(keyed) == _numbers(reference)          # includes split-half


@pytest.mark.parametrize("key,message", [("", "contain(s) text answers"), ("A, B", "has 2 answers, but 6 items")])
def test_unusable_key_is_explained(load, dialogs, answers, key, message):
    assert message in _item_analysis(load(answers[0]), list(answers[0]), key)


def test_cvi_keeps_item_numbers_when_a_rating_is_missing(load, dialogs):
    w = load(pd.DataFrame({"e1": [4, 4, 4], "e2": [4, np.nan, 1], "e3": [4, 4, 1]}))
    _select(w.item_cvi_vars, ["e1", "e2", "e3"])
    w.run_cvi()
    t = _last(w.ia_tabs)
    assert "Item Row 1 3 1.000" in t and "Item Row 3 1 0.333" in t and "Item Row 2" not in t
    assert "Not analysed: item row(s) 2" in t
