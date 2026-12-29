"""Opening and saving: SPSS labels, project files, Word/HTML export and the unsaved-work question."""
import zipfile

import numpy as np
import pandas as pd
import pytest
from PyQt6.QtWidgets import QFileDialog

from psystat_lib import files as pio


@pytest.fixture()
def choose(ps, monkeypatch):
    """choose(path, filter): the file the next open / save dialogs return."""
    def _choose(path, chosen=""):
        for name in ("getOpenFileName", "getSaveFileName"):
            monkeypatch.setattr(QFileDialog, name, staticmethod(lambda *a, **k: (str(path), chosen)))
        return str(path)
    return _choose


@pytest.fixture()
def analysed(load, dialogs, examples):
    """Experiment data with one t test (a text tab and a chart tab)."""
    w = load(examples["experiment"])
    w.t_dv.setCurrentText("contact_quality_post")
    w.t_iv.setCurrentText("condition")
    w.run_compare()
    return w


# ── SPSS ──────────────────────────────────────────────────────────────────────
def test_spss_keeps_codes_and_labels(window, dialogs, choose, tmp_path):
    pyreadstat = pytest.importorskip("pyreadstat")
    df = pd.DataFrame({"q1": [1.0, 5.0, 3.0], "sex": [1.0, 2.0, np.nan], "score": [1.5, 2.0, 9.0], "name": ["a", "b", "c"]})
    path = choose(tmp_path / "x.sav")
    pyreadstat.write_sav(df, path, column_labels=["I feel fine", "Sex", "", ""],
                         variable_value_labels={"q1": {1.0: "Disagree", 3.0: "Neither, nor", 5.0: "Agree"}, "sex": {1.0: "F", 2.0: "M"}},
                         variable_measure={"q1": "ordinal", "sex": "nominal", "score": "scale", "name": "nominal"},
                         missing_ranges={"score": [9.0]})
    window.load_data()
    assert list(window.df["q1"]) == [1, 5, 3] and pd.api.types.is_integer_dtype(window.df["q1"])
    assert pd.isna(window.df["score"].iloc[2])                                 # user-defined missing value
    assert window.var_labels["q1"] == "I feel fine"
    assert window.var_value_labels["sex"] == "1=F, 2=M"
    assert window.var_scales == {"q1": "Ordinal", "sex": "Nominal", "score": "Interval", "name": "Nominal"}
    window.recode_var_combo.setCurrentText("q1")
    window.apply_value_labels()
    assert list(window.df["q1_label"]) == ["Disagree", "Agree", "Neither, nor"]


def test_failed_load_keeps_current_data(load, dialogs, choose, tmp_path):
    w = load(pd.DataFrame({"a": [1, 2]}))
    bad = tmp_path / "bad.sav"
    bad.write_text("not spss")
    choose(bad)
    w.load_data()
    assert dialogs[-1][0] == "critical" and list(w.df["a"]) == [1, 2] and not w.history


# ── projects ──────────────────────────────────────────────────────────────────
def test_project_file_keeps_every_type(tmp_path):
    df = pd.DataFrame({
        "i": [1, 2, 3], "f": [0.1, np.nan, 1 / 3], "inf": [np.inf, -np.inf, 0.0], "t": ["NA", "007", None],
        "b": [True, False, True], "d": pd.to_datetime(["2026-01-02", None, "2026-03-04 05:06:07"], format="ISO8601"),
        "I": pd.array([1, None, 3], dtype="Int64"),
        "c": pd.Categorical(["lo", None, "hi"], categories=["lo", "hi"], ordered=True)})
    df["mixed"] = pd.Series([1, "x", None], dtype=object)
    p = tmp_path / "x.psystat"
    pio.save_project(p, {"df": df, "var_labels": {"i": "é"}})
    back = pio.load_project(p)
    assert back["var_labels"] == {"i": "é"} and list(back["df"].columns) == list(df.columns)
    for c in df:
        a, b = df[c], back["df"][c]
        assert a.dtype == b.dtype or c in ("d", "mixed"), c
        assert [None if pd.isna(v) else v for v in a] == [None if pd.isna(v) else v for v in b], c


def test_project_rejects_other_files(tmp_path):
    p = tmp_path / "x.psystat"
    p.write_text("hello")
    with pytest.raises(ValueError, match="not a PsyStat project"):
        pio.load_project(p)
    with zipfile.ZipFile(p, "w") as zf:
        zf.writestr("project.json", '{"format": 99}')
    with pytest.raises(ValueError, match="newer version"):
        pio.load_project(p)


def test_failed_save_keeps_previous_project(tmp_path):
    p = tmp_path / "x.psystat"
    pio.save_project(p, {"df": pd.DataFrame({"a": [1]})})
    with pytest.raises(TypeError):
        pio.save_project(p, {"df": pd.DataFrame({"a": [2]}), "bad": object()})
    assert list(pio.load_project(p)["df"]["a"]) == [1] and [f.name for f in tmp_path.iterdir()] == ["x.psystat"]


def test_project_round_trip_in_the_app(analysed, choose, tmp_path):
    w = analysed
    assert w._has_unsaved_work()
    w.var_table.item(0, 1).setText("Participant")
    w.cfa_syntax.setPlainText("F =~ a + b + c")
    path = choose(tmp_path / "study", "PsyStat Project (*.psystat)") + ".psystat"          # extension is added
    assert w.save_project() and w.project_path == path and not w._has_unsaved_work()

    before = w.df.copy()
    titles = [w.t_tabs.tabText(i) for i in range(w.t_tabs.count())]
    w.data_table.item(0, 4).setText("77")
    w.cfa_syntax.clear()
    choose(path)
    w._confirm_unsaved = lambda: True
    w.open_project()
    pd.testing.assert_frame_equal(w.df, before)
    assert w.var_labels["participant_id"] == "Participant" and w.cfa_syntax.toPlainText() == "F =~ a + b + c"
    assert [w.t_tabs.tabText(i) for i in range(w.t_tabs.count())] == titles
    assert "t = 10.932" in w.t_tabs.widget(0).toPlainText() and "data:image/png" in w.t_tabs.widget(0).toHtml()
    assert not w._has_unsaved_work() and not w.history


def test_loading_a_dataset_detaches_the_project(analysed, choose, tmp_path):
    choose(tmp_path / "p.psystat")
    analysed.save_project()
    analysed.load_sample("survey_example.csv")
    assert analysed.project_path is None                                       # Ctrl+S must not overwrite the old project
    analysed.undo_data()
    assert "condition" in analysed.df


@pytest.mark.parametrize("answer,closes", [("Cancel", False), ("Discard", True), ("Save", True)])
def test_closing_with_unsaved_work_asks(ps, analysed, choose, monkeypatch, tmp_path, answer, closes):
    path = choose(tmp_path / "saved.psystat")
    monkeypatch.setattr(ps.QMessageBox, "question", staticmethod(lambda *a, **k: getattr(ps.QMessageBox.StandardButton, answer)))
    assert analysed.close() is closes
    assert (tmp_path / "saved.psystat").exists() is (answer == "Save"), path


# ── export ────────────────────────────────────────────────────────────────────
def test_export_word_has_tables_and_charts(analysed, dialogs, choose, tmp_path):
    docx = pytest.importorskip("docx")
    path = choose(tmp_path / "out", "Word Document (*.docx)") + ".docx"
    analysed.export_all_results()
    assert dialogs[-1][0] == "information", dialogs[-1]
    doc = docx.Document(path)
    cells = [c.text for t in doc.tables for row in t.rows for c in row.cells]
    assert "contact_quality_post" in cells and "5.061" in cells and "t = 10.932" in cells
    assert len(doc.inline_shapes) == 1
    text = "\n".join(p.text for p in doc.paragraphs)
    assert "Compare Means: Independent Samples" in text and "toggle APA Mode" not in text


def test_export_html_has_charts(analysed, choose, tmp_path):
    path = choose(tmp_path / "out.html")
    analysed.export_all_results()
    page = open(path, encoding="utf-8").read()
    assert page.count("data:image/png") == 1 and "10.932" in page and page.count("<body") == 1


def test_save_dataset_adds_extension(load, dialogs, choose, tmp_path):
    w = load(pd.DataFrame({"a": [1, 2]}))
    choose(tmp_path / "d", "Excel Workbook (*.xlsx)")
    w.save_dataset()
    assert list(pd.read_excel(tmp_path / "d.xlsx")["a"]) == [1, 2] and len(dialogs) == 1
