"""Data grid, crash recovery, and labels that look like HTML."""
import os

import numpy as np
import pandas as pd
import pytest
from PyQt6.QtCore import QLockFile, Qt


def test_grid_shows_every_row_of_a_large_file(load):
    n = 60_000
    w = load(pd.DataFrame({"a": np.arange(n), "b": ["x"] * n}))
    grid = w.data_table
    assert grid.rowCount() == n and grid.item(n - 1, 0).text() == str(n - 1)
    index = grid.model().index(n - 1, 0)
    grid.model().setData(index, "7,5", Qt.ItemDataRole.EditRole)              # what an editor in the cell does
    assert w.df.at[n - 1, "a"] == 7.5 and grid.model().data(index) == "7.5"
    w.undo_data()
    assert grid.item(n - 1, 0).text() == str(n - 1)


def test_unchanged_cell_is_not_an_edit(load):
    w = load(pd.DataFrame({"a": [1.5, np.nan]}))
    steps = len(w.history)
    grid = w.data_table
    grid.model().setData(grid.model().index(0, 0), "1.5", Qt.ItemDataRole.EditRole)
    assert len(w.history) == steps


def test_group_labels_with_angle_brackets_stay_visible(load, dialogs):
    rng = np.random.default_rng(1)
    w = load(pd.DataFrame({"age": np.repeat(["<18", "<high"], 30), "score<b": rng.normal(size=60)}))
    w.t_dv.setCurrentText("score<b")
    w.t_iv.setCurrentText("age")
    w.run_compare()
    text = w.t_tabs.widget(0).toPlainText()
    assert "score<b by age" in text and "\n<18\n" in text and "\n<high\n" in text
    title, html = w._result_sections(w.t_tabs)[0]
    assert "&lt;18" in html and "&lt;high" in html                            # also in exports and project files


@pytest.fixture
def crashed(ps, load):
    """A session with a dataset, a label and a result that was autosaved and whose process is gone."""
    w = load(pd.DataFrame({"g": ["a", "b"] * 10, "y": np.arange(20.0)}))
    w.var_labels["y"] = "Outcome"
    w.t_dv.setCurrentText("y")
    w.t_iv.setCurrentText("g")
    w.run_compare()
    w._has_unsaved_work = lambda: True
    w.autosave_session()
    path = w.get_autosave_path() + ".psystat"
    assert os.path.exists(path)
    return w, path


def test_open_window_is_not_offered_for_recovery(ps, crashed, monkeypatch):
    _, path = crashed
    asked = []
    monkeypatch.setattr(ps.QMessageBox, "question", staticmethod(lambda *a, **k: asked.append(a)))
    other = ps.PsyStat()
    other.check_for_crash_recovery()
    assert not asked and os.path.exists(path)
    other.close()


def test_recovery_restores_data_labels_and_results(ps, crashed, monkeypatch):
    w, path = crashed
    w._autosave_lock.unlock()                                                 # what the end of the process does
    monkeypatch.setattr(ps.QMessageBox, "question", staticmethod(lambda *a, **k: ps.QMessageBox.StandardButton.Yes))
    other = ps.PsyStat()
    other.check_for_crash_recovery()
    assert other.df.shape == (20, 2) and other.var_labels["y"] == "Outcome"
    assert "y by g" in other.t_tabs.widget(0).toPlainText()
    assert not os.path.exists(path) and other._has_unsaved_work()
    assert os.path.exists(other.get_autosave_path() + ".psystat")
    other._has_unsaved_work = lambda: False
    other.close()
    assert not os.path.exists(other.get_autosave_path() + ".psystat")
