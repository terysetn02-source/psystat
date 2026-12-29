"""Data Management must never change, shift or drop a value that the user did not ask to change."""
import numpy as np
import pandas as pd
import pytest

import psystat_io as pio


@pytest.fixture()
def win(load, dialogs):
    return load(pd.DataFrame({"a": [1, 2, 3, 4], "b": [1.5, np.nan, 2.5, 9.0], "g": ["x", "y", None, "x"]}))


def _values(series):
    return [None if pd.isna(v) else v for v in series]


def _grid(win):
    t = win.data_table
    return [[t.item(r, c).text() for c in range(t.columnCount())] for r in range(t.rowCount())]


def _assert_grid_matches_data(win):
    assert win.data_table.rowCount() == len(win.df)
    for r, row in enumerate(_grid(win)):
        for c, text in enumerate(row):
            v = win.df.iat[r, c]
            assert (text == "") if pd.isna(v) else (text == str(v)), (r, c)


def _paste(ps, win, text, row=0, col=0):
    ps.QApplication.clipboard().setText(text)
    win.data_table.setCurrentCell(row, col)
    win.paste_from_clipboard()


def _dummy(win, var, method):
    win.dummy_var.setCurrentText(var)
    win.dummy_method.setCurrentIndex(next(i for i in range(win.dummy_method.count()) if method in win.dummy_method.itemText(i)))
    win.create_dummy()


# ── grid and data stay aligned ────────────────────────────────────────────────
@pytest.mark.parametrize("below,expected", [(False, [1, None, 2, 3, 4]), (True, [1, 2, None, 3, 4])])
def test_insert_row_keeps_grid_and_data_aligned(win, below, expected):
    win.data_table.setCurrentCell(1, 0)
    win._ctx_insert_row(below=below)
    assert _values(win.df["a"]) == expected
    _assert_grid_matches_data(win)
    win.data_table.item(4, 0).setText("44")                  # an edit after the insert reaches the row it is typed in
    assert win.df["a"].iloc[4] == 44 and win.df["a"].iloc[3] == 3


def test_add_row_and_clear_cells(win):
    win.add_manual_row()
    _assert_grid_matches_data(win)
    win.data_table.setCurrentCell(0, 0)
    win._ctx_clear_cells()                                   # an integer column
    assert _values(win.df["a"]) == [None, 2, 3, 4, None]


# ── undo ──────────────────────────────────────────────────────────────────────
def test_cell_edit_can_be_undone_and_redone(win):
    win.data_table.item(0, 0).setText("99")
    assert win.df["a"].iloc[0] == 99 and win.undo_action.isEnabled()
    win.undo_data()
    assert list(win.df["a"]) == [1, 2, 3, 4] and win.data_table.item(0, 0).text() == "1"
    win.redo_data()
    assert win.df["a"].iloc[0] == 99


def test_rejected_or_unchanged_edit_adds_no_undo_step(win):
    win.data_table.item(0, 0).setText("abc")
    win.data_table.item(1, 0).setText("2 ")
    assert list(win.df["a"]) == [1, 2, 3, 4] and not win.history


def test_undo_restores_labels(win):
    win.var_labels["a"] = "Age"
    win.var_table.item(0, 0).setText("age")
    assert win.var_labels["age"] == "Age"
    win.undo_data()
    assert list(win.df.columns) == ["a", "b", "g"] and win.var_labels["a"] == "Age"


def test_failed_operation_leaves_no_history(win, dialogs):
    win.recode_var_combo.setCurrentText("g")
    win.recode_rules.setText("nothere=1")
    win.run_recode()
    assert dialogs[-1][0] == "warning" and not win.history and not win.redo_stack


# ── paste ─────────────────────────────────────────────────────────────────────
def test_paste_keeps_empty_first_cell_in_place(ps, win):
    _paste(ps, win, "\t7\n8\t9\n")
    assert _values(win.df["a"]) == [None, 8, 3, 4] and _values(win.df["b"]) == [7, 9, 2.5, 9]


def test_paste_mixed_types(ps, win, dialogs):
    _paste(ps, win, "5.5")
    assert list(win.df["a"]) == [5.5, 2, 3, 4]
    _paste(ps, win, "1,5", col=1)
    assert win.df["b"].iloc[0] == 1.5
    _paste(ps, win, "abc", row=1)
    assert list(win.df["a"]) == ["5.5", "abc", "3", "4"] and "no longer treats" in dialogs[-1][1]


def test_paste_grows_the_sheet(ps, win):
    _paste(ps, win, "1\t2\n3\t4", row=3, col=2)
    assert win.df.shape == (5, 4)
    _assert_grid_matches_data(win)


def test_clipboard_parsing():
    assert pio.parse_clipboard('a\t"x\ty"\r\n\r\n\t1\r\n') == [["a", "x\ty"], [""], ["", "1"]]
    assert pio.parse_clipboard('"a\t1\nb\t2') == [['"a', "1"], ["b", "2"]]


def test_fill_down(win):
    win.data_table.setRangeSelected(__import__("PyQt6.QtWidgets", fromlist=["x"]).QTableWidgetSelectionRange(0, 0, 2, 1), True)
    win.fill_down_selection()
    assert list(win.df["a"]) == [1, 1, 1, 4] and list(win.df["b"]) == [1.5, 1.5, 1.5, 9.0]


# ── missing values stay missing ───────────────────────────────────────────────
@pytest.mark.parametrize("method", ["Median", "Mean"])
def test_split_keeps_missing(win, method):
    _dummy(win, "b", method)
    assert _values(win.df.iloc[:, -1]) == [0, None, 0, 1]


def test_one_hot_keeps_missing_and_can_be_repeated(win):
    _dummy(win, "g", "One-Hot")
    _dummy(win, "g", "One-Hot")
    assert list(win.df.columns) == ["a", "b", "g", "g_x", "g_y"]
    assert _values(win.df["g_x"]) == [1, 0, None, 1]


def test_filter_does_not_remove_missing(win, dialogs):
    win.remove_filter_var.setCurrentText("b")
    win.remove_filter_op.setCurrentText("!=")
    win.remove_filter_val.setText("9")
    win.remove_cases_by_filter()
    assert list(win.df["a"]) == [2, 4] and "were kept" in dialogs[-1][1]


# ── recode and compute ────────────────────────────────────────────────────────
@pytest.mark.parametrize("rules,expected", [("x=1, y=2", [1, 2, None, 1]), ("x=low, y=high", ["low", "high", None, "low"])])
def test_recode_without_forcing_numbers(win, dialogs, rules, expected):
    win.recode_var_combo.setCurrentText("g")
    win.recode_rules.setText(rules)
    win.recode_force_num.setChecked(False)
    win.run_recode()
    assert dialogs[-1][0] == "information" and _values(win.df["g"]) == expected


def test_conversion_reports_lost_values(win, dialogs):
    win.cast_data_type("g", "Numeric (Float)")
    assert "3 value(s) are not numbers" in dialogs[-1][1]


def test_subtract_follows_list_order(win):
    win.transform_vars.item(1).setSelected(True)             # b is clicked before a
    win.transform_vars.item(0).setSelected(True)
    win.new_var_name.setText("d")
    win.compute_score("subtract")
    assert _values(win.df["d"]) == [-0.5, None, 0.5, -5.0]


def test_z_score(load, dialogs):
    w = load(pd.DataFrame({"v": [1.0, 2.0, 3.0, np.nan], "k": [5.0, 5.0, 5.0, 5.0]}))
    w.transform_vars.item(0).setSelected(True)
    w.compute_score("z")
    assert _values(w.df["v_Z"]) == [-1, 0, 1, None]
    w.transform_vars.clearSelection()
    w.transform_vars.item(1).setSelected(True)
    w.compute_score("z")
    assert "k_Z" not in w.df and dialogs[-1][0] == "warning"
