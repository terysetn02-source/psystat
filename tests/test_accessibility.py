"""Everything must be reachable from the keyboard, have a name for screen readers, and stay readable in both themes."""
import re

import pandas as pd
import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QKeySequence
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QAbstractItemView, QAbstractSpinBox, QApplication, QComboBox, QHeaderView, QLineEdit, QSlider, QTextEdit


@pytest.fixture()
def win(load, dialogs, examples):
    w = load(examples["experiment"])
    w.show()
    QApplication.processEvents()
    return w


def test_module_buttons_work_from_the_keyboard(win):
    btn = win.nav_buttons[5]
    assert btn.accessibleName() == "Compare Means" and btn.focusPolicy() & Qt.FocusPolicy.TabFocus
    btn.setFocus()
    QTest.keyClick(btn, Qt.Key.Key_Space)
    assert win.tabs.currentIndex() == 5
    assert [b.isChecked() for b in win.nav_buttons].index(True) == 5 and sum(b.isChecked() for b in win.nav_buttons) == 1


def test_module_buttons_still_work_with_the_mouse(win):
    QTest.mouseClick(win.nav_buttons[7], Qt.MouseButton.LeftButton)
    assert win.tabs.currentIndex() == 7
    QTest.mouseClick(win.nav_buttons[7], Qt.MouseButton.LeftButton)          # a second click must not switch it off
    assert win.nav_buttons[7].isChecked()


def test_every_input_has_an_accessible_name(win):
    unnamed = []
    for cls in (QComboBox, QAbstractSpinBox, QLineEdit, QAbstractItemView, QSlider, QTextEdit):
        for w in win.findChildren(cls):
            internal = isinstance(w, QHeaderView) or isinstance(w.parent(), (QComboBox, QAbstractSpinBox)) \
                or w.objectName() in ("VarBank", "qt_spinbox_lineedit") or "Popup" in type(w.parent()).__name__ \
                or w.parent().metaObject().className() == "QComboBoxPrivateContainer"
            if not internal and not w.accessibleName():
                unnamed.append((cls.__name__, [k for k, v in vars(win).items() if v is w]))
    assert not unnamed


def test_run_shortcut_runs_the_visible_module(win):
    win.display_tab(5)
    win.t_dv.setCurrentText("age")
    win.t_iv.setCurrentText("condition")
    win.run_current_module()
    assert win.t_tabs.count() == 1
    win.display_tab(3)                                                       # two Run buttons: the one near the focus is used
    win.item_cvi_vars.setFocus()
    if win.item_cvi_vars.hasFocus():
        win.item_cvi_vars.item(1).setSelected(True)
        win.run_current_module()
        assert "I-CVI" in win.ia_tabs.tabText(win.ia_tabs.count() - 1)


def test_shortcuts_are_unique(win):
    seen = {}
    for menu in win.menuBar().actions():
        for act in menu.menu().actions():
            for key in act.shortcuts():
                text = key.toString(QKeySequence.SequenceFormat.PortableText)
                assert text not in seen, (text, seen.get(text), act.text())
                seen[text] = act.text()
    assert {"Ctrl+S", "Ctrl+O", "Ctrl+Z", "Ctrl+Return"} <= set(seen)


def _contrast(a, b):
    def lum(c):
        ch = [v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4 for v in (c.redF(), c.greenF(), c.blueF())]
        return 0.2126 * ch[0] + 0.7152 * ch[1] + 0.0722 * ch[2]
    hi, lo = sorted((lum(a), lum(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


@pytest.mark.parametrize("dark", [False, True])
def test_text_is_readable_in_both_themes(win, dark):
    """WCAG 2 AA asks for a contrast of at least 4.5:1."""
    win.display_tab(5)
    win.t_dv.setCurrentText("age")
    win.t_iv.setCurrentText("condition")
    win.run_compare()                                                        # made in the light theme
    if dark:
        win.toggle_theme()
    QApplication.processEvents()
    grid, result = win.data_table.palette(), win.t_tabs.widget(0).sections[0][1].palette()
    for bg in (grid.base(), grid.alternateBase()):
        assert _contrast(grid.text().color(), bg.color()) >= 4.5
    html = win.t_tabs.widget(0).sections[0][1].toHtml()
    text = pd.unique(pd.Series(re.findall(r"[^-]color:(#[0-9a-f]{6})", html)))
    from PyQt6.QtGui import QColor
    for c in text:
        assert _contrast(QColor(c), result.base().color()) >= 4.5, c
