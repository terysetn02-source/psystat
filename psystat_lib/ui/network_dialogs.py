"""Dialogs of the network module."""
from PyQt6.QtCore import QEvent, QObject, Qt
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (QAbstractItemView, QColorDialog, QDialog, QDialogButtonBox, QHBoxLayout, QLabel,
    QLineEdit, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout)

from psystat_lib.engines.network import _sna_community_color, _sna_text_color


class _SNAWheelFilter(QObject):
    """Makes the mouse wheel scroll a QScrollArea even when the pointer is over a matplotlib canvas
    (the canvas otherwise swallows wheel events).  Wheel = vertical, Shift+wheel = horizontal,
    Ctrl+wheel = zoom."""

    def __init__(self, scroll_area, zoom_cb, parent=None):
        super().__init__(parent)
        self._sa = scroll_area
        self._zoom = zoom_cb

    def eventFilter(self, obj, ev):
        if ev.type() == QEvent.Type.Wheel:
            dy, dx = ev.angleDelta().y(), ev.angleDelta().x()
            mods = ev.modifiers()
            if mods & Qt.KeyboardModifier.ControlModifier:
                if dy:
                    self._zoom(1.12 if dy > 0 else 1 / 1.12)
            elif mods & Qt.KeyboardModifier.ShiftModifier:
                bar = self._sa.horizontalScrollBar()
                bar.setValue(bar.value() - int((dy or dx) * 0.9))
            else:
                v, h = self._sa.verticalScrollBar(), self._sa.horizontalScrollBar()
                if dy:
                    v.setValue(v.value() - int(dy * 0.9))
                if dx:
                    h.setValue(h.value() - int(dx * 0.9))
            ev.accept()
            return True
        return False


class _SNASubscaleDialog(QDialog):
    """Assign variables to named subscales / constructs and pick a colour for each."""

    def __init__(self, variables, assignment, colors, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Define Subscales / Constructs")
        self.resize(560, 700)
        self._colors = dict(colors or {})
        lay = QVBoxLayout(self)

        lay.addWidget(QLabel("<b>1. Assign variables to subscales.</b> Select one or more rows, type a "
                             "name, then click <b>Assign</b>. You can also type directly in the Subscale column."))
        self.tbl = QTableWidget(len(variables), 2)
        self.tbl.setHorizontalHeaderLabels(["Variable", "Subscale"])
        self.tbl.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.tbl.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.tbl.horizontalHeader().setStretchLastSection(True)
        self.tbl.setColumnWidth(0, 240)
        for r, v in enumerate(variables):
            it = QTableWidgetItem(str(v))
            it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.tbl.setItem(r, 0, it)
            self.tbl.setItem(r, 1, QTableWidgetItem((assignment or {}).get(v, "")))
        lay.addWidget(self.tbl, 3)

        row = QHBoxLayout()
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("Subscale name, e.g. Anxiety")
        b_assign = QPushButton("Assign to selected")
        b_clear = QPushButton("Clear selected")
        b_assign.clicked.connect(self._assign)
        b_clear.clicked.connect(self._clear_selected)
        self.name_edit.returnPressed.connect(self._assign)
        row.addWidget(self.name_edit, 1)
        row.addWidget(b_assign)
        row.addWidget(b_clear)
        lay.addLayout(row)

        lay.addWidget(QLabel("<b>2. Pick a colour for each subscale.</b> Click a colour button to change it."))
        self.col_tbl = QTableWidget(0, 2)
        self.col_tbl.setHorizontalHeaderLabels(["Subscale", "Colour"])
        self.col_tbl.horizontalHeader().setStretchLastSection(True)
        self.col_tbl.setColumnWidth(0, 240)
        self.col_tbl.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        lay.addWidget(self.col_tbl, 2)

        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

        self.tbl.itemChanged.connect(self._on_item_changed)
        self._rebuild_colors()

    def _names(self):
        out = []
        for r in range(self.tbl.rowCount()):
            it = self.tbl.item(r, 1)
            nm = it.text().strip() if it else ""
            if nm and nm not in out:
                out.append(nm)
        return out

    def _next_color(self):
        used = {c.lower() for c in self._colors.values()}
        for i in range(60):
            c = _sna_community_color(i)
            if c.lower() not in used:
                return c
        return '#CCCCCC'

    def _rebuild_colors(self):
        names = self._names()
        for nm in names:
            if nm not in self._colors:
                self._colors[nm] = self._next_color()
        self.col_tbl.setRowCount(len(names))
        for r, nm in enumerate(names):
            it = QTableWidgetItem(nm)
            it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.col_tbl.setItem(r, 0, it)
            c = self._colors[nm]
            btn = QPushButton(c.upper())
            btn.setStyleSheet(f"background-color:{c}; color:{_sna_text_color(c)}; "
                              f"border:1px solid #6B7280; padding:4px; font-weight:bold;")
            btn.clicked.connect(lambda _=False, n=nm: self._pick(n))
            self.col_tbl.setCellWidget(r, 1, btn)

    def _pick(self, name):
        col = QColorDialog.getColor(QColor(self._colors.get(name, '#CCCCCC')), self, f"Colour for {name}")
        if col.isValid():
            self._colors[name] = col.name()
            self._rebuild_colors()

    def _on_item_changed(self, item):
        if item.column() == 1:
            self._rebuild_colors()

    def _set_selected(self, text):
        rows = sorted({i.row() for i in self.tbl.selectedIndexes()})
        self.tbl.blockSignals(True)
        for r in rows:
            self.tbl.setItem(r, 1, QTableWidgetItem(text))
        self.tbl.blockSignals(False)
        self._rebuild_colors()

    def _assign(self):
        name = self.name_edit.text().strip()
        if name:
            self._set_selected(name)

    def _clear_selected(self):
        self._set_selected("")

    def result_data(self):
        assignment = {}
        for r in range(self.tbl.rowCount()):
            it = self.tbl.item(r, 1)
            nm = it.text().strip() if it else ""
            if nm:
                assignment[self.tbl.item(r, 0).text()] = nm
        colors = {n: self._colors[n] for n in set(assignment.values()) if n in self._colors}
        return assignment, colors
