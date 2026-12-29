"""The spreadsheet of Data Management: a table view that reads the dataset directly, so every row is shown whatever the
size of the file."""
from PyQt6.QtCore import QAbstractTableModel, QItemSelection, QItemSelectionModel, QModelIndex, Qt, pyqtSignal
from PyQt6.QtWidgets import QTableView

from psystat_lib.files import is_missing


class _FrameModel(QAbstractTableModel):
    def __init__(self, grid, frame):
        super().__init__(grid)
        self._grid = grid
        self._frame = frame                 # callable: the dataset now, or None
        self._shape = (0, 0)

    def reload(self):
        self.beginResetModel()
        df = self._frame()
        self._shape = (0, 0) if df is None else df.shape
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else self._shape[0]

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else self._shape[1]

    def text(self, row, col):
        df = self._frame()
        if df is None or row >= len(df) or col >= df.shape[1]:
            return ""
        value = df.iat[row, col]
        return "" if is_missing(value) else str(value)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if index.isValid() and role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.EditRole):
            return self.text(index.row(), index.column())
        return None

    def setData(self, index, value, role=Qt.ItemDataRole.EditRole):
        if not index.isValid() or role != Qt.ItemDataRole.EditRole:
            return False
        if str(value) != self.text(index.row(), index.column()):
            self._grid.item(index.row(), index.column()).setText(str(value))
        return True

    def flags(self, index):
        return super().flags(index) | Qt.ItemFlag.ItemIsEditable

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        if orientation == Qt.Orientation.Vertical:
            return str(section + 1)
        df = self._frame()
        return str(df.columns[section]) if df is not None and section < df.shape[1] else ""


class _Cell:
    def __init__(self, grid, row, col):
        self._grid, self._at = grid, (row, col)

    def text(self):
        """The text just typed while an edit is being stored; otherwise the stored value."""
        typed = self._grid._typed.get(self._at)
        return self._grid.model().text(*self._at) if typed is None else typed

    def setText(self, text):
        """Offer text for this cell. Whoever listens to cellChanged decides what is stored."""
        grid = self._grid
        grid._typed[self._at] = text
        try:
            grid.cellChanged.emit(*self._at)
        finally:
            grid._typed.pop(self._at, None)
            index = grid.model().index(*self._at)
            grid.model().dataChanged.emit(index, index)


class DataGrid(QTableView):
    MAX_WIDTH = 200
    cellChanged = pyqtSignal(int, int)

    def __init__(self, frame):
        super().__init__()
        self._typed = {}
        self.setModel(_FrameModel(self, frame))

    def reload(self):
        """The dataset was replaced or changed shape."""
        self.model().reload()
        for col in range(self.columnCount()):       # widths follow the header and the rows in view
            self.resizeColumnToContents(col)
            if self.columnWidth(col) > self.MAX_WIDTH:
                self.setColumnWidth(col, self.MAX_WIDTH)

    def rowCount(self):
        return self.model().rowCount()

    def columnCount(self):
        return self.model().columnCount()

    def item(self, row, col):
        return _Cell(self, row, col) if row < self.rowCount() and col < self.columnCount() else None

    def setCurrentCell(self, row, col):
        self.setCurrentIndex(self.model().index(row, col))

    def selectCells(self, top, left, bottom, right):
        model = self.model()
        self.selectionModel().select(QItemSelection(model.index(top, left), model.index(bottom, right)),
                                     QItemSelectionModel.SelectionFlag.ClearAndSelect)
