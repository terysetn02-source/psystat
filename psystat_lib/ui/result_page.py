"""The results of one run on one page: tables, charts and syntax below each other, with a bar to jump to each part."""
from datetime import datetime

from PyQt6.QtCore import QEvent, QObject, Qt, QTimer
from PyQt6.QtWidgets import (QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton, QScrollArea, QTabWidget, QVBoxLayout,
    QWidget)

from psystat_lib.libs import FigureCanvas, MATPLOTLIB_AVAILABLE
from psystat_lib.widgets import ResultView

CHART_HEIGHT = (400, 900)          # shortest and tallest chart on a page, in pixels


class ResultTabs(QTabWidget):
    """The results of a module, one tab per run. A new result comes to the front."""

    def __init__(self):
        super().__init__()
        self._empty = QLabel("No results yet.\nChoose the variables on the left, then press Run (Ctrl+Enter).", self)
        self._empty.setObjectName("NoResults")
        self._empty.setAlignment(Qt.AlignmentFlag.AlignCenter)

    def tabInserted(self, index):
        super().tabInserted(index)
        self.setCurrentIndex(index)
        self._empty.hide()

    def tabRemoved(self, index):
        super().tabRemoved(index)
        self._empty.setVisible(self.count() == 0)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._empty.setGeometry(self.rect().adjusted(20, 20, -20, -20))


class _WheelToPage(QObject):
    """A chart would swallow the mouse wheel and the page would stop scrolling under the pointer."""

    def __init__(self, page):
        super().__init__(page)
        self.page = page

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.Wheel and not event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            bar = self.page.scroll.verticalScrollBar()
            bar.setValue(bar.value() - event.angleDelta().y())
            return True
        return False


class ResultPage(QWidget):
    """One run of an analysis. Creating the page adds it to `tabs`; `add` appends a section."""

    def __init__(self, tabs, title):
        super().__init__()
        self.sections = []                       # (title, widget)
        self._half_open = False                  # the last grid row has room for one more narrow section
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self.bar = QWidget()
        self.bar.setObjectName("SectionBar")
        self._bar_layout = QHBoxLayout(self.bar)
        self._bar_layout.setContentsMargins(10, 6, 10, 6)
        self._bar_layout.setSpacing(6)
        self._bar_layout.addStretch()
        self.bar.hide()
        outer.addWidget(self.bar)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)   # a bar that comes and goes changes the width
        body = QWidget()
        body.setObjectName("ResultBody")
        self._grid = QGridLayout(body)
        self._grid.setContentsMargins(0, 0, 0, 16)
        self._grid.setSpacing(12)
        self._grid.setColumnStretch(0, 1)
        self._grid.setColumnStretch(1, 1)
        self.scroll.setWidget(body)
        outer.addWidget(self.scroll)
        self._wheel = _WheelToPage(self)
        tabs.addTab(self, f"{title} ({datetime.now().strftime('%H:%M:%S')})")

    def add(self, title, content, half=False, collapsed=False):
        """Append a section. `content` is HTML or a widget. Two `half` sections in a row share one line; a `collapsed`
        section shows only its heading until it is opened."""
        if isinstance(content, str):
            view = ResultView()
            view.setHtml(content)
            content = view
        section = QWidget()
        box = QVBoxLayout(section)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(4)
        heading = None
        if collapsed:
            shown = title.replace("&", "&&")
            heading = QPushButton(f"▸  {shown}")
            heading.setObjectName("SectionToggle")
            heading.setCheckable(True)

            def toggle(on):
                heading.setText(f"{'▾' if on else '▸'}  {shown}")
                content.setVisible(on)
            heading.toggled.connect(toggle)
            box.addWidget(heading)
        elif not isinstance(content, ResultView):          # tables bring their own headings
            label = QLabel(title)
            label.setObjectName("SectionHeading")
            box.addWidget(label)
        box.addWidget(content)
        box.addStretch()
        if isinstance(content, ResultView):
            content.show_whole()
        elif MATPLOTLIB_AVAILABLE:
            canvases = content.findChildren(FigureCanvas)
            for canvas in canvases:
                canvas.installEventFilter(self._wheel)
            if canvases:
                low, high = CHART_HEIGHT
                inches = max(c.figure.get_figheight() for c in canvases)
                content.setFixedHeight(low if half else int(min(max(inches * 100, low + 60), high)))
        if collapsed:
            content.setVisible(False)

        if half and self._half_open:
            self._grid.addWidget(section, self._grid.rowCount() - 1, 1)
            self._half_open = False
        else:
            self._grid.addWidget(section, self._grid.rowCount(), 0, 1, 1 if half else 2)
            self._half_open = half
        self.sections.append((title, content))

        jump = QPushButton(title.replace("&", "&&"))              # a single & would become a keyboard mark
        jump.setObjectName("SectionJump")
        jump.setToolTip(f"Go to {title}")

        def go():
            if heading is not None:
                heading.setChecked(True)
            QTimer.singleShot(0, lambda: self.scroll.verticalScrollBar().setValue(section.y()))
        jump.clicked.connect(go)
        self._bar_layout.insertWidget(self._bar_layout.count() - 1, jump)
        self.bar.setVisible(len(self.sections) > 1)
        return content

    def toPlainText(self):
        return "\n".join(w.toPlainText() for _t, w in self.sections if isinstance(w, ResultView))
