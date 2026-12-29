"""Fonts, icons and the widgets shared by all modules."""
import re

import numpy as np
from PyQt6.QtCore import QMimeData, QSize, Qt
from PyQt6.QtGui import (QBrush, QColor, QDrag, QFont, QIcon, QPixmap, QTextBlockFormat, QTextCursor, QTextFrameFormat,
    QTextTable)
from PyQt6.QtWidgets import (QAbstractItemView, QDialog, QDialogButtonBox, QFrame, QHBoxLayout, QLabel, QLineEdit,
    QListWidget, QPushButton, QSizePolicy, QTextEdit, QVBoxLayout)

from psystat_lib.libs import Figure, MATPLOTLIB_AVAILABLE


_UI_FONT_FAMILIES = ["Segoe UI", "SF Pro Text", "Helvetica Neue", "Arial", "DejaVu Sans"]
_MONO_FONT_FAMILIES = ["Consolas", "Menlo", "Monaco", "DejaVu Sans Mono", "Courier New"]


def _ui_font(size=10, weight=None):
    """Cross-platform UI font: Segoe UI on Windows, the system font on macOS, DejaVu Sans on Linux."""
    f = QFont()
    f.setFamilies(_UI_FONT_FAMILIES)
    f.setPointSize(size)
    if weight is not None:
        f.setWeight(weight)
    return f


def _mono_font(size=12):
    """Cross-platform monospace font (Consolas / Menlo / DejaVu Sans Mono)."""
    f = QFont()
    f.setFamilies(_MONO_FONT_FAMILIES)
    f.setPointSize(size)
    f.setStyleHint(QFont.StyleHint.Monospace)
    return f


# PsyStat app icon embedded as base64 PNG -- a statistics-themed emblem (normal
# distribution curve with a centre line) rendered on a dark professional background.
# Embedded directly so the app has no external icon-file dependency.
PSYSTAT_ICON_B64 = (
    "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"
)


def _make_psystat_qicon():
    """Decodes the embedded base64 PNG icon and returns a QIcon for the main window."""
    try:
        import base64
        raw = base64.b64decode(PSYSTAT_ICON_B64)
        pix = QPixmap()
        pix.loadFromData(raw)
        return QIcon(pix)
    except Exception:
        return QIcon()


def format_nav_label(label):
    """
    Smart two-line formatter for nav bar button labels.
    Each label is split into at most two balanced lines so the text fits
    comfortably inside the nav button without cropping or overflow.
    Hard-coded overrides are used wherever an automatic split would look odd.
    """
    overrides = {
        "Data Management":                   "Data\nManagement",
        "Data Visualization":                "Data\nVisualization",
        "Descriptives & Crosstabs":          "Descriptives\n& Crosstabs",
        "Item Analysis & CVI":               "Item Analysis\n& CVI",
        "Correlation":                       "Correlation",
        "Compare Means":                     "Compare\nMeans",
        "Analysis of Variance":              "Analysis of\nVariance",
        "Regression":                        "Regression",
        "Mediation Analysis":                "Mediation\nAnalysis",
        "Categorical PCA (CATPCA)":          "Categorical\nPCA (CATPCA)",
        "Cluster & Profile Analysis (LCA)":  "Cluster & Profile\nAnalysis (LCA)",
        "Forecasting (Time Series)":         "Forecasting\n(Time Series)",
        "Exploratory (EFA)":                 "Exploratory\n(EFA)",
        "Confirmatory (CFA)":                "Confirmatory\n(CFA)",
        "SEM (Graph & Syntax)":              "SEM\n(Graph & Syntax)",
        "Network Analysis":                  "Network\nAnalysis",
        "Power Analysis":                    "Power\nAnalysis",
    }
    if label in overrides:
        return overrides[label]
    # Fallback: split near the midpoint on a word boundary
    if len(label) <= 12:
        return label
    words = label.split()
    mid_char = len(label) // 2
    best_split, best_dist, pos = 1, float('inf'), 0
    for i, w in enumerate(words[:-1]):
        pos += len(w) + 1
        dist = abs(pos - mid_char)
        if dist < best_dist:
            best_dist = dist
            best_split = i + 1
    return ' '.join(words[:best_split]) + '\n' + ' '.join(words[best_split:])


def generate_nav_icon(kind, dark=False, size_px=48, dpi=100):
    """
    Renders a tiny matplotlib thumbnail that visually hints at what an analysis
    module does (e.g. a bell curve for Descriptives, a scatter cloud for
    Correlation), returned as a QPixmap. Used by the top navigation bar instead
    of plain text labels. Rendered once at startup and cached by the caller --
    these are not meant to be regenerated on every click.
    Returns None if matplotlib isn't available, so callers can fall back to a
    text-only button.
    """
    if not MATPLOTLIB_AVAILABLE:
        return None
    import io
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    accent = '#6FCF97' if dark else '#334155'
    accent2 = '#A7F3C5' if dark else '#94A3B8'
    accent3 = '#FBBF24' if dark else '#F59E0B'
    fig = Figure(figsize=(size_px / dpi, size_px / dpi), dpi=dpi)
    ax = fig.add_subplot(111)
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    rng = np.random.default_rng(7)

    try:
        if kind == "Data Management":
            # Small spreadsheet grid
            for i in range(4):
                ax.axhline(i / 3, color=accent, linewidth=0.8, alpha=0.6)
                ax.axvline(i / 3, color=accent, linewidth=0.8, alpha=0.6)
        elif kind == "Data Visualization":
            x = np.linspace(0, 1, 30)
            ax.plot(x, 0.5 + 0.3 * np.sin(x * 6), color=accent, linewidth=1.8)
            ax.fill_between(x, 0, 0.5 + 0.3 * np.sin(x * 6), color=accent, alpha=0.15)
        elif "Descriptives" in kind:
            x = np.linspace(-3, 3, 100)
            y = np.exp(-x**2 / 2)
            ax.plot(x, y, color=accent, linewidth=1.8)
            ax.fill_between(x, 0, y, color=accent, alpha=0.2)
        elif "Item Analysis" in kind:
            vals = [0.8, 0.6, 0.9, 0.7]
            ax.bar(range(4), vals, color=accent, width=0.6)
            ax.axhline(0.7, color=accent3, linewidth=1, linestyle='--')
        elif kind == "Correlation":
            x = rng.normal(0, 1, 25)
            y = 0.7 * x + rng.normal(0, 0.5, 25)
            ax.scatter(x, y, color=accent, s=10, alpha=0.7)
            ax.plot([-2, 2], [-1.4, 1.4], color=accent3, linewidth=1.2)
        elif "Compare Means" in kind:
            ax.bar([0, 1], [0.4, 0.7], color=[accent, accent2], width=0.5)
            ax.plot([0, 1], [0.55, 0.85], color=accent3, linewidth=1)
        elif "Analysis of Variance" in kind:
            ax.bar([0, 1, 2], [0.4, 0.75, 0.55], color=[accent, accent2, accent3], width=0.6)
        elif kind == "Regression":
            x = rng.normal(0, 1, 25)
            y = 0.6 * x + rng.normal(0, 0.4, 25)
            ax.scatter(x, y, color=accent, s=8, alpha=0.6)
            ax.plot([-2, 2], [-1.2, 1.2], color=accent3, linewidth=1.5)
        elif "Mediation" in kind:
            pts = {'X': (0.05, 0.1), 'M': (0.5, 0.85), 'Y': (0.95, 0.1)}
            for (x1, y1), (x2, y2) in [(pts['X'], pts['M']), (pts['M'], pts['Y']), (pts['X'], pts['Y'])]:
                ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                            arrowprops=dict(arrowstyle='->', color=accent, lw=1.2))
            for name, (x, y) in pts.items():
                ax.scatter([x], [y], color=accent3, s=60, zorder=5)
        elif "CATPCA" in kind:
            theta = np.linspace(0, 2 * np.pi, 8)
            ax.scatter(np.cos(theta) * 0.4 + 0.5, np.sin(theta) * 0.4 + 0.5, color=accent, s=15)
            ax.annotate('', xy=(0.9, 0.5), xytext=(0.1, 0.5), arrowprops=dict(arrowstyle='->', color=accent3, lw=1.2))
        elif "Cluster" in kind or "LCA" in kind:
            c1 = rng.normal([0.3, 0.3], 0.08, (8, 2))
            c2 = rng.normal([0.7, 0.7], 0.08, (8, 2))
            ax.scatter(c1[:, 0], c1[:, 1], color=accent, s=12)
            ax.scatter(c2[:, 0], c2[:, 1], color=accent2, s=12)
        elif "Forecasting" in kind:
            x = np.linspace(0, 1, 20)
            y = 0.3 + 0.3 * x + 0.05 * np.sin(x * 20)
            ax.plot(x, y, color=accent, linewidth=1.5)
            xf = np.linspace(1, 1.3, 8)
            yf = 0.3 + 0.3 * xf
            ax.plot(xf, yf, color=accent3, linewidth=1.5, linestyle='--')
        elif "EFA" in kind:
            ax.bar(range(5), [0.9, 0.6, 0.35, 0.2, 0.1], color=accent, width=0.6)
        elif "CFA" in kind:
            pts = {'F': (0.5, 0.85), 'i1': (0.15, 0.1), 'i2': (0.5, 0.1), 'i3': (0.85, 0.1)}
            for k2 in ('i1', 'i2', 'i3'):
                ax.annotate('', xy=pts[k2], xytext=pts['F'], arrowprops=dict(arrowstyle='->', color=accent, lw=1.1))
            ax.scatter(*pts['F'], color=accent3, s=70, zorder=5)
            for k2 in ('i1', 'i2', 'i3'):
                ax.scatter(*pts[k2], color=accent2, s=35, zorder=5, marker='s')
        elif "SEM" in kind:
            pts = {'A': (0.1, 0.7), 'B': (0.5, 0.7), 'C': (0.9, 0.3)}
            ax.annotate('', xy=pts['B'], xytext=pts['A'], arrowprops=dict(arrowstyle='->', color=accent, lw=1.2))
            ax.annotate('', xy=pts['C'], xytext=pts['B'], arrowprops=dict(arrowstyle='->', color=accent, lw=1.2))
            for _, (x, y) in pts.items():
                ax.scatter([x], [y], color=accent3, s=50, zorder=5)
        elif "Network" in kind:
            theta = np.linspace(0, 2 * np.pi, 6, endpoint=False)
            xs, ys = np.cos(theta) * 0.35 + 0.5, np.sin(theta) * 0.35 + 0.5
            for i in range(6):
                for j in range(i + 1, 6):
                    if rng.random() > 0.55:
                        ax.plot([xs[i], xs[j]], [ys[i], ys[j]], color=accent, linewidth=0.7, alpha=0.6)
            ax.scatter(xs, ys, color=accent3, s=30, zorder=5)
        elif "Power" in kind:
            x = np.linspace(0, 1, 40)
            y = 1 / (1 + np.exp(-12 * (x - 0.5)))
            ax.plot(x, y, color=accent, linewidth=1.8)
            ax.axhline(0.8, color=accent3, linewidth=1, linestyle='--')
        elif "Mixed" in kind:
            for start, slope in ((0.55, 0.35), (0.35, 0.3), (0.2, 0.2), (0.05, 0.3)):
                ax.plot([0, 1], [start, start + slope], color=accent, linewidth=1.0, alpha=0.7)
            ax.plot([0, 1], [0.29, 0.58], color=accent3, linewidth=2.0)
        elif "Imputation" in kind:
            for r in range(3):
                for c in range(3):
                    gap = (r, c) in ((0, 1), (1, 2), (2, 0))
                    ax.scatter([0.15 + 0.35 * c], [0.15 + 0.35 * r], marker="s", s=36, color="none" if gap else accent,
                               edgecolor=accent3 if gap else accent, linewidth=1.3)
        elif "Bayesian" in kind:
            x = np.linspace(0, 1, 60)
            ax.plot(x, 0.45 * np.exp(-((x - 0.35) / 0.2) ** 2), color=accent, linewidth=1.4, linestyle="--")
            ax.plot(x, 0.95 * np.exp(-((x - 0.62) / 0.1) ** 2), color=accent3, linewidth=1.8)
        else:
            ax.scatter([0.5], [0.5], color=accent, s=40)

        if any(k in kind for k in ("Descriptives", "Item Analysis", "Correlation", "Compare", "Variance", "Regression", "Forecasting", "EFA")):
            ax.margins(0.06)                       # these are drawn in the units of their data
        else:
            ax.set_xlim(-0.05, 1.05)
            ax.set_ylim(-0.05, 1.05)
        fig.patch.set_alpha(0)
        ax.patch.set_alpha(0)
        fig.tight_layout(pad=0.15)

        canvas = FigureCanvasAgg(fig)
        buf = io.BytesIO()
        fig.savefig(buf, format='png', transparent=True, dpi=dpi)
        buf.seek(0)
        pixmap = QPixmap()
        pixmap.loadFromData(buf.read())
        return pixmap
    except Exception:
        return None


class VarSelectDialog(QDialog):
    def __init__(self, available_vars, selected_vars, title="Select Variables", parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumSize(550, 450)
        
        layout = QHBoxLayout(self)
        
        left_layout = QVBoxLayout()
        left_layout.addWidget(QLabel("Available Variables:"))
        self.search_bar = QLineEdit()
        self.search_bar.setPlaceholderText("Search...")
        self.search_bar.textChanged.connect(self.filter_available)
        left_layout.addWidget(self.search_bar)
        
        self.list_avail = QListWidget()
        self.list_avail.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        left_layout.addWidget(self.list_avail)
        layout.addLayout(left_layout)
        
        mid_layout = QVBoxLayout()
        mid_layout.addStretch()
        self.btn_add = QPushButton("►")
        self.btn_remove = QPushButton("◄")
        self.btn_add.clicked.connect(self.add_vars)
        self.btn_remove.clicked.connect(self.remove_vars)
        mid_layout.addWidget(self.btn_add)
        mid_layout.addWidget(self.btn_remove)
        mid_layout.addStretch()
        layout.addLayout(mid_layout)
        
        right_layout = QVBoxLayout()
        right_layout.addWidget(QLabel("Selected Variables:"))
        self.list_selected = QListWidget()
        self.list_selected.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        right_layout.addWidget(self.list_selected)
        
        btn_box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        btn_box.accepted.connect(self.accept)
        btn_box.rejected.connect(self.reject)
        right_layout.addWidget(btn_box)
        layout.addLayout(right_layout)
        
        self.all_avail = [v for v in available_vars if v not in selected_vars]
        self.list_avail.addItems(self.all_avail)
        self.list_selected.addItems(selected_vars)
        
    def filter_available(self, text):
        self.list_avail.clear()
        if text:
            filtered = [v for v in self.all_avail if text.lower() in v.lower()]
            self.list_avail.addItems(filtered)
        else:
            self.list_avail.addItems(self.all_avail)
            
    def add_vars(self):
        items = self.list_avail.selectedItems()
        for item in items:
            text = item.text()
            self.list_selected.addItem(text)
            self.all_avail.remove(text)
            self.list_avail.takeItem(self.list_avail.row(item))
            
    def remove_vars(self):
        items = self.list_selected.selectedItems()
        for item in items:
            text = item.text()
            self.all_avail.append(text)
            self.list_selected.takeItem(self.list_selected.row(item))
        self.filter_available(self.search_bar.text())
        
    def get_selected(self):
        return [self.list_selected.item(i).text() for i in range(self.list_selected.count())]


class NavTopButton(QPushButton):
    """
    A single item in the two-row top navigation bar: a real button (keyboard focus, Space/Enter, screen-reader name
    and state) whose icon and two-line text are child labels, because Qt lets a button's own icon collapse when the
    bar is made small:
        - QLabel(icon pixmap) on top  — 32×32px, reliable fixed size
        - QLabel(text) on bottom      — 28px tall to comfortably hold 2 text lines
    The icon is now smaller (32 vs 44px) and the font larger (12 vs 10px) so
    labels are readable without being cramped.
    """

    def __init__(self, index, label, icon_pixmap=None, parent=None):
        super().__init__(parent)
        self.nav_index = index
        self.setCheckable(True)
        self.setAccessibleName(label)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        # Minimum height is kept very small (1 px) so the QSplitter can drag
        # the nav panel all the way up without being blocked by a hard floor.
        # The preferred/natural height stays ~86 px (icon 34 + label 38 + padding),
        # but Qt only enforces the *minimum*, so users can freely collapse the bar.
        self.setMinimumSize(60, 1)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        self.setObjectName("NavTopButton")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip(label)              # full label always visible on hover

        v = QVBoxLayout(self)
        v.setContentsMargins(4, 4, 4, 4)
        v.setSpacing(3)
        v.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.icon_label = QLabel()
        self.icon_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        # Use a minimum height rather than fixed so the icon can shrink when the
        # splitter is dragged up (fixed height would block further collapse).
        self.icon_label.setMinimumHeight(1)
        self.icon_label.setMaximumHeight(34)
        self.icon_label.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        if icon_pixmap is not None and not icon_pixmap.isNull():
            scaled = icon_pixmap.scaled(34, 34,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation)
            self.icon_label.setPixmap(scaled)
        v.addWidget(self.icon_label)

        # Smart two-line label using the module-level format_nav_label()
        formatted = format_nav_label(label)
        self.text_label = QLabel(formatted)
        self.text_label.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter)
        self.text_label.setWordWrap(True)
        # Minimum height of 1 (not 38) so the label can compress when user
        # drags the splitter handle all the way to the top.
        self.text_label.setMinimumHeight(1)
        self.text_label.setStyleSheet(
            "font-size: 13px; font-weight: 500; background: transparent; "
            "line-height: 1.4; padding: 0px 2px;"
        )
        v.addWidget(self.text_label)
        for lbl in (self.icon_label, self.text_label):
            lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

    def sizeHint(self):
        return self.layout().sizeHint()          # QPushButton would only measure its own (empty) text

    def minimumSizeHint(self):
        return QSize(60, 1)


VAR_MIME = "application/x-psystat-variable"


class VariableBank(QListWidget):
    """
    Universal 'Available Variables' source list, placed at the top of each tab's
    control column. Items can be dragged out onto any drop-enabled QListWidget
    (upgraded via enable_drag_drop_target) or QComboBox (via enable_drag_drop_combo)
    elsewhere in the same tab. The bank always lists every column in the dataset
    (or numeric-only columns, depending on the tab) -- it does not remove an item
    once it has been "used" downstream, since multiple analyses can reuse the same
    variable simultaneously (e.g. a variable can be both a covariate and a plotted
    axis at once).
    """
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setDragEnabled(True)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setDragDropMode(QAbstractItemView.DragDropMode.DragOnly)
        self.setObjectName("VarBank")

    def startDrag(self, supportedActions):
        items = self.selectedItems()
        if not items:
            return
        names = [i.text() for i in items if i.flags() & Qt.ItemFlag.ItemIsEnabled]
        if not names:
            return
        drag = QDrag(self)
        mime = QMimeData()
        mime.setData(VAR_MIME, ",".join(names).encode("utf-8"))
        mime.setText(",".join(names))
        drag.setMimeData(mime)
        drag.exec(Qt.DropAction.CopyAction)


# (resource_path is defined once at the top of the file; the former cwd-based
#  duplicate here overrode it and broke bundled-file lookup when launched
#  from a different working directory.)
_NOT_A_TAG = re.compile(
    r"<(?!/?(?:a|b|big|blockquote|body|br|caption|center|code|dd|details|div|dl|dt|em|font|h[1-6]|head|hr|html|i|img|li|meta|"
    r"nobr|ol|p|pre|s|small|span|strong|style|sub|summary|sup|table|tbody|td|tfoot|th|thead|title|tr|tt|u|ul)"
    r"(?:\s[^<>]*|/)?>|!)", re.IGNORECASE)


def _rule_table(table):
    """APA rules: a line above and below the header row and one below the last row; labels in the first column left.
    Qt's HTML engine cannot select a last row, so this is set on the cells."""
    last = table.rows() - 1
    header = 0 if table.cellAt(0, 0).firstCursorPosition().charFormat().fontWeight() >= QFont.Weight.DemiBold else None
    ink = QBrush(QColor("#1A1A2E"))
    for r in {0, last}:
        for c in range(table.columns()):
            cell = table.cellAt(r, c)
            fmt = cell.format().toTableCellFormat()
            solid = QTextFrameFormat.BorderStyle.BorderStyle_Solid
            if r == 0:
                fmt.setTopBorder(1.5)
                fmt.setTopBorderStyle(solid)
                fmt.setTopBorderBrush(ink)
            if r == last or r == header:
                fmt.setBottomBorder(1.5 if r == last else 1)
                fmt.setBottomBorderStyle(solid)
                fmt.setBottomBorderBrush(ink)
            cell.setFormat(fmt)
    left = QTextBlockFormat()
    left.setAlignment(Qt.AlignmentFlag.AlignLeft)
    for r in range(table.rows()):
        cell = table.cellAt(r, 0)
        cursor = cell.firstCursorPosition()
        cursor.setPosition(cell.lastCursorPosition().position(), QTextCursor.MoveMode.KeepAnchor)
        cursor.mergeBlockFormat(left)


class ResultView(QTextEdit):
    """Read-only results page. Names and labels from the data, such as the group '<18', are shown as text: only the tags
    that PsyStat itself writes count as HTML."""

    def __init__(self, *args):
        super().__init__(*args)
        self.setReadOnly(True)

    def setHtml(self, html):
        super().setHtml(_NOT_A_TAG.sub("&lt;", html))
        for frame in self.document().rootFrame().childFrames():
            if isinstance(frame, QTextTable):
                _rule_table(frame)

    def show_whole(self):
        """Grow to the height of the text and leave the scrolling to the page around it."""
        self._whole = True
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.document().documentLayout().documentSizeChanged.connect(self._fit_height)
        self._fit_height()

    def _fit_height(self, *_):
        bar = self.horizontalScrollBar()
        height = int(self.document().size().height()) + 2 * self.frameWidth() + 4
        self.setFixedHeight(height + (bar.sizeHint().height() if bar.maximum() > 0 else 0))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if getattr(self, "_whole", False):
            self._fit_height()

    def wheelEvent(self, event):
        if getattr(self, "_whole", False) and not event.modifiers():
            event.ignore()                       # the page scrolls
        else:
            super().wheelEvent(event)


def _make_err_tab(exc):
    """Styled error QTextEdit panel — replaces bare str(e) error tabs."""
    import traceback as _tb
    _detail = _tb.format_exc().strip()
    _html = (
        "<div style='background:#FDF4F4;border-left:2px solid #B85450;"
        "padding:14px 18px;margin:10px;border-radius:6px;'>"
        "<h3 style='color:#991B1B;margin:0 0 8px 0;'>⚠ Analysis Error</h3>"
        f"<p style='color:#7F1D1D;font-size:13px;'><b>{type(exc).__name__}:</b> {exc}</p>"
        "<p style='color:#6B7280;font-size:12px;margin:6px 0 0 0;'>"
        "Possible causes: selected variables are not numeric, too few complete cases, "
        "or variable assignments do not match what this analysis expects.<br>"
        "<details><summary style='cursor:pointer;'>Technical detail</summary>"
        f"<pre style='font-size:10.5px;white-space:pre-wrap;margin-top:4px;'>{_detail}</pre>"
        "</details></p></div>"
    )
    _tv = ResultView()
    _tv.setHtml(_html)
    return _tv
