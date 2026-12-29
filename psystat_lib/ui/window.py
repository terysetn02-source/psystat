"""The main window: it combines the modules."""
import os
import re
import sys

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (QAbstractItemView, QAbstractSpinBox, QApplication, QBoxLayout, QComboBox, QFormLayout,
    QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QPushButton, QSlider, QSplitter, QStackedWidget,
    QTextEdit, QVBoxLayout, QWidget)

from psystat_lib.background import BackgroundMixin
from psystat_lib.ui.anova import AnovaMixin
from psystat_lib.ui.bayesian import BayesianMixin
from psystat_lib.ui.catpca import CatpcaMixin
from psystat_lib.ui.cfa import CfaMixin
from psystat_lib.ui.charts import ChartsMixin
from psystat_lib.ui.clusters import ClustersMixin
from psystat_lib.ui.compare_means import CompareMeansMixin
from psystat_lib.ui.correlation import CorrelationMixin
from psystat_lib.ui.data import DataMixin
from psystat_lib.ui.descriptives import DescriptivesMixin
from psystat_lib.ui.efa import EfaMixin
from psystat_lib.ui.forecasting import ForecastingMixin
from psystat_lib.ui.history import HistoryMixin
from psystat_lib.ui.item_analysis import ItemAnalysisMixin
from psystat_lib.ui.layout import LayoutMixin
from psystat_lib.ui.mediation import MediationMixin
from psystat_lib.ui.menus import GLOBAL_WINDOWS, MenusMixin
from psystat_lib.ui.network import NetworkMixin
from psystat_lib.ui.output import OutputMixin
from psystat_lib.ui.power import PowerMixin
from psystat_lib.ui.regression import RegressionMixin
from psystat_lib.ui.sem import SemMixin
from psystat_lib.ui.sem_report import SemReportMixin
from psystat_lib.ui.session import SessionMixin
from psystat_lib.ui.theme import ThemeMixin
from psystat_lib.ui.transform import TransformMixin
from psystat_lib.ui.visualization import VisualizationMixin
from psystat_lib.widgets import _make_psystat_qicon, generate_nav_icon, NavTopButton


class PsyStat(MenusMixin, BackgroundMixin, SessionMixin, SemReportMixin, ChartsMixin, OutputMixin, ThemeMixin,
              LayoutMixin, HistoryMixin, DataMixin, TransformMixin, VisualizationMixin, DescriptivesMixin,
              ItemAnalysisMixin, CorrelationMixin, CompareMeansMixin, AnovaMixin, RegressionMixin, MediationMixin,
              CatpcaMixin, ClustersMixin, ForecastingMixin, EfaMixin, CfaMixin, SemMixin, NetworkMixin, PowerMixin,
              BayesianMixin, QMainWindow):
    NAV_ITEMS = [
        "Data Management",
        "Data Visualization",
        "Descriptives & Crosstabs",
        "Item Analysis & CVI",
        "Correlation",
        "Compare Means",
        "Analysis of Variance",
        "Regression",
        "Mediation Analysis",
        "Categorical PCA (CATPCA)",
        "Cluster & Profile Analysis (LCA)",
        "Forecasting (Time Series)",
        "Exploratory (EFA)",
        "Confirmatory (CFA)",
        "SEM (Graph & Syntax)",
        "Network Analysis",
        "Power Analysis",
        "Bayesian Analysis",
    ]

    def __init__(self):
        super().__init__()
        self.setWindowTitle("PsyStat - Statistical Environment")
        self.setWindowIcon(_make_psystat_qicon())
        # Screen-aware sizing — avoids "Unable to set geometry" on high-DPI displays
        screen = QApplication.primaryScreen()
        if screen:
            avail = screen.availableGeometry()
            w = min(1400, int(avail.width() * 0.92))
            h = min(900, int(avail.height() * 0.92))
            self.resize(w, h)
            self.move(avail.x() + (avail.width() - w) // 2,
                      avail.y() + (avail.height() - h) // 2)
        else:
            self.resize(1400, 900)
        self.setWindowIcon(_make_psystat_qicon())
        
        # Unique ID so multiple open windows never clobber each other's autosave file.
        # id(self) is unique within a process (two windows in one process share the same
        # PID, so os.getpid() alone is insufficient).
        self._autosave_id = f"{os.getpid()}_{id(self)}"

        self.df = None
        self.history = []
        self.redo_stack = []
        self.project_path = None
        self._dirty = False            # data or labels changed since they were last saved
        self._saved_result_ids = []
        self.MAX_UNDO_HISTORY = 50  # single-cell edits are undoable too; cap full-DataFrame snapshots to bound memory use
        self.decimals = 3
        self.is_dark_mode = False
        self.is_apa_mode  = False   # Dual-mode: False = exploratory, True = APA publication
        
        self.var_labels = {}
        self.var_value_labels = {}
        self.var_scales = {}

        self.setup_menu()
        
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.main_layout = QVBoxLayout(self.central_widget)
        self.main_layout.setContentsMargins(0, 0, 0, 0)
        self.main_layout.setSpacing(0)

        self.nav_items = list(self.NAV_ITEMS)

        # --- Two-row top navigation bar. Each of the 17 module buttons is a
        # NavTopButton: a custom QWidget with a 34px matplotlib icon above a
        # two-line text label. Arranged in two rows of 9 columns (9 + 8 = 17),
        # so the full menu is visible at once on a 1366px+ wide screen without
        # any scrolling. The bar height (~190px) is proportional to the window
        # below -- it takes ~21% of a 900px-tall window, leaving the analysis
        # panels the other 79%. ---
        nav_bar_container = QWidget()
        nav_bar_container.setObjectName("NavBarContainer")
        nav_bar_outer = QVBoxLayout(nav_bar_container)
        nav_bar_outer.setContentsMargins(4, 4, 4, 0)
        nav_bar_outer.setSpacing(0)

        nav_grid_widget = QWidget()
        nav_grid = QGridLayout(nav_grid_widget)
        nav_grid.setContentsMargins(4, 4, 4, 4)
        nav_grid.setHorizontalSpacing(3)
        nav_grid.setVerticalSpacing(3)
        COLS = 9  # 9 + 8 = 17 items across two rows

        self.nav_buttons = []
        for i, item in enumerate(self.nav_items):
            icon_pixmap = generate_nav_icon(item, dark=self.is_dark_mode, size_px=48, dpi=100)
            btn = NavTopButton(i, item, icon_pixmap)
            btn.clicked.connect(lambda _checked, index=i: self.display_tab(index))
            self.nav_buttons.append(btn)
            row, col = divmod(i, COLS)
            nav_grid.addWidget(btn, row, col)

        # Fill remaining cells in the last row so buttons stretch proportionally.
        # CRITICAL: only fill if the last row is INCOMPLETE (nav_items % COLS != 0).
        # When nav_items is an exact multiple of COLS (e.g. 18 % 9 == 0), every
        # cell is already occupied by a real button — adding spacers here would
        # overwrite the entire last row of buttons with invisible QWidget covers,
        # making all of CATPCA through Bayesian unclickable.
        remainder = len(self.nav_items) % COLS
        if remainder != 0:
            last_row = (len(self.nav_items) - 1) // COLS
            for fill_col in range(remainder, COLS):
                spacer = QWidget()
                # No minimum height — lets the nav panel compress freely upward
                nav_grid.addWidget(spacer, last_row, fill_col)

        # All columns share width equally so buttons stretch with the window
        for c in range(COLS):
            nav_grid.setColumnStretch(c, 1)

        nav_bar_outer.addWidget(nav_grid_widget)

        # ── APA Mode toggle button — right-aligned below nav grid ────────────
        apa_bar = QWidget()
        apa_bar_layout = QHBoxLayout(apa_bar)
        apa_bar_layout.setContentsMargins(6, 3, 8, 3)
        apa_bar_layout.setSpacing(8)
        apa_bar_layout.addStretch()

        # Explanatory label
        apa_info = QLabel("Output mode:")
        apa_info.setStyleSheet("font-size:12px; color:#6B7280;")
        apa_bar_layout.addWidget(apa_info)

        # The toggle button
        self.apa_mode_btn = QPushButton("🎨 APA Mode: OFF")
        self.apa_mode_btn.setToolTip(
            "Toggle between Exploratory (colourful) and APA Publication output.\n\n"
            "APA Mode ON:  black & white, bold p-values only, no emoji, journal-ready tables.\n"
            "APA Mode OFF: current colourful exploratory output for analysis."
        )
        self.apa_mode_btn.setFixedHeight(28)
        self.apa_mode_btn.setStyleSheet(
            "QPushButton { background:#F8F7F5; color:#334155; font-weight:600; "
            "border:1.5px solid #334155; border-radius:5px; padding:2px 12px; font-size:12px; }"
            "QPushButton:hover { background:#E2E8F0; }"
        )
        self.apa_mode_btn.clicked.connect(self.toggle_apa_mode)
        apa_bar_layout.addWidget(self.apa_mode_btn)

        nav_bar_outer.addWidget(apa_bar)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setObjectName("NavBarSeparator")
        sep.setFixedHeight(2)
        nav_bar_outer.addWidget(sep)

        # ── Vertical QSplitter lets user drag the nav bar taller or shorter ──
        # The nav bar sits in the top pane; the module content (QStackedWidget)
        # fills the bottom pane. Dragging the handle redistributes space between
        # them, so users can shrink the menu to get a larger results area.
        self._main_vsplitter = QSplitter(Qt.Orientation.Vertical)
        self._main_vsplitter.setHandleWidth(6)
        # Allow the top pane (nav bar) to collapse fully so users can drag it
        # all the way up to hide it, or all the way down to see more nav detail.
        self._main_vsplitter.setChildrenCollapsible(True)

        # Give the nav container a tiny minimum so it doesn't block upward dragging.
        nav_bar_container.setMinimumHeight(1)

        self._main_vsplitter.addWidget(nav_bar_container)   # top pane

        self.tabs = QStackedWidget()
        self._main_vsplitter.addWidget(self.tabs)           # bottom pane

        # Default split: nav bar ~190 px, rest goes to content
        self._main_vsplitter.setSizes([190, 710])
        self._main_vsplitter.setStretchFactor(0, 0)   # nav: doesn't auto-grow
        self._main_vsplitter.setStretchFactor(1, 1)   # content: absorbs all resize

        self.main_layout.addWidget(self._main_vsplitter, stretch=1)

        self.init_data_tab()
        self.init_viz_tab()
        self.init_descriptives_tab()
        self.init_item_analysis_tab()
        self.init_correlation_tab()
        self.init_compare_means_tab()
        self.init_anova_tab()
        self.init_regression_tab()
        self.init_mediation_tab()
        self.init_catpca_tab()
        self.init_lca_tab()
        self.init_forecast_tab()
        self.init_efa_tab()
        self.init_cfa_tab()
        self.init_sem_tab()
        self.init_sna_tab()
        self.init_power_tab()
        self.init_bayes_tab()   # NEW: Bayesian Analysis module

        self.inter_var1.setAccessibleName("First variable to multiply")
        self.inter_var2.setAccessibleName("Second variable to multiply")
        self._name_controls()
        self.apply_modern_theme()
        self.display_tab(0)
        self.data_table.setFocus()

        # --- Crash recovery / autosave ---
        self.autosave_timer = QTimer(self)
        self.autosave_timer.setInterval(120_000)  # 2 minutes
        self.autosave_timer.timeout.connect(self.autosave_session)
        self.autosave_timer.start()
        self._hold_autosave_lock()
        # Defer the recovery check until after the window is shown, so the prompt
        # doesn't appear before the user can see the app exists.
        QTimer.singleShot(300, self.check_for_crash_recovery)

    def closeEvent(self, event):
        """Clean shutdown: stop background timers, remove this window from the
        global keep-alive list so Qt can free it, then delete the autosave file
        so the next launch does not offer to recover an intentionally closed session.

        Two bugs fixed here:
        FIX (Memory leak): open_new_window appends every new PsyStat window to
        GLOBAL_WINDOWS but never removes it on close. Without the discard below,
        every closed window stays alive in RAM until the whole process exits.

        FIX (Dangling timer / segfault on exit): autosave_timer is started in
        __init__ and fires every 2 minutes. If it fires while Qt is tearing down
        the window (after closeEvent but before the object is destroyed), it can
        trigger a segfault or a delayed crash dialog. Stopping it here eliminates
        that race.
        """
        if not self._confirm_unsaved():
            event.ignore()
            return

        for worker in self._stopping_workers:              # a thread must not outlive its Qt object
            worker.wait(5000)

        # Stop the background autosave timer BEFORE any widget teardown.
        try:
            self.autosave_timer.stop()
        except Exception:
            pass

        # Release this window from the global keep-alive list (memory leak fix).
        try:
            GLOBAL_WINDOWS.discard(self) if hasattr(GLOBAL_WINDOWS, 'discard')                 else (GLOBAL_WINDOWS.remove(self) if self in GLOBAL_WINDOWS else None)
        except Exception:
            pass

        # A closed window leaves nothing to recover.
        self._autosave_lock.unlock()
        try:
            os.remove(self.get_autosave_path() + ".psystat")
        except FileNotFoundError:
            pass
        except OSError as e:
            print(f"[PsyStat] Warning: could not delete the autosave file on close: {e}", file=sys.stderr)
        event.accept()

    def _name_controls(self):
        """Give every input the text of its visible label as accessible name, for screen readers."""
        inputs = (QComboBox, QAbstractSpinBox, QLineEdit, QAbstractItemView, QTextEdit, QSlider)

        def plain(text):
            return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text)).strip(" :")

        def name(widget, text):
            if isinstance(widget, inputs) and not widget.accessibleName() and text:
                widget.setAccessibleName(plain(text))

        for form in self.findChildren(QFormLayout):
            for row in range(form.rowCount()):
                label = form.itemAt(row, QFormLayout.ItemRole.LabelRole)
                field = form.itemAt(row, QFormLayout.ItemRole.FieldRole)
                if label and field and isinstance(label.widget(), QLabel):
                    if field.widget() is not None:       # an empty QComboBox is falsy
                        name(field.widget(), label.widget().text())
                    elif field.layout():
                        for k in range(field.layout().count()):
                            name(field.layout().itemAt(k).widget(), label.widget().text())
        for box in self.findChildren(QBoxLayout):
            text = ""
            for k in range(box.count()):
                w = box.itemAt(k).widget()
                if isinstance(w, QLabel) and w.objectName() != "InfoLabel":
                    text = w.text()
                else:
                    name(w, text)
        for edit in self.findChildren(QLineEdit):
            name(edit, edit.placeholderText())
        self.data_table.setAccessibleName("Dataset")
        self.var_table.setAccessibleName("Variable information")

    def run_current_module(self):
        """Ctrl+Enter: press the Run button nearest to the keyboard focus, or the first one of the module."""
        page = self.tabs.currentWidget()
        buttons = [b for b in page.findChildren(QPushButton)
                   if b.text().startswith("▶") and b.isVisible() and b.isEnabled()]
        box = QApplication.focusWidget()
        while box is not None and box is not page:
            near = [b for b in buttons if box.isAncestorOf(b) or b is box]
            if near:
                return near[0].click()
            box = box.parentWidget()
        if buttons:
            buttons[0].click()

    def display_tab(self, index):
        self.tabs.setCurrentIndex(index)
        if hasattr(self, 'nav_buttons') and 0 <= index < len(self.nav_buttons):
            for i, btn in enumerate(self.nav_buttons):
                btn.setChecked(i == index)
