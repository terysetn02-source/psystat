"""Data Management: loading, the grid and variable information."""
import os

import numpy as np
import pandas as pd
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QKeySequence, QShortcut
from PyQt6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QFileDialog, QFormLayout, QFrame,
    QGridLayout, QGroupBox, QHBoxLayout, QHeaderView, QInputDialog, QLabel, QLineEdit, QListWidget, QMessageBox,
    QPushButton, QScrollArea, QSizePolicy, QSpinBox, QSplitter, QTableWidget, QTableWidgetItem, QTabWidget,
    QToolButton, QVBoxLayout, QWidget)

from psystat_lib.helpers import _is_text_col
from psystat_lib import files as pio
from psystat_lib.grid import DataGrid


class DataMixin:
    def init_data_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(0, 0, 0, 0)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        left_panel = QWidget()
        # RESPONSIVE FIX: allow left panel to expand horizontally with splitter
        left_panel.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        cl = QVBoxLayout(left_panel)
        cl.setContentsMargins(8, 8, 8, 8)
        cl.setSpacing(6)

        self.add_info_box(cl, "<b>Data Management:</b> Use this section to load datasets, recode errors, reverse scores, and compute new aggregate variables (e.g., Means or Sums) before running your main analyses.")

        # --- Import / Export: kept as its own permanent row above the grouped tools,
        # since loading/saving a file is a different kind of action than transforming
        # variables and shouldn't be buried inside a sub-tab. ---
        btn_h = QHBoxLayout()
        btn_load = QPushButton("📂 Load CSV/Excel/SPSS")
        btn_load.clicked.connect(self.load_data)

        btn_save = QPushButton("💾 Save Dataset")
        btn_save.setStyleSheet("background-color: #334155;")
        btn_save.clicked.connect(self.save_dataset)

        btn_h.addWidget(btn_load); btn_h.addWidget(btn_save)
        cl.addLayout(btn_h)

        # ── Undo / Redo row ───────────────────────────────────────────────────
        undo_h = QHBoxLayout()
        undo_h.setSpacing(6)

        self.dm_undo_btn = QPushButton("↩ Undo")
        self.dm_undo_btn.setToolTip("Undo the last data change (Ctrl+Z)")
        self.dm_undo_btn.setEnabled(False)
        self.dm_undo_btn.clicked.connect(self._dm_undo)
        self.dm_undo_btn.setStyleSheet(
            "QPushButton { background:#F1F5F9; color:#334155; border:1px solid #CBD5E1;"
            " border-radius:5px; padding:5px 12px; font-size:12px; font-weight:500; }"
            "QPushButton:hover:enabled { background:#334155; color:#fff; }"
            "QPushButton:disabled { color:#9CA3AF; border-color:#E5E7EB; }"
        )

        self.dm_redo_btn = QPushButton("↪ Redo")
        self.dm_redo_btn.setToolTip("Redo the last undone change (Ctrl+Y)")
        self.dm_redo_btn.setEnabled(False)
        self.dm_redo_btn.clicked.connect(self._dm_redo)
        self.dm_redo_btn.setStyleSheet(
            "QPushButton { background:#F1F5F9; color:#334155; border:1px solid #CBD5E1;"
            " border-radius:5px; padding:5px 12px; font-size:12px; font-weight:500; }"
            "QPushButton:hover:enabled { background:#334155; color:#fff; }"
            "QPushButton:disabled { color:#9CA3AF; border-color:#E5E7EB; }"
        )

        _undo_lbl = QLabel("History:")
        _undo_lbl.setStyleSheet("font-size:11px; color:#6B7280;")
        undo_h.addWidget(_undo_lbl)
        undo_h.addWidget(self.dm_undo_btn)
        undo_h.addWidget(self.dm_redo_btn)
        undo_h.addStretch()
        cl.addLayout(undo_h)

        # --- The remaining variable-transformation tools are grouped into sub-tabs
        # by intent, instead of six QGroupBoxes stacked in one long scroll. This is
        # the same QTabWidget pattern already used for Dataset/Variable view on the
        # right side of this tab, kept uniform across the app. ---
        # ── ACCORDION DATA MANAGEMENT ────────────────────────────────────────────
        # Replaces the old 3-tab QTabWidget. All sections are always visible as
        # collapsible headers — no more hunting through tabs for Recode & Reverse
        # or Remove Cases. Implementation uses QToolButton (arrow indicator) +
        # QFrame (content body) pairs, toggled by clicking the header button.

        # Helper: create one accordion section
        def _make_accordion_section(parent_layout, title, content_widget, start_open=True):
            """Returns (header_btn, body_frame) for the accordion section."""
            # Header button — full-width, left-aligned, arrow indicator
            hdr = QToolButton()
            title = title.replace("&", "&&")
            hdr.setText(("▼  " if start_open else "▶  ") + title)
            hdr.setCheckable(True)
            hdr.setChecked(start_open)
            hdr.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
            hdr.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            hdr.setStyleSheet(
                "QToolButton { text-align: left; padding: 7px 10px; font-weight: 600;"
                " font-size: 12px; border: none; border-top: 0.5px solid #D1D5DB;"
                " background: #F8FAFC; color: #1E293B; }"
                "QToolButton:checked { background: #EEF2F7; color: #334155; }"
                "QToolButton:hover { background: #E2E8F0; }"
            )
            parent_layout.addWidget(hdr)

            # Body frame
            body = QFrame()
            body.setFrameShape(QFrame.Shape.NoFrame)
            body_layout = QVBoxLayout(body)
            body_layout.setContentsMargins(0, 0, 0, 0)
            body_layout.setSpacing(0)
            body_layout.addWidget(content_widget)
            body.setVisible(start_open)
            parent_layout.addWidget(body)

            def _toggle(checked):
                body.setVisible(checked)
                hdr.setText(("▼  " if checked else "▶  ") + title)
            hdr.toggled.connect(_toggle)
            return hdr, body

        # ── Section 1: Compute & Transform ───────────────────────────────────
        compute_widget = QWidget()
        cgl_outer = QVBoxLayout(compute_widget)
        cgl_outer.setAlignment(Qt.AlignmentFlag.AlignTop)
        cgl_outer.setContentsMargins(10, 8, 10, 8)
        cgl_outer.setSpacing(6)

        cg = QGroupBox("Sum / Mean / Subtract / Z-Score")
        cg.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        cgl = QVBoxLayout(cg)
        cgl.setSpacing(5)
        self.transform_vars = QListWidget()
        self.transform_vars.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.transform_vars.setMinimumHeight(70)
        self.setup_list_selection(cgl, "Select Variables:", self.transform_vars, "Compute Variables")
        self.new_var_name = QLineEdit(); self.new_var_name.setPlaceholderText("New Variable Name")
        cgl.addWidget(self.new_var_name)
        btn_grid = QGridLayout()
        btn_sum = QPushButton("Sum (Total)"); btn_sum.clicked.connect(lambda: self.compute_score('sum'))
        btn_mean = QPushButton("Mean"); btn_mean.clicked.connect(lambda: self.compute_score('mean'))
        btn_sub = QPushButton("Subtract (V1−V2)"); btn_sub.clicked.connect(lambda: self.compute_score('subtract'))
        btn_z = QPushButton("Z-Score"); btn_z.clicked.connect(lambda: self.compute_score('z'))
        btn_grid.addWidget(btn_sum, 0, 0); btn_grid.addWidget(btn_mean, 0, 1)
        btn_grid.addWidget(btn_sub, 1, 0); btn_grid.addWidget(btn_z, 1, 1)
        cgl.addLayout(btn_grid)
        cgl_outer.addWidget(cg)

        dup_g = QGroupBox("Duplicate && Convert Variable")
        dup_g.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        dup_l = QFormLayout(dup_g)
        dup_l.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        dup_l.setVerticalSpacing(5)
        self.dup_var_combo = QComboBox()
        self.dup_new_name = QLineEdit(); self.dup_new_name.setPlaceholderText("New numeric variable name")
        btn_dup = QPushButton("Duplicate (Force to Numeric)"); btn_dup.clicked.connect(self.duplicate_variable)
        dup_l.addRow("Original Variable:", self.dup_var_combo)
        dup_l.addRow("New Name:", self.dup_new_name)
        dup_l.addRow(btn_dup)
        cgl_outer.addWidget(dup_g)

        ig = QGroupBox("Interaction && Dummy Variables")
        ig.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        igl = QVBoxLayout(ig); igl.setSpacing(5)
        lbl_inter = QLabel("<b>Interaction (Var1 × Var2)</b>")
        lbl_inter.setWordWrap(True); lbl_inter.setMinimumWidth(10)
        igl.addWidget(lbl_inter)
        ih = QHBoxLayout()
        self.inter_var1 = QComboBox(); self.inter_var2 = QComboBox()
        ih.addWidget(self.inter_var1); ih.addWidget(QLabel("×")); ih.addWidget(self.inter_var2)
        igl.addLayout(ih)
        btn_inter = QPushButton("Multiply && Create"); btn_inter.clicked.connect(self.create_interaction)
        igl.addWidget(btn_inter)
        lbl_dum = QLabel("<b>Create Dummy Variable</b>")
        lbl_dum.setWordWrap(True); lbl_dum.setMinimumWidth(10)
        igl.addWidget(lbl_dum)
        self.dummy_var = QComboBox()
        self.dummy_method = QComboBox()
        self.dummy_method.addItems(["Median Split (0/1)", "Mean Split (0/1)", "One-Hot Encoding"])
        igl.addWidget(self.dummy_var); igl.addWidget(self.dummy_method)
        btn_dum = QPushButton("Generate Dummy"); btn_dum.clicked.connect(self.create_dummy)
        igl.addWidget(btn_dum)
        cgl_outer.addWidget(ig)

        _make_accordion_section(cl, "🧮  Compute & Transform", compute_widget, start_open=True)

        # ── Section 2: Recode & Reverse (always visible header) ──────────────
        recode_widget = QWidget()
        rcl_outer = QVBoxLayout(recode_widget)
        rcl_outer.setAlignment(Qt.AlignmentFlag.AlignTop)
        rcl_outer.setContentsMargins(10, 8, 10, 8)
        rcl_outer.setSpacing(6)

        rcg = QGroupBox("Recode Variable")
        rcg.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        rcl = QFormLayout(rcg)
        rcl.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        rcl.setVerticalSpacing(5)
        self.recode_var_combo = QComboBox()
        self.recode_rules = QLineEdit(); self.recode_rules.setPlaceholderText("e.g., Male=1, Female=2, 99=NaN")
        self.recode_new_var_chk = QCheckBox("Create as new variable")
        self.recode_new_name = QLineEdit(); self.recode_new_name.setPlaceholderText("New var name")
        self.recode_new_name.setEnabled(False)
        self.recode_new_var_chk.toggled.connect(self.recode_new_name.setEnabled)
        self.recode_force_num = QCheckBox("Force to Numeric (unmatched text becomes missing)")
        self.recode_force_num.setChecked(True)
        rcl.addRow("Variable:", self.recode_var_combo)
        rcl.addRow("Rules:", self.recode_rules)
        rcl.addRow("", self.recode_new_var_chk)
        rcl.addRow("New Name:", self.recode_new_name)
        rcl.addRow("", self.recode_force_num)
        btn_recode = QPushButton("Recode Values"); btn_recode.clicked.connect(self.run_recode)
        rcl.addRow(btn_recode)
        btn_labels = QPushButton("Create Text Copy from Value Labels")
        btn_labels.setToolTip("Creates a text version of the variable, e.g. 1 becomes 'Female', using the value labels in\n"
                              "Variable Info. Useful for group names in tables and charts.")
        btn_labels.clicked.connect(self.apply_value_labels)
        rcl.addRow(btn_labels)
        rcl_outer.addWidget(rcg)

        rg = QGroupBox("Reverse-Score Variables")
        rg.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        rgl = QVBoxLayout(rg); rgl.setSpacing(5)
        self.reverse_vars = QListWidget()
        self.reverse_vars.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.reverse_vars.setMinimumHeight(70)
        self.setup_list_selection(rgl, "Select Variables to Reverse:", self.reverse_vars, "Reverse Variables")
        rev_h = QHBoxLayout()
        self.scale_min = QSpinBox(); self.scale_min.setValue(1)
        self.scale_max = QSpinBox(); self.scale_max.setValue(5)
        rev_h.addWidget(QLabel("Min:")); rev_h.addWidget(self.scale_min)
        rev_h.addWidget(QLabel("Max:")); rev_h.addWidget(self.scale_max)
        rgl.addLayout(rev_h)
        self.rev_new_var_chk = QCheckBox("Create as new variable (append '_Rev')")
        self.rev_new_var_chk.setChecked(True)
        rgl.addWidget(self.rev_new_var_chk)
        btn_rev = QPushButton("Reverse Selected"); btn_rev.clicked.connect(self.reverse_score)
        rgl.addWidget(btn_rev)
        rcl_outer.addWidget(rg)

        _make_accordion_section(cl, "🔁  Recode & Reverse", recode_widget, start_open=False)

        # ── Section 3: Remove Cases (always visible header) ──────────────────
        remove_widget = QWidget()
        rm_outer = QVBoxLayout(remove_widget)
        rm_outer.setAlignment(Qt.AlignmentFlag.AlignTop)
        rm_outer.setContentsMargins(10, 8, 10, 8)
        rm_outer.setSpacing(6)

        rm_g = QGroupBox("Remove Cases (Rows)")
        rm_g.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        rm_l = QVBoxLayout(rm_g); rm_l.setSpacing(6)
        self.add_info_box(rm_l, "Remove rows matching a condition. Use Undo (Ctrl+Z) to reverse.")
        filter_form = QFormLayout()
        filter_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.remove_filter_var = QComboBox()
        self.remove_filter_op = QComboBox()
        self.remove_filter_op.addItems(["==", "!=", ">", ">=", "<", "<=", "contains", "is missing"])
        self.remove_filter_val = QLineEdit()
        self.remove_filter_val.setPlaceholderText("Value (leave blank for 'is missing')")
        filter_form.addRow("Variable:", self.remove_filter_var)
        filter_form.addRow("Condition:", self.remove_filter_op)
        filter_form.addRow("Value:", self.remove_filter_val)
        rm_l.addLayout(filter_form)
        btn_rm_filter = QPushButton("🗑 Remove Matching Rows")
        btn_rm_filter.clicked.connect(self.remove_cases_by_filter)
        rm_l.addWidget(btn_rm_filter)
        sep_lbl = QLabel("— or remove by row number —")
        sep_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sep_lbl.setStyleSheet("color: #9CA3AF; font-size: 11px; padding: 2px 0;")
        rm_l.addWidget(sep_lbl)
        idx_form = QFormLayout()
        idx_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.remove_row_indices = QLineEdit()
        self.remove_row_indices.setPlaceholderText("e.g. 3, 7, 15-20  (1-based row numbers)")
        idx_form.addRow("Row indices:", self.remove_row_indices)
        rm_l.addLayout(idx_form)
        btn_rm_idx = QPushButton("🗑 Remove by Row Number")
        btn_rm_idx.clicked.connect(self.remove_cases_by_index)
        rm_l.addWidget(btn_rm_idx)
        rm_outer.addWidget(rm_g)

        _make_accordion_section(cl, "🗑  Remove Cases", remove_widget, start_open=False)

        cl.addStretch()

        # RESPONSIVE FIX: walk every label, groupbox, formLayout, combo, listwidget
        # in the left panel to ensure they all adapt to panel width changes.
        for _lbl in left_panel.findChildren(QLabel):
            _lbl.setWordWrap(True)
            _lbl.setMinimumWidth(10)
        for _gb in left_panel.findChildren(QGroupBox):
            _gb.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
        for _fl in left_panel.findChildren(QFormLayout):
            if _fl.property("wrap_all_rows"):
                _fl.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
            else:
                _fl.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        for _lw in left_panel.findChildren(QListWidget):
            _lw.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        for _cb in left_panel.findChildren(QComboBox):
            _cb.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(200)
        scroll.setWidget(left_panel)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        splitter.addWidget(scroll)

        right_panel = QWidget()
        rl = QVBoxLayout(right_panel)
        rl.setContentsMargins(10, 8, 10, 8)
        rl.setSpacing(4)

        # ── Spreadsheet toolbar row 1: title + primary actions ────────────────
        top = QHBoxLayout(); top.setSpacing(6)
        top.addWidget(QLabel("<h2 style='margin:0;'>Dataset View</h2>"))
        top.addStretch()

        btn_new_sheet = QPushButton("🆕 New Sheet")
        btn_new_sheet.setToolTip("Create a blank spreadsheet for manual data entry")
        btn_new_sheet.clicked.connect(self.new_blank_sheet)

        btn_add_row = QPushButton("✚ Add Row")
        btn_add_row.setObjectName("AdvBtn")
        btn_add_row.setToolTip("Append one empty row at the bottom (Ctrl+Enter)")
        btn_add_row.clicked.connect(self.add_manual_row)

        btn_add_rows_n = QPushButton("✚ Add N Rows")
        btn_add_rows_n.setObjectName("AdvBtn")
        btn_add_rows_n.setToolTip("Append a specified number of empty rows")
        btn_add_rows_n.clicked.connect(self.add_n_rows)

        btn_add_col = QPushButton("✚ Add Variable")
        btn_add_col.setObjectName("AdvBtn")
        btn_add_col.setToolTip("Add a new column (variable) to the dataset")
        btn_add_col.clicked.connect(self.add_manual_variable)

        btn_del_row = QPushButton("🗑 Delete Row(s)")
        btn_del_row.setObjectName("AdvBtn")
        btn_del_row.setStyleSheet("color:#B85450;")
        btn_del_row.setToolTip("Delete the currently selected row(s)")
        btn_del_row.clicked.connect(self.delete_selected_rows)

        btn_del_col = QPushButton("🗑 Delete Col")
        btn_del_col.setObjectName("AdvBtn")
        btn_del_col.setStyleSheet("color:#B85450;")
        btn_del_col.setToolTip("Delete the currently selected column")
        btn_del_col.clicked.connect(self.delete_selected_col)

        for b in [btn_new_sheet, btn_add_row, btn_add_rows_n, btn_add_col,
                  btn_del_row, btn_del_col]:
            top.addWidget(b)
        rl.addLayout(top)

        # ── Toolbar row 2: clipboard + rename + find + save ───────────────────
        top2 = QHBoxLayout(); top2.setSpacing(6)

        btn_paste = QPushButton("📋 Paste from Clipboard")
        btn_paste.setToolTip(
            "Paste tab-separated data copied from Excel or Google Sheets.\n"
            "If the dataset is empty the first row is used as column headers.\n"
            "If data already exists, paste starts at the selected cell.")
        btn_paste.clicked.connect(self.paste_from_clipboard)

        btn_copy = QPushButton("📄 Copy Selection")
        btn_copy.setToolTip("Copy selected cells to clipboard (tab-separated, for Excel)")
        btn_copy.clicked.connect(self.copy_selection_to_clipboard)

        btn_rename_col = QPushButton("✏ Rename Column")
        btn_rename_col.setObjectName("AdvBtn")
        btn_rename_col.setToolTip("Rename the currently selected column header")
        btn_rename_col.clicked.connect(self.rename_selected_column)

        btn_fill_down = QPushButton("⬇ Fill Down")
        btn_fill_down.setObjectName("AdvBtn")
        btn_fill_down.setToolTip("Fill selected cells downward with the value of the top cell")
        btn_fill_down.clicked.connect(self.fill_down_selection)

        btn_save_sheet = QPushButton("💾 Save Dataset")
        btn_save_sheet.setStyleSheet("background-color:#334155; color:white; font-weight:bold;")
        btn_save_sheet.setToolTip("Save the current dataset as CSV or Excel")
        btn_save_sheet.clicked.connect(self.save_dataset)

        self.lbl_sheet_status = QLabel("No data loaded")
        self.lbl_sheet_status.setStyleSheet("color:#6B7280; font-size:12px; padding-left:8px;")

        for b in [btn_paste, btn_copy, btn_rename_col, btn_fill_down, btn_save_sheet]:
            top2.addWidget(b)
        top2.addStretch()
        top2.addWidget(self.lbl_sheet_status)
        rl.addLayout(top2)

        self.data_tabs = QTabWidget()

        # ── Main data grid ─────────────────────────────────────────────────────
        self.data_table = DataGrid(lambda: self.df)
        self.data_table.setAlternatingRowColors(True)
        self.data_table.setSelectionMode(QAbstractItemView.SelectionMode.ContiguousSelection)
        self.data_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.data_table.horizontalHeader().setDefaultSectionSize(100)
        self.data_table.horizontalHeader().setMinimumSectionSize(60)
        self.data_table.verticalHeader().setDefaultSectionSize(24)
        self.data_table.verticalHeader().setVisible(True)
        self.data_table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.data_table.customContextMenuRequested.connect(self.show_data_table_context_menu)
        self.data_table.cellChanged.connect(self.update_dataframe_cell)
        for _keys, _slot in ((QKeySequence.StandardKey.Copy, self.copy_selection_to_clipboard),
                             (QKeySequence.StandardKey.Paste, self.paste_from_clipboard),
                             (QKeySequence(Qt.Key.Key_Delete), self._ctx_clear_cells)):
            QShortcut(QKeySequence(_keys), self.data_table, activated=_slot,
                      context=Qt.ShortcutContext.WidgetShortcut)     # not while a cell is being edited
        # Double-click header to rename column
        self.data_table.horizontalHeader().sectionDoubleClicked.connect(self.rename_column_by_index)
        self.data_tabs.addTab(self.data_table, "📊 Dataset")

        self.var_table = QTableWidget()
        self.var_table.verticalHeader().setDefaultSectionSize(40)  # FIX: 40px ensures combos are fully visible
        self.var_table.cellChanged.connect(self.rename_variable)
        self.data_tabs.addTab(self.var_table, "📋 Variable Info")

        rl.addWidget(self.data_tabs)
        splitter.addWidget(right_panel)
        # RESPONSIVE FIX: stretchFactor(0, 1) lets the left panel grow with the
        # window — previously 0 kept it fixed-width so text/menus clipped on resize.
        # stretchFactor(1, 2) gives the data grid proportionally more space.
        splitter.setSizes([380, 820])
        splitter.setStretchFactor(0, 1)   # left panel: proportional growth
        splitter.setStretchFactor(1, 2)   # data grid: gets more space
        splitter.setCollapsible(0, False)
        splitter.setCollapsible(1, False)

        layout.addWidget(splitter)
        self.tabs.addWidget(tab)

    def _ensure_df_exists(self):
        if self.df is None:
            self.df = pd.DataFrame()
            self.var_labels = {}
            self.var_value_labels = {}
            self.var_scales = {}

    def add_manual_variable(self):
        self._ensure_df_exists()
        name, ok = QInputDialog.getText(self, "New Variable", "Enter variable name:")
        if not ok or not name.strip(): return
        name = name.strip()
        
        if name in self.df.columns:
            return QMessageBox.warning(self, "Warning", "Variable already exists.")
            
        self.save_state()
        if len(self.df) == 0:
            self.df[name] = pd.Series(dtype='object')
        else:
            self.df[name] = np.nan
            
        self.var_labels[name] = ""
        self.var_value_labels[name] = ""
        self.var_scales[name] = "Nominal"
        
        self.update_global_dropdowns()
        self.populate_data_tables()
        self._update_sheet_status()

    def add_manual_row(self):
        self._ensure_df_exists()
        if len(self.df.columns) == 0:
            return QMessageBox.warning(self, "Warning", "Please add a variable (column) first.")
        self._insert_blank_rows(len(self.df), 1)
        self.data_table.scrollToBottom()

    def _insert_blank_rows(self, position, n):
        """Insert n empty rows before `position` and redraw the grid, so that grid rows and data rows stay aligned."""
        self.save_state()
        # Same dtypes as the data, so that a text column stays a text column
        blank = self.df.iloc[:0].reindex(range(n))
        parts = [p for p in (self.df.iloc[:position], blank, self.df.iloc[position:]) if len(p)]
        self.df = pd.concat(parts, ignore_index=True)
        self.populate_data_tables()

    @staticmethod
    def _parse_cell_number(raw):
        return pio.parse_number(raw)

    def update_dataframe_cell(self, row, col):
        """An edited grid cell: store it, and make the edit undoable if it changed anything."""
        if self.df is None or row >= len(self.df) or col >= self.df.shape[1]:
            return
        before = self._snapshot()
        self._store_cell_edit(row, col)
        old, new = before[0].iat[row, col], self.df.iat[row, col]
        if (pio.is_missing(old) and pio.is_missing(new)) or (type(old) is type(new) and old == new):
            return
        self._push_history(before)
        if before[0].dtypes.iloc[col] != self.df.dtypes.iloc[col]:
            self.update_global_dropdowns()       # the variable may have become text or numeric
        self._refresh_var_table_only()
        self._update_sheet_status()

    def _store_cell_edit(self, row, col):
        """Write an edited table cell back to the DataFrame without silently corrupting column types.

        * numeric column + valid number            -> stored (column is widened int -> float if needed)
        * numeric column + text that is not a number -> REJECTED: the previous value is restored and the user is told
          (storing it would turn the whole column into text and silently break every later analysis)
        * blank / all-missing column + text        -> allowed (new manual variables may hold text)
        * text column                              -> the typed text is kept as typed
        """
        if self.df is None:
            return
        item = self.data_table.item(row, col)
        if item is None or row >= len(self.df) or col >= self.df.shape[1]:
            return
        try:
            raw = item.text().strip()
            series = self.df.iloc[:, col]
            dtype = series.dtype
            old = series.iloc[row]
            name = str(self.df.columns[col])

            def _disp(v):
                return "" if (v is None or v is pd.NA or (isinstance(v, float) and v != v)) else str(v)

            def _assign(value):
                try:
                    self.df.iat[row, col] = value
                except (TypeError, ValueError):
                    s_ = self.df.iloc[:, col]
                    numeric_val = isinstance(value, (int, float, np.number)) and not isinstance(value, bool)
                    target = "float64" if (pd.api.types.is_numeric_dtype(s_) and numeric_val) else object
                    self.df.isetitem(col, s_.astype(target))
                    self.df.iat[row, col] = value

            if raw.lower() in ("", "nan", "na", "null"):
                _assign(np.nan)
                return

            num = self._parse_cell_number(raw)
            is_numeric_col = pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype)
            others = series.drop(series.index[row]).dropna()

            if is_numeric_col:
                if num is not None:
                    _assign(num)
                elif others.empty:
                    _assign(raw)                      # blank column: this is the first value, and it is text
                else:
                    msg = (f"'{raw}' is not a valid number.\n\nColumn '{name}' is numeric ({dtype}), so the previous "
                           f"value ({_disp(old) or 'blank'}) was restored.\n\nTo store text in this column, change the "
                           f"variable's type in Variable View first.")
                    self.statusBar().showMessage(f"Invalid entry '{raw}' in numeric column '{name}' - previous value restored.", 8000)
                    QMessageBox.warning(self, "Invalid entry", msg)
            else:
                has_text = bool(others.map(lambda v: isinstance(v, str)).any()) if len(others) else False
                if num is not None and not has_text:
                    _assign(num)
                else:
                    _assign(raw)
        except Exception as _edit_e:
            import sys as _s
            print(f"[PsyStat] Cell edit error: {_edit_e}", file=_s.stderr)
            try:
                self.statusBar().showMessage(f"Could not store the edited value: {_edit_e}", 8000)
            except Exception:
                pass

    def new_blank_sheet(self):
        """Create a blank spreadsheet for manual data entry."""
        if self.df is not None and len(self.df) > 0:
            reply = QMessageBox.question(
                self, "New Blank Sheet",
                "This will replace the current dataset with an empty sheet.\n"
                "Unsaved data will be lost.\n\nContinue?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return

        self.save_state()
        # Start with 30 rows × 10 columns of blank variables
        n_rows, n_cols = 30, 10
        col_names = [f"var{i+1}" for i in range(n_cols)]
        self.df = pd.DataFrame(
            [[np.nan] * n_cols for _ in range(n_rows)],
            columns=col_names,
        )
        self.var_labels       = {c: "" for c in col_names}
        self.var_value_labels = {c: "" for c in col_names}
        self.var_scales       = {c: "Ratio" for c in col_names}
        self.update_global_dropdowns()
        self.populate_data_tables()
        self._update_sheet_status()
        QMessageBox.information(
            self, "Blank Sheet Created",
            f"A blank sheet with {n_rows} rows and {n_cols} columns has been created.\n\n"
            "• Type values directly into any cell.\n"
            "• Double-click a column header to rename it.\n"
            "• Use '✚ Add Row / Add N Rows' to extend the sheet.\n"
            "• Use '📋 Paste from Clipboard' to paste data from Excel/Sheets.\n"
            "• Press 💾 Save Dataset when done.",
        )

    def add_n_rows(self):
        """Append N blank rows chosen by the user."""
        self._ensure_df_exists()
        if len(self.df.columns) == 0:
            return QMessageBox.warning(self, "No Variables", "Add at least one variable first.")
        n, ok = QInputDialog.getInt(self, "Add Rows", "How many rows to add?",
                                    value=10, min=1, max=10000)
        if not ok: return
        self._insert_blank_rows(len(self.df), n)

    def delete_selected_rows(self):
        """Delete currently selected rows from the dataset.

        SAFETY: QTableWidget visual row positions are only guaranteed to match
        pandas iloc positions when (a) the DataFrame has a clean RangeIndex AND
        (b) QTableWidget sorting is disabled (setSortingEnabled is not called here,
        so the table never reorders rows independently of the DataFrame).
        We enforce contract (a) by calling reset_index(drop=True) after every
        delete, so the mapping visual_row → iloc[visual_row] stays valid across
        multiple successive deletions. If sorting were ever enabled in the future,
        this function would need a persistent row-ID column approach instead.
        """
        if self.df is None: return
        visual_rows = sorted(set(idx.row() for idx in self.data_table.selectedIndexes()), reverse=True)
        if not visual_rows:
            return QMessageBox.information(self, "No Selection", "Click a row number on the left to select it first.")
        reply = QMessageBox.question(
            self, "Delete Rows",
            f"Delete {len(visual_rows)} selected row(s)?\nUse Ctrl+Z to undo.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes: return
        # Close any open cell editor BEFORE modifying the model.
        self.data_table.setCurrentIndex(self.data_table.rootIndex())
        self.data_table.clearSelection()
        self.save_state()
        # Ensure a clean RangeIndex so visual position == pandas position.
        # After any prior delete+reset_index this is already true; guard anyway.
        if not isinstance(self.df.index, pd.RangeIndex) or list(self.df.index) != list(range(len(self.df))):
            self.df = self.df.reset_index(drop=True)
        valid_positions = [r for r in visual_rows if 0 <= r < len(self.df)]
        # Use .iloc to get the rows by position, then drop by their index labels.
        actual_labels = self.df.iloc[valid_positions].index.tolist()
        self.df = self.df.drop(index=actual_labels).reset_index(drop=True)
        self.populate_data_tables()
        self._update_sheet_status()

    def delete_selected_col(self):
        """Delete the currently selected column(s)."""
        if self.df is None: return
        selected_cols = sorted(set(idx.column() for idx in self.data_table.selectedIndexes()), reverse=True)
        if not selected_cols:
            return QMessageBox.information(self, "No Selection", "Click a column header to select it first.")
        col_names = [self.df.columns[c] for c in selected_cols if c < len(self.df.columns)]
        if not col_names: return
        reply = QMessageBox.question(
            self, "Delete Column(s)",
            f"Delete column(s): {', '.join(col_names)}?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes: return
        # FIX: Close any open cell editor before modifying the model
        # to prevent "commitData called with editor not belonging to this view"
        self.data_table.setCurrentIndex(self.data_table.rootIndex())
        self.data_table.clearSelection()
        self.save_state()
        self.df.drop(columns=col_names, inplace=True)
        for name in col_names:
            self.var_labels.pop(name, None)
            self.var_value_labels.pop(name, None)
            self.var_scales.pop(name, None)
        self.update_global_dropdowns()
        self.populate_data_tables()
        self._update_sheet_status()

    def paste_from_clipboard(self):
        """
        Paste tab-separated data from the clipboard (Excel / Google Sheets format).

        Behaviour:
          • If the dataset is empty (no columns), the first pasted row is treated
            as column headers and subsequent rows become data rows.
          • If data already exists, paste starts at the currently selected cell
            (top-left of selection), expanding the grid as needed.
          • Rows shorter than the paste block are padded with NaN.
          • Numeric strings are converted to float/int automatically.
        """
        clipboard = QApplication.clipboard()
        text = clipboard.text()
        if not text.strip():
            return QMessageBox.warning(self, "Empty Clipboard", "Nothing found in the clipboard.")

        pasted = pio.parse_clipboard(text)

        self.save_state()
        self._ensure_df_exists()

        # ── Case A: empty dataset — first row → headers ───────────────────────
        if len(self.df.columns) == 0:
            headers = [str(h).strip() or f"var{i+1}" for i, h in enumerate(pasted[0])]
            # Deduplicate headers
            seen = {}
            deduped = []
            for h in headers:
                if h in seen:
                    seen[h] += 1
                    deduped.append(f"{h}_{seen[h]}")
                else:
                    seen[h] = 0
                    deduped.append(h)

            data_rows = pasted[1:] if len(pasted) > 1 else []
            n_cols    = len(deduped)
            records   = []
            for row in data_rows:
                padded = (row + [""] * n_cols)[:n_cols]
                records.append([pio.parse_cell(v) for v in padded])

            # If nothing but headers, create 20 blank rows
            if not records:
                records = [[np.nan] * n_cols for _ in range(20)]

            self.df = pd.DataFrame(records, columns=deduped)
            self.var_labels       = {c: "" for c in deduped}
            self.var_value_labels = {c: "" for c in deduped}
            self.var_scales       = {c: "Ratio" for c in deduped}
            self.update_global_dropdowns()
            self.populate_data_tables()
            self._update_sheet_status()
            QMessageBox.information(self, "Paste Complete",
                f"Pasted {len(records)} rows × {n_cols} columns.\n"
                "First row used as column headers.")
            return

        # ── Case B: data exists — paste at selected cell ──────────────────────
        selected = self.data_table.selectedIndexes()
        start_row = selected[0].row()  if selected else 0
        start_col = selected[0].column() if selected else 0

        n_paste_rows = len(pasted)
        n_paste_cols = max(len(r) for r in pasted)

        # Expand rows if necessary
        rows_needed = start_row + n_paste_rows - len(self.df)
        if rows_needed > 0:
            blank = pd.DataFrame(
                [[np.nan] * len(self.df.columns)] * rows_needed,
                columns=self.df.columns,
            )
            self.df = pd.concat([self.df, blank], ignore_index=True)

        # Expand columns if necessary
        cols_needed = start_col + n_paste_cols - len(self.df.columns)
        for ci in range(cols_needed):
            new_col = f"var{len(self.df.columns)+1}"
            self.df[new_col] = np.nan
            self.var_labels[new_col] = ""
            self.var_value_labels[new_col] = ""
            self.var_scales[new_col] = "Ratio"

        # Write values
        self.df, became_text = pio.assign_block(
            self.df, start_row, start_col, [[pio.parse_cell(v) for v in row] for row in pasted])

        self.update_global_dropdowns()
        self.populate_data_tables()
        self._update_sheet_status()
        QMessageBox.information(self, "Paste Complete",
            f"Pasted {n_paste_rows} row(s) × {n_paste_cols} column(s) "
            f"starting at row {start_row+1}, column {start_col+1}."
            + self._became_text_note(became_text))

    @staticmethod
    def _became_text_note(columns):
        if not columns:
            return ""
        return (f"\n\n⚠ {', '.join(columns)}: now contain(s) text, so PsyStat no longer treats the column(s) as numeric. "
                "Press Undo if that was not intended.")

    def copy_selection_to_clipboard(self):
        """Copy selected cells to clipboard as tab-separated text (Excel-compatible)."""
        selected = self.data_table.selectedIndexes()
        if not selected:
            return QMessageBox.information(self, "No Selection", "Select some cells first.")
        rows = sorted(set(idx.row()    for idx in selected))
        cols = sorted(set(idx.column() for idx in selected))
        lines = []
        for r in rows:
            row_vals = []
            for c in cols:
                item = self.data_table.item(r, c)
                row_vals.append(item.text() if item else "")
            lines.append("\t".join(row_vals))
        QApplication.clipboard().setText("\n".join(lines))
        self.statusBar().showMessage(f"{len(rows)} row(s) × {len(cols)} column(s) copied to clipboard.", 4000)

    def rename_selected_column(self):
        """Rename the column that is currently selected (any cell in it)."""
        selected = self.data_table.selectedIndexes()
        if not selected:
            return QMessageBox.information(self, "No Selection",
                "Click any cell in the column you want to rename first.")
        col_idx = selected[0].column()
        self.rename_column_by_index(col_idx)

    def rename_column_by_index(self, col_idx):
        """Rename a column given its index — triggered by double-clicking header.

        FIX (Variable Bank Duplication / Stale Names): After renaming, any
        QListWidget items or QComboBox selections holding the old name would
        silently lose their selection when update_global_dropdowns() cleared and
        rebuilt those widgets (the old name no longer exists in the new column
        list, so sync_list's name-based re-selection found nothing to restore).
        This caused a KeyError when the user subsequently ran an analysis that
        referenced the now-renamed column.

        Fix: _propagate_rename() walks every managed list widget and combo box,
        replacing the old name with the new name IN PLACE before
        update_global_dropdowns() rebuilds the lists. The subsequent rebuild
        then finds and preserves the (now-updated) selection by name correctly.
        """
        if self.df is None or col_idx >= len(self.df.columns): return
        old_name = self.df.columns[col_idx]
        new_name, ok = QInputDialog.getText(
            self, "Rename Column", f"New name for '{old_name}':", text=old_name)
        if not ok or not new_name.strip() or new_name.strip() == old_name: return
        new_name = new_name.strip()
        if new_name in self.df.columns:
            return QMessageBox.warning(self, "Name Exists",
                f"A variable named '{new_name}' already exists.")
        self.save_state()
        self.df.rename(columns={old_name: new_name}, inplace=True)
        self.var_labels[new_name]       = self.var_labels.pop(old_name, "")
        self.var_value_labels[new_name] = self.var_value_labels.pop(old_name, "")
        self.var_scales[new_name]       = self.var_scales.pop(old_name, "Ratio")
        # Propagate the rename into every active analysis panel BEFORE rebuilding
        self._propagate_rename(old_name, new_name)
        self.update_global_dropdowns()
        self.populate_data_tables()

    def _propagate_rename(self, old_name, new_name):
        """Walk every managed list widget and combo, replacing old_name → new_name.

        Called by rename_column_by_index() before update_global_dropdowns() so
        that the subsequent sync_list() name-based re-selection finds new_name
        (which now exists in the column list) instead of old_name (which is gone).
        This preserves the user's analysis configuration across a rename.
        """
        all_list_names = [
            'transform_vars', 'reverse_vars', 'item_vars', 'item_cvi_vars', 'corr_vars', 'corr_covs',
            'reg_block1', 'reg_block2', 'reg_block3', 'efa_vars', 'anova_dv', 'anova_covar',
            'clus_vars', 'lca_vars', 'lgcm_vars', 'rm_vars', 'sna_vars',
            'med_ivs', 'med_covs', 'anova_iv', 'catpca_vars', 'xtab_v1', 'xtab_v2',
            'desc_list', 'bayes_dv', 'bayes_iv', 'bayes_covs', 'bayes_med', 'mix_wide', 'mix_slopes',
            'mix_fixed', 'imp_vars', 'imp_x',
        ]
        for name in all_list_names:
            w = getattr(self, name, None)
            if w is None: continue
            for i in range(w.count()):
                it = w.item(i)
                if it and it.text() == old_name:
                    it.setText(new_name)

        all_combo_names = [
            't_dv', 'reg_dv', 'inter_var1', 'inter_var2', 'viz_y', 'fore_y', 'viz_m',
            'med_m', 'med_y', 'dummy_var', 't_iv', 'sem_var_combo', 'recode_var_combo',
            'viz_x', 'fore_t', 'dup_var_combo', 'remove_filter_var', 'cfa_group', 'mix_group',
            'mix_y', 'imp_y',
        ]
        for name in all_combo_names:
            w = getattr(self, name, None)
            if w is None: continue
            # Update the text of the matching item in the dropdown list
            for i in range(w.count()):
                if w.itemText(i) == old_name:
                    w.setItemText(i, new_name)
            # If it was the currently selected item, update currentText too
            if w.currentText() == old_name:
                w.setCurrentText(new_name)

        # Also update any VariableBank widgets so they show the new name
        for bank in getattr(self, 'var_banks', []):
            for i in range(bank.count()):
                it = bank.item(i)
                if it and it.text() == old_name:
                    it.setText(new_name)

    def fill_down_selection(self):
        """Fill selected cells downward with the value of the topmost cell."""
        selected = self.data_table.selectedIndexes()
        if not selected:
            return QMessageBox.information(self, "No Selection", "Select a range of cells first.")
        cols = sorted(set(idx.column() for idx in selected))
        rows = sorted(set(idx.row()    for idx in selected))
        if len(rows) < 2:
            return QMessageBox.information(self, "Too Few Rows",
                "Select at least 2 rows: the source value and cells to fill into.")
        self.save_state()
        for c in cols:                           # the value comes from the same column, so its type cannot change
            column = self.df.iloc[:, c].copy()
            column.iloc[rows[1:]] = column.iloc[rows[0]]
            self.df.isetitem(c, column)
        self.populate_data_tables()

    def show_data_table_context_menu(self, pos):
        """Right-click context menu on the data grid."""
        from PyQt6.QtWidgets import QMenu
        menu = QMenu(self)
        menu.addAction("✚ Insert Row Above",    lambda: self._ctx_insert_row(below=False))
        menu.addAction("✚ Insert Row Below",    lambda: self._ctx_insert_row(below=True))
        menu.addAction("✚ Add N Rows",          self.add_n_rows)
        menu.addSeparator()
        menu.addAction("🗑 Delete Selected Row(s)",  self.delete_selected_rows)
        menu.addAction("🗑 Delete Selected Column",  self.delete_selected_col)
        menu.addSeparator()
        menu.addAction("📋 Paste from Clipboard",    self.paste_from_clipboard)
        menu.addAction("📄 Copy Selection",          self.copy_selection_to_clipboard)
        menu.addSeparator()
        menu.addAction("⬇ Fill Down",               self.fill_down_selection)
        menu.addAction("✏ Rename Column",            self.rename_selected_column)
        menu.addSeparator()
        menu.addAction("🧹 Clear Cell(s)", self._ctx_clear_cells)
        menu.exec(self.data_table.viewport().mapToGlobal(pos))

    def _ctx_insert_row(self, below=False):
        """Insert a blank row above the first, or below the last, selected row."""
        if self.df is None: return
        selected = sorted(set(idx.row() for idx in self.data_table.selectedIndexes()))
        at = 0 if not selected else (selected[-1] + 1 if below else selected[0])
        self._insert_blank_rows(at, 1)

    def _ctx_clear_cells(self):
        """Set selected cells to missing."""
        selected = self.data_table.selectedIndexes()
        if self.df is None or not selected: return
        self.save_state()
        for col in sorted(set(idx.column() for idx in selected)):
            rows = [idx.row() for idx in selected if idx.column() == col]
            values = self.df.iloc[:, col].copy()
            values = values.mask(np.isin(np.arange(len(values)), rows))
            self.df.isetitem(col, values)
        self.populate_data_tables()

    def _update_sheet_status(self):
        """Update the status label showing current dataset shape."""
        if self.df is None or len(self.df) == 0:
            self.lbl_sheet_status.setText("No data loaded")
        else:
            n_missing = int(self.df.isna().sum().sum())
            self.lbl_sheet_status.setText(
                f"{len(self.df):,} rows × {len(self.df.columns)} columns"
                + (f"  |  {n_missing:,} missing cells" if n_missing > 0 else "  |  No missing")
            )

    def read_csv_robust(self, file_name):
        """
        Reads a CSV with automatic encoding and delimiter fallback. Plain
        pd.read_csv() throws an opaque UnicodeDecodeError on the very common case
        of Excel-exported CSVs (cp1252/Latin-1), and silently mis-parses
        semicolon-delimited CSVs (common in European locales) into a single
        garbage column if the delimiter isn't specified. This tries the realistic
        encodings in order of likelihood, uses csv.Sniffer to detect the actual
        delimiter (so it can be reported back accurately), and returns
        (dataframe, encoding_used, delimiter_used). Raises the last exception if
        nothing works, so the caller's except block still surfaces a clear message.
        """
        import csv as _csv
        # A UTF-8 BOM is the one case plain 'utf-8' will *decode without error* but
        # get subtly wrong (the BOM marker leaks into the first column's name instead
        # of being stripped) -- so detect it up front and prioritize utf-8-sig.
        try:
            with open(file_name, 'rb') as fh:
                raw_start = fh.read(4)
        except Exception:
            raw_start = b''
        has_bom = raw_start.startswith(b'\xef\xbb\xbf')
        encodings_to_try = ['utf-8-sig', 'utf-8', 'cp1252', 'latin-1'] if has_bom else ['utf-8', 'utf-8-sig', 'cp1252', 'latin-1']

        last_err = None
        for enc in encodings_to_try:
            try:
                with open(file_name, 'r', encoding=enc, newline='') as fh:
                    sample = fh.read(8192)
                try:
                    delim = _csv.Sniffer().sniff(sample, delimiters=',;\t|').delimiter
                except Exception:
                    delim = ','
                df = pd.read_csv(file_name, encoding=enc, sep=delim)
                if df.shape[1] == 1 and df.shape[0] > 0:
                    # One column after Sniffer detection could mean:
                    #   (a) Sniffer chose the wrong delimiter (e.g. read a ';'-delimited
                    #       file as comma-delimited, so all values land in one column), OR
                    #   (b) The file is LEGITIMATELY single-column (a list of scores, IDs…)
                    #
                    # FIX: We now distinguish these cases. Try alternate delimiters but
                    # only prefer a multi-column result if the Sniffer also confirms a
                    # header row exists (has_header), meaning the extra columns are real
                    # variables — not artefacts of an incorrect delimiter split.
                    # If no alternate gives >1 column, return the original 1-column df
                    # without raising an error, so single-column files load correctly.
                    _sniffer = _csv.Sniffer()
                    try:
                        _has_header_orig = _sniffer.has_header(sample)
                    except Exception:
                        _has_header_orig = True   # assume header if Sniffer can't decide
                    for forced_sep in [';', ',', '\t', '|']:
                        if forced_sep == delim:
                            continue
                        try:
                            df_try = pd.read_csv(file_name, encoding=enc, sep=forced_sep)
                            if df_try.shape[1] > 1 and _has_header_orig:
                                # Multi-column with a plausible header → delimiter fix
                                return df_try, enc, forced_sep
                        except Exception:
                            continue
                    # No better delimiter found — the file is legitimately single-column
                if delim == ';':
                    # European locale: ';' separates fields and ',' is the decimal mark ("3,14"). Plain read_csv leaves such
                    # columns as text, so prefer the decimal=',' reading when it yields more numeric columns.
                    try:
                        df_dec = pd.read_csv(file_name, encoding=enc, sep=';', decimal=',')
                        if (sum(pd.api.types.is_numeric_dtype(df_dec[c]) for c in df_dec.columns) >
                                sum(pd.api.types.is_numeric_dtype(df[c]) for c in df.columns)):
                            df = df_dec
                    except Exception:
                        pass
                return df, enc, delim
            except (UnicodeDecodeError, UnicodeError) as e:
                last_err = e
                continue
            except Exception as e:
                last_err = e
                continue
        raise last_err if last_err is not None else IOError("Could not read CSV file with any supported encoding.")

    def _read_dataset(self, path):
        """Read a data file: (df, var_labels, var_value_labels, var_scales, note), or None when the user cancels."""
        ext = os.path.splitext(path)[1].lower()
        note = ""
        labels = values = scales = None
        if ext in ('.csv', '.tsv', '.txt'):
            df, enc_used, delim_used = self.read_csv_robust(path)
            if enc_used != 'utf-8' or delim_used != ',':
                note = f"\n(Detected encoding: {enc_used}, delimiter: '{delim_used}')"
        elif ext in ('.xlsx', '.xls', '.xlsm'):
            with pd.ExcelFile(path) as xl:        # closed afterwards: an open handle locks the file on Windows
                sheet = xl.sheet_names[0]
                if len(xl.sheet_names) > 1:
                    sheet, ok = QInputDialog.getItem(self, "Select Sheet", "Multiple sheets found. Select one to load:", xl.sheet_names, 0, False)
                    if not ok or not sheet:
                        return None
                df = xl.parse(sheet)
        elif ext == '.sav':
            df, labels, values, scales = pio.read_spss(path)
            n_labelled = sum(1 for v in values.values() if v)
            note = (f"\n(SPSS file: {n_labelled} variable(s) have value labels, shown under Variable Info. "
                    "The data keep their numeric codes.)" if n_labelled else "")
        else:
            raise ValueError(f"'{ext}' files are not supported. Use CSV, TSV, Excel (.xlsx/.xls) or SPSS (.sav).")
        # Files without a header row give integer column names; Qt widgets need text.
        df.columns = [str(c) for c in df.columns]
        if labels is None:
            labels = {c: "" for c in df.columns}
            values = {c: "" for c in df.columns}
            scales = {c: ("Nominal" if _is_text_col(df[c]) else
                          "Ratio" if pd.api.types.is_float_dtype(df[c]) else "Interval") for c in df.columns}
        return df, labels, values, scales, note

    def _set_dataset(self, df, labels, value_labels, scales):
        """Replace the dataset. Undo brings the previous one back; the new data are not part of the open project file."""
        self.save_state()
        self.df = df
        self.var_labels, self.var_value_labels, self.var_scales = labels, value_labels, scales
        self.project_path = None
        self._dirty = False
        self.update_global_dropdowns()
        self.populate_data_tables()
        self._update_title()

    def load_data(self):
        file_name, _ = QFileDialog.getOpenFileName(self, "Open Dataset", "", "Data Files (*.csv *.tsv *.txt *.xlsx *.xls *.xlsm *.sav);;PsyStat Project (*.psystat);;All Files (*)")
        if file_name.lower().endswith(".psystat"):
            return self.open_project(file_name)
        if file_name:
            try:
                loaded = self._read_dataset(file_name)
                if loaded is None:
                    return
                df, labels, value_labels, scales, encoding_note = loaded
                self._set_dataset(df, labels, value_labels, scales)

                # ENHANCEMENT: Rich data-load summary with missing data report
                n_rows, n_cols = len(self.df), len(self.df.columns)
                total_cells = n_rows * n_cols
                missing_cells = int(self.df.isnull().sum().sum())
                pct_missing = missing_cells / total_cells * 100 if total_cells > 0 else 0.0
                cols_with_missing = int((self.df.isnull().sum() > 0).sum())
                # Find worst column
                miss_per_col = self.df.isnull().sum()
                worst_col = miss_per_col.idxmax() if cols_with_missing > 0 else None
                worst_pct  = miss_per_col.max() / n_rows * 100 if worst_col else 0.0
                # Numeric/categorical split
                n_numeric = int(sum(not _is_text_col(self.df[_c]) for _c in self.df.columns))
                n_categ   = n_cols - n_numeric
                summary_lines = [
                    f"✅ Dataset loaded: {n_rows:,} rows × {n_cols} columns{encoding_note}",
                    f"",
                    f"📋 Variable types: {n_numeric} numeric, {n_categ} text/categorical",
                ]
                if missing_cells == 0:
                    summary_lines.append("✅ No missing values detected — complete dataset.")
                else:
                    summary_lines.append(f"⚠ Missing values: {missing_cells:,} cells ({pct_missing:.1f}%) across {cols_with_missing} variable(s).")
                    if worst_col:
                        summary_lines.append(f"   Most missing: '{worst_col}' ({worst_pct:.1f}% missing).")
                    summary_lines.append("   Use Transform → Compute Score to create scale means that handle missing items,")
                    summary_lines.append("   or inspect the Variable View for per-column counts.")
                QMessageBox.information(self, "Data Loaded", "\n".join(summary_lines))
            except UnicodeDecodeError as e:
                QMessageBox.critical(self, "Encoding Error", f"Could not read this file with any common encoding (UTF-8, CP1252, Latin-1).\nThe file may be corrupted or use an unsupported encoding.\n\nDetails: {str(e)}")
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Could not load data:\n{str(e)}")

    def _ask_save_path(self, title, filters, suggested=""):
        """Save dialog that always returns a path whose extension is one of the offered types ('' when cancelled).

        filters: [("CSV — comma separated", ".csv"), ...]. Without a known extension, the chosen type decides."""
        text = ";;".join(f"{label} (*{ext})" for label, ext in filters)
        path, chosen = QFileDialog.getSaveFileName(self, title, suggested, text)
        if not path:
            return ""
        if os.path.splitext(path)[1].lower() in [ext for _, ext in filters]:
            return path
        path += next((ext for label, ext in filters if chosen.startswith(label)), filters[0][1])
        # The dialog asked about replacing the name without the extension, not about this file
        if os.path.exists(path) and QMessageBox.question(
                self, "Replace File?", f"{path} already exists. Replace it?") != QMessageBox.StandardButton.Yes:
            return ""
        return path

    def save_dataset(self):
        if self.df is None or len(self.df.columns) == 0:
            return QMessageBox.warning(self, "Nothing to Save",
                "The dataset is empty. Add some data first.")
        path = self._ask_save_path("Save Dataset", [
            ("CSV — comma separated", ".csv"), ("Excel Workbook", ".xlsx"), ("TSV — tab separated", ".tsv")])
        if not path:
            return
        try:
            ext = os.path.splitext(path)[1].lower()
            if ext == ".xlsx":
                self.df.to_excel(path, index=False, engine='openpyxl')
            elif ext == ".tsv":
                self.df.to_csv(path, index=False, sep='\t', encoding='utf-8')
            else:
                self.df.to_csv(path, index=False, encoding='utf-8-sig')      # the BOM makes Excel read accents correctly
            has_labels = any(self.var_labels.values()) or any(self.var_value_labels.values())
            if not has_labels and self.project_path is None:
                self._dirty = False
                self._update_title()
            QMessageBox.information(self, "Saved",
                f"Dataset saved:\n{path}\n\n{len(self.df):,} rows × {len(self.df.columns)} columns."
                + ("\n\nThis format cannot store variable labels and value labels. "
                   "Use File → Save Project to keep them." if has_labels else ""))
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Could not save file:\n{str(e)}")

    def populate_data_tables(self):
        if self.df is None: return
        
        self.data_table.reload()
        self._update_sheet_status()

        self.var_table.blockSignals(True)
        self.var_table.clearContents()
        self.var_table.setColumnCount(6)
        self.var_table.setHorizontalHeaderLabels(["Variable Name", "Variable Label", "Value Labels (e.g., 1=Low)", "Measurement Scale", "Data Type", "Missing Values"])
        
        self.var_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.var_table.horizontalHeader().setStretchLastSection(True)
        self.var_table.verticalHeader().setDefaultSectionSize(40)  # FIX: 40px for full combo visibility
        
        self.var_table.setRowCount(len(self.df.columns))

        # Fix 5: one vectorised pass for all missing counts instead of per-column calls
        missing_counts = self.df.isna().sum()

        for i, col in enumerate(self.df.columns):
            self.var_table.setItem(i, 0, QTableWidgetItem(str(col)))
            self.var_table.setItem(i, 1, QTableWidgetItem(self.var_labels.get(col, "")))
            self.var_table.setItem(i, 2, QTableWidgetItem(self.var_value_labels.get(col, "")))
            
            scale_combo = QComboBox()
            scale_combo.addItems(["Nominal", "Ordinal", "Interval", "Ratio"])
            scale_combo.setCurrentText(self.var_scales.get(col, "Interval"))
            scale_combo.currentTextChanged.connect(lambda text, c=col: self.update_scale(c, text))
            # FIX: explicit light-mode style so text is always visible
            scale_combo.setStyleSheet("QComboBox { background-color: #FFFFFF; color: #111827; "" font-size: 12px; border: 1px solid #D1D5DB; border-radius: 4px; "" padding: 2px 6px; min-height: 28px; } ""QComboBox:hover { border: 1.5px solid #334155; } ""QComboBox::drop-down { border: none; width: 20px; } ""QComboBox QAbstractItemView { background: #FFFFFF; color: #111827; "" selection-background-color: #EFF3F8; selection-color: #1B5E3B; font-size: 12px; }")
            scale_combo.setAccessibleName(f"Measurement scale of {col}")
            self.var_table.setCellWidget(i, 3, scale_combo)
            
            # Interactive Type Casting Box
            type_combo = QComboBox()
            type_combo.addItems(["Numeric (Float)", "Integer", "String/Text", "Category"])
            current_dtype = str(self.df[col].dtype)
            if 'float' in current_dtype: type_combo.setCurrentText("Numeric (Float)")
            elif 'int' in current_dtype: type_combo.setCurrentText("Integer")
            elif 'category' in current_dtype: type_combo.setCurrentText("Category")
            else: type_combo.setCurrentText("String/Text")
            type_combo.currentTextChanged.connect(lambda text, c=col: self.cast_data_type(c, text))
            type_combo.setStyleSheet("QComboBox { background-color: #FFFFFF; color: #111827; "" font-size: 12px; border: 1px solid #D1D5DB; border-radius: 4px; "" padding: 2px 6px; min-height: 28px; } ""QComboBox:hover { border: 1.5px solid #334155; } ""QComboBox::drop-down { border: none; width: 20px; } ""QComboBox QAbstractItemView { background: #FFFFFF; color: #111827; "" selection-background-color: #EFF3F8; selection-color: #1B5E3B; font-size: 12px; }")
            type_combo.setAccessibleName(f"Data type of {col}")
            self.var_table.setCellWidget(i, 4, type_combo)
            
            m_item = QTableWidgetItem(str(missing_counts[col]))  # use pre-computed value
            m_item.setFlags(m_item.flags() ^ Qt.ItemFlag.ItemIsEditable)
            self.var_table.setItem(i, 5, m_item)
            
        self.var_table.setColumnWidth(0, 150)
        self.var_table.setColumnWidth(1, 200)
        self.var_table.setColumnWidth(2, 250) 
        self.var_table.setColumnWidth(3, 180)  # Measurement Scale
        self.var_table.setColumnWidth(4, 150)  # Data Type
        
        self.var_table.blockSignals(False)

    def _refresh_var_table_only(self):
        """Lightweight refresh: rebuild var_table metadata without touching data_table.
        Use this for operations that change row values or row count but do NOT add,
        remove, or rename columns (e.g. recode, reverse score, remove cases, add rows).
        For structural changes (new/deleted/renamed columns) use populate_data_tables().
        """
        if self.df is None:
            return
        self.var_table.blockSignals(True)
        self.var_table.clearContents()
        self.var_table.setColumnCount(6)
        self.var_table.setHorizontalHeaderLabels([
            "Variable Name", "Variable Label",
            "Value Labels (e.g., 1=Low)", "Measurement Scale",
            "Data Type", "Missing Values"
        ])
        self.var_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.var_table.horizontalHeader().setStretchLastSection(True)
        self.var_table.verticalHeader().setDefaultSectionSize(36)
        self.var_table.setRowCount(len(self.df.columns))

        missing_counts = self.df.isna().sum()  # one vectorised pass

        for i, col in enumerate(self.df.columns):
            self.var_table.setItem(i, 0, QTableWidgetItem(str(col)))
            self.var_table.setItem(i, 1, QTableWidgetItem(self.var_labels.get(col, "")))
            self.var_table.setItem(i, 2, QTableWidgetItem(self.var_value_labels.get(col, "")))

            scale_combo = QComboBox()
            scale_combo.addItems(["Nominal", "Ordinal", "Interval", "Ratio"])
            scale_combo.setCurrentText(self.var_scales.get(col, "Interval"))
            scale_combo.currentTextChanged.connect(lambda text, c=col: self.update_scale(c, text))
            # FIX: explicit light-mode style so text is always visible
            scale_combo.setStyleSheet("QComboBox { background-color: #FFFFFF; color: #111827; "" font-size: 12px; border: 1px solid #D1D5DB; border-radius: 4px; "" padding: 2px 6px; min-height: 28px; } ""QComboBox:hover { border: 1.5px solid #334155; } ""QComboBox::drop-down { border: none; width: 20px; } ""QComboBox QAbstractItemView { background: #FFFFFF; color: #111827; "" selection-background-color: #EFF3F8; selection-color: #1B5E3B; font-size: 12px; }")
            scale_combo.setAccessibleName(f"Measurement scale of {col}")
            self.var_table.setCellWidget(i, 3, scale_combo)

            type_combo = QComboBox()
            type_combo.addItems(["Numeric (Float)", "Integer", "String/Text", "Category"])
            current_dtype = str(self.df[col].dtype)
            if 'float' in current_dtype:       type_combo.setCurrentText("Numeric (Float)")
            elif 'int' in current_dtype:        type_combo.setCurrentText("Integer")
            elif 'category' in current_dtype:   type_combo.setCurrentText("Category")
            else:                               type_combo.setCurrentText("String/Text")
            type_combo.currentTextChanged.connect(lambda text, c=col: self.cast_data_type(c, text))
            type_combo.setStyleSheet("QComboBox { background-color: #FFFFFF; color: #111827; "" font-size: 12px; border: 1px solid #D1D5DB; border-radius: 4px; "" padding: 2px 6px; min-height: 28px; } ""QComboBox:hover { border: 1.5px solid #334155; } ""QComboBox::drop-down { border: none; width: 20px; } ""QComboBox QAbstractItemView { background: #FFFFFF; color: #111827; "" selection-background-color: #EFF3F8; selection-color: #1B5E3B; font-size: 12px; }")
            type_combo.setAccessibleName(f"Data type of {col}")
            self.var_table.setCellWidget(i, 4, type_combo)

            m_item = QTableWidgetItem(str(missing_counts[col]))
            m_item.setFlags(m_item.flags() ^ Qt.ItemFlag.ItemIsEditable)
            self.var_table.setItem(i, 5, m_item)

        self.var_table.setColumnWidth(0, 150)
        self.var_table.setColumnWidth(1, 200)
        self.var_table.setColumnWidth(2, 250)
        self.var_table.setColumnWidth(4, 150)
        self.var_table.blockSignals(False)

    def update_scale(self, col, text):
        self.save_state()
        self.var_scales[col] = text

    def cast_data_type(self, col, type_str):
        try:
            self.save_state()
            before = self.df[col]
            if type_str == "Numeric (Float)":
                self.df[col] = pd.to_numeric(self.df[col], errors='coerce').astype(float)
            elif type_str == "Integer":
                # 'Int64' allows for missing NA values in integer columns
                self.df[col] = pd.to_numeric(self.df[col], errors='coerce').astype('Int64')
            elif type_str == "String/Text":
                self.df[col] = self.df[col].astype(str)
            elif type_str == "Category":
                self.df[col] = self.df[col].astype('category')
                
            self.update_global_dropdowns()
            self.populate_data_tables()
            QMessageBox.information(self, "Success", f"Variable '{col}' has been converted to {type_str}."
                                    + self._lost_values_note(before, self.df[col]))
        except Exception as e:
            self._rollback_state()
            QMessageBox.critical(self, "Error", f"Could not change type for {col}:\n{str(e)}")

    @staticmethod
    def _lost_values_note(before, after):
        """Warning text when a conversion to numbers turned existing values into missing values ('' when it did not)."""
        lost = int((before.notna() & after.isna()).sum())
        if not lost:
            return ""
        return (f"\n\n⚠ {lost} value(s) are not numbers and are now missing. Press Undo to get them back, or use "
                "Recode to give each text value a number first.")

    def rename_variable(self, row, col):
        if self.df is None: return
        old_name = self.df.columns[row]
        
        if col == 0: 
            new_name = self.var_table.item(row, col).text().strip()
            if new_name and old_name != new_name and new_name not in self.df.columns:
                self.save_state()
                self.df.rename(columns={old_name: new_name}, inplace=True)
                self.var_labels[new_name] = self.var_labels.pop(old_name, "")
                self.var_value_labels[new_name] = self.var_value_labels.pop(old_name, "")
                self.var_scales[new_name] = self.var_scales.pop(old_name, "Interval")
                self.update_global_dropdowns()
                self.populate_data_tables()
        elif col == 1: 
            new_label = self.var_table.item(row, col).text().strip()
            if new_label != self.var_labels.get(old_name, ""):
                self.save_state()
                self.var_labels[old_name] = new_label
        elif col == 2:
            new_val_label = self.var_table.item(row, col).text().strip()
            if new_val_label != self.var_value_labels.get(old_name, ""):
                self.save_state()
                self.var_value_labels[old_name] = new_val_label
