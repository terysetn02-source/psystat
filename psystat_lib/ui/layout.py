"""Panels, variable lists and selection dialogs shared by the modules."""
import re

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QAbstractButton, QAbstractSpinBox, QCheckBox, QComboBox, QFormLayout, QFrame, QGroupBox, QHBoxLayout, QLabel,
    QLineEdit, QListWidget, QMessageBox, QPushButton, QRadioButton, QScrollArea, QSizePolicy, QSplitter, QVBoxLayout,
    QWidget)

from psystat_lib.ui.result_page import ResultTabs
from psystat_lib.widgets import VAR_MIME, VariableBank, VarSelectDialog


class LayoutMixin:
    def add_info_box(self, layout, text):
        info = QLabel(text)
        info.setObjectName("InfoLabel")
        info.setWordWrap(True)
        info.setMinimumWidth(10) # FLUID WRAP TRICK
        layout.addWidget(info)

    def open_var_dialog(self, list_widget, title):
        if self.df is None:
            QMessageBox.warning(self, "No Data", "Please load a dataset first.")
            return

        # Determine which columns to show — grouping/categorical widgets show all cols;
        # numeric-only widgets (DVs, predictors, items) show numeric only.
        ALL_COL_WIDGETS = [
            self.item_vars, self.anova_iv, self.dummy_var, self.catpca_vars,
            self.xtab_v1, self.xtab_v2, self.desc_list,
            # Bayes widgets accept all variable types — show all columns
            self.bayes_dv, self.bayes_iv, self.bayes_covs, self.bayes_med, self.mix_fixed, self.imp_vars, self.imp_x,
        ]
        for attr in ('t_iv', 'bayes_iv', 'remove_filter_var'):
            if hasattr(self, attr) and getattr(self, attr) is list_widget:
                ALL_COL_WIDGETS.append(list_widget)

        if list_widget in ALL_COL_WIDGETS:
            available = [str(c) for c in self.df.columns]
        else:
            available = [str(c) for c in self.df.select_dtypes(include=[np.number]).columns]

        # SAFETY: If the list_widget has no items yet (edge case), populate it now
        if list_widget.count() == 0 and available:
            list_widget.addItems(available)

        selected = [item.text() for item in list_widget.selectedItems()]

        dlg = VarSelectDialog(available, selected, title, self)
        if dlg.exec():
            new_selected = dlg.get_selected()
            new_selected_set = set(new_selected)

            # Ensure every variable chosen in the dialog exists as an item in the widget.
            # (Handles edge case where available changed between widget creation and now.)
            existing_texts = {list_widget.item(i).text() for i in range(list_widget.count())}
            for var in new_selected:
                if var not in existing_texts:
                    list_widget.addItem(var)
                    list_widget.item(list_widget.count() - 1).setHidden(False)

            list_widget.clearSelection()
            for i in range(list_widget.count()):
                it = list_widget.item(i)
                is_sel = it.text() in new_selected_set
                it.setSelected(is_sel)
                it.setHidden(False)   # keep all items visible

    def clear_drop_target(self, list_widget):
        """Clears selection in the list widget (used by each box's Clear button)."""
        list_widget.clearSelection()
        for i in range(list_widget.count()):
            list_widget.item(i).setHidden(False)   # keep all items visible

    def enable_drag_drop_target(self, list_widget, single=False):
        """
        Upgrades a plain QListWidget into a JASP-style drop target IN PLACE, without
        requiring the widget to be constructed as a DropListWidget subclass. This keeps
        every existing `self.xxx_vars.selectedItems()` read in every analysis function
        working untouched -- dropping a variable from the Available Variables bank simply
        selects the matching row in this list (or, if `single` is True, replaces the prior
        single selection -- the auto-swap behavior for one-slot boxes like a DV picker).
        """
        list_widget.setAcceptDrops(True)
        list_widget._psystat_single_drop = single

        def _drag_enter(event, w=list_widget):
            if event.mimeData().hasFormat(VAR_MIME):
                event.acceptProposedAction()
            else:
                event.ignore()

        def _drag_move(event, w=list_widget):
            if event.mimeData().hasFormat(VAR_MIME):
                event.acceptProposedAction()
            else:
                event.ignore()

        def _drop(event, w=list_widget):
            if not event.mimeData().hasFormat(VAR_MIME):
                event.ignore()
                return
            names = [n.strip() for n in bytes(event.mimeData().data(VAR_MIME)).decode("utf-8").split(",") if n.strip()]
            if not names:
                event.ignore()
                return
            if getattr(w, '_psystat_single_drop', False):
                # Auto-swap: the previously selected item goes back to looking empty
                # Only one slot allowed: deselect the previous item (keep visible).
                for i in range(w.count()):
                    prev = w.item(i)
                    if prev.isSelected():
                        prev.setSelected(False)
                        prev.setHidden(False)   # keep visible
                names = names[:1]
            matched = False
            unmatched = []
            for name in names:
                hit = False
                for i in range(w.count()):
                    it = w.item(i)
                    if it.text() == name:
                        it.setSelected(True)
                        it.setHidden(False)
                        matched = True
                        hit = True
                        break
                if not hit:
                    unmatched.append(name)
            event.acceptProposedAction()
            if unmatched:
                self.statusBar().showMessage(
                    f"⚠ '{', '.join(unmatched)}' not valid for this box (wrong type or already placed elsewhere).", 4000
                )
            if matched:
                self.statusBar().showMessage("✓ Variable added.", 3000)

        list_widget.dragEnterEvent = _drag_enter
        list_widget.dragMoveEvent = _drag_move
        list_widget.dropEvent = _drop
        list_widget.setToolTip("Use Pop-up Select to add variables, or drag directly from another field.")

    def enable_drag_drop_combo(self, combo):
        """
        Upgrades a plain QComboBox into a drag-and-drop target IN PLACE. Used for
        single-variable boxes (Dependent Variable, X-axis, etc). Dropping a variable
        on it sets currentText -- if a value was already selected, the drop silently
        SWAPS it out (the requested JASP auto-swap-back-to-bank behavior). Drops are
        only accepted if the dragged name is one of the combo's current choices, so a
        numeric-only DV box will correctly reject a categorical/text variable.
        """
        combo.setAcceptDrops(True)

        def _drag_enter(event, w=combo):
            if event.mimeData().hasFormat(VAR_MIME):
                event.acceptProposedAction()
            else:
                event.ignore()

        def _drag_move(event, w=combo):
            if event.mimeData().hasFormat(VAR_MIME):
                event.acceptProposedAction()
            else:
                event.ignore()

        def _drop(event, w=combo):
            if not event.mimeData().hasFormat(VAR_MIME):
                event.ignore()
                return
            names = [n.strip() for n in bytes(event.mimeData().data(VAR_MIME)).decode("utf-8").split(",") if n.strip()]
            if not names:
                event.ignore()
                return
            name = names[0]
            idx = w.findText(name)
            if idx >= 0:
                w.setCurrentIndex(idx)
                event.acceptProposedAction()
                self.statusBar().showMessage(f"✓ '{name}' set.", 3000)
            else:
                event.ignore()
                self.statusBar().showMessage(f"⚠ '{name}' not valid for this box (wrong type).", 4000)

        combo.dragEnterEvent = _drag_enter
        combo.dragMoveEvent = _drag_move
        combo.dropEvent = _drop
        combo.setToolTip("Drag a variable here to set it (replaces current selection).")

    def make_variable_bank(self, numeric_only=False, height=170):
        """
        Creates a compact 'Available Variables' source panel as its own QGroupBox.
        Kept for any caller that still wants a short, stacked bank block. For the
        standard tab layout, prefer build_bank_panel(), which returns a full-height
        panel meant to sit in its own dedicated left column (see create_split_module's
        `bank` parameter) rather than stacked above the input fields.
        """
        box = QGroupBox("📦 Available Variables")
        box.setObjectName("VarBankBox")
        v = QVBoxLayout(box)
        v.setSpacing(4)
        hint = QLabel("Drag a variable into a box on the right →")
        hint.setObjectName("InfoLabel")
        hint.setWordWrap(True)
        v.addWidget(hint)
        bank = VariableBank()
        bank.setMinimumHeight(height)
        bank._numeric_only = numeric_only
        v.addWidget(bank)
        if not hasattr(self, 'var_banks'):
            self.var_banks = []
        self.var_banks.append(bank)
        return box

    def build_bank_panel(self, numeric_only=False):
        """
        Creates the full-height 'Available Variables' panel used as the dedicated
        LEFT-most column of an analysis tab (Bank | Controls | Results), instead of
        being stacked above the controls. This is the standard, uniform pattern: call
        this once per tab and pass the result as create_split_module's `bank=`
        argument. The panel fills all available vertical space so the variable list
        is easy to scan and drag from, with a persistent search box and a clear
        explanation of how to use it (drag to a field on the right, or use the
        Pop-up Select button that remains on every field as a non-drag alternative).
        """
        panel = QWidget()
        panel.setObjectName("BankPanel")
        v = QVBoxLayout(panel)
        v.setContentsMargins(8, 8, 8, 8)
        v.setSpacing(6)

        title = QLabel("📦 Available Variables")
        title.setObjectName("BankTitle")
        v.addWidget(title)

        hint = QLabel("Use the Pop-up Select button on each field to choose variables.")
        hint.setObjectName("InfoLabel")
        hint.setWordWrap(True)
        v.addWidget(hint)

        search = QLineEdit()
        search.setPlaceholderText("🔍 Filter variables…")
        v.addWidget(search)

        bank = VariableBank()
        bank._numeric_only = numeric_only
        bank.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)

        def filter_bank(text):
            text = text.lower().strip()
            for i in range(bank.count()):
                item = bank.item(i)
                item.setHidden(text not in item.text().lower())
        search.textChanged.connect(filter_bank)

        v.addWidget(bank)
        if not hasattr(self, 'var_banks'):
            self.var_banks = []
        self.var_banks.append(bank)
        panel.setMinimumWidth(190)
        panel.setMaximumWidth(260)
        return panel

    def build_reference_panel(self, title, html_content):
        """
        Creates a left-column reference/legend panel matching the visual style of
        build_bank_panel(), for tabs that have no dataset variables to drag (e.g.
        Power Analysis, which works entirely from manually-entered numbers). Keeps
        the same Bank | Controls | Results three-pane visual rhythm used everywhere
        else in the app, but shows static reference content instead of an empty
        variable list, which would otherwise be confusing.
        """
        panel = QWidget()
        panel.setObjectName("BankPanel")
        v = QVBoxLayout(panel)
        v.setContentsMargins(10, 10, 10, 10)
        v.setSpacing(6)

        title_lbl = QLabel(title)
        title_lbl.setObjectName("BankTitle")
        title_lbl.setWordWrap(True)
        v.addWidget(title_lbl)

        content = QLabel(html_content)
        content.setObjectName("InfoLabel")
        content.setWordWrap(True)
        content.setTextFormat(Qt.TextFormat.RichText)
        content.setAlignment(Qt.AlignmentFlag.AlignTop)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(content)
        v.addWidget(scroll)

        panel.setMinimumWidth(190)
        panel.setMaximumWidth(260)
        return panel

    def setup_list_selection(self, layout, label_text, list_widget, dialog_title, single=False):
        lbl = QLabel(label_text)
        lbl.setStyleSheet("margin-top: 5px; margin-bottom: 0px;")
        lbl.setWordWrap(True)
        lbl.setMinimumWidth(10) # FLUID WRAP TRICK
        layout.addWidget(lbl)
        
        h = QHBoxLayout()
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(5)
        
        btn_adv = QPushButton("🔍 Pop-up Select")
        btn_adv.setObjectName("AdvBtn")
        btn_adv.clicked.connect(lambda: self.open_var_dialog(list_widget, dialog_title))
        
        btn_clr = QPushButton("Clear")
        btn_clr.setObjectName("ClearBtn")
        btn_clr.clicked.connect(lambda: self.clear_drop_target(list_widget))
        
        h.addWidget(btn_adv)
        h.addWidget(btn_clr)
        h.addStretch()
        
        layout.addLayout(h)
        layout.addWidget(list_widget)

        hint = QLabel("Use Pop-up Select above, or drag a variable from another drop field.")
        hint.setObjectName("DropHint")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        # Make this box a native drag-and-drop target (JASP-style), in addition to
        # the existing Pop-up Select / Clear buttons which remain fully functional.
        self.enable_drag_drop_target(list_widget, single=single)
        list_widget.setAccessibleName(re.sub(r"<[^>]+>", " ", label_text).strip(" :"))

    def create_split_module(self, controls_widget, bank=None):
        module_tab = QWidget()
        layout = QVBoxLayout(module_tab)
        layout.setContentsMargins(0, 0, 0, 0)
        
        splitter = QSplitter(Qt.Orientation.Horizontal)

        bank_pane_present = bank is not None
        if bank_pane_present:
            splitter.addWidget(bank)
            # FIX: Hide the bank panel entirely — it duplicated the Pop-up Select
            # buttons already in every control panel (user request). The bank widget
            # stays alive so update_global_dropdowns() can still populate it, but
            # it is rendered at zero width and invisible.
            bank.setVisible(False)
            bank.setMaximumWidth(0)
        
        # ── Controls panel: fully responsive resize ──────────────────────────
        # The key insight: Qt refuses to drag a splitter pane below the child
        # widget's minimumSizeHint, which for a panel full of QGroupBoxes and
        # QListWidgets is typically 350-400 px. We must set explicit minimum
        # widths of 1 px on BOTH the controls_widget AND the scroll area so
        # the QSplitter handle can move freely all the way to the left edge.
        # setWidgetResizable(True) then re-lays out the inner widget at whatever
        # width the scroll area actually occupies, so text wraps instead of clips.

        controls_widget.setSizePolicy(
            QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        controls_widget.setMinimumWidth(1)   # ← lets splitter squash it to any width

        # Every QLabel: word-wrap + fluid minimum so text reflows when narrow
        for _lbl in controls_widget.findChildren(QLabel):
            _lbl.setWordWrap(True)
            _lbl.setMinimumWidth(1)

        for _btn in controls_widget.findChildren(QAbstractButton):            # text that a narrow panel cuts off
            if isinstance(_btn, (QCheckBox, QRadioButton)) and not _btn.toolTip():
                _btn.setToolTip(_btn.text())

        # Every QGroupBox: expanding width, maximum height (no vertical wastage)
        for _gb in controls_widget.findChildren(QGroupBox):
            _gb.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
            _gb.setMinimumWidth(1)

        # Every QFormLayout
        for _fl in controls_widget.findChildren(QFormLayout):
            _fl.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)       # labels above fields: neither is cut off
            for _row in range(_fl.rowCount()):                                 # a short label stays on one line
                _item = _fl.itemAt(_row, QFormLayout.ItemRole.LabelRole)
                _lbl = _item.widget() if _item else None
                if isinstance(_lbl, QLabel) and _lbl.fontMetrics().horizontalAdvance(_lbl.text()) < 260:
                    _lbl.setWordWrap(False)
            _fl.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
            _fl.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)

        # Every QListWidget / QComboBox / QSpinBox: expand to fill, no fixed floor
        for _lw in controls_widget.findChildren(QListWidget):
            _lw.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
            _lw.setMinimumWidth(1)
        for _cb in controls_widget.findChildren(QComboBox):
            _cb.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
            _cb.setMinimumWidth(1)
        for _sb in controls_widget.findChildren(QAbstractSpinBox):
            _sb.setMinimumWidth(1)

        # Scroll area: setWidgetResizable drives layout recalculation at runtime;
        # HScrollBar off forces wrapping rather than overflow; minimum of 1 px
        # removes the last size floor that would block leftward dragging.
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(1)           # ← critical: no floor on the pane
        scroll.setWidget(controls_widget)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        splitter.addWidget(scroll)

        results_panel = QWidget()
        rp_layout = QVBoxLayout(results_panel)
        rp_layout.setContentsMargins(10, 10, 10, 10)

        toolbar = QHBoxLayout()
        toolbar.addStretch()
        btn_export = QPushButton("💾 Export to Word/HTML")
        btn_export.setStyleSheet("background-color: #334155; color: white;")
        toolbar.addWidget(btn_export)
        rp_layout.addLayout(toolbar)

        out_tabs = ResultTabs()
        out_tabs.setTabsClosable(True)

        def close_tab(index):
            if out_tabs.tabText(index) not in ["Interactive Builder", "Syntax Editor"]:
                out_tabs.removeTab(index)
        out_tabs.tabCloseRequested.connect(close_tab)

        rp_layout.addWidget(out_tabs)

        btn_export.clicked.connect(lambda: self._export_sections(self._result_sections(out_tabs)))

        splitter.addWidget(results_panel)

        # Stretch factors and collapsibility:
        # - The hidden bank pane (index 0 when present) stays at 0 px.
        # - The controls pane: stretchFactor=0 so it does NOT grow when the
        #   window widens (all extra space goes to results), but the user can
        #   drag the handle freely left or right.  setCollapsible=True lets
        #   them drag it all the way to zero (fully hidden left panel).
        # - The results pane: stretchFactor=1 absorbs all window resize.
        if bank_pane_present:
            splitter.setSizes([0, 340, 900])
            splitter.setStretchFactor(0, 0)   # bank: hidden, never grows
            splitter.setStretchFactor(1, 0)   # controls: user-sized, doesn't auto-grow
            splitter.setStretchFactor(2, 1)   # results: absorbs all extra space
            splitter.setCollapsible(0, True)
            splitter.setCollapsible(1, True)  # ← allow left panel to collapse fully
            splitter.setCollapsible(2, False)
        else:
            splitter.setSizes([340, 900])
            splitter.setStretchFactor(0, 0)
            splitter.setStretchFactor(1, 1)
            splitter.setCollapsible(0, True)
            splitter.setCollapsible(1, False)
        layout.addWidget(splitter)
        return module_tab, out_tabs

    def update_global_dropdowns(self):
        if self.df is None: return
        # No caching: always sync all widgets when called.
        # Caching previously caused combos and lists to stay empty on repeated loads.
        # Defence-in-depth: force str on all column names before passing to Qt widgets
        # (primary fix is in load_data, but this catches any other entry points)
        cols     = [str(c) for c in self.df.select_dtypes(include=[np.number]).columns]
        all_cols = [str(c) for c in self.df.columns]

        def sync_list(w, items):
            sel = {i.text() for i in w.selectedItems()}  # preserve existing selection
            w.clear(); w.addItems(items)
            for i in range(w.count()):
                it = w.item(i)
                is_sel = it.text() in sel
                it.setSelected(is_sel)
                it.setHidden(False)   # ALL items visible — users can see and select directly

        def sync_combo(w, items):
            cur = w.currentText()
            w.clear(); w.addItems([""] + items)
            if cur in items: w.setCurrentText(cur)

        list_widgets = []
        # Include med_ivs and med_covs BEFORE sync_list runs so they are populated
        for list_name in ['transform_vars', 'reverse_vars', 'item_cvi_vars', 'corr_vars', 'corr_covs',
                          'reg_block1', 'reg_block2', 'reg_block3', 'efa_vars', 'anova_dv', 'anova_covar',
                          'clus_vars', 'lca_vars', 'lgcm_vars', 'rm_vars', 'sna_vars',
                          'med_ivs', 'med_covs', 'mix_wide', 'mix_slopes']:
            if hasattr(self, list_name): list_widgets.append(getattr(self, list_name))
        for w in list_widgets: sync_list(w, cols)

        all_col_lists = []
        # bayes_dv/iv/covs/med added here: Bayesian analyses accept any variable type
        # (continuous, binary, ordinal) so all columns must be shown, not just numeric.
        for list_name in ['item_vars', 'anova_iv', 'catpca_vars', 'xtab_v1', 'xtab_v2', 'desc_list',
                          'bayes_dv', 'bayes_iv', 'bayes_covs', 'bayes_med', 'mix_fixed', 'imp_vars', 'imp_x']:
            if hasattr(self, list_name): all_col_lists.append(getattr(self, list_name))
        for w in all_col_lists: sync_list(w, all_cols)
            
        combo_num = []
        for combo_name in ['t_dv', 'reg_dv', 'inter_var1', 'inter_var2', 'viz_y', 'fore_y', 'viz_m', 'med_m', 'med_y', 'mix_y', 'imp_y']:
            if hasattr(self, combo_name): combo_num.append(getattr(self, combo_name))
        for w in combo_num: sync_combo(w, cols)
            
        combo_all = []
        for combo_name in ['dummy_var', 't_iv', 'sem_var_combo', 'recode_var_combo', 'viz_x', 'fore_t', 'dup_var_combo', 'remove_filter_var',
                           'cfa_group', 'mix_group']:
            if hasattr(self, combo_name): combo_all.append(getattr(self, combo_name))
        for w in combo_all: sync_combo(w, all_cols)

        # FIX: VariableBanks always show ALL columns (numeric + text).
        # Text columns (group labels, IDs, categories) were previously hidden from
        # numeric-only banks, making it impossible to drag grouping variables into
        # Compare Means, ANOVA, etc. Individual run_*() functions already enforce
        # type constraints at analysis time — the bank source should never filter.
        if hasattr(self, 'var_banks'):
            for bank in self.var_banks:
                bank.clear()
                bank.addItems([str(c) for c in all_cols])   # guard: ensure str col names
