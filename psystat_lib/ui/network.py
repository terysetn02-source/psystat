"""The Network module: settings, computation and results."""
from datetime import datetime

import numpy as np
import pandas as pd
from PyQt6.QtCore import QSize, Qt, QTimer
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QColorDialog, QComboBox, QDialog,
    QDoubleSpinBox, QFileDialog, QFormLayout, QFrame, QHBoxLayout, QLabel, QListWidget, QMessageBox, QPushButton,
    QScrollArea, QSizePolicy, QSpinBox, QVBoxLayout, QWidget)

from psystat_lib import libs
from psystat_lib.background import _cancellable
from psystat_lib.engines.network import (_sna_addrow, _SNA_ADJ_NAMES, _sna_boot_figure, _sna_boot_summary_html,
    _sna_bootstrap, _sna_community_color, _sna_compute_bridge, _sna_corr_matrix, _SNA_CORR_NAMES,
    _sna_detect_communities, _sna_draw_bridge_charts, _sna_draw_centrality_charts, _sna_estimate, _SNA_METHOD_NAMES,
    _SNA_METHOD_TIPS, _SNA_NEG_COLOR, _SNA_POS_COLOR, _sna_text_color)
from psystat_lib.helpers import _chart_name
from psystat_lib.libs import (_lazy_load_nx, Figure, FigureCanvas, MATPLOTLIB_AVAILABLE, NavigationToolbar,
    NX_AVAILABLE)
from psystat_lib.ui.network_dialogs import _SNASubscaleDialog, _SNAWheelFilter
from psystat_lib.widgets import _make_err_tab, ResultView


class NetworkMixin:
    def init_sna_tab(self):
        # user-adjustable network appearance (persist for the session)
        self.sna_pos_color = _SNA_POS_COLOR
        self.sna_neg_color = _SNA_NEG_COLOR
        self.sna_subscales = {}        # variable -> subscale name
        self.sna_subscale_colors = {}  # subscale name -> #RRGGBB
        cw = QWidget()
        cl = QVBoxLayout(cw)
        cl.setAlignment(Qt.AlignmentFlag.AlignTop)
        
        if not NX_AVAILABLE: 
            lbl = QLabel("<b>Missing networkx module.</b><br><br>Network Analysis requires the external 'networkx' library.<br>Please install it via your terminal or command prompt by running:<br><br><code>pip install networkx</code>")
            lbl.setWordWrap(True)
            lbl.setMinimumWidth(10)
            lbl.setStyleSheet("font-size: 14px;")
            cl.addWidget(lbl)
            tab, self.sna_tabs = self.create_split_module(cw, bank=self.build_bank_panel(numeric_only=True))
            self.tabs.addWidget(tab); return

        self.add_info_box(cl, "<b>Psychometric Network Analysis (SNA):</b> Map out complex systems by examining how variables (nodes) connect to each other. Edges can be estimated with <b>EBICglasso</b> (recommended; Friedman et al., 2008; Foygel &amp; Drton, 2010; Epskamp &amp; Fried, 2018), significance-tested or unregularised partial correlations, or zero-order correlations. Rank-based correlations suit non-normal / ordinal data, and an optional bootstrap checks edge accuracy and centrality stability (Epskamp, Borsboom &amp; Fried, 2018). (Default: green = positive, red = negative; node and edge colours are adjustable below.)")

        self.sna_vars = QListWidget()
        self.sna_vars.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.sna_vars.setMinimumHeight(150)
        self.setup_list_selection(cl, "Select Variables for Network:", self.sna_vars, "Network Variables")

        form = QFormLayout()
        # Labels sit ABOVE their fields so long labels use the full panel width. (WrapLongRows squeezed them into a
        # narrow column where they wrapped to 3 lines and were clipped at the row height.)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        form.setProperty("wrap_all_rows", True)     # survives the global WrapLongRows pass in create_split_module
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setVerticalSpacing(6)
        self.sna_method = QComboBox()
        self.sna_method.addItems(_SNA_METHOD_NAMES)
        for _i, _tip in enumerate(_SNA_METHOD_TIPS):
            self.sna_method.setItemData(_i, _tip, Qt.ItemDataRole.ToolTipRole)
        self.sna_method.setToolTip(_SNA_METHOD_TIPS[0])
        _sna_addrow(form, "Estimation method:", self.sna_method)
        self.sna_corr_type = QComboBox()
        self.sna_corr_type.addItems(_SNA_CORR_NAMES)
        self.sna_corr_type.setToolTip("Use Spearman or Nonparanormal for skewed or ordinal (e.g. Likert) items.")
        _sna_addrow(form, "Correlation type:", self.sna_corr_type)
        self.sna_gamma = QDoubleSpinBox()
        self.sna_gamma.setRange(0.0, 1.0)
        self.sna_gamma.setDecimals(2)
        self.sna_gamma.setSingleStep(0.25)
        self.sna_gamma.setValue(0.5)
        self.sna_gamma.setToolTip("EBIC hyperparameter. 0.5 is the usual default; 0 favours sensitivity, larger values favour specificity (sparser networks).")
        _sna_addrow(form, "EBIC hyperparameter (\u03b3):", self.sna_gamma)
        self.sna_alpha = QDoubleSpinBox()
        self.sna_alpha.setRange(0.001, 0.50)
        self.sna_alpha.setDecimals(3)
        self.sna_alpha.setSingleStep(0.01)
        self.sna_alpha.setValue(0.05)
        _sna_addrow(form, "Significance level (\u03b1):", self.sna_alpha)
        self.sna_adjust = QComboBox()
        self.sna_adjust.addItems(_SNA_ADJ_NAMES)
        _sna_addrow(form, "Multiple-testing correction:", self.sna_adjust)

        self.sna_threshold = QDoubleSpinBox()
        self.sna_threshold.setRange(0.0, 1.0)
        self.sna_threshold.setValue(0.0)
        self.sna_threshold.setSingleStep(0.05)
        self.sna_threshold.setToolTip("Edges with a smaller absolute weight are hidden. Leave at 0 for EBICglasso and significance-tested networks.")
        _sna_addrow(form, "Minimum |edge weight| to display:", self.sna_threshold)

        self.sna_boot_check = QCheckBox("Bootstrap accuracy && stability analysis")
        self.sna_boot_check.setToolTip("Nonparametric bootstrap of edge weights and case-dropping bootstrap of centrality (CS-coefficient). "
                                       "Can take several minutes for many variables; you can cancel.")
        _sna_addrow(form, "", self.sna_boot_check)
        self.sna_boot_n = QSpinBox()
        self.sna_boot_n.setRange(20, 5000)
        self.sna_boot_n.setSingleStep(50)
        self.sna_boot_n.setValue(100)
        _sna_addrow(form, "Bootstrap samples:", self.sna_boot_n)
        self.sna_method.currentIndexChanged.connect(self._sna_method_changed)
        self._sna_method_changed(0)
        
        self.sna_layout = QComboBox()
        self.sna_layout.addItems(["Spring Layout (Fruchterman-Reingold)", "Circular Layout", "Kamada-Kawai Layout"])
        _sna_addrow(form, "Graph Layout:", self.sna_layout)

        # ---- Appearance: node colours / subscales / edges / labels ----
        self.sna_color_mode = QComboBox()
        self.sna_color_mode.addItems(["Auto - detected communities", "Custom - my own subscales"])
        _sna_addrow(form, "Node colours:", self.sna_color_mode)

        self.sna_btn_subscales = QPushButton("Define Subscales && Colours...")
        self.sna_btn_subscales.clicked.connect(self._sna_open_subscales)
        _sna_addrow(form, "", self.sna_btn_subscales)
        self.sna_subscale_label = QLabel("No subscales defined yet.")
        self.sna_subscale_label.setWordWrap(True)
        _sna_addrow(form, "", self.sna_subscale_label)

        self.sna_pos_btn = QPushButton()
        self.sna_pos_btn.clicked.connect(lambda: self._sna_pick_edge_color('pos'))
        _sna_addrow(form, "Positive edge colour:", self.sna_pos_btn)
        self.sna_neg_btn = QPushButton()
        self.sna_neg_btn.clicked.connect(lambda: self._sna_pick_edge_color('neg'))
        _sna_addrow(form, "Negative edge colour:", self.sna_neg_btn)
        self.sna_dashed_neg = QCheckBox("Draw negative edges dashed")
        self.sna_dashed_neg.setChecked(True)
        _sna_addrow(form, "", self.sna_dashed_neg)

        self.sna_label_size = QSpinBox()
        self.sna_label_size.setRange(6, 28)
        self.sna_label_size.setValue(11)
        _sna_addrow(form, "Node label font size:", self.sna_label_size)
        self.sna_label_color = QComboBox()
        self.sna_label_color.addItems(["Auto (best contrast)", "Black", "White"])
        _sna_addrow(form, "Node label colour:", self.sna_label_color)
        self.sna_node_scale = QSpinBox()
        self.sna_node_scale.setRange(30, 250)
        self.sna_node_scale.setSingleStep(10)
        self.sna_node_scale.setSuffix(" %")
        self.sna_node_scale.setValue(100)
        self.sna_node_scale.setToolTip("Scales node circles. Lower = smaller nodes. Nodes also auto-shrink slightly for large networks.")
        _sna_addrow(form, "Node size:", self.sna_node_scale)

        _btn_reset = QPushButton("Reset colours to default")
        _btn_reset.clicked.connect(self._sna_reset_colors)
        _sna_addrow(form, "", _btn_reset)
        self._sna_refresh_color_buttons()
        
        self.sna_show_extended = QCheckBox("Show Extended Analysis (Centrality Charts & Bridge Analysis)")
        self.sna_show_extended.setChecked(True)
        self.sna_show_extended.setToolTip(
            "When checked, also generates:\n"
            "• Centrality Charts — Strength, Betweenness, Closeness bar charts\n"
            "• Bridge Analysis — Bridge Strength and Bridge Betweenness charts"
        )
        _sna_addrow(form, "", self.sna_show_extended)
        self.sna_show_lasso_note = QCheckBox("Append regularisation & stability guidance note")
        self.sna_show_lasso_note.setChecked(True)
        self.sna_show_lasso_note.setToolTip(
            "Appends a methodological note about EBICglasso regularisation and\n"
            "bootstrap stability testing (bootnet) — recommended for publication."
        )
        _sna_addrow(form, "", self.sna_show_lasso_note)

        btn = QPushButton("▶ Run Network Analysis")
        self._btn_run_sna = btn
        btn.clicked.connect(self.run_sna)
        btn.setStyleSheet("margin-top: 15px;")
        form.addRow(btn)
        
        # Let every label use the full row width (otherwise word-wrapped labels collapse to a narrow column).
        for _r in range(form.rowCount()):
            _li = form.itemAt(_r, QFormLayout.ItemRole.LabelRole)
            _lw = _li.widget() if _li is not None else None
            if isinstance(_lw, QLabel):
                _lw.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        cl.addLayout(form)

        tab, self.sna_tabs = self.create_split_module(cw, bank=self.build_bank_panel(numeric_only=True))
        self.tabs.addWidget(tab)

    @staticmethod
    def _sna_swatch_style(color):
        return (f"background-color:{color}; color:{_sna_text_color(color)}; "
                f"border:1px solid #6B7280; padding:4px; font-weight:bold;")

    def _sna_refresh_color_buttons(self):
        for btn, col in ((self.sna_pos_btn, self.sna_pos_color), (self.sna_neg_btn, self.sna_neg_color)):
            btn.setText(col.upper())
            btn.setStyleSheet(self._sna_swatch_style(col))

    def _sna_pick_edge_color(self, which):
        cur = self.sna_pos_color if which == 'pos' else self.sna_neg_color
        col = QColorDialog.getColor(QColor(cur), self, "Choose edge colour")
        if col.isValid():
            if which == 'pos':
                self.sna_pos_color = col.name()
            else:
                self.sna_neg_color = col.name()
            self._sna_refresh_color_buttons()

    def _sna_reset_colors(self):
        self.sna_pos_color = _SNA_POS_COLOR
        self.sna_neg_color = _SNA_NEG_COLOR
        self.sna_subscale_colors = {}
        self._sna_refresh_color_buttons()
        self._sna_update_subscale_label()

    def _sna_current_variables(self):
        variables = [item.text() for item in self.sna_vars.selectedItems()]
        if not variables:
            variables = [self.sna_vars.item(i).text() for i in range(self.sna_vars.count())]
        return variables

    def _sna_update_subscale_label(self):
        names = []
        for v, g in self.sna_subscales.items():
            if g not in names:
                names.append(g)
        if names:
            self.sna_subscale_label.setText(
                f"{len(names)} subscale(s): " + ", ".join(names) +
                " (choose 'Custom' above to use them)")
        else:
            self.sna_subscale_label.setText("No subscales defined yet.")

    def _sna_open_subscales(self):
        variables = self._sna_current_variables()
        if not variables:
            QMessageBox.information(self, "No variables", "Load data first, then select the network variables.")
            return
        dlg = _SNASubscaleDialog(variables, self.sna_subscales, self.sna_subscale_colors, self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            assignment, colors = dlg.result_data()
            kept = {k: v for k, v in self.sna_subscales.items() if k not in variables}
            kept.update(assignment)
            self.sna_subscales = kept
            self.sna_subscale_colors.update(colors)
            self._sna_update_subscale_label()
            if assignment:
                self.sna_color_mode.setCurrentIndex(1)

    def _sna_method_changed(self, idx):
        """Enable only the options relevant to the chosen estimator and set a sensible default threshold."""
        self.sna_gamma.setEnabled(idx == 0)
        self.sna_alpha.setEnabled(idx == 1)
        self.sna_adjust.setEnabled(idx == 1)
        self.sna_threshold.setValue([0.0, 0.0, 0.15, 0.30][idx] if 0 <= idx < 4 else 0.0)

    def _sna_run_bootstrap(self, X, variables, method_idx, corr_idx, gamma, alpha, adj_idx, threshold,
                           base_lambda, W_main, timestamp):
        nboot = int(self.sna_boot_n.value())
        res = self._compute("Bootstrapping the network. This can take several minutes…", _sna_bootstrap,
                            X, method_idx, corr_idx, gamma, alpha, adj_idx, threshold, base_lambda, W_main,
                            nboot=nboot, progress=True)
        html_body = _sna_boot_summary_html(res, variables, W_main, method_idx)
        tv = ResultView()
        tv.setHtml(self.get_apa_css() + self.apa_banner() + html_body)
        self.sna_tabs.addTab(tv, f"Bootstrap Summary ({timestamp})")
        if MATPLOTLIB_AVAILABLE:
            fig = _sna_boot_figure(res, variables, W_main, self.is_dark_mode)
            self.sna_tabs.addTab(self.make_zoomable_chart(fig), f"Stability Plots ({timestamp})")

    def _make_network_widget(self, build, start_pos, fig_w, fig_h, n_nodes, allow_popup=True, fit_window=False):
        """Network plot container: matplotlib toolbar + zoom, Open-in-Window and Save-300-DPI buttons, and a
        scroll area (scroll bars, mouse wheel; Ctrl+wheel zooms) for networks with many variables."""
        canvas = build(fig_w, fig_h, start_pos)
        base_w, base_h = (560, 490) if (fit_window or n_nodes <= 12) else (int(fig_w * 100), int(fig_h * 100))
        zoom = {'z': 1.0}
        wrapper = QWidget()
        v = QVBoxLayout(wrapper)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)

        bar = QHBoxLayout()
        bar.setContentsMargins(0, 0, 0, 0)
        bar.setSpacing(4)
        canvas.setAccessibleName(_chart_name(canvas.figure))

        toolbar = NavigationToolbar(canvas, wrapper)
        toolbar.setIconSize(QSize(18, 18))
        toolbar.setMaximumHeight(32)
        bar.addWidget(toolbar, stretch=1)

        btn_css = ("QPushButton { background:#334155; color:white; border:none; padding:3px 9px; "
                   "font-size:12px; border-radius:4px; } QPushButton:hover { background:#1E293B; }")
        zoom_lbl = QLabel("100%")
        zoom_lbl.setMinimumWidth(40)
        zoom_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        btn_zo, btn_zi, btn_fit = QPushButton("\u2212"), QPushButton("+"), QPushButton("Fit")
        for b_, tip in ((btn_zo, "Zoom out (Ctrl + wheel)"), (btn_zi, "Zoom in (Ctrl + wheel)"),
                        (btn_fit, "Reset zoom")):
            b_.setStyleSheet(btn_css)
            b_.setMaximumHeight(28)
            b_.setToolTip(tip)
        btn_zo.setMaximumWidth(30)
        btn_zi.setMaximumWidth(30)
        for w_ in (btn_zo, zoom_lbl, btn_zi, btn_fit):
            bar.addWidget(w_)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(canvas)
        canvas.setMinimumSize(base_w, base_h)

        def set_zoom(z):
            z = max(0.4, min(3.5, z))
            zoom['z'] = z
            canvas.setMinimumSize(int(base_w * z), int(base_h * z))
            zoom_lbl.setText(f"{int(round(z * 100))}%")
        btn_zo.clicked.connect(lambda: set_zoom(zoom['z'] / 1.2))
        btn_zi.clicked.connect(lambda: set_zoom(zoom['z'] * 1.2))
        btn_fit.clicked.connect(lambda: set_zoom(1.0))
        wrapper._wheel_filter = _SNAWheelFilter(scroll, lambda f: set_zoom(zoom['z'] * f), wrapper)
        canvas.installEventFilter(wrapper._wheel_filter)

        if allow_popup:
            btn_pop = QPushButton("\u2922  Open in Window")
            btn_pop.setToolTip("Open the network in a separate, resizable window (nodes can still be dragged).")
            btn_pop.setStyleSheet(btn_css.replace('#334155', '#1A1A2E'))
            btn_pop.setMaximumHeight(28)
            btn_pop.clicked.connect(lambda: self._sna_open_network_window(build, canvas, fig_w, fig_h, n_nodes))
            bar.addWidget(btn_pop)

        btn_save = QPushButton("\U0001F4BE Save 300 DPI")
        btn_save.setToolTip("Save at 300 DPI (PNG / TIFF) or as vector (SVG / PDF) for journal submission.")
        btn_save.setStyleSheet(btn_css)
        btn_save.setMaximumHeight(28)

        def _save_300dpi():
            path, _flt = QFileDialog.getSaveFileName(
                wrapper, "Save Network Plot (300 DPI)", "network_plot.png",
                "PNG Image (*.png);;TIFF Image (*.tif *.tiff);;SVG Vector (*.svg);;PDF Document (*.pdf)")
            if not path:
                return
            try:
                ext = path.rsplit('.', 1)[-1].lower() if '.' in path else 'png'
                if ext not in ('png', 'tif', 'tiff', 'svg', 'pdf'):
                    path += '.png'
                    ext = 'png'
                fg = canvas.figure
                kw = dict(bbox_inches='tight', pad_inches=0.15, facecolor=fg.get_facecolor())
                if ext in ('svg', 'pdf'):
                    fg.savefig(path, **kw)
                else:
                    fg.savefig(path, dpi=300, **kw)
                self.statusBar().showMessage(
                    f"\u2713 Network plot saved ({'vector' if ext in ('svg', 'pdf') else '300 DPI'}): {path}", 5000)
            except Exception as e_save:
                QMessageBox.critical(wrapper, "Save Error", f"Could not save the figure:\n{e_save}")
        btn_save.clicked.connect(_save_300dpi)
        bar.addWidget(btn_save)

        bar_w = QWidget()
        bar_w.setLayout(bar)
        bar_w.setMaximumHeight(36)
        v.addWidget(bar_w)
        v.addWidget(scroll, stretch=1)
        wrapper.canvas = canvas
        return wrapper

    def _sna_open_network_window(self, build, canvas, fig_w, fig_h, n_nodes):
        """Open the network in its own window, starting from the node positions currently shown."""
        dlg = QDialog(self)
        dlg.setWindowFlag(Qt.WindowType.Window, True)
        dlg.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
        dlg.setWindowFlag(Qt.WindowType.WindowMinimizeButtonHint, True)
        dlg.setWindowTitle("Network Plot")
        dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        dlg.resize(1280, 900)
        lay = QVBoxLayout(dlg)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self._make_network_widget(build, canvas.get_positions(), fig_w, fig_h, n_nodes,
                                                allow_popup=False, fit_window=True))
        alive = []
        for d_ in getattr(self, '_sna_popups', []):      # drop windows that were closed (and deleted by Qt)
            try:
                if d_.isVisible():
                    alive.append(d_)
            except RuntimeError:
                pass
        self._sna_popups = alive + [dlg]
        dlg.show()

    @_cancellable
    def run_sna(self):
        self._lock_run_btn('_btn_run_sna', 'Running…')
        QTimer.singleShot(50, lambda: self._unlock_run_btn('_btn_run_sna', '▶ Run Network Analysis'))
        if not NX_AVAILABLE or self.df is None: return
        variables = [item.text() for item in self.sna_vars.selectedItems()]
        if not variables:
            variables = [self.sna_vars.item(i).text() for i in range(self.sna_vars.count())]
        if len(variables) < 2: return
        # Lazy-load networkx on first run (shows wait cursor during import)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            if not _lazy_load_nx():
                QApplication.restoreOverrideCursor()
                QMessageBox.critical(self, "Module Missing", "networkx could not be loaded.")
                return
        finally:
            QApplication.restoreOverrideCursor()

        try:
            data = self.df[variables].dropna()
            if len(data) < 10 or (self.sna_method.currentIndex() in (1, 2) and len(data) < len(variables) + 2):
                QMessageBox.warning(self, "Not enough data",
                    f"Only {len(data)} complete rows for {len(variables)} variables. "
                    f"Unregularised partial correlations need more rows than variables; EBICglasso needs at least 10 rows.")
                return
            
            # --- Calculating Gaussian Graphical Model (Partial Correlations) ---
            method_idx = self.sna_method.currentIndex()
            corr_idx = self.sna_corr_type.currentIndex()
            gamma = float(self.sna_gamma.value())
            sig_alpha = float(self.sna_alpha.value())
            adj_idx = self.sna_adjust.currentIndex()
            X = data.values.astype(float)
            n_obs, n_var = X.shape
            R = _sna_corr_matrix(X, corr_idx)
            if not np.all(np.isfinite(R)):
                QMessageBox.warning(self, "Invalid correlations",
                    "Some selected variables have zero variance or non-numeric values. "
                    "Remove constant variables and try again.")
                return

            # Partial correlations need the INVERSE of the correlation matrix. If one variable is a
            # linear combination of others (e.g. a total/sum/mean score selected together with its own
            # items) the matrix is singular: the inverse is numerically meaningless and the signs are random.
            is_singular = float(np.linalg.eigvalsh(R).min()) < 1e-8
            if is_singular and method_idx in (1, 2):
                dep = []
                for _i in range(n_var):
                    _oth = [_j for _j in range(n_var) if _j != _i]
                    _beta = np.linalg.lstsq(R[np.ix_(_oth, _oth)], R[_oth, _i], rcond=None)[0]
                    _r2 = float(R[_oth, _i] @ _beta)
                    if _r2 > 0.999:
                        dep.append(f"{variables[_i]} (R\u00b2 = {_r2:.4f})")
                QMessageBox.warning(self, "Variables are linearly dependent",
                    "Partial correlations cannot be computed: the correlation matrix is singular.\n\n"
                    "This usually means a total / sum / mean score was selected together with the items "
                    "it is made from (the total is perfectly predicted by its items).\n\n"
                    "Variables perfectly predicted by the others:\n  " + "\n  ".join(dep or ["(see correlation matrix)"]) +
                    "\n\nRemove the total score (or its items) and run again. To relate a total score to other "
                    "constructs, use a separate network that contains totals only.")
                return
            vif_vals = None if is_singular else np.diag(np.linalg.inv(R))      # VIF = 1 / (1 - R\u00b2)

            try:
                partial_corr, est_info = self._compute("Estimating the network…", _sna_estimate, X, method_idx, corr_idx, gamma, sig_alpha, adj_idx)
            except ImportError:
                QMessageBox.critical(self, "scikit-learn required",
                    "EBICglasso uses the graphical lasso from scikit-learn. Install it with:\n\n    pip install scikit-learn\n\n"
                    "or choose another estimation method.")
                return
            except Exception as e_est:
                QMessageBox.warning(self, "Network estimation failed", f"{type(e_est).__name__}: {e_est}")
                return

            corr_matrix = pd.DataFrame(partial_corr, index=data.columns, columns=data.columns)
            # -------------------------------------------------------------------
            
            threshold = self.sna_threshold.value()
            W_main = np.where(np.abs(partial_corr) >= threshold, partial_corr, 0.0)
            np.fill_diagonal(W_main, 0.0)

            G = libs.nx.Graph()
            for v in variables:
                G.add_node(v)

            for i in range(len(variables)):
                for j in range(i+1, len(variables)):
                    v1, v2 = variables[i], variables[j]
                    weight = corr_matrix.loc[v1, v2]
                    if weight != 0 and abs(weight) >= threshold:
                        G.add_edge(v1, v2, weight=float(weight), dist=1.0 / abs(float(weight)))
            
            timestamp = datetime.now().strftime("%H:%M:%S")
            
            out = self.get_apa_css() + self.apa_banner() + "<h2>Psychometric Network Statistics</h2>"
            _poss = n_var * (n_var - 1) // 2
            if method_idx == 0:
                method_short = f"EBICglasso network (\u03b3 = {gamma:g})"
                _mdesc = f"EBICglasso (\u03b3 = {gamma:g}; selected \u03bb = {est_info.get('lambda', float('nan')):.4f}, EBIC = {est_info.get('ebic', float('nan')):.1f})"
            elif method_idx == 1:
                method_short = "Partial correlation network (significant edges)"
                _mdesc = f"Partial correlations, edges retained if {_SNA_ADJ_NAMES[adj_idx]}-adjusted p &lt; {sig_alpha:g}"
            elif method_idx == 2:
                method_short = "Partial correlation network (unregularised)"
                _mdesc = "Unregularised partial correlations (threshold only)"
            else:
                method_short = "Correlation network"
                _mdesc = "Zero-order correlations (threshold only)"
            out += f"<p><b>Total Nodes (Variables):</b> {G.number_of_nodes()} | <b>Total Edges (Partial Corrs):</b> {G.number_of_edges()} | <b>Density:</b> {self.fmt(libs.nx.density(G))}</p>"
            out += (f"<p><b>Estimator:</b> {_mdesc} | <b>Correlations:</b> {_SNA_CORR_NAMES[corr_idx]} | <b>n</b> = {n_obs} | "
                    f"<b>Edges present:</b> {G.number_of_edges()} of {_poss} possible ({100.0 * G.number_of_edges() / max(_poss, 1):.0f}%)</p>")
            if method_idx == 0 and is_singular:
                out += ("<p style='color:#B45309;'><b>Caution - linear dependence:</b> the selected variables are perfectly collinear "
                        "(e.g. a total score together with its own items). Regularisation can still fit a model, but edges involving the "
                        "composite are not interpretable. Remove the composite or its items.</p>")
            _hi_vif = [f"{v} (VIF = {x:.1f})" for v, x in zip(variables, (vif_vals if vif_vals is not None else [])) if x > 10]
            if _hi_vif:
                out += ("<p style='color:#B45309;'><b>Caution - multicollinearity:</b> "
                        + ", ".join(__import__('html').escape(s) for s in _hi_vif) +
                        ". Variables that are almost perfectly predicted by the others (typically a composite or "
                        "total score analysed together with its own items) make partial correlations unstable, "
                        "and the composite will show spurious negative links to its items. Consider removing it.</p>")
            member, communities, modularity_q = _sna_detect_communities(G, list(variables))
            custom_groups = (self.sna_color_mode.currentIndex() == 1)
            if custom_groups and not any(self.sna_subscales.get(n) for n in G.nodes()):
                QMessageBox.information(self, "No subscales defined",
                    "'Custom' node colours is selected but none of the plotted variables are assigned "
                    "to a subscale. Auto-detected communities are used instead.")
                custom_groups = False
            group_of, group_cols, group_order = {}, {}, []
            if custom_groups:
                for n in variables:
                    g = self.sna_subscales.get(n) or "Unassigned"
                    group_of[n] = g
                    if g not in group_order:
                        group_order.append(g)
                if "Unassigned" in group_order:
                    group_order.remove("Unassigned")
                    group_order.append("Unassigned")
                for gi, g in enumerate(group_order):
                    group_cols[g] = '#C8CDD3' if g == "Unassigned" else (self.sna_subscale_colors.get(g) or _sna_community_color(gi))
                out += (f"<p><b>Node groups:</b> {len([g for g in group_order if g != 'Unassigned'])} "
                        f"user-defined subscale(s)</p>")
            else:
                for ci, comm in enumerate(communities):
                    gname = f"Community {ci + 1}"
                    group_order.append(gname)
                    group_cols[gname] = _sna_community_color(ci)
                    for n in comm:
                        group_of[n] = gname
                if G.number_of_edges() > 0:
                    out += (f"<p><b>Communities detected:</b> {len(communities)} (greedy modularity, "
                            f"Q = {self.fmt(modularity_q)})</p>")
            group_sizes = {g: sum(1 for n in G.nodes() if group_of.get(n) == g) for g in group_order}
            
            deg = libs.nx.degree_centrality(G)
            bet = libs.nx.betweenness_centrality(G, weight='dist')
            try: clo = libs.nx.closeness_centrality(G, distance='dist')
            except Exception: clo = {n: np.nan for n in G.nodes()}
            ei = {node: sum(G[node][nb]['weight'] for nb in G[node]) for node in G.nodes()}   # expected influence (signed)
            
            strength = {}
            for node in G.nodes():
                strength[node] = sum(abs(G[node][neighbor]['weight']) for neighbor in G[node])
            
            out += "<table class='apa'><tr><th>Node (Variable)</th><th>Node Strength (Influence)</th><th>Expected Influence</th><th>Degree Centrality</th><th>Betweenness Centrality</th><th>Closeness Centrality</th><th>Subscale / Community</th></tr>"
            for node in G.nodes():
                _gname = group_of.get(node, '')
                _cc = group_cols.get(_gname, '#C8CDD3')
                out += f"<tr><td style='text-align:left;'><b>{node}</b></td><td>{self.fmt(strength[node])}</td><td>{self.fmt(ei[node])}</td><td>{self.fmt(deg[node])}</td><td>{self.fmt(bet[node])}</td><td>{self.fmt(clo[node])}</td><td><span style='color:{_cc};'>&#9632;</span> {__import__('html').escape(str(_gname))}</td></tr>"
            out += "</table><div class='interpret'><i>Note.</i> <b>Interpretation (Epskamp et al., 2012):</b><br>"
            out += "<b>Node Strength:</b> The sum of absolute correlation weights connected to a node. High strength means the item heavily influences the overall network.<br>"
            out += "<b>Degree:</b> Proportional to the number of direct connections.<br>"
            out += "<b>Expected Influence:</b> The sum of <i>signed</i> edge weights of a node (Robinaugh et al., 2016); unlike strength it respects the sign of the connections.<br>"
            out += "<b>Betweenness:</b> How often a variable acts as a bridge along the shortest path between other variables (path length = 1 / |edge weight|, as in qgraph). Identifies key gatekeepers.<br>"
            out += "<b>Closeness:</b> How close a node is to all other nodes (inverse weighted distance; higher means faster influence spread).</div>"
            _edges_sorted = sorted(G.edges(data=True), key=lambda e: -abs(e[2]['weight']))
            if _edges_sorted:
                _esc = __import__('html').escape
                _wlabel = "Correlation" if method_idx == 3 else "Partial correlation"
                out += f"<h3>Edge Weights</h3><table class='apa'><tr><th>Edge</th><th>{_wlabel}</th><th>Sign</th></tr>"
                for _u, _v, _d in _edges_sorted:
                    out += (f"<tr><td style='text-align:left;'>{_esc(str(_u))} \u2013 {_esc(str(_v))}</td>"
                            f"<td>{self.fmt(_d['weight'])}</td><td>{'positive' if _d['weight'] > 0 else 'negative'}</td></tr>")
                out += "</table>"
            
            tv = ResultView(); tv.setHtml(out)
            self.sna_tabs.addTab(tv, f"Network Metrics ({timestamp})")
            
            if MATPLOTLIB_AVAILABLE:
                _n_nodes = max(G.number_of_nodes(), 1)
                fig_w = float(min(26.0, max(8.0, 8.0 + 0.55 * (_n_nodes - 8))))
                fig_h = fig_w * 0.875
                layout_style = self.sna_layout.currentText()
                # Layout graph: always POSITIVE weights (layouts treat weight as attraction / distance, so the
                # signed partial correlations must not be used directly). Real edges use |weight|; every other
                # pair gets a faint pull so disconnected clusters / isolated nodes stay on the canvas.
                _HL = libs.nx.Graph()
                _HL.add_nodes_from(G.nodes())
                _nl = list(G.nodes())
                for _i in range(len(_nl)):
                    for _j in range(_i + 1, len(_nl)):
                        _w = abs(G[_nl[_i]][_nl[_j]]['weight']) if G.has_edge(_nl[_i], _nl[_j]) else 0.0
                        _w = max(_w, 0.03)
                        _HL.add_edge(_nl[_i], _nl[_j], weight=_w, dist=1.0 / _w)
                _spring_k = 1.6 / np.sqrt(max(G.number_of_nodes(), 1))
                if "Circular" in layout_style:
                    pos = libs.nx.circular_layout(G)
                elif "Kamada" in layout_style:
                    try:
                        pos = libs.nx.kamada_kawai_layout(_HL, weight='dist')    # strong link = short distance
                    except Exception:
                        pos = libs.nx.spring_layout(_HL, weight='weight', seed=42, k=_spring_k, iterations=200)
                else:
                    pos = libs.nx.spring_layout(_HL, weight='weight', seed=42, k=_spring_k, iterations=200)
                
                label_fs = int(self.sna_label_size.value())
                label_mode = self.sna_label_color.currentIndex()   # 0 auto, 1 black, 2 white
                pos_col, neg_col = self.sna_pos_color, self.sna_neg_color
                neg_dashed = self.sna_dashed_neg.isChecked()
                # node size grows with label length so names never spill out of the circle
                _scale = self.sna_node_scale.value() / 100.0
                _density = min(1.0, max(0.6, (10.0 / _n_nodes) ** 0.25))
                _max_str = max(strength.values()) if strength else 0.0
                node_diam = {}
                for _n in G.nodes():
                    _d = min(40.0, max(18.0, label_fs * 0.40 * len(str(_n)) + 8.0))
                    if _max_str > 0:
                        _d += 8.0 * strength.get(_n, 0) / _max_str     # strength grows the node a little
                    node_diam[_n] = _d * _density * _scale
                node_sizes = [node_diam[_n] ** 2 for _n in G.nodes()]
                node_list = list(G.nodes())
                node_cols = [group_cols.get(group_of.get(n), '#C8CDD3') for n in node_list]
                txt_default = 'white' if self.is_dark_mode else '#1E293B'
                edge_list = sorted(G.edges(data=True), key=lambda e: abs(e[2]['weight']))  # strong edges drawn last (on top)
                max_w = max([abs(e[2]['weight']) for e in edge_list], default=1.0) or 1.0
                has_pos = any(e[2]['weight'] > 0 for e in edge_list)
                has_neg = any(e[2]['weight'] < 0 for e in edge_list)

                from matplotlib.lines import Line2D
                from matplotlib.patches import Patch
                legend_handles = []
                if has_pos:
                    legend_handles.append(Line2D([0], [0], color=pos_col, lw=3, ls='-', label='Positive partial correlation'))
                if has_neg:
                    legend_handles.append(Line2D([0], [0], color=neg_col, lw=3, ls=('--' if neg_dashed else '-'), label='Negative partial correlation'))
                if edge_list:
                    legend_handles.append(Line2D([0], [0], color='#9CA3AF', lw=1, alpha=0.5, label='Thin / faint = weak'))
                    legend_handles.append(Line2D([0], [0], color='#9CA3AF', lw=6, alpha=0.95, label=f'Thick / bold = strong (max |r| = {max_w:.2f})'))
                if custom_groups or len(group_order) > 1:
                    for g in group_order:
                        legend_handles.append(Patch(facecolor=group_cols[g], edgecolor='#6B7280',
                                                    label=f'{g} ({group_sizes[g]})'))
                legend_cols = max(1, min(3, len(legend_handles)))
                legend_rows = -(-len(legend_handles) // legend_cols) if legend_handles else 0
                legend_bottom = 0.0 if not legend_handles else min(0.40, (0.05 + 0.045 * legend_rows) * 7.0 / fig_h)

                title_main = f"{method_short}  (min |weight| \u2265 {threshold:g}, n = {n_obs})"
                title_sub = "* Click and drag nodes to reposition"

                def _build_network_canvas(width_in, height_in, start_pos):
                    """Create a complete, independent network figure + canvas (used for the tab and the pop-out window)."""
                    fig = Figure(figsize=(width_in, height_in))
                    ax = fig.add_subplot(111)
                    pos = {k: np.array(v, dtype=float) for k, v in start_pos.items()}
                    art = {}

                    def apply_layout():
                        """All margins are defined in INCHES and converted to figure fractions, so the title,
                        plot and legend keep the same proportions at any window / figure size."""
                        W, H = fig.get_size_inches()
                        fs_main = max(10.0, min(15.0, 9.5 + 0.30 * W))
                        fs_sub = fs_main - 2.5
                        pad_top = 0.12 + 0.012 * H                             # gap above the title (scales with size)
                        h_main = fs_main * 1.35 / 72.0
                        h_sub = fs_sub * 1.35 / 72.0
                        top_in = pad_top + h_main + 0.04 + h_sub + 0.22        # title block + gap to the plot
                        for k_ in ('t1', 't2'):
                            if art.get(k_) is not None:
                                art[k_].remove()
                        art['t1'] = fig.text(0.5, 1 - pad_top / H, title_main, ha='center', va='top',
                                             fontsize=fs_main, fontweight='bold', color=txt_default)
                        art['t2'] = fig.text(0.5, 1 - (pad_top + h_main + 0.04) / H, title_sub, ha='center', va='top',
                                             fontsize=fs_sub, color='#9CA3AF')
                        for _old in list(fig.legends):
                            _old.remove()
                        bottom_in = 0.20
                        if legend_handles:
                            fs_leg = max(8.0, min(11.0, 7.5 + 0.2 * W))
                            ncol = max(1, min(4, len(legend_handles), int(W / 3.2)))
                            rows = -(-len(legend_handles) // ncol)
                            leg_h = rows * fs_leg * 1.7 / 72.0 + 0.25
                            leg = fig.legend(handles=legend_handles, loc='lower center', ncol=ncol, fontsize=fs_leg,
                                             frameon=True, bbox_to_anchor=(0.5, 0.12 / H), bbox_transform=fig.transFigure,
                                             facecolor='#1F2937' if self.is_dark_mode else 'white',
                                             edgecolor='#4B5563' if self.is_dark_mode else '#CBD5E1')
                            for t_ in leg.get_texts():
                                t_.set_color(txt_default)
                            bottom_in = 0.12 + leg_h + 0.20
                        side = 0.25
                        top = max(0.40, 1 - top_in / H)
                        bottom = min(0.55, bottom_in / H)
                        fig.subplots_adjust(left=side / W, right=1 - side / W, top=top, bottom=bottom)

                    def draw_network():
                        ax.clear()
                        if self.is_dark_mode:
                            fig.patch.set_facecolor('#1F2937')
                            ax.set_facecolor('#374151')
                        else:
                            fig.patch.set_facecolor('white')
                            ax.set_facecolor('white')

                        # Edges: colour = sign, linestyle = sign, width AND opacity = strength
                        for u, v, d in edge_list:
                            w = d['weight']
                            rel = min(abs(w) / max_w, 1.0)
                            c = pos_col if w > 0 else neg_col
                            s = 'solid' if (w > 0 or not neg_dashed) else 'dashed'
                            thick = 0.8 + 7.2 * rel
                            a_ = 0.35 + 0.60 * rel
                            ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], color=c, linewidth=thick,
                                    linestyle=s, alpha=a_, zorder=1, solid_capstyle='round')

                        # Nodes: colour = community / subscale
                        libs.nx.draw_networkx_nodes(G, pos, nodelist=node_list, ax=ax, node_color=node_cols, node_size=node_sizes,
                                               edgecolors='#F9FAFB' if self.is_dark_mode else '#1F2937', linewidths=1.5)
                        import matplotlib.patheffects as _pe
                        bg_txt = '#F9FAFB' if self.is_dark_mode else '#111827'
                        bg_halo = '#1F2937' if self.is_dark_mode else '#FFFFFF'
                        for n, col in zip(node_list, node_cols):
                            est_w = label_fs * 0.62 * len(str(n))
                            if est_w <= node_diam[n] * 1.1:
                                tc = '#000000' if label_mode == 1 else ('#FFFFFF' if label_mode == 2 else _sna_text_color(col))
                                halo = '#FFFFFF' if tc == '#000000' else '#000000'
                                ax.text(pos[n][0], pos[n][1], str(n), ha='center', va='center', fontsize=label_fs,
                                        fontweight='bold', color=tc, zorder=5,
                                        path_effects=[_pe.withStroke(linewidth=2.5, foreground=halo)])
                            else:
                                ax.annotate(str(n), xy=(pos[n][0], pos[n][1]), xytext=(0, -(node_diam[n] / 2.0 + 2)),
                                            textcoords='offset points', ha='center', va='top', fontsize=label_fs,
                                            fontweight='bold', color=bg_txt, zorder=5,
                                            path_effects=[_pe.withStroke(linewidth=2.5, foreground=bg_halo)])
                        ax.margins(0.15)
                        ax.axis('off')
                        apply_layout()

                    draw_network()
                    canvas = FigureCanvas(fig)
                    canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
                    canvas.dragging_node = None
                    canvas.get_positions = lambda: pos

                    def _toolbar_active():
                        tb = getattr(canvas, 'toolbar', None)
                        return bool(tb is not None and getattr(getattr(tb, 'mode', ''), 'value', getattr(tb, 'mode', '')))

                    def on_press(event):
                        if _toolbar_active() or event.button != 1:
                            return
                        if event.inaxes != ax or event.xdata is None or event.ydata is None:
                            return
                        min_dist, closest = float('inf'), None
                        for n, p in pos.items():
                            dist = np.hypot(p[0] - event.xdata, p[1] - event.ydata)
                            if dist < min_dist:
                                min_dist, closest = dist, n
                        if min_dist < 0.15:
                            canvas.dragging_node = closest

                    def on_motion(event):
                        if canvas.dragging_node is None or event.inaxes != ax or event.xdata is None:
                            return
                        pos[canvas.dragging_node] = np.array([event.xdata, event.ydata])
                        draw_network()
                        canvas.draw_idle()

                    def on_release(event):
                        canvas.dragging_node = None

                    def on_resize(event):
                        apply_layout()

                    canvas.mpl_connect('button_press_event', on_press)
                    canvas.mpl_connect('motion_notify_event', on_motion)
                    canvas.mpl_connect('button_release_event', on_release)
                    canvas.mpl_connect('resize_event', on_resize)
                    return canvas

                self.sna_tabs.addTab(
                    self._make_network_widget(_build_network_canvas, pos, fig_w, fig_h, _n_nodes),
                    f"Network Plot ({timestamp})")

                # ── EXTENDED ANALYSIS: Centrality Charts & Bridge Analysis ──
                if getattr(self, 'sna_show_extended', None) is not None and self.sna_show_extended.isChecked():
                    try:
                        centrality_widget = _sna_draw_centrality_charts(
                            G, strength, bet, clo, self.is_dark_mode, self.make_zoomable_chart
                        )
                        self.sna_tabs.addTab(centrality_widget, f"Centrality Charts ({timestamp})")
                    except Exception as e_cent:
                        self.sna_tabs.addTab(_make_err_tab(e_cent), "⚠ Centrality Error")

                    try:
                        bridge_s, bridge_b = _sna_compute_bridge(G, group_of)
                        bridge_widget = _sna_draw_bridge_charts(
                            G, bridge_s, bridge_b, self.is_dark_mode, self.make_zoomable_chart
                        )
                        self.sna_tabs.addTab(bridge_widget, f"Bridge Analysis ({timestamp})")
                    except Exception as e_bri:
                        self.sna_tabs.addTab(_make_err_tab(e_bri), "⚠ Bridge Error")

            if self.sna_boot_check.isChecked():
                try:
                    self._sna_run_bootstrap(X, list(variables), method_idx, corr_idx, gamma, sig_alpha, adj_idx,
                                            threshold, est_info.get('lambda'), W_main, timestamp)
                except Exception as e_boot:
                    QApplication.restoreOverrideCursor()
                    self.sna_tabs.addTab(_make_err_tab(e_boot), "\u26a0 Bootstrap Error")

            # Regularisation & stability guidance note (Fix 8)
            if getattr(self, 'sna_show_lasso_note', None) is not None and self.sna_show_lasso_note.isChecked():
                _note_html = self.get_apa_css() + self.apa_banner()
                _note_html += """
<h2>Methodological Guidance: Network Analysis Best Practices</h2>
<p><b>Implemented in this module:</b> EBICglasso (graphical lasso with extended BIC selection, &gamma; default 0.5),
significance-tested partial correlations (Bonferroni, Holm, Benjamini-Hochberg), unregularised partial correlations,
zero-order correlation networks; Pearson, Spearman and nonparanormal (rank-based normal scores) correlations;
expected influence; and bootstrap accuracy / stability analysis (CS-coefficient). Polychoric correlations are not
implemented here &mdash; for strongly ordinal data use the Spearman or nonparanormal option, or <i>qgraph::cor_auto</i> in R.</p>
<p><b>References.</b> Friedman, Hastie &amp; Tibshirani (2008), <i>Biostatistics</i>, 9, 432&ndash;441. Foygel &amp; Drton (2010),
<i>Advances in Neural Information Processing Systems</i>, 23, 604&ndash;612. Epskamp &amp; Fried (2018), <i>Psychological Methods</i>, 23, 617&ndash;634.
Epskamp, Borsboom &amp; Fried (2018), <i>Behavior Research Methods</i>, 50, 195&ndash;212. Liu, Lafferty &amp; Wasserman (2009),
<i>Journal of Machine Learning Research</i>, 10, 2295&ndash;2328. Robinaugh, Millner &amp; McNally (2016), <i>Journal of Abnormal Psychology</i>, 125, 747&ndash;757.
Benjamini &amp; Hochberg (1995), <i>JRSS B</i>, 57, 289&ndash;300. Holm (1979), <i>Scandinavian Journal of Statistics</i>, 6, 65&ndash;70.</p>
<div class='interpret'>
<h3>1. Regularisation (EBICglasso) — Recommended for Exploratory Networks</h3>
<p>PsyStat uses an <b>unregularised GGM</b> (full partial-correlation matrix). This is appropriate
for confirmatory analysis when the network structure is known. For <b>exploratory</b> psychometric
network research, the standard in published work is the
<b>EBIC graphical LASSO (EBICglasso)</b>, which shrinks small partial correlations to exactly
zero, producing a sparser and more replicable network. Unregularised networks may include
spurious edges, especially when N &lt; 200.</p>
<p><b>R code to replicate with regularisation:</b></p>
<pre style='background:#1E293B;color:#E2E8F0;padding:10px;border-radius:6px;font-size:12px;'>
library(qgraph)
cormat &lt;- cor(your_data, use="pairwise.complete.obs")
net &lt;- qgraph(cormat, graph="glasso", sampleSize=nrow(your_data), gamma=0.5)
centralityPlot(net)
</pre>
<h3>2. Bootstrap Stability Testing — Required Before Interpreting Centrality</h3>
<p>Centrality indices (strength, betweenness, closeness) are <b>unstable in small samples</b>.
Before interpreting or ranking nodes by centrality, run <b>bootnet</b> in R to obtain
95% confidence intervals and the Case-Stability (CS) coefficient (should be ≥ 0.25,
ideally ≥ 0.50; Epskamp et al., 2018).</p>
<pre style='background:#1E293B;color:#E2E8F0;padding:10px;border-radius:6px;font-size:12px;'>
library(bootnet)
net_boot &lt;- estimateNetwork(your_data, default="EBICglasso")
boot_res  &lt;- bootnet(net_boot, nBoots=1000, statistics=c("strength","betweenness","closeness"))
plot(boot_res, statistics="strength")        # CI plot
corStability(boot_res)                        # CS coefficients
</pre>
<h3>3. Community Detection</h3>
<p>PsyStat uses <b>greedy modularity maximisation</b> (Clauset et al., 2004) for community
detection. For psychometric networks, the <b>walktrap</b> algorithm (Pons &amp; Latapy, 2005)
via igraph is also widely used and may give different community assignments.</p>
<p><b>References:</b> Epskamp, S., Borsboom, D., &amp; Fried, E. I. (2018). <i>Behavior Research Methods</i>, 50, 195–212.</p>
</div>"""
                _note_tv = ResultView(); _note_tv.setHtml(_note_html)
                self.sna_tabs.addTab(_note_tv, "📋 Guidance Notes")

            self.sna_tabs.setCurrentIndex(self.sna_tabs.count() - 1)
        except Exception as e:
            self.sna_tabs.addTab(_make_err_tab(e), "⚠ Error")
