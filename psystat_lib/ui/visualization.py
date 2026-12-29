"""The Visualization module: settings, computation and results."""
from datetime import datetime

import numpy as np
import pandas as pd
import scipy.stats as stats
from PyQt6.QtCore import QSize, Qt, QTimer
from PyQt6.QtWidgets import (QCheckBox, QComboBox, QDialog, QFormLayout, QGroupBox, QHBoxLayout, QMessageBox,
    QPushButton, QSizePolicy, QSlider, QVBoxLayout, QWidget)

from psystat_lib.libs import Figure, FigureCanvas, MATPLOTLIB_AVAILABLE, NavigationToolbar
from psystat_lib.ui.menus import GLOBAL_WINDOWS
from psystat_lib.widgets import _make_err_tab, ResultView


class VisualizationMixin:
    def init_viz_tab(self):
        cw = QWidget()
        cl = QVBoxLayout(cw)
        cl.setAlignment(Qt.AlignmentFlag.AlignTop)
        
        self.add_info_box(cl, "<b>Data Visualization (Graph Builder):</b> Create robust diagnostic and interaction charts. Select your plot type and variables, and customize the aesthetics to match your preferences.")


        dg = QGroupBox("Data Selection")
        dg.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        form = QFormLayout(dg)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows) # Corrected Fluid Layout Fix
        form.setVerticalSpacing(5)
        
        self.viz_type = QComboBox()
        self.viz_type.addItems(["Histogram", "Scatterplot", "Bar Chart", "Line Plot", "Moderation Chart (Interaction)"])
        self.viz_x = QComboBox()
        self.viz_y = QComboBox()
        self.viz_m = QComboBox()
        self.viz_m.setEnabled(False)
        self.enable_drag_drop_combo(self.viz_x)
        self.enable_drag_drop_combo(self.viz_y)
        self.enable_drag_drop_combo(self.viz_m)
        
        self.viz_type.currentTextChanged.connect(lambda t: self.viz_m.setEnabled(t == "Moderation Chart (Interaction)"))
        
        form.addRow("Plot Type:", self.viz_type)
        form.addRow("X-Axis Variable:", self.viz_x)
        form.addRow("Y-Axis (Target Variable):", self.viz_y)
        form.addRow("Moderator (Z) Variable:", self.viz_m)
        cl.addWidget(dg)
        
        ag = QGroupBox("Aesthetics && Design")
        ag.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        aform = QFormLayout(ag)
        aform.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows) # Corrected Fluid Layout Fix
        aform.setVerticalSpacing(5)
        self.viz_palette = QComboBox()
        self.viz_palette.addItems(["Standard", "Pastel", "Seaborn", "Monochrome"])
        self.viz_grid = QCheckBox("Show Gridlines"); self.viz_grid.setChecked(True)
        self.viz_alpha = QSlider(Qt.Orientation.Horizontal)
        self.viz_alpha.setRange(20, 100); self.viz_alpha.setValue(70)
        
        aform.addRow("Color Palette:", self.viz_palette)
        aform.addRow("Gridlines:", self.viz_grid)
        aform.addRow("Transparency:", self.viz_alpha)
        cl.addWidget(ag)
        
        btn_row = QHBoxLayout()
        btn = QPushButton("▶ Generate Graph")
        self._btn_run_viz = btn
        btn.setStyleSheet("margin-top: 10px;")
        btn.clicked.connect(self.run_viz)
        btn_row.addWidget(btn)

        btn_zoom = QPushButton("↗ Pop Out Chart")
        btn_zoom.setStyleSheet("margin-top: 10px; background-color: #374151;")
        btn_zoom.setToolTip("Opens the current chart in a new, larger, resizable window with full zoom/pan/save controls.")
        btn_zoom.clicked.connect(self.pop_out_viz)
        btn_row.addWidget(btn_zoom)

        cl.addLayout(btn_row)
        cl.addStretch()
        
        tab, self.viz_tabs = self.create_split_module(cw, bank=self.build_bank_panel())
        self.tabs.addWidget(tab)

    def pop_out_viz(self):
        """
        Opens the currently displayed chart in a standalone, resizable window with
        matplotlib's full navigation toolbar (pan, zoom-rectangle, home, save).
        Works by finding the FigureCanvasQTAgg inside the current result tab's
        zoomable-chart wrapper, then creating a fresh QDialog that displays the
        same underlying matplotlib Figure at a much larger size.
        """
        if not MATPLOTLIB_AVAILABLE:
            return

        current_widget = self.viz_tabs.currentWidget()
        if current_widget is None:
            QMessageBox.information(self, "No Chart", "Generate a chart first, then click Pop Out.")
            return

        # The zoomable chart wrapper is: QWidget → [NavigationToolbar, FigureCanvasQTAgg]
        # Walk the child widgets to find the canvas.
        canvas_widget = None
        for child in current_widget.findChildren(FigureCanvas):
            canvas_widget = child
            break

        if canvas_widget is None:
            QMessageBox.information(self, "No Chart", "The current tab doesn't contain a zoomable matplotlib chart.")
            return

        fig = canvas_widget.figure

        dlg = QDialog(self)
        dlg.setWindowTitle("Chart — Zoomed View")
        dlg.setWindowFlags(dlg.windowFlags() | Qt.WindowType.WindowMaximizeButtonHint)
        dlg.resize(900, 650)
        dlg.setSizeGripEnabled(True)

        layout = QVBoxLayout(dlg)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(2)

        # Fresh canvas for the pop-out — same figure object, new canvas instance.
        # This is safe because FigureCanvasQTAgg stores a reference to the Figure,
        # not a copy; drawing calls on this canvas render the same figure.
        new_canvas = FigureCanvas(fig)
        new_canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        new_canvas.updateGeometry()

        toolbar = NavigationToolbar(new_canvas, dlg)
        toolbar.setIconSize(QSize(20, 20))

        layout.addWidget(toolbar)
        layout.addWidget(new_canvas)

        dlg.show()
        new_canvas.draw()

        # Keep the dialog alive by adding it to the global windows list used elsewhere
        GLOBAL_WINDOWS.add(dlg)
        dlg.finished.connect(lambda: GLOBAL_WINDOWS.remove(dlg) if dlg in GLOBAL_WINDOWS else None)

    def run_viz(self):
        self._lock_run_btn('_btn_run_viz', 'Running…')
        QTimer.singleShot(50, lambda: self._unlock_run_btn('_btn_run_viz', '▶ Generate Graph'))
        if not MATPLOTLIB_AVAILABLE or self.df is None: return
        ptype = self.viz_type.currentText()
        x_var = self.viz_x.currentText()
        y_var = self.viz_y.currentText()
        m_var = self.viz_m.currentText()
        if not x_var: return
        
        try:
            fig = Figure(figsize=(7,5))
            ax = fig.add_subplot(111)
            
            alpha_val = self.viz_alpha.value() / 100.0
            palette_name = self.viz_palette.currentText()
            
            if palette_name == "Standard": colors = ['#334155', '#2196A6', '#E07B3A', '#B85450', '#7B6FA0']
            elif palette_name == "Pastel": colors = ['#A78BFA', '#34D399', '#FBBF24', '#F87171', '#60A5FA']
            elif palette_name == "Seaborn": colors = ['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B2']
            else: colors = ['#374151', '#6B7280', '#9CA3AF', '#D1D5DB', '#F3F4F6']

            if self.is_dark_mode:
                fig.patch.set_facecolor('#1F2937'); ax.set_facecolor('#374151')
                ax.xaxis.label.set_color('white'); ax.yaxis.label.set_color('white')
                ax.title.set_color('white'); ax.tick_params(colors='white')
                main_color = colors[0] if palette_name != "Monochrome" else '#CBD5E1'
            else:
                main_color = colors[0]

            if self.viz_grid.isChecked():
                ax.grid(True, linestyle='--', alpha=0.5, color='#9CA3AF' if not self.is_dark_mode else '#4B5563')

            if ptype == "Histogram":
                data = self.df[x_var].dropna()
                ax.hist(data, bins=20, color=main_color, edgecolor='black', alpha=alpha_val)
                ax.set_xlabel(x_var); ax.set_ylabel("Frequency")
                
            elif ptype == "Scatterplot":
                if not y_var: return
                data = self.df[[x_var, y_var]].dropna()
                ax.scatter(data[x_var], data[y_var], color=main_color, alpha=alpha_val)
                self.plot_smooth_fit(ax, data[x_var], data[y_var], '#B85450')
                ax.set_xlabel(x_var); ax.set_ylabel(y_var)
                
            elif ptype == "Bar Chart":
                data = self.df[x_var].value_counts()
                ax.bar(data.index.astype(str), data.values, color=main_color, edgecolor='black', alpha=alpha_val)
                ax.set_xlabel(x_var); ax.set_ylabel("Count")
                
            elif ptype == "Line Plot":
                if not y_var: return
                data = self.df[[x_var, y_var]].dropna()
                if pd.api.types.is_numeric_dtype(data[x_var]):
                    data = data.sort_values(x_var, kind='stable')     # a line must run left to right (row order would zig-zag back and forth)
                ax.plot(data[x_var], data[y_var], color=main_color, marker='o', alpha=alpha_val)
                ax.set_xlabel(x_var); ax.set_ylabel(y_var)
                
            elif ptype == "Moderation Chart (Interaction)":
                if not y_var or not m_var:
                    raise ValueError("Moderation Charts require X, Y, and a Moderator (Z) variable.")
                data = self.df[[x_var, y_var, m_var]].dropna()
                _cont_mod = (pd.api.types.is_numeric_dtype(data[m_var]) and data[m_var].nunique() > 5
                             and pd.api.types.is_numeric_dtype(data[x_var]))
                if _cont_mod:
                    # Model-based simple-slopes plot: y = b0 + b1 x + b2 m + b3 x*m, lines at M - 1SD, M, M + 1SD (Aiken & West, 1991)
                    import statsmodels.api as _sm
                    xv, yv, mv = (data[c].astype(float).to_numpy() for c in (x_var, y_var, m_var))
                    Xd = np.column_stack([np.ones(len(xv)), xv, mv, xv * mv])
                    fitm = _sm.OLS(yv, Xd).fit()
                    beta, V, dfr = fitm.params, np.asarray(fitm.cov_params()), fitm.df_resid
                    tcrit = stats.t.ppf(0.975, dfr)
                    ax.scatter(xv, yv, color='#9CA3AF', alpha=min(alpha_val, 0.5), s=14, zorder=1)
                    xl = np.linspace(xv.min(), xv.max(), 100)
                    _p_int = float(fitm.pvalues[3])
                    for i, (lab, mval) in enumerate([("-1 SD", mv.mean() - mv.std(ddof=1)), ("Mean", mv.mean()), ("+1 SD", mv.mean() + mv.std(ddof=1))]):
                        c = colors[i % len(colors)]
                        X0 = np.column_stack([np.ones_like(xl), xl, np.full_like(xl, mval), xl * mval])
                        yl = X0 @ beta
                        se = np.sqrt(np.einsum('ij,jk,ik->i', X0, V, X0))
                        ss = beta[1] + beta[3] * mval
                        sse = float(np.sqrt(V[1, 1] + 2 * mval * V[1, 3] + mval ** 2 * V[3, 3]))
                        ps = 2 * stats.t.sf(abs(ss / sse), dfr)
                        ax.plot(xl, yl, color=c, linewidth=2.5, label=f"{m_var} {lab}: slope = {ss:.2f} ({'p < .001' if ps < .001 else 'p = ' + f'{ps:.3f}'.lstrip('0')})", zorder=3)
                        ax.fill_between(xl, yl - tcrit * se, yl + tcrit * se, color=c, alpha=0.15, zorder=2)
                    ax.text(0.02, 0.02, f"Interaction (x\u00d7m): b = {beta[3]:.3f}, " + ("p < .001" if _p_int < .001 else "p = " + f"{_p_int:.3f}".lstrip('0')),
                            transform=ax.transAxes, fontsize=9, color='white' if self.is_dark_mode else 'black',
                            bbox=dict(boxstyle='round', facecolor='#374151' if self.is_dark_mode else 'white', alpha=0.8))
                else:
                    data['Mod_Cat'] = data[m_var].astype(str)
                    x_is_numeric = pd.api.types.is_numeric_dtype(data[x_var])
                    if not x_is_numeric:
                        data['X_Numeric'] = data[x_var].astype('category').cat.codes
                        plot_x = 'X_Numeric'
                        _lv = list(data[x_var].astype('category').cat.categories)
                        ax.set_xticks(range(len(_lv)))
                        ax.set_xticklabels(_lv)
                    else:
                        plot_x = x_var
                    for i, cat in enumerate(sorted(data['Mod_Cat'].unique())):
                        subset = data[data['Mod_Cat'] == cat]
                        c = colors[i % len(colors)]
                        ax.scatter(subset[plot_x], subset[y_var], label=f"{m_var}: {cat}", color=c, alpha=alpha_val)
                        if len(subset) > 2:
                            self.plot_smooth_fit(ax, subset[plot_x], subset[y_var], c)

                ax.set_xlabel(x_var); ax.set_ylabel(y_var)
                ax.legend(facecolor='#374151' if self.is_dark_mode else 'white', labelcolor='white' if self.is_dark_mode else 'black')

            title_str = f"{ptype} of {x_var}"
            if y_var and ptype not in ["Histogram", "Bar Chart"]: title_str += f" and {y_var}"
            if ptype == "Moderation Chart (Interaction)": title_str += f" moderated by {m_var}"
            import textwrap as _tw
            if ptype == "Moderation Chart (Interaction)":
                title_str = f"Moderation Chart: {x_var} \u2192 {y_var}\nmoderated by {m_var}"      # explicit two-line title
            elif len(title_str) > 55:
                title_str = "\n".join(_tw.wrap(title_str, 55))
            ax.set_title(title_str, fontweight='bold', pad=10)

            fig.tight_layout(pad=1.5)
            chart = self.make_zoomable_chart(fig)
            timestamp = datetime.now().strftime("%H:%M:%S")
            self.viz_tabs.addTab(chart, f"Graph ({timestamp})")
            self.viz_tabs.setCurrentIndex(self.viz_tabs.count() - 1)

            # ── Interpretation panel for visualization ────────────────────────
            interp_map = {
                "Histogram": (
                    "A histogram displays the frequency distribution of a single continuous variable. "
                    "The x-axis shows value ranges (bins) and the y-axis shows the count or density of observations in each bin. "
                    "<b>What to look for:</b> Approximately bell-shaped curves suggest normality. "
                    "Strong skewness (tail extends to the right = positive; left = negative) may violate normality assumptions. "
                    "Bimodal distributions (two peaks) may suggest the sample contains two distinct subgroups."
                ),
                "Box Plot": (
                    "A box plot (box-and-whisker plot) summarises the distribution of a variable. "
                    "The box spans the interquartile range (IQR = Q3 − Q1, the middle 50% of data). "
                    "The horizontal line inside the box is the <b>median</b>. "
                    "Whiskers extend to 1.5 × IQR beyond the box edges. Points beyond the whiskers are potential <b>outliers</b>. "
                    "<b>What to look for:</b> Asymmetric boxes indicate skewness. Widely spaced boxes across groups suggest group differences. "
                    "Many outlier points may warrant investigation before parametric testing."
                ),
                "Scatter Plot": (
                    "A scatter plot displays the relationship between two continuous variables. Each dot is one observation. "
                    "<b>What to look for:</b> A linear trend (upward = positive correlation; downward = negative) supports a Pearson correlation. "
                    "Curved patterns suggest a non-linear relationship. Clusters may indicate subgroup differences. "
                    "Isolated points far from the main cloud are potential influential outliers (verify with Cook's Distance in regression)."
                ),
                "Bar Chart": (
                    "A bar chart displays the mean (or count) of a variable across categories. "
                    "Error bars (if shown) represent ±1 SE or 95% confidence intervals. "
                    "<b>What to look for:</b> Non-overlapping confidence intervals across bars suggest group means differ significantly. "
                    "Overlapping error bars do not guarantee non-significance — run a formal test (t-test, ANOVA) to confirm."
                ),
                "Violin Plot": (
                    "A violin plot combines a box plot with a kernel density estimate, showing the full distribution shape for each group. "
                    "Wider sections indicate more observations at that value. The inner box shows the IQR and median. "
                    "<b>What to look for:</b> Differently shaped violins across groups suggest distributional differences beyond the mean. "
                    "Bimodal shapes within a group may indicate hidden subgroups."
                ),
                "Raincloud Plot": (
                    "A raincloud plot combines raw data points (the 'rain'), a violin/density estimate (the 'cloud'), "
                    "and a box plot summary. This is the most transparent visualization recommended by APA for group comparisons "
                    "(Allen et al., 2019). "
                    "<b>What to look for:</b> The raw points reveal sample size and outliers. "
                    "The density shape shows distributional form. The box summarises central tendency and spread."
                ),
                "Line Chart": (
                    "A line chart connects data points in sequence (typically over time or ordered conditions). "
                    "<b>What to look for:</b> Upward/downward trends over time suggest growth or decline. "
                    "Sharp discontinuities may indicate events or interventions. "
                    "Parallel lines for different groups suggest no interaction; non-parallel (crossing) lines suggest a Group × Time interaction."
                ),
                "Correlation Heatmap": (
                    "A correlation heatmap displays the matrix of pairwise Pearson (or Spearman) correlations between variables. "
                    "Colour intensity represents correlation strength; red/warm = positive, blue/cool = negative. "
                    "<b>Interpretation guidelines (Cohen, 1988):</b> |r| = .10 = small, .30 = medium, .50 = large. "
                    "<b>What to look for:</b> Clusters of highly correlated variables may indicate a common latent factor (relevant for EFA/PCA). "
                    "Very high correlations (|r| > .85) between predictors in regression may indicate multicollinearity."
                ),
                "Moderation Chart (Interaction)": (
                    "A moderation (interaction) chart plots the relationship between X and Y at different levels of a moderator (M). "
                    "Lines represent the conditional effect of X on Y for each level of M (typically: −1 SD, mean, +1 SD). "
                    "<b>What to look for:</b> Non-parallel (fan-shaped or crossing) lines indicate a significant X × M interaction — "
                    "the effect of X on Y depends on the level of M. Parallel lines suggest no meaningful moderation."
                ),
            }
            guide_text = interp_map.get(ptype,
                f"This {ptype} visualises the distribution or relationship of the selected variables. "
                "Use the chart to inspect patterns, outliers, and distributional assumptions before running inferential tests. "
                "Click 'Save 300 DPI' to export a publication-ready figure.")
            interp_html = (
                self.get_apa_css() + self.apa_banner() +
                f"<h2>How to Read This Chart — {ptype}</h2>"
                f"<div class='interpret' style='font-size:14px;line-height:1.8;'>{guide_text}</div>"
                "<br>"
                "<div class='interpret'><i>Note.</i> <b>Publication tips:</b> "
                "Click <b>Save 300 DPI</b> to export the figure at journal-standard resolution (300 DPI PNG or TIFF). "
                "For APA 7th edition: figures should have a brief title above (<i>Figure N. Description.</i>) "
                "and a legend below if colours encode group membership. "
                "Avoid unnecessary gridlines, 3D effects, and chartjunk (Tufte, 2001).</div>"
            )
            tv_interp = ResultView(); tv_interp.setHtml(interp_html)
            self.viz_tabs.addTab(tv_interp, f"Chart Guide ({timestamp})")
        except Exception as e:
            self.viz_tabs.addTab(_make_err_tab(e), "⚠ Error")
