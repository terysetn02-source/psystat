"""Chart containers and charts used by several modules."""
import numpy as np
import pandas as pd
import scipy.stats as stats
from PyQt6.QtCore import QSize
from PyQt6.QtWidgets import (QDialog, QFileDialog, QHBoxLayout, QLabel, QMessageBox, QPushButton, QSizePolicy,
    QVBoxLayout, QWidget)

from psystat_lib.helpers import _chart_name
from psystat_lib.libs import Figure, FigureCanvas, MATPLOTLIB_AVAILABLE, NavigationToolbar


class ChartsMixin:
    def plot_smooth_fit(self, ax, x, y, color):
        """Helper to plot smoothed lines with 95% Confidence Intervals."""
        if len(x) < 3 or x.std() == 0: return
        
        mask = ~np.isnan(x) & ~np.isnan(y)
        x_cl = x[mask].values if isinstance(x, pd.Series) else x[mask]
        y_cl = y[mask].values if isinstance(y, pd.Series) else y[mask]
        
        m, b = np.polyfit(x_cl, y_cl, 1)
        x_line = np.linspace(x_cl.min(), x_cl.max(), 100)
        y_line = m * x_line + b
        
        n = len(x_cl)
        if n > 2:
            t_val = stats.t.ppf(1 - 0.05/2, n - 2)
            resid = y_cl - (m * x_cl + b)
            s_err = np.sqrt(np.sum(resid**2) / (n - 2))
            mean_x = np.mean(x_cl)
            sum_sq_x = np.sum((x_cl - mean_x)**2)
            
            ci = t_val * s_err * np.sqrt(1/n + (x_line - mean_x)**2 / sum_sq_x)
            
            ax.plot(x_line, y_line, color=color, linewidth=2.5)
            ax.fill_between(x_line, y_line - ci, y_line + ci, color=color, alpha=0.2)

    def build_residual_normality_plots(self, residuals):
        """
        SPSS-style residual normality diagnostics: a Normal P-P Plot (observed vs.
        expected cumulative probability of the standardized residuals) side-by-side
        with a Normal Q-Q Plot (theoretical vs. sample quantiles). Both carry a 45°
        reference line so departure from normality can be eyeballed directly, exactly
        like SPSS's "Normal P-P Plot of Regression Standardized Residual". The
        Shapiro-Wilk result is annotated on the figure so the numeric test and the
        visual check are read together rather than in isolation.
        """
        if not MATPLOTLIB_AVAILABLE:
            return None
        res = np.asarray(residuals, dtype=float)
        res = res[~np.isnan(res)]
        if len(res) < 3:
            return None
        std_res = (res - res.mean()) / res.std(ddof=1)

        is_dark = self.is_dark_mode
        text_c = 'white' if is_dark else 'black'
        point_c = '#334155' if is_dark else '#334155'
        line_c = '#B85450'

        fig = Figure(figsize=(10, 4.6))
        ax1 = fig.add_subplot(121)
        ax2 = fig.add_subplot(122)
        if is_dark:
            fig.patch.set_facecolor('#1F2937')
            ax1.set_facecolor('#1F2937'); ax2.set_facecolor('#1F2937')

        # --- Normal P-P Plot ---
        sorted_res = np.sort(std_res)
        n_obs = len(sorted_res)
        observed_cp = (np.arange(1, n_obs + 1) - 0.5) / n_obs
        expected_cp = stats.norm.cdf(sorted_res)
        ax1.scatter(expected_cp, observed_cp, s=14, color=point_c, alpha=0.7, edgecolors='none')
        ax1.plot([0, 1], [0, 1], color=line_c, linewidth=1.6)
        ax1.set_xlabel("Expected Cumulative Probability", color=text_c)
        ax1.set_ylabel("Observed Cumulative Probability", color=text_c)
        ax1.set_title("Normal P-P Plot of\nRegression Standardized Residual", fontsize=10.5, fontweight='bold', color=text_c)
        ax1.set_xlim(-0.02, 1.02); ax1.set_ylim(-0.02, 1.02)
        ax1.tick_params(colors=text_c)

        # --- Normal Q-Q Plot ---
        (osm, osr), (slope, intercept, r) = stats.probplot(std_res, dist="norm")
        ax2.scatter(osm, osr, s=14, color=point_c, alpha=0.7, edgecolors='none')
        ax2.plot(osm, slope * osm + intercept, color=line_c, linewidth=1.6)
        ax2.set_xlabel("Theoretical Quantiles", color=text_c)
        ax2.set_ylabel("Sample Quantiles (Std. Residuals)", color=text_c)
        ax2.set_title(f"Normal Q-Q Plot of Residuals\nR² = {r**2:.3f}", fontsize=10.5, fontweight='bold', color=text_c)
        ax2.tick_params(colors=text_c)

        for ax in (ax1, ax2):
            for spine in ['top', 'right']:
                ax.spines[spine].set_visible(False)

        fig.set_layout_engine("tight", pad=1.5)
        chart = self.make_zoomable_chart(fig)

        wrapper = QWidget()
        wl = QVBoxLayout(wrapper)

        shapiro_w, shapiro_p = (np.nan, np.nan)
        if 3 <= len(res) <= 5000:
            try:
                shapiro_w, shapiro_p = stats.shapiro(res)
            except Exception:
                pass

        if not np.isnan(shapiro_p):
            verdict = "does not significantly deviate from normality" if shapiro_p > 0.05 else "significantly deviates from normality"
            badge_color = "#334155" if shapiro_p > 0.05 else "#B85450"
            note_html = (f"<b>Shapiro-Wilk:</b> W = {self.fmt(shapiro_w)}, {self.apa_p(shapiro_p)} "
                         f"— residual distribution <span style='color:{badge_color}; font-weight:bold;'>{verdict}</span>. "
                         f"Points hugging the red reference line in both plots above confirm this visually; "
                         f"systematic curvature or S-shapes indicate skew or heavy/light tails.")
        else:
            note_html = "<i>Shapiro-Wilk requires between 3 and 5000 residuals; use the plots above to assess normality visually for this sample size.</i>"

        note = QLabel(note_html)
        note.setObjectName("InfoLabel")
        note.setWordWrap(True)
        wl.addWidget(note)
        wl.addWidget(chart)
        return wrapper

    def build_raincloud_plot(self, groups_dict, dv_label, title="Raincloud Plot"):
        """
        Builds a hand-rolled raincloud plot (Allen et al., 2019): a half-violin
        kernel-density "cloud" + jittered raw-data "rain" + a slim boxplot, one row
        per group. `groups_dict` is an ordered dict-like of {group_label: 1D array}.
        Returns a QWidget ready to drop into a results tab, or None if there isn't
        enough data to plot (fewer than 2 valid points in any group, or no groups).
        Used for Independent-Samples T-Tests and One-Way ANOVA, as requested.
        """
        if not MATPLOTLIB_AVAILABLE or not groups_dict:
            return None
        from scipy.stats import gaussian_kde

        labels = list(groups_dict.keys())
        cleaned = {}
        skipped = []   # groups dropped due to insufficient data or zero variance
        for lbl in labels:
            arr = np.asarray(groups_dict[lbl], dtype=float)
            arr = arr[~np.isnan(arr)]
            if len(arr) < 2:
                skipped.append((lbl, f"N={len(arr)} (need ≥ 2)"))
                continue
            # FIX: use tolerance-based zero-variance check (np.std with ddof=0 can
            # return tiny non-zero values for all-identical floats due to rounding).
            # gaussian_kde raises LinAlgError: singular matrix when all values are
            # identical, so we catch this here rather than inside the plot loop.
            _std = float(np.std(arr, ddof=0))
            if _std < 1e-12:
                # Still include the group for the scatter + boxplot (those work on
                # constant data), but mark it so KDE is skipped for that group.
                cleaned[lbl] = (arr, False)   # (array, kde_ok)
                skipped.append((lbl, "zero variance — KDE skipped, dots and box shown"))
            else:
                cleaned[lbl] = (arr, True)
        if not cleaned:
            return None
        labels = list(cleaned.keys())
        n_groups = len(labels)

        is_dark = self.is_dark_mode
        palette = ['#334155', '#2196A6', '#E07B3A', '#B85450', '#5B8DB8', '#7B6FA0', '#C07040', '#5A8A5A']

        fig = Figure(figsize=(7.5, max(3.5, 1.3 * n_groups + 1.2)))
        ax = fig.add_subplot(111)
        if is_dark:
            fig.patch.set_facecolor('#1F2937'); ax.set_facecolor('#1F2937')
        text_color = 'white' if is_dark else 'black'

        for idx, lbl in enumerate(labels):
            vals, kde_ok = cleaned[lbl]   # unpack (array, kde_ok flag)
            y_base = idx
            color = palette[idx % len(palette)]

            # KDE cloud — skip for zero-variance groups (would raise LinAlgError)
            if kde_ok:
                try:
                    kde = gaussian_kde(vals)
                    x_grid = np.linspace(vals.min(), vals.max(), 200)
                    density = kde(x_grid)
                    density = density / density.max() * 0.4
                    ax.fill_between(x_grid, y_base + 0.08, y_base + 0.08 + density,
                                     color=color, alpha=0.55, linewidth=0, zorder=2)
                except np.linalg.LinAlgError:
                    # Singular matrix — all values effectively identical despite std > 1e-12
                    pass   # scatter + boxplot still drawn below
                except Exception:
                    pass

            rng = np.random.default_rng(42)
            jitter = rng.uniform(-0.12, -0.02, size=len(vals))
            ax.scatter(vals, y_base + jitter, s=10, color=color, alpha=0.5, zorder=1, edgecolors='none')

            bp = ax.boxplot([vals], positions=[y_base + 0.03], vert=False, widths=0.06,
                             patch_artist=True, showfliers=False, zorder=3)
            for patch in bp['boxes']:
                patch.set_facecolor(color); patch.set_alpha(0.85)
            for el in ('whiskers', 'caps', 'medians'):
                for line in bp[el]:
                    line.set_color(text_color)

        ax.set_yticks(range(n_groups))
        ax.set_yticklabels(labels, color=text_color)
        ax.set_xlabel(dv_label, color=text_color)
        ax.tick_params(axis='x', colors=text_color)
        _title_full = title
        if skipped:
            _skip_note = "; ".join(f"{l} ({r})" for l, r in skipped)
            _title_full = f"{title}\n⚠ Groups excluded or KDE skipped: {_skip_note}"
        ax.set_title(_title_full, fontweight='bold', color=text_color, fontsize=9 if skipped else 10)
        for spine in ['top', 'right', 'left']:
            ax.spines[spine].set_visible(False)
        fig.set_layout_engine("tight", pad=1.5)

        chart = self.make_zoomable_chart(fig)
        wrapper = QWidget()
        wl = QVBoxLayout(wrapper)
        note = QLabel("Raincloud plot: distribution shape (cloud), raw observations (rain), and median/IQR (box) shown together.")
        note.setObjectName("InfoLabel")
        note.setWordWrap(True)
        wl.addWidget(note)
        wl.addWidget(chart)
        return wrapper

    def make_resizable_canvas(self, fig):
        """
        Wraps a matplotlib Figure in a FigureCanvas that actually grows and shrinks
        with its container. Plain FigureCanvas() does not reliably expand inside
        nested Qt layouts (QSplitter -> QTabWidget -> QVBoxLayout, as used throughout
        this app) -- it sits at its initial figsize/dpi pixel size and clips or
        leaves blank space when the window is resized, unless given an explicit
        Expanding size policy. This is the standard fix used across PyQt+matplotlib
        integrations. Every chart in the app should be created via this helper
        instead of calling FigureCanvas(fig) directly.

        Returns the raw FigureCanvasQTAgg (not a wrapper widget) -- some callers
        (e.g. the interactive draggable SNA network plot) need direct access to
        canvas.mpl_connect()/draw_idle() and would break if this returned something
        else. For a canvas with zoom/pan controls attached, wrap the result in
        make_zoomable_chart() instead of embedding it directly.
        """
        fig.set_dpi(100)                        # some systems configure Matplotlib for print: labels would not fit the window
        canvas = FigureCanvas(fig)
        canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        canvas.updateGeometry()
        return canvas

    def make_zoomable_chart(self, fig):
        """
        Builds a complete chart widget with:
          • matplotlib NavigationToolbar (pan / zoom-rect / home / back / forward / save)
          • ⤢ Pop-Out button — opens the chart in a resizable popup window where
            text never overlaps because the figure re-renders at the new window size.
        Returns a single QWidget ready to addTab() / addWidget() anywhere.
        """
        canvas = self.make_resizable_canvas(fig)
        wrapper = QWidget()
        wrapper.setObjectName("ZoomableChart")
        v = QVBoxLayout(wrapper)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)

        # ── Top bar: matplotlib toolbar + pop-out button ──────────────────────
        bar_row = QHBoxLayout()
        bar_row.setContentsMargins(0, 0, 0, 0)
        bar_row.setSpacing(0)

        canvas.setAccessibleName(_chart_name(canvas.figure))

        toolbar = NavigationToolbar(canvas, wrapper)
        toolbar.setIconSize(QSize(18, 18))
        toolbar.setMaximumHeight(32)
        for child in toolbar.findChildren(QLabel):
            child.setStyleSheet("font-size: 11px;")
        bar_row.addWidget(toolbar, stretch=1)

        # Pop-out button
        btn_popup = QPushButton("⤢  Open in Window")
        btn_popup.setToolTip(
            "Open this chart in a resizable popup window.\n"
            "Drag the window corners to resize — the chart will re-render\n"
            "at the new size with no overlapping text."
        )
        btn_popup.setStyleSheet(
            "QPushButton { background:#1A1A2E; color:white; border:none; "
            "padding:3px 10px; font-size:12px; border-radius:4px; } "
            "QPushButton:hover { background:#1E293B; }"
        )
        btn_popup.setMaximumHeight(28)
        btn_popup.clicked.connect(lambda: self._popup_chart(fig))
        bar_row.addWidget(btn_popup)

        # ── Save for Publication (300 DPI) button ────────────────────────────
        btn_save_pub = QPushButton("💾 Save 300 DPI")
        btn_save_pub.setToolTip(
            "Save this chart at 300 DPI — the minimum resolution required\n"
            "by most peer-reviewed journals (APA, APA 7th, Nature, Elsevier).\n"
            "Saves as PNG (lossless) or TIFF (for print submissions)."
        )
        btn_save_pub.setStyleSheet(
            "QPushButton { background:#334155; color:white; border:none; "
            "padding:3px 10px; font-size:12px; border-radius:4px; margin-left:4px; } "
            "QPushButton:hover { background:#1E293B; }"
        )
        btn_save_pub.setMaximumHeight(28)

        def _save_300dpi():
            path, selected_filter = QFileDialog.getSaveFileName(
                wrapper,
                "Save Figure for Publication (300 DPI)",
                "",
                "PNG Image (*.png);;TIFF Image (*.tif *.tiff);;SVG Vector (*.svg);;PDF Document (*.pdf)"
            )
            if not path:
                return
            try:
                # Determine format from extension / filter
                ext = path.rsplit('.', 1)[-1].lower() if '.' in path else 'png'
                if ext not in ('png', 'tif', 'tiff', 'svg', 'pdf'):
                    path += '.png'; ext = 'png'
                dpi_out = 300 if ext not in ('svg', 'pdf') else None
                if dpi_out:
                    fig.savefig(path, dpi=dpi_out, bbox_inches='tight',
                                facecolor=fig.get_facecolor())
                else:
                    fig.savefig(path, bbox_inches='tight',
                                facecolor=fig.get_facecolor())
                self.statusBar().showMessage(
                    f"✓ Figure saved at {'300 DPI' if dpi_out else 'vector'}: {path}", 5000)
            except Exception as e:
                QMessageBox.critical(wrapper, "Save Error",
                    f"Could not save figure:\n{e}")

        btn_save_pub.clicked.connect(_save_300dpi)
        bar_row.addWidget(btn_save_pub)

        bar_widget = QWidget()
        bar_widget.setLayout(bar_row)
        bar_widget.setMaximumHeight(34)

        v.addWidget(bar_widget)
        v.addWidget(canvas)
        return wrapper

    def _popup_chart(self, fig):
        """
        Open the given matplotlib Figure in a large, resizable QDialog.
        The figure is re-rendered at the dialog's size so axis labels and
        tick text never overlap regardless of how the user resizes it.
        """
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as _Canvas2
        from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as _Toolbar2
        import copy

        dlg = QDialog(self)
        dlg.setWindowTitle("Chart — Popup View")
        dlg.setMinimumSize(820, 580)
        dlg.resize(1000, 680)
        dlg_layout = QVBoxLayout(dlg)
        dlg_layout.setContentsMargins(6, 6, 6, 6)
        dlg_layout.setSpacing(4)

        # Re-render a copy of the figure so resizing the popup doesn't affect
        # the embedded in-app canvas.
        try:
            fig2 = copy.deepcopy(fig)
        except Exception:
            fig2 = fig   # fall back to shared reference if deepcopy fails

        # Set a larger default size for the popup
        fig2.set_size_inches(11, 7.5, forward=True)
        try:
            fig2.set_layout_engine("tight", pad=1.5)
        except Exception:
            pass

        canvas2  = _Canvas2(fig2)
        toolbar2 = _Toolbar2(canvas2, dlg)
        toolbar2.setIconSize(QSize(20, 20))

        # Hint label
        hint = QLabel(
            "Drag the window edges to resize — the chart updates automatically.  "
            "Use the toolbar to zoom, pan, and save."
        )
        hint.setStyleSheet("color:#6B7280; font-size:11px; padding:2px 4px;")
        hint.setWordWrap(True)

        dlg_layout.addWidget(hint)
        dlg_layout.addWidget(toolbar2)
        dlg_layout.addWidget(canvas2, stretch=1)

        # Close button at the bottom
        btn_close = QPushButton("Close")
        btn_close.setMaximumWidth(100)
        btn_close.clicked.connect(dlg.accept)
        close_row = QHBoxLayout()
        close_row.addStretch(); close_row.addWidget(btn_close)
        dlg_layout.addLayout(close_row)

        dlg.exec()
