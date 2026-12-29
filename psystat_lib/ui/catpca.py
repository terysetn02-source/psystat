"""The Catpca module: settings, computation and results."""
from datetime import datetime

import numpy as np
import pandas as pd
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (QAbstractItemView, QComboBox, QFormLayout, QGroupBox, QListWidget, QPushButton,
    QSizePolicy, QSpinBox, QVBoxLayout, QWidget)

from psystat_lib.background import _cancellable
from psystat_lib.engines.catpca import _catpca
from psystat_lib.helpers import _assert_variation, _is_text_col
from psystat_lib.libs import Figure, MATPLOTLIB_AVAILABLE, SKLEARN_AVAILABLE
from psystat_lib.widgets import _make_err_tab, ResultView


class CatpcaMixin:
    def init_catpca_tab(self):
        cw = QWidget()
        cl = QVBoxLayout(cw)
        cl.setAlignment(Qt.AlignmentFlag.AlignTop)
        
        if not SKLEARN_AVAILABLE:
            self.add_info_box(cl,
                "<b>CATPCA requires scikit-learn.</b> Install with:<br>"
                "<code>pip install scikit-learn</code><br>then restart PsyStat.")
            cl.addStretch()
            tab, self.catpca_tabs = self.create_split_module(cw, bank=self.build_bank_panel())
            self.tabs.addWidget(tab); return
            
        self.add_info_box(cl, "<b>Categorical Principal Component Analysis (CATPCA):</b> A non-linear version of PCA suited for variables that are not strictly numeric (ordinal or nominal data). The analysis dynamically utilizes Optimal Scaling through Ordinal Encoding to calculate dimensional space. Use this to reduce dimensions of survey items or mixed-type data.")

        cg = QGroupBox("Configuration")
        cg.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        cgl = QVBoxLayout(cg)
        cgl.setSpacing(5)

        self.catpca_vars = QListWidget(); self.catpca_vars.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.catpca_vars.setMinimumHeight(150)
        self.setup_list_selection(cgl, "Select Variables to Reduce (Mixed Data allowed):", self.catpca_vars, "CATPCA Variables")

        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows) # Corrected Fluid Layout Fix
        self.catpca_k = QSpinBox(); self.catpca_k.setRange(2, 10); self.catpca_k.setValue(2)
        form.addRow("Number of Components to Extract:", self.catpca_k)
        
        self.catpca_missing = QComboBox()
        self.catpca_missing.addItems(["Drop missing rows (Listwise)", "Impute missing as separate category"])
        form.addRow("Missing Value Handling:", self.catpca_missing)
        cgl.addLayout(form)

        btn = QPushButton("▶ Run CATPCA")
        self._btn_run_catpca = btn
        btn.setStyleSheet("margin-top: 10px;")
        btn.clicked.connect(self.run_catpca)
        cgl.addWidget(btn)
        
        cl.addWidget(cg)

        tab, self.catpca_tabs = self.create_split_module(cw, bank=self.build_bank_panel())
        self.tabs.addWidget(tab)

        
    @_cancellable
    def run_catpca(self):
        self._lock_run_btn('_btn_run_catpca', 'Running\u2026')
        QTimer.singleShot(50, lambda: self._unlock_run_btn('_btn_run_catpca', '\u25b6 Run CATPCA'))
        if self.df is None: return
        selected = [item.text() for item in self.catpca_vars.selectedItems()]
        if len(selected) < 3: return

        k = self.catpca_k.value()
        drop_missing = "Drop" in self.catpca_missing.currentText()

        try:
            if drop_missing:
                data = self.df[selected].dropna()
                _assert_variation(data, selected, min_n=len(selected) + 2, what='CATPCA')
            else:
                data = self.df[selected].copy()
                for _c in selected:
                    if data[_c].isna().any():
                        data[_c] = data[_c].astype(object).where(data[_c].notna(), "Missing")
            if len(data) < len(selected) + 2:
                raise ValueError("Too few cases for this analysis.")
            if k >= len(selected):
                raise ValueError("The number of dimensions must be smaller than the number of variables.")

            # Per-variable scaling level: text/category -> Nominal; integer-valued with <= 10 levels -> Ordinal; otherwise Numeric
            overrides = getattr(self, 'catpca_scaling_overrides', {})
            scaling = {}
            for col in selected:
                if col in overrides:
                    scaling[col] = overrides[col]
                elif _is_text_col(data[col]) or str(data[col].dtype) in ('category', 'object'):
                    scaling[col] = 'Nominal'
                elif ((pd.api.types.is_integer_dtype(data[col]) or
                       (pd.api.types.is_float_dtype(data[col]) and bool(np.all(np.mod(data[col].dropna().values, 1) == 0))))
                      and data[col].nunique() <= 10):
                    scaling[col] = 'Ordinal'
                else:
                    scaling[col] = 'Numeric'

            res = self._compute("Scaling the categories…", _catpca, data, scaling, k)
            eig = res['eigenvalues']
            m_var = len(selected)
            explained = [float(e) / m_var * 100 for e in eig[:k]]
            method_label = ("Categorical PCA by optimal scaling (PRINCALS alternating least squares; "
                            "all-numeric input reduces to ordinary PCA)")
            # Cronbach's alpha per dimension (ten Berge & Hofstee, 1999 / SPSS CATPCA): alpha = m (lambda - 1) / ((m - 1) lambda)
            cronbach_alphas = [(m_var * (float(e) - 1.0) / ((m_var - 1) * float(e))) if e > 0 else float('nan') for e in eig[:k]]
            row_scores = res['scores']

            timestamp = datetime.now().strftime("%H:%M:%S")
            out = self.get_apa_css() + self.apa_banner() + "<h2>CATPCA Summary</h2>"
            out += f"<p><b>Method:</b> {method_label}. N = {len(data)}; converged in {res['iterations']} iterations.</p>"

            out += "<h3>Variable Scaling Levels</h3><table class='apa'><tr><th>Variable</th><th>Scaling Level</th><th>Categories</th></tr>"
            for j, col in enumerate(selected):
                out += f"<tr><td style='text-align:left;'>{col}</td><td>{scaling[col]}</td><td>{len(res['cats'][j])}</td></tr>"
            out += "</table>"

            out += ("<h3>Model Summary</h3><table class='apa'><tr><th>Dimension</th><th>Eigenvalue (VAF)</th><th>% of Variance</th>"
                    "<th>Cumulative %</th><th>Cronbach's &alpha;</th></tr>")
            cum_var = 0.0
            for i in range(k):
                cum_var += explained[i]
                alpha_i = cronbach_alphas[i]
                alpha_color = "#B85450" if (not np.isnan(alpha_i) and alpha_i < 0) else "inherit"
                out += (f"<tr><td>Dimension {i+1}</td><td>{self.fmt(eig[i])}</td><td>{self.fmt(explained[i])}%</td>"
                        f"<td>{self.fmt(cum_var)}%</td><td style='color:{alpha_color};'>{self.fmt(alpha_i)}</td></tr>")
            out += (f"<tr><td><b>Total</b></td><td>{self.fmt(float(np.sum(eig[:k])))}</td><td>{self.fmt(cum_var)}%</td><td>&nbsp;</td><td>&nbsp;</td></tr></table>")
            out += ("<div class='interpret'><i>Note.</i> Eigenvalues are the variance accounted for (VAF) by each dimension in the optimally "
                    "quantified variables (total = number of variables). Cronbach's &alpha; per dimension = m(&lambda;&minus;1) / ((m&minus;1)&lambda;) "
                    "(ten Berge &amp; Kiers, 1991); it is negative when &lambda; &lt; 1, i.e. that dimension should not be retained.</div>")

            out += "<h3>Component Loadings</h3><table class='apa'><tr><th>Variable</th>"
            for i in range(k): out += f"<th>Dimension {i+1}</th>"
            out += "</tr>"
            for j, col in enumerate(selected):
                out += f"<tr><td style='text-align:left;'>{col}</td>"
                for i in range(k):
                    v = float(res['loadings'][j, i])
                    out += f"<td>{('<b>' + self.fmt(v) + '</b>') if abs(v) >= 0.4 else self.fmt(v)}</td>"
                out += "</tr>"
            out += "</table><div class='interpret'><i>Note.</i> Loadings are correlations between the quantified variables and the dimensions; |loading| &ge; .40 is bolded.</div>"

            out += "<h3>Category Quantifications</h3><table class='apa'><tr><th>Variable</th><th>Category</th><th>Frequency</th><th>Quantification</th></tr>"
            for j, col in enumerate(selected):
                if scaling[col] == 'Numeric':
                    out += f"<tr><td style='text-align:left;'>{col}</td><td colspan='3'><i>numeric scaling: the standardised observed values are used</i></td></tr>"
                    continue
                for ci, cat in enumerate(res['cats'][j]):
                    out += (f"<tr><td style='text-align:left;'>{col if ci == 0 else ''}</td><td>{cat}</td><td>{int(res['freqs'][j][ci])}</td>"
                            f"<td>{self.fmt(float(res['quant'][j][ci]))}</td></tr>")
            out += ("</table><div class='interpret'><i>Note.</i> Quantifications are the optimal scores of the categories (standardised to mean 0, SD 1). "
                    "For ordinal variables they are constrained to be non-decreasing in the category order (monotone regression); "
                    "nominal variables are unconstrained.</div>")

            tv = ResultView(); tv.setHtml(out)
            self.catpca_tabs.addTab(tv, f"Results ({timestamp})")

            # Biplot: object scores and variable loading vectors (dimensions 1 and 2)
            if MATPLOTLIB_AVAILABLE and k >= 2:
                fig = Figure(figsize=(7, 6))
                ax = fig.add_subplot(111)
                if self.is_dark_mode:
                    fig.patch.set_facecolor('#1F2937'); ax.set_facecolor('#374151')
                    ax.xaxis.label.set_color('white'); ax.yaxis.label.set_color('white')
                    ax.title.set_color('white'); ax.tick_params(colors='white')
                ax.axhline(0, color='#9CA3AF', linestyle='--')
                ax.axvline(0, color='#9CA3AF', linestyle='--')
                sc_ = row_scores[:, :2]
                scale_ = 1.0 / max(np.abs(sc_).max(), 1e-9)
                ax.scatter(sc_[:, 0] * scale_, sc_[:, 1] * scale_, color='#9CA3AF', s=12, alpha=0.4, zorder=1)
                for j, col in enumerate(selected):
                    x, y = float(res['loadings'][j, 0]), float(res['loadings'][j, 1])
                    ax.arrow(0, 0, x, y, head_width=0.03, head_length=0.05, fc='#334155', ec='#334155', alpha=0.8, zorder=2)
                    ax.text(x * 1.1, y * 1.1, col, color='#334155' if self.is_dark_mode else '#1B5E3B',
                            ha='center', va='center', fontsize=8, fontweight='bold', zorder=3)
                ax.set_xlim(-1.15, 1.15); ax.set_ylim(-1.15, 1.15)
                ax.set_xlabel(f"Dimension 1 ({self.fmt(explained[0])}% variance)")
                ax.set_ylabel(f"Dimension 2 ({self.fmt(explained[1])}% variance)")
                ax.set_title("CATPCA Biplot (loadings and scaled object scores)")
                fig.tight_layout(pad=1.5)
                chart = self.make_zoomable_chart(fig)
                self.catpca_tabs.addTab(chart, f"Biplot ({timestamp})")

            self.catpca_tabs.setCurrentIndex(self.catpca_tabs.count() - 1)
        except Exception as e:
            self.catpca_tabs.addTab(_make_err_tab(e), "⚠ Error")
