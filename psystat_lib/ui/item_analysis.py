"""The Item analysis module: settings, computation and results."""
from datetime import datetime

import numpy as np
import pandas as pd
import scipy.stats as stats
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (QAbstractItemView, QDoubleSpinBox, QFormLayout, QGroupBox, QLabel, QLineEdit,
    QListWidget, QPushButton, QSizePolicy, QVBoxLayout, QWidget)

from psystat_lib.helpers import _assert_variation, _score_answers, calc_cronbach_alpha, calc_mcdonalds_omega
from psystat_lib.widgets import _make_err_tab, ResultView


class ItemAnalysisMixin:
    def init_item_analysis_tab(self):
        cw = QWidget()
        cl = QVBoxLayout(cw)
        cl.setAlignment(Qt.AlignmentFlag.AlignTop)
        
        self.add_info_box(cl, "<b>Item Analysis & CVI:</b> Evaluate psychometric properties of survey items. Computes Item Difficulty (Mean), Item Discrimination (Item-Rest Correlation), and Alternate Weight (Alpha if Item Deleted).")


        ig = QGroupBox("Classical Item Analysis")
        ig.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        igl = QVBoxLayout(ig)
        
        self.item_vars = QListWidget(); self.item_vars.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.item_vars.setMinimumHeight(120)
        self.setup_list_selection(igl, "Select Items to Analyze (text answers need a scoring key):", self.item_vars, "Item Analysis")
        
        ik_vbox = QVBoxLayout()
        ik_vbox.addSpacing(10) 
        lbl_key = QLabel("<b>Scoring Key (Optional):</b><br>One correct answer for all items (e.g., <b>1</b>), or one per item in list order, "
                         "separated by commas (e.g., <b>A, C, B, D</b>).<br>Matches are scored 1 (correct), other answers 0 (incorrect).")
        lbl_key.setWordWrap(True)
        lbl_key.setMinimumWidth(10) # Fluid Layout Trick
        ik_vbox.addWidget(lbl_key)
        
        self.item_key_input = QLineEdit()
        self.item_key_input.setPlaceholderText("Leave blank to use raw scores")
        self.item_key_input.setMaximumWidth(250) 
        ik_vbox.addWidget(self.item_key_input)
        
        igl.addLayout(ik_vbox)

        btn_ia = QPushButton("▶ Run Item Analysis")
        self._btn_run_ia = btn_ia
        btn_ia.clicked.connect(self.run_item_analysis)
        igl.addWidget(btn_ia)
        cl.addWidget(ig)
        
        cg = QGroupBox("Content Validity Index (I-CVI) Calculator")
        cg.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        cgl = QVBoxLayout(cg)
        
        self.item_cvi_vars = QListWidget(); self.item_cvi_vars.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.item_cvi_vars.setMinimumHeight(120)
        self.setup_list_selection(cgl, "Select Expert Rating Columns:", self.item_cvi_vars, "I-CVI Raters")
        
        self.cvi_thresh = QDoubleSpinBox(); self.cvi_thresh.setRange(0.01, 10.0); self.cvi_thresh.setValue(2.5)
        ch = QFormLayout()
        ch.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows) # Corrected Fluid Layout Fix
        self.cvi_thresh.setToolTip(
            "A rating counts as 'Relevant' when it is GREATER than this value.\n"
            "4-point relevance scale (1-4): use 2.5, so that ratings of 3 and 4 count as relevant.\n"
            "Binary coding (0 = not relevant, 1 = relevant): use 0.5.")
        ch.addRow("Rating counts as 'Relevant' if greater than (4-point scale: 2.5 = ratings 3 and 4; 0/1 coding: 0.5 - detected automatically):", self.cvi_thresh)
        cgl.addLayout(ch)
        btn_cvi = QPushButton("▶ Calculate I-CVI")
        self._btn_run_cvi = btn_cvi
        btn_cvi.clicked.connect(self.run_cvi)
        cgl.addWidget(btn_cvi)
        cl.addWidget(cg)

        tab, self.ia_tabs = self.create_split_module(cw, bank=self.build_bank_panel())
        self.tabs.addWidget(tab)

    def run_item_analysis(self):
        if self.df is None: return
        selected = [item.text() for item in self.item_vars.selectedItems()]
        self._lock_run_btn('_btn_run_ia', 'Running…')
        QTimer.singleShot(50, lambda: self._unlock_run_btn('_btn_run_ia', '▶ Run Item Analysis'))
        if not selected:
            selected = [c for c in map(str, self.df.columns) if pd.api.types.is_numeric_dtype(self.df[c])]
        if len(selected) < 2: return
        
        try:
            raw_data = self.df[selected].dropna()
            key_str = self.item_key_input.text().strip()
            if not key_str:
                text_items = [c for c in selected if not pd.api.types.is_numeric_dtype(raw_data[c])]
                if text_items:
                    raise ValueError(f"{', '.join(text_items)} contain(s) text answers. Enter a scoring key, or remove the item(s) from the selection.")
            _assert_variation(raw_data, [] if key_str else selected, min_n=3, what='the item analysis')
            
            out = self.get_apa_css() + self.apa_banner() + f"<h2>Item Analysis Statistics</h2>"
            out += self.build_missing_data_note(self.df, selected, len(raw_data))
            
            if key_str:
                keys = [k.strip() for k in key_str.split(",")]
                if len(keys) == 1:
                    keys = keys * len(selected)
                if len(keys) != len(selected):
                    raise ValueError(f"The scoring key has {len(keys)} answers, but {len(selected)} items are selected. "
                                     "Enter one answer for all items, or one per item.")
                data = pd.DataFrame({c: _score_answers(raw_data[c], k) for c, k in zip(selected, keys)}, index=raw_data.index)
                if data.sum(axis=1).nunique() < 2:
                    raise ValueError("Every respondent has the same total score with this key. Check that the key matches the answers in the data.")
                out += ("<p><b>Scoring key applied</b> (1 = correct, 0 = incorrect): "
                        + ", ".join(f"{c} = <b>{k}</b>" for c, k in zip(selected, keys)) + ".</p>")
            else:
                data = raw_data
                
            total_score = data.sum(axis=1)
            overall_alpha = calc_cronbach_alpha(data)
            overall_omega, omega_loadings = calc_mcdonalds_omega(data)
            # omega_loadings is now either a pd.Series (success) or a str (failure reason)
            _omega_fail_reason = omega_loadings if isinstance(omega_loadings, str) else None
            if _omega_fail_reason: omega_loadings = None
            
            out += "<div style='display:flex; gap:20px; margin:14px 0;'>"
            out += f"<div style='flex:1; background:#EFF3F8; border:1px solid #334155; border-radius:10px; padding:14px; text-align:center;'>"
            out += f"<div style='font-size:13px; color:#1E293B; font-weight:bold;'>CRONBACH'S α</div>"
            out += f"<div style='font-size:30px; font-weight:900; color:#1E293B;'>{self.fmt(overall_alpha)}</div>"
            try:   # Feldt (1965) 95% confidence interval for alpha, as psych::alpha / Feldt CI
                _nn, _kk = len(data), data.shape[1]
                _a = float(overall_alpha)
                _lo = 1 - (1 - _a) * stats.f.ppf(0.975, _nn - 1, (_nn - 1) * (_kk - 1))
                _hi = 1 - (1 - _a) * stats.f.ppf(0.025, _nn - 1, (_nn - 1) * (_kk - 1))
                out += f"<div style='font-size:12px; color:#475569;'>95% CI [{self.fmt(_lo)}, {self.fmt(_hi)}] (Feldt)</div>"
            except Exception:
                pass
            out += "</div>"
            # Spearman-Brown corrected split-half (odd/even split)
            try:
                _n_items = len(selected)
                if _n_items >= 2:
                    _odd_items  = [selected[i] for i in range(0, _n_items, 2)]
                    _even_items = [selected[i] for i in range(1, _n_items, 2)]
                    _odd_scores  = data[_odd_items].sum(axis=1)
                    _even_scores = data[_even_items].sum(axis=1)
                    _r_half, _ = stats.pearsonr(_odd_scores, _even_scores)
                    _sb = (2 * _r_half) / (1 + _r_half)
                    _sb_col = "#047857" if _sb >= 0.70 else ("#B45309" if _sb >= 0.60 else "#B91C1C")
                    out += (f"<div style='margin-top:10px; padding:8px 12px; background:#F0FDF4; "
                            f"border-left:4px solid #059669; border-radius:4px; font-size:13px;'>"
                            f"<b>Split-Half Reliability (Spearman-Brown):</b> "
                            f"<span style='font-size:22px; font-weight:900; color:{_sb_col};'>{self.fmt(_sb)}</span>"
                            f"<br><span style='color:#6B7280; font-size:12px;'>Odd/even item split. "
                            f"r between halves = {self.fmt(_r_half)}. "
                            f"Spearman-Brown = 2r/(1+r). SPSS splits first half / second half instead, so its value differs.</span></div>")
            except Exception:
                pass
            out += f"<div style='flex:1; background:#ECFDF5; border:2px solid #059669; border-radius:10px; padding:14px; text-align:center;'>"
            out += f"<div style='font-size:13px; color:#047857; font-weight:bold;'>McDONALD'S ω (OMEGA)</div>"
            if not np.isnan(overall_omega):
                out += f"<div style='font-size:30px; font-weight:900; color:#047857;'>{self.fmt(overall_omega)}</div></div>"
            else:
                out += f"<div style='font-size:16px; font-weight:bold; color:#9CA3AF;'>N/A</div><div style='font-size:12px;color:#475569;'>{_omega_fail_reason or 'needs at least 3 items'}</div></div>"
            out += "</div>"
            if not np.isnan(overall_omega):
                out += "<p style='font-size:12px; color:#6B7280;'><i>ω estimated from a single-factor model (McDonald, 1999); unlike α it does not assume equal item loadings, so it is generally the more accurate reliability estimate when loadings vary.</i></p>"
            
            out += "<table class='apa'><tr><th>Item</th><th>Mean (Difficulty)</th><th>SD</th><th>Item-Rest Correlation (Discrimination)</th><th>Cronbach's α if Deleted</th><th>Factor Loading (λ)</th></tr>"
            
            for col in selected:
                item_mean = data[col].mean()
                item_sd = data[col].std()
                rest_score = total_score - data[col]
                
                if data[col].std() == 0 or rest_score.std() == 0:
                    disc_r = np.nan
                else:
                    try: disc_r, _ = stats.pearsonr(data[col], rest_score)
                    except: disc_r = np.nan
                
                del_data = data.drop(columns=[col])
                alpha_del = calc_cronbach_alpha(del_data)
                load_str = self.fmt(omega_loadings[col]) if omega_loadings is not None and hasattr(omega_loadings, "index") and col in omega_loadings.index else "—"
                
                out += f"<tr><td style='text-align:left;'><b>{col}</b></td><td>{self.fmt(item_mean)}</td><td>{self.fmt(item_sd)}</td><td>{self.fmt(disc_r)}</td><td>{self.fmt(alpha_del)}</td><td>{load_str}</td></tr>"
                
            out += "</table>"
            # Reverse-keyed items: a negative loading on the common factor (or a negative item-rest correlation) means the item is
            # scored in the opposite direction; alpha and omega are then not meaningful until it is reverse-scored (psych::alpha warns likewise).
            try:
                _neg_items = []
                for col in selected:
                    _ld = omega_loadings[col] if (omega_loadings is not None and hasattr(omega_loadings, 'index') and col in omega_loadings.index) else np.nan
                    _rest = total_score - data[col]
                    _r = stats.pearsonr(data[col], _rest)[0] if (data[col].std() > 0 and _rest.std() > 0) else np.nan
                    if (pd.notna(_ld) and _ld < 0) or (pd.isna(_ld) and pd.notna(_r) and _r < 0):
                        _neg_items.append(col)
                if _neg_items:
                    out += ("<div style='background:#FDF4F4;border-left:4px solid #B85450;padding:10px 14px;margin:10px 0;"
                            "font-size:13px;color:#7F1D1D;'><b>⚠ Possible reverse-keyed item(s):</b> "
                            f"<b>{', '.join(map(str, _neg_items))}</b> correlate(s) negatively with the rest of the scale. "
                            "Cronbach's &alpha; and McDonald's &omega; assume all items are scored in the same direction, so the values above "
                            "are not valid reliability estimates. "
                            + ("Check the scoring key of these items." if key_str else
                               "Reverse-score these items (Data Management &rarr; Reverse Score) and run the analysis again.") + "</div>")
            except Exception:
                pass
            out += "<div class='interpret'><i>Note.</i> <b>Guidelines (DeVellis, 2016):</b><br><b>Item Difficulty (Mean):</b> Represents the average score or proportion of endorsement. For 0/1 coded data, this is the proportion of correct answers (p-value).<br><b>Discrimination:</b> Item-rest correlations &lt; .20 indicate the item may not be measuring the same construct.<br><b>Alternate Weight (α if deleted):</b> If this value is higher than the Overall α, removing the item improves scale reliability.<br><b>Reliability thresholds (Hair et al., 2019):</b> α and ω ≥ .70 = acceptable, ≥ .80 = good, ≥ .90 = excellent.</div>"
            
            apa_block = self.build_apa_writeup("Reliability", {
                "k": len(selected), "alpha": overall_alpha, "omega": overall_omega
            })
            out += apa_block
            
            tv = ResultView(); tv.setHtml(out)
            timestamp = datetime.now().strftime("%H:%M:%S")
            self.ia_tabs.addTab(tv, f"Item Stats ({timestamp})")
            self.ia_tabs.setCurrentIndex(self.ia_tabs.count() - 1)
        except Exception as e:
            self.ia_tabs.addTab(_make_err_tab(e), "⚠ Error")

    def run_cvi(self):
        if self.df is None: return
        raters = [item.text() for item in self.item_cvi_vars.selectedItems()]
        self._lock_run_btn('_btn_run_cvi', 'Running…')
        QTimer.singleShot(50, lambda: self._unlock_run_btn('_btn_run_cvi', '▶ Calculate I-CVI'))
        if not raters: return
        
        try:
            from math import comb
            ratings = self.df[raters].apply(pd.to_numeric, errors='coerce').reset_index(drop=True)
            data = ratings.dropna()              # the index keeps each item's row number in the dataset
            if data.empty:
                raise ValueError("No item was rated by all selected experts.")
            threshold = self.cvi_thresh.value()
            _auto = ""
            if len(data) and float(np.nanmax(data.values)) <= 1.0:      # 0/1 relevance coding
                threshold = 0.5
                _auto = " (ratings are coded 0/1: threshold set to 0.5 automatically)"
            N = len(raters)

            out = self.get_apa_css() + self.apa_banner() + "<h2>Content Validity Index (I-CVI)</h2>"
            out += f"<p><b>Number of Experts/Raters:</b> {N} &nbsp;|&nbsp; <b>Items:</b> {len(data)} &nbsp;|&nbsp; <b>Relevant if rating &gt;</b> {threshold:g}{_auto}</p>"
            out += ("<table class='apa'><tr><th>Row Index (Item)</th><th>Relevant Ratings Count</th><th>I-CVI</th>"
                    "<th>Modified kappa (&kappa;*)</th><th>Status</th></tr>")

            unrated = ratings.index.difference(data.index)
            if len(unrated):
                _rows = ", ".join(str(i + 1) for i in unrated)
                out = out.replace("<table class='apa'>", "<div style='background:#FFFBEB;border-left:4px solid #D97706;padding:8px 12px;"
                                  "margin:10px 0;font-size:13px;color:#78350F;'>⚠ <b>Not analysed:</b> item row(s) " + _rows +
                                  " lack a rating from at least one expert. S-CVI is based on the other items.</div><table class='apa'>", 1)

            sum_cvi = 0
            ua_count = 0
            for idx in range(len(data)):
                row_ratings = data.iloc[idx]
                relevant_count = int((row_ratings > threshold).sum())
                i_cvi = relevant_count / N

                sum_cvi += i_cvi
                if relevant_count == N: ua_count += 1

                # modified kappa (Polit, Beck & Owen, 2007): chance agreement pc = C(N, A) * 0.5^N
                pc = comb(N, relevant_count) * 0.5 ** N
                kappa = (i_cvi - pc) / (1 - pc) if pc < 1 else float('nan')
                excellent = (i_cvi >= 1.0) if N <= 5 else (i_cvi >= 0.78)
                status = ("<span class='sig'>Excellent</span>" if excellent else
                          ("<span class='warn'>Revise/Reject</span>" if i_cvi < 0.70 else "Acceptable"))
                out += (f"<tr><td>Item Row {data.index[idx]+1}</td><td>{relevant_count}</td><td>{self.fmt(i_cvi)}</td>"
                        f"<td>{self.fmt(kappa)}</td><td>{status}</td></tr>")

            s_cvi_ave = sum_cvi / len(data)
            s_cvi_ua = ua_count / len(data)

            out += "</table>"
            out += f"<p><b>Scale-level CVI (S-CVI/Ave):</b> {self.fmt(s_cvi_ave)}</p>"
            out += f"<p><b>Scale-level CVI Universal Agreement (S-CVI/UA):</b> {self.fmt(s_cvi_ua)}</p>"
            out += ("<div class='interpret'><i>Note.</i> <b>Guidelines (Lynn, 1986; Polit &amp; Beck, 2006):</b> I-CVI should be 1.00 with 3-5 experts and "
                    "&ge; .78 with 6 or more experts. S-CVI/Ave &ge; .90 is recommended for the scale. Modified kappa &kappa;* adjusts I-CVI for chance agreement "
                    "(Polit, Beck &amp; Owen, 2007): &ge; .74 excellent, .60&ndash;.73 good, .40&ndash;.59 fair, &lt; .40 poor.</div>")

            tv = ResultView(); tv.setHtml(out)
            timestamp = datetime.now().strftime("%H:%M:%S")
            self.ia_tabs.addTab(tv, f"I-CVI ({timestamp})")
            self.ia_tabs.setCurrentIndex(self.ia_tabs.count() - 1)
        except Exception as e:
            self.ia_tabs.addTab(_make_err_tab(e), "⚠ Error")
