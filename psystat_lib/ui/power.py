"""The Power module: settings, computation and results."""
from datetime import datetime

import numpy as np
import pandas as pd
import scipy.stats as stats
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (QButtonGroup, QComboBox, QDoubleSpinBox, QFrame, QHBoxLayout, QLabel, QMessageBox,
    QPushButton, QRadioButton, QScrollArea, QSpinBox, QVBoxLayout, QWidget)

from psystat_lib import libs
from psystat_lib.engines.power import _corr_power_exact, _t_power
from psystat_lib.libs import _lazy_load_power, Figure, MATPLOTLIB_AVAILABLE
from psystat_lib.widgets import _make_err_tab, ResultView


class PowerMixin:
    def init_power_tab(self):
        cw = QWidget()
        cl = QVBoxLayout(cw)
        cl.setAlignment(Qt.AlignmentFlag.AlignTop)
        cl.setSpacing(8)

        self.add_info_box(cl, (
            "<b>Power Analysis</b> — works like G*Power: select your test family first, then the "
            "form updates to show exactly the inputs that test needs. "
            "<b>A Priori</b> = find N before collecting data. "
            "<b>Post-Hoc</b> = find achieved power for a given N. "
            "<b>Sensitivity</b> = find the smallest effect you could have detected."
        ))

        # ── Per-test configuration table ──────────────────────────────────────
        # Each entry: (display label, effect-size label, ES unit hint, ES min, ES max, ES default, ES step)
        self._pwr_cfg = {
            "Independent Samples T-Test": {
                "es_label": "Effect Size — Cohen's d:", "es_hint": "Small=.20  Medium=.50  Large=.80",
                "es_min": 0.01, "es_max": 4.0, "es_val": 0.50, "es_step": 0.05,
                "groups_label": None, "groups_val": None,  # no extra inputs
                "tip": "Compares means of two independent groups. d = (M₁−M₂)/SD_pooled.",
            },
            "Paired Samples T-Test": {
                "es_label": "Effect Size — Cohen's d:", "es_hint": "Small=.20  Medium=.50  Large=.80",
                "es_min": 0.01, "es_max": 4.0, "es_val": 0.50, "es_step": 0.05,
                "groups_label": None, "groups_val": None,
                "tip": "Compares two related measurements from the same subjects (pre/post, matched pairs).",
            },
            "ANOVA — One-Way (Between Groups)": {
                "es_label": "Effect Size — Cohen's f:", "es_hint": "Small=.10  Medium=.25  Large=.40",
                "es_min": 0.01, "es_max": 2.0, "es_val": 0.25, "es_step": 0.05,
                "groups_label": "Number of Groups:", "groups_val": 3,
                "tip": "One categorical IV with 3+ levels. f = SD_means / SD_pooled.",
            },
            "ANOVA — Two-Way / Factorial": {
                "es_label": "Effect Size — Cohen's f:", "es_hint": "Small=.10  Medium=.25  Large=.40",
                "es_min": 0.01, "es_max": 2.0, "es_val": 0.25, "es_step": 0.05,
                "groups_label": None, "groups_val": None,  # handled by factor A/B widgets
                "tip": "Two categorical IVs. Choose which effect (A, B, or A×B) you want to power.",
            },
            "Multiple Regression — Omnibus R²": {
                "es_label": "Effect Size — Cohen's f²:", "es_hint": "Small=.02  Medium=.15  Large=.35",
                "es_min": 0.01, "es_max": 3.0, "es_val": 0.15, "es_step": 0.01,
                "groups_label": "Total Number of Predictors:", "groups_val": 4,
                "tip": "Power for the full model F-test. f² = R²/(1−R²). E.g. R²=.13 → f²≈.15.",
            },
            "Multiple Regression — R² Increase / Interaction": {
                "es_label": "Effect Size — Cohen's f² (R² change):", "es_hint": "Small=.02  Medium=.15  Large=.35",
                "es_min": 0.01, "es_max": 3.0, "es_val": 0.02, "es_step": 0.01,
                "groups_label": "Predictors Being Tested (Set B):", "groups_val": 1,
                "tip": "Power for a specific subset of predictors (e.g. an interaction term). f² = ΔR²/(1−R²_full).",
            },
            "Logistic Regression (Continuous Predictor, Binary Outcome)": {
                "es_label": "Odds Ratio to Detect:", "es_hint": "Typically 1.5–3.0 for medium effects",
                "es_min": 1.01, "es_max": 20.0, "es_val": 2.0, "es_step": 0.1,
                "groups_label": None, "groups_val": None,  # handled by baseline p0 widget
                "tip": "Binary outcome, one continuous predictor. Enter the odds ratio you want to detect.",
            },
            "Correlation — Pearson r": {
                "es_label": "Effect Size — Pearson r:", "es_hint": "Small=.10  Medium=.30  Large=.50",
                "es_min": 0.01, "es_max": 0.99, "es_val": 0.30, "es_step": 0.05,
                "groups_label": None, "groups_val": None,
                "tip": "Two-tailed test of H₀: r=0. Enter the correlation coefficient you want to detect.",
            },
            "Chi-Square Test (Goodness-of-Fit or Independence)": {
                "es_label": "Effect Size — Cohen's w:", "es_hint": "Small=.10  Medium=.30  Large=.50",
                "es_min": 0.01, "es_max": 2.0, "es_val": 0.30, "es_step": 0.05,
                "groups_label": "Degrees of Freedom (df):", "groups_val": 1,
                "tip": "w = √(Σ(p_obs−p_exp)²/p_exp). df=(rows−1)×(cols−1) for independence test.",
            },
            "Mediation (Indirect Effect — see note)": {
                "es_label": None, "es_hint": None,
                "es_min": None, "es_max": None, "es_val": None, "es_step": None,
                "groups_label": None, "groups_val": None,
                "tip": "No closed-form power formula for mediation — see guidance shown when selected.",
            },
        }
        self._pwr_test_keys = list(self._pwr_cfg.keys())

        # ── Mode selector — Radio buttons (G*Power style) ─────────────────────
        cl.addWidget(QLabel("<b>Analysis Mode:</b>"))
        self.p_mode = QButtonGroup(cw)
        mode_opts = [
            ("A Priori — Required N",
             "A Priori: Find the sample size (N) you need before data collection,\ngiven effect size, α, and target power."),
            ("Post-Hoc — Achieved Power",
             "Post-Hoc: Find the power your completed study achieved,\ngiven its actual N and observed (or assumed) effect size."),
            ("Sensitivity — Min Detectable Effect",
             "Sensitivity: Find the smallest effect your study can reliably detect,\ngiven N and a target power level."),
        ]
        _mode_keys = ["A Priori", "Post-Hoc", "Sensitivity"]
        _mode_container = QWidget()
        _mode_vl = QVBoxLayout(_mode_container)
        _mode_vl.setContentsMargins(4, 2, 4, 6)
        _mode_vl.setSpacing(3)
        for idx, (label, tip) in enumerate(mode_opts):
            rb = QRadioButton(label)
            rb.setToolTip(tip)
            # QRadioButton does NOT have setWordWrap — use short labels + tooltip instead
            rb.setStyleSheet(
                "QRadioButton { font-size: 13px; padding: 4px 6px; border-radius: 5px; } "
                "QRadioButton:checked { background: #EFF3F8; color: #1B5E3B; font-weight: 600; } "
                "QRadioButton:hover { background: #F8F7F5; }"
            )
            if idx == 0: rb.setChecked(True)
            self.p_mode.addButton(rb, idx)
            _mode_vl.addWidget(rb)
        cl.addWidget(_mode_container)

        sep0 = QFrame(); sep0.setFrameShape(QFrame.Shape.HLine)
        sep0.setStyleSheet("color: #D1D5DB; margin: 4px 0;"); cl.addWidget(sep0)

        # ── Test family selector — Radio buttons ───────────────────────────────
        cl.addWidget(QLabel("<b>Statistical Test:</b>"))
        self.p_test = QButtonGroup(cw)
        _test_labels = {
            "Independent Samples T-Test":
                ("Independent t-test", "Compare means of 2 independent groups. d = (M₁−M₂)/SD_pooled."),
            "Paired Samples T-Test":
                ("Paired t-test", "Compare 2 related measurements (pre/post, matched pairs)."),
            "ANOVA — One-Way (Between Groups)":
                ("One-way ANOVA", "One IV with 3+ levels. f = SD_means / SD_pooled."),
            "ANOVA — Two-Way / Factorial":
                ("Two-way ANOVA", "Two IVs; choose main effect A, B, or A×B interaction."),
            "Multiple Regression — Omnibus R²":
                ("Regression: Omnibus R²", "Full model F-test. f² = R²/(1−R²)."),
            "Multiple Regression — R² Increase / Interaction":
                ("Regression: ΔR²", "Power for a specific block of predictors. f² = ΔR²/(1−R²_full)."),
            "Logistic Regression (Continuous Predictor, Binary Outcome)":
                ("Logistic Regression", "Binary outcome, one continuous predictor (OR-based)."),
            "Correlation — Pearson r":
                ("Pearson Correlation", "Two-tailed test of H₀: r = 0."),
            "Chi-Square Test (Goodness-of-Fit or Independence)":
                ("Chi-Square", "w = √(Σ(p_obs−p_exp)²/p_exp); df = (rows−1)×(cols−1)."),
            "Mediation (Indirect Effect — see note)":
                ("Mediation (see note)", "No closed-form formula — guidance provided."),
        }
        _test_scroll = QScrollArea()
        _test_scroll.setWidgetResizable(True)
        _test_scroll.setMaximumHeight(250)
        _test_scroll.setFrameShape(QFrame.Shape.NoFrame)
        _test_inner = QWidget()
        _test_vl = QVBoxLayout(_test_inner)
        _test_vl.setContentsMargins(4, 2, 4, 2)
        _test_vl.setSpacing(2)
        for idx, (key, (short_label, tip)) in enumerate(_test_labels.items()):
            rb = QRadioButton(short_label)
            rb.setToolTip(tip)
            rb.setProperty("pwr_key", key)          # store full key for run_power lookup
            rb.setStyleSheet(
                "QRadioButton { font-size: 13px; padding: 4px 6px; border-radius: 5px; } "
                "QRadioButton:checked { background: #EFF3F8; color: #1B5E3B; font-weight: 600; } "
                "QRadioButton:hover { background: #F8F7F5; }"
            )
            if idx == 0: rb.setChecked(True)
            self.p_test.addButton(rb, idx)
            _test_vl.addWidget(rb)
        _test_scroll.setWidget(_test_inner)
        cl.addWidget(_test_scroll)

        # ── Dynamic tip label (updates when test changes) ─────────────────────
        self.lbl_test_explain = QLabel()
        self.lbl_test_explain.setObjectName("InfoLabel")
        self.lbl_test_explain.setWordWrap(True)
        self.lbl_test_explain.setText(list(_test_labels.values())[0][1])
        cl.addWidget(self.lbl_test_explain)

        # ── Separator ─────────────────────────────────────────────────────────
        sep = QFrame(); sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet("color: #D1D5DB;"); cl.addWidget(sep)

        # ── Dynamic effect-size block ──────────────────────────────────────────
        self._pwr_es_row = QHBoxLayout()
        self.lbl_es = QLabel("Effect Size:")
        self.lbl_es.setMinimumWidth(240)
        self.p_es = QDoubleSpinBox()
        self.p_es.setMinimumWidth(100)
        self.p_es.setDecimals(3)
        self.lbl_es_conv = QLabel()          # shows "Small=.20  Medium=.50  Large=.80"
        self.lbl_es_conv.setStyleSheet("color: #6B7280; font-size: 12px;")
        self._pwr_es_row.addWidget(self.lbl_es)
        self._pwr_es_row.addWidget(self.p_es)
        self._pwr_es_row.addWidget(self.lbl_es_conv)
        self._pwr_es_row.addStretch()
        cl.addLayout(self._pwr_es_row)

        # ── Alpha ─────────────────────────────────────────────────────────────
        alp_row = QHBoxLayout()
        alp_row.addWidget(QLabel("Alpha Error (α):"))
        self.p_alp = QDoubleSpinBox()
        self.p_alp.setRange(0.001, 0.20); self.p_alp.setValue(0.05)
        self.p_alp.setDecimals(3); self.p_alp.setMinimumWidth(100)
        alp_hint = QLabel("  Standard = .05 (one-tailed: .025 per tail)")
        alp_hint.setStyleSheet("color:#6B7280; font-size:12px;")
        alp_row.addWidget(self.p_alp); alp_row.addWidget(alp_hint); alp_row.addStretch()
        cl.addLayout(alp_row)

        # ── Tails selector (shown for Correlation and t-tests) ────────────────
        tail_row = QHBoxLayout(); tail_row.setSpacing(6)
        self.lbl_tails = QLabel("Tails:")
        self.lbl_tails.setMinimumWidth(180)
        self.p_tails = QComboBox()
        self.p_tails.setMinimumWidth(220)
        self.p_tails.addItems(["Two-tailed (H\u2081: ρ \u2260 0 / d \u2260 0)", "One-tailed (H\u2081: ρ > 0 / d > 0)"])
        tail_hint = QLabel("  One-tailed: only when direction specified a priori")
        tail_hint.setStyleSheet("color:#6B7280; font-size:12px;")
        tail_row.addWidget(self.lbl_tails); tail_row.addWidget(self.p_tails)
        tail_row.addWidget(tail_hint); tail_row.addStretch()
        cl.addLayout(tail_row)

        # ── Power ─────────────────────────────────────────────────────────────
        pwr_row = QHBoxLayout()
        self.lbl_pwr = QLabel("Target Power (1−β):")
        self.lbl_pwr.setMinimumWidth(180)
        self.p_pwr = QDoubleSpinBox()
        self.p_pwr.setRange(0.10, 0.99); self.p_pwr.setValue(0.80)
        self.p_pwr.setDecimals(2); self.p_pwr.setMinimumWidth(100)
        pwr_hint = QLabel("  Standard = .80  |  High-stakes studies: .90 or .95")
        pwr_hint.setStyleSheet("color:#6B7280; font-size:12px;")
        pwr_row.addWidget(self.lbl_pwr); pwr_row.addWidget(self.p_pwr)
        pwr_row.addWidget(pwr_hint); pwr_row.addStretch()
        cl.addLayout(pwr_row)

        # ── Known N (post-hoc / sensitivity) ─────────────────────────────────
        n_row = QHBoxLayout()
        self.lbl_n_given = QLabel("Sample Size You Have (N):")
        self.lbl_n_given.setMinimumWidth(220)
        self.p_n_given = QSpinBox()
        self.p_n_given.setRange(2, 1_000_000); self.p_n_given.setValue(100)
        self.p_n_given.setMinimumWidth(100)
        n_row.addWidget(self.lbl_n_given); n_row.addWidget(self.p_n_given); n_row.addStretch()
        cl.addLayout(n_row)

        # ── Test-specific extra inputs ─────────────────────────────────────────
        # Groups / DF / predictors generic row
        grp_row = QHBoxLayout()
        self.lbl_groups = QLabel("Number of Groups:")
        self.lbl_groups.setMinimumWidth(220)
        self.p_groups = QSpinBox()
        self.p_groups.setRange(1, 500); self.p_groups.setValue(3)
        self.p_groups.setMinimumWidth(100)
        grp_row.addWidget(self.lbl_groups); grp_row.addWidget(self.p_groups); grp_row.addStretch()
        cl.addLayout(grp_row)

        # Total predictors (regression interaction)
        tpred_row = QHBoxLayout()
        self.lbl_total_preds = QLabel("Total Predictors in Full Model:")
        self.lbl_total_preds.setMinimumWidth(220)
        self.p_total_preds = QSpinBox()
        self.p_total_preds.setRange(1, 200); self.p_total_preds.setValue(5)
        self.p_total_preds.setMinimumWidth(100)
        tpred_row.addWidget(self.lbl_total_preds); tpred_row.addWidget(self.p_total_preds); tpred_row.addStretch()
        cl.addLayout(tpred_row)

        # Two-way ANOVA: Factor A levels
        fa_row = QHBoxLayout()
        self.lbl_factor_a = QLabel("Factor A — Number of Levels:")
        self.lbl_factor_a.setMinimumWidth(220)
        self.p_factor_a = QSpinBox(); self.p_factor_a.setRange(2, 50); self.p_factor_a.setValue(2)
        self.p_factor_a.setMinimumWidth(100)
        fa_row.addWidget(self.lbl_factor_a); fa_row.addWidget(self.p_factor_a); fa_row.addStretch()
        cl.addLayout(fa_row)

        # Two-way ANOVA: Factor B levels
        fb_row = QHBoxLayout()
        self.lbl_factor_b = QLabel("Factor B — Number of Levels:")
        self.lbl_factor_b.setMinimumWidth(220)
        self.p_factor_b = QSpinBox(); self.p_factor_b.setRange(2, 50); self.p_factor_b.setValue(3)
        self.p_factor_b.setMinimumWidth(100)
        fb_row.addWidget(self.lbl_factor_b); fb_row.addWidget(self.p_factor_b); fb_row.addStretch()
        cl.addLayout(fb_row)

        # Two-way ANOVA: which effect
        fe_row = QHBoxLayout()
        self.lbl_twoway_effect = QLabel("Effect to Power:")
        self.lbl_twoway_effect.setMinimumWidth(220)
        self.p_twoway_effect = QComboBox()
        self.p_twoway_effect.setMinimumWidth(240)
        self.p_twoway_effect.addItems(["Main Effect of Factor A", "Main Effect of Factor B", "Interaction (A × B)"])
        fe_row.addWidget(self.lbl_twoway_effect); fe_row.addWidget(self.p_twoway_effect); fe_row.addStretch()
        cl.addLayout(fe_row)

        # Logistic: baseline event rate
        lp0_row = QHBoxLayout()
        self.lbl_logistic_p0 = QLabel("Baseline Event Rate p₀ (at mean X):")
        self.lbl_logistic_p0.setMinimumWidth(260)
        self.p_logistic_p0 = QDoubleSpinBox()
        self.p_logistic_p0.setRange(0.01, 0.99); self.p_logistic_p0.setValue(0.50)
        self.p_logistic_p0.setSingleStep(0.05); self.p_logistic_p0.setMinimumWidth(100)
        lp0_hint = QLabel("  Proportion of outcome=1 when X is at its mean")
        lp0_hint.setStyleSheet("color:#6B7280; font-size:12px;")
        lp0_row.addWidget(self.lbl_logistic_p0); lp0_row.addWidget(self.p_logistic_p0)
        lp0_row.addWidget(lp0_hint); lp0_row.addStretch()
        cl.addLayout(lp0_row)

        # Logistic: R² of predictor with covariates
        lr2_row = QHBoxLayout()
        self.lbl_logistic_r2 = QLabel("R² of X with Other Predictors:")
        self.lbl_logistic_r2.setMinimumWidth(260)
        self.p_logistic_r2 = QDoubleSpinBox()
        self.p_logistic_r2.setRange(0.0, 0.95); self.p_logistic_r2.setValue(0.0)
        self.p_logistic_r2.setSingleStep(0.05); self.p_logistic_r2.setMinimumWidth(100)
        lr2_hint = QLabel("  0 if X is the only predictor (no multicollinearity)")
        lr2_hint.setStyleSheet("color:#6B7280; font-size:12px;")
        lr2_row.addWidget(self.lbl_logistic_r2); lr2_row.addWidget(self.p_logistic_r2)
        lr2_row.addWidget(lr2_hint); lr2_row.addStretch()
        cl.addLayout(lr2_row)

        # Mediation note
        self.lbl_mediation_note = QLabel(
            "⚠️ <b>No closed-form power formula exists for mediation.</b><br>"
            "Power for the indirect effect (a×b) depends on both the a and b paths jointly and is "
            "best estimated by Monte Carlo simulation. As a practical heuristic: bootstrapped mediation "
            "analyses are commonly recommended to have N ≥ 200 (Fritz &amp; MacKinnon, 2007; Schoemann et al., 2017). "
            "Alternatively, power each path individually using the Correlation or Regression options above, "
            "then take the more conservative (lower) N."
        )
        self.lbl_mediation_note.setWordWrap(True)
        self.lbl_mediation_note.setObjectName("InfoLabel")
        cl.addWidget(self.lbl_mediation_note)

        # ── Run button ────────────────────────────────────────────────────────
        sep2 = QFrame(); sep2.setFrameShape(QFrame.Shape.HLine)
        sep2.setStyleSheet("color: #D1D5DB;"); cl.addWidget(sep2)
        btn = QPushButton("▶  Calculate Power")
        self._btn_run_power = btn
        btn.setMinimumHeight(36)
        btn.clicked.connect(self.run_power)
        cl.addLayout(self._btn_row(btn))

        cl.addStretch()

        # ── Wire up the dynamic update ─────────────────────────────────────────
        def update_power_inputs():
            # FIX: read from QButtonGroup (radio buttons) not QComboBox
            _tb = self.p_test.checkedButton()
            _mb = self.p_mode.checkedButton()
            t    = _tb.property('pwr_key') if _tb else self._pwr_test_keys[0]
            mode = _mb.text() if _mb else 'A Priori'
            cfg  = self._pwr_cfg.get(t, {})

            is_apriori     = mode.startswith("A Priori")
            is_posthoc     = mode.startswith("Post-Hoc")
            is_sensitivity = mode.startswith("Sensitivity")
            is_twoway      = "Two-Way" in t
            is_logistic    = "Logistic" in t
            is_mediation   = "Mediation" in t
            is_interaction = "Interaction" in t and "ANOVA" not in t

            # Update tip label
            self.lbl_test_explain.setText(cfg.get("tip", ""))

            # Hide everything first, then show only what this test needs
            all_optional = [
                self.lbl_es, self.p_es, self.lbl_es_conv,
                self.lbl_pwr, self.p_pwr,
                self.lbl_n_given, self.p_n_given,
                self.lbl_groups, self.p_groups,
                self.lbl_total_preds, self.p_total_preds,
                self.lbl_factor_a, self.p_factor_a,
                self.lbl_factor_b, self.p_factor_b,
                self.lbl_twoway_effect, self.p_twoway_effect,
                self.lbl_logistic_p0, self.p_logistic_p0,
                self.lbl_logistic_r2, self.p_logistic_r2,
                self.lbl_mediation_note,
                self.lbl_tails, self.p_tails,
            ]
            for w in all_optional:
                w.setVisible(False)

            # Tails selector: shown for Correlation and t-tests, hidden otherwise
            show_tails = ("Correlation" in t) or ("Independent" in t) or ("Paired" in t)
            self.lbl_tails.setVisible(show_tails)
            self.p_tails.setVisible(show_tails)

            if is_mediation:
                self.lbl_mediation_note.setVisible(True)
                return

            # Effect-size range always follows the selected test (also in sensitivity mode, where the box is hidden), so a value
            # left over from another test family (e.g. an odds ratio of 2.0 -> Pearson r) is never silently clamped and used.
            es_min  = cfg.get("es_min",  0.01)
            es_max  = cfg.get("es_max",  5.0)
            es_val  = cfg.get("es_val",  0.30)
            _es_old = self.p_es.value()
            _test_changed = getattr(self, '_pwr_last_test', None) != t
            self._pwr_last_test = t
            self.p_es.setRange(es_min, es_max)
            if _test_changed or not (es_min <= _es_old <= es_max):
                self.p_es.setValue(es_val)
            # Effect size — always shown unless sensitivity (ES is the output)
            if not is_sensitivity:
                es_lbl = cfg.get("es_label", "Effect Size:")
                es_hint = cfg.get("es_hint", "")
                es_step = cfg.get("es_step", 0.05)
                self.lbl_es.setText(es_lbl)
                self.p_es.setSingleStep(es_step)
                self.lbl_es_conv.setText(es_hint)
                self.lbl_es.setVisible(True)
                self.p_es.setVisible(True)
                self.lbl_es_conv.setVisible(True)

            # Power — shown unless post-hoc (power is the output)
            if not is_posthoc:
                self.lbl_pwr.setVisible(True)
                self.p_pwr.setVisible(True)

            # Known N — shown for post-hoc and sensitivity
            if is_posthoc or is_sensitivity:
                self.lbl_n_given.setVisible(True)
                self.p_n_given.setVisible(True)

            # Groups / DF / predictors
            grp_cfg = cfg.get("groups_label")
            if grp_cfg and not is_twoway and not is_logistic:
                self.lbl_groups.setText(grp_cfg)
                if cfg.get("groups_val") is not None:
                    self.p_groups.setValue(cfg["groups_val"])
                self.lbl_groups.setVisible(True)
                self.p_groups.setVisible(True)

            # Interaction regression: also show total predictors
            if is_interaction:
                self.lbl_total_preds.setVisible(True)
                self.p_total_preds.setVisible(True)

            # Two-way ANOVA specific
            if is_twoway:
                self.lbl_factor_a.setVisible(True); self.p_factor_a.setVisible(True)
                self.lbl_factor_b.setVisible(True); self.p_factor_b.setVisible(True)
                self.lbl_twoway_effect.setVisible(True); self.p_twoway_effect.setVisible(True)

            # Logistic specific
            if is_logistic:
                self.lbl_logistic_p0.setVisible(True); self.p_logistic_p0.setVisible(True)
                self.lbl_logistic_r2.setVisible(True); self.p_logistic_r2.setVisible(True)

        # FIX: QButtonGroup signal for radio buttons
        def _update_test_explain():
            update_power_inputs()
            btn = self.p_test.checkedButton()
            if btn and hasattr(self, 'lbl_test_explain'):
                key = btn.property('pwr_key') or ''
                # Find tip from _test_labels dict built during init
                tip = btn.toolTip()
                self.lbl_test_explain.setText(tip)
        self.p_test.buttonClicked.connect(lambda _: _update_test_explain())
        self.p_mode.buttonClicked.connect(lambda _: update_power_inputs())
        update_power_inputs()   # initial state

        power_reference_html = (
            "<b>Alpha (α):</b> False-positive rate. Standard = .05<br>"
            "<b>Power (1−β):</b> Probability of detecting a real effect. Standard = .80<br><br>"
            "<b>Effect Size Conventions (Cohen, 1988):</b><br>"
            "• T-tests — <i>d:</i> .20 / .50 / .80<br>"
            "• ANOVA — <i>f:</i> .10 / .25 / .40<br>"
            "• Regression — <i>f²:</i> .02 / .15 / .35<br>"
            "• Correlation — <i>r:</i> .10 / .30 / .50<br>"
            "• Chi-Square — <i>w:</i> .10 / .30 / .50<br>"
            "<small>(Small / Medium / Large)</small><br><br>"
            "<b>Two-Way ANOVA:</b> Power each effect separately — main effects and interaction "
            "typically require different Ns.<br><br>"
            "<b>Logistic OR→f conversion:</b> Use Peduzzi et al. (1996) rule: minimum 10 events "
            "per predictor variable.<br><br>"
            "<b>Tip:</b> The power curve graph shows where your effect falls on a "
            "Small/Medium/Large ruler."
        )
        tab, self.power_tabs = self.create_split_module(
            cw, bank=self.build_reference_panel("📏 Power Reference", power_reference_html)
        )
        self.tabs.addWidget(tab)

        # Force an immediate layout pass so all dynamically-shown widgets are
        # positioned correctly before the user first clicks the Power tab.
        # Without this, widgets added to QHBoxLayout rows inside a scroll area
        # may not render until the tab is activated for the first time.
        cw.show()
        cw.updateGeometry()
        update_power_inputs()   # re-run after widget is parented to ensure visibility flags stick

    def _btn_row(self, *btns):
        """Helper: returns a QHBoxLayout with buttons left-aligned."""
        row = QHBoxLayout()
        for b in btns:
            row.addWidget(b)
        row.addStretch()
        return row

    def run_power(self):
        self._lock_run_btn('_btn_run_power', 'Running…')
        QTimer.singleShot(50, lambda: self._unlock_run_btn('_btn_run_power', '▶  Calculate Power'))
        # Power analysis does not require a loaded dataset (pure calculation)
        # but we still add the guard for consistency with all other run_* functions
        # (some power tests use N-from-data mode in future extensions)
        # Load power classes lazily (deferred from module level to preserve fast startup)
        if not _lazy_load_power():
            QMessageBox.critical(self, "Missing Library",
                "statsmodels is required for power analysis.\n"
                "Install with: pip install statsmodels")
            return
        try:
            from scipy.optimize import brentq
            # FIX: read from QButtonGroup
            _tb = self.p_test.checkedButton()
            _mb = self.p_mode.checkedButton()
            t    = _tb.property('pwr_key') if _tb else self._pwr_test_keys[0]
            mode = _mb.text() if _mb else 'A Priori'
            a = self.p_alp.value()
            timestamp = datetime.now().strftime("%H:%M:%S")

            # --- Mediation: no closed-form power; show guidance only, no graph ---
            if "Mediation" in t:
                out = self.get_apa_css() + self.apa_banner() + "<h2>Mediation Power</h2>"
                out += (
                    "<div style='background:#FFFBEB; border-left:4px solid #D97706; padding:10px 14px; "
                    "margin:10px 0; font-size:13.5px; color:#78350F;'>"
                    "⚠ <b>This calculator does not compute mediation power.</b> The indirect effect (a×b) "
                    "depends jointly on two regression paths and has no simple closed-form power formula — "
                    "an honest estimate requires Monte Carlo simulation (repeatedly simulating data and running "
                    "the bootstrap mediation test), which is not implemented here. "
                    "As a starting heuristic, bootstrapped mediation analyses are commonly recommended to have "
                    "N ≥ 100 (Fritz &amp; MacKinnon, 2007). Please double-check the power of your specific <i>a</i> "
                    "and <i>b</i> paths individually — run each as its own Correlation or Regression power analysis "
                    "above — rather than relying on a single N for the whole mediation model.</div>"
                )
                tv = ResultView(); tv.setHtml(out)
                self.power_tabs.addTab(tv, f"Power Calculation ({timestamp})")
                self.power_tabs.setCurrentIndex(self.power_tabs.count() - 1)
                return

            es = self.p_es.value()
            p = self.p_pwr.value()
            n_given = self.p_n_given.value()

            def get_power(N, effect_size, pwr_val_unused=None):
                """Returns achieved power for a given N and effect size. The single
                source of truth that get_size_for_power / get_power_for_n /
                get_min_es_for_n all invert via root-finding, so each test family's
                statistical logic lives in exactly one place."""
                if N is None or N <= 1 or np.isnan(N):
                    return np.nan
                if "Independent" in t:
                    # equal groups of N/2: delta = d * sqrt(N/4), df = N - 2
                    if N <= 2: return np.nan
                    return _t_power(effect_size * np.sqrt(N / 4.0), N - 2, a, self.p_tails.currentIndex() == 0)
                elif "Paired" in t:
                    # delta = dz * sqrt(N), df = N - 1
                    return _t_power(effect_size * np.sqrt(N), N - 1, a, self.p_tails.currentIndex() == 0)
                elif "ANOVA" in t and "One-Way" in t:
                    g = max(1, self.p_groups.value())
                    return libs.FTestAnovaPower().power(effect_size=effect_size, nobs=N, alpha=a, k_groups=g)
                elif "Two-Way" in t:
                    la, lb = max(2, self.p_factor_a.value()), max(2, self.p_factor_b.value())
                    total_cells = la * lb
                    eff = self.p_twoway_effect.currentText()
                    df_num = (la - 1) if "Factor A" in eff else (lb - 1) if "Factor B" in eff else (la - 1) * (lb - 1)
                    df_denom = N - total_cells
                    if df_denom <= 0:
                        return np.nan
                    nc = (effect_size**2) * N
                    fcrit = stats.f.ppf(1 - a, df_num, df_denom)
                    return 1 - stats.ncf.cdf(fcrit, df_num, df_denom, nc)
                elif "Omnibus" in t:
                    u = max(1, self.p_groups.value())
                    v = N - u - 1
                    if v <= 0: return np.nan
                    nc = effect_size * N
                    fcrit = stats.f.ppf(1 - a, u, v)
                    return 1 - stats.ncf.cdf(fcrit, u, v, nc)
                elif "Interaction" in t:
                    u_tested = self.p_groups.value()
                    u_total = self.p_total_preds.value()
                    df_num = u_tested if u_tested > 0 else u_total
                    v = N - u_total - 1
                    if v <= 0: return np.nan
                    nc = effect_size * N
                    fcrit = stats.f.ppf(1 - a, df_num, v)
                    return 1 - stats.ncf.cdf(fcrit, df_num, v, nc)
                elif "Logistic" in t:
                    p0 = self.p_logistic_p0.value()
                    r2_other = self.p_logistic_r2.value()
                    OR = effect_size   # for logistic, ES spinbox holds the odds ratio
                    if OR <= 0: return np.nan
                    beta = abs(np.log(OR))   # an OR below 1 is as detectable as its reciprocal
                    z_alpha = stats.norm.ppf(1 - a/2)
                    inner = N * p0 * (1 - p0) * (beta**2) * (1 - r2_other)
                    if inner < 0: return np.nan
                    z_stat = np.sqrt(inner) - z_alpha
                    return stats.norm.cdf(z_stat)
                elif "Correlation" in t:
                    # Exact power for a bivariate-normal sample (G*Power "Correlation: Bivariate normal model", exact distribution of r)
                    two_tailed = self.p_tails.currentIndex() == 0
                    return _corr_power_exact(abs(effect_size), N, a, two_tailed)
                elif "Chi-Square" in t:
                    # FIX: use df from groups spinbox (df = n_bins - 1, so n_bins = df + 1)
                    df_chi = max(1, self.p_groups.value())
                    return libs.GofChisquarePower().power(effect_size=effect_size, nobs=N, alpha=a, n_bins=df_chi + 1)
                return np.nan

            def get_size_for_power(pwr_val, effect_size=None):
                """A priori: solve for N given a target power and effect size."""
                es_use = effect_size if effect_size is not None else es
                if "Logistic" in t:
                    p0 = self.p_logistic_p0.value()
                    r2_other = self.p_logistic_r2.value()
                    OR = es_use   # ES spinbox holds the odds ratio for logistic
                    if OR <= 0 or abs(np.log(OR)) < 1e-12: return np.nan
                    beta = np.log(OR)
                    z_alpha = stats.norm.ppf(1 - a/2)
                    z_power = stats.norm.ppf(pwr_val)
                    n_req = ((z_alpha + z_power)**2) / (p0 * (1 - p0) * beta**2) / max(1e-9, (1 - r2_other))
                    return np.ceil(n_req)
                if "Independent" in t or "Paired" in t:
                    # smallest N (Independent: per-group n, total = 2n) whose power reaches the target
                    two = self.p_tails.currentIndex() == 0
                    if abs(es_use) < 1e-12: return np.nan
                    if "Independent" in t:
                        pw = lambda n: _t_power(es_use * np.sqrt(n / 2.0), 2 * n - 2, a, two)
                        n_lo = 2
                    else:
                        pw = lambda n: _t_power(es_use * np.sqrt(n), n - 1, a, two)
                        n_lo = 2
                    if pw(n_lo) >= pwr_val: return float(n_lo * (2 if "Independent" in t else 1))
                    n_hi = n_lo
                    while pw(n_hi) < pwr_val:
                        n_hi *= 2
                        if n_hi > 1e8: return np.nan
                    while n_hi - n_lo > 1:
                        mid = (n_lo + n_hi) // 2
                        if pw(mid) >= pwr_val: n_hi = mid
                        else: n_lo = mid
                    return float(n_hi * (2 if "Independent" in t else 1))
                elif "ANOVA" in t and "One-Way" in t:
                    g = max(1, self.p_groups.value())
                    # statsmodels' nobs is the TOTAL sample size (df2 = nobs - k); round up to a balanced design (multiple of k)
                    _n_tot = libs.FTestAnovaPower().solve_power(effect_size=es_use, alpha=a, power=pwr_val, k_groups=g)
                    return float(np.ceil(np.ceil(_n_tot) / g) * g)
                elif "Two-Way" in t:
                    la, lb = max(2, self.p_factor_a.value()), max(2, self.p_factor_b.value())
                    total_cells = la * lb
                    def objective(N):
                        pw = get_power(N, es_use)
                        return (pw if not np.isnan(pw) else -1.0) - pwr_val
                    lo = total_cells + 2
                    if objective(lo) >= 0: return lo
                    try:
                        return np.ceil(brentq(objective, lo, 200000))
                    except Exception:
                        return np.nan
                elif "Omnibus" in t:
                    u = max(1, self.p_groups.value())
                    def objective(N):
                        pw = get_power(N, es_use)
                        return (pw if not np.isnan(pw) else -1.0) - pwr_val
                    if objective(u + 2) >= 0: return u + 2
                    try:
                        return np.ceil(brentq(objective, u + 2, 200000))
                    except Exception:
                        return np.nan
                elif "Interaction" in t:
                    u_total = self.p_total_preds.value()
                    def objective(N):
                        pw = get_power(N, es_use)
                        return (pw if not np.isnan(pw) else -1.0) - pwr_val
                    if objective(u_total + 2) >= 0: return u_total + 2
                    try:
                        return np.ceil(brentq(objective, u_total + 2, 200000))
                    except Exception:
                        return np.nan
                elif "Correlation" in t:
                    # smallest integer N whose EXACT power reaches the target (start from the Fisher-z estimate, then adjust)
                    two_tailed = self.p_tails.currentIndex() == 0
                    tails = 2 if two_tailed else 1
                    if not (0 < abs(es_use) < 1): return np.nan
                    n0 = int(np.ceil(((stats.norm.ppf(1 - a / tails) + stats.norm.ppf(pwr_val)) / np.arctanh(abs(es_use))) ** 2 + 3))
                    n = max(5, n0)
                    while n < 100000 and _corr_power_exact(abs(es_use), n, a, two_tailed) < pwr_val:
                        n += 1
                    while n > 5 and _corr_power_exact(abs(es_use), n - 1, a, two_tailed) >= pwr_val:
                        n -= 1
                    return float(n)
                elif "Chi-Square" in t:
                    df_chi = max(1, self.p_groups.value())
                    return np.ceil(libs.GofChisquarePower().solve_power(effect_size=es_use, alpha=a, power=pwr_val, n_bins=df_chi + 1))
                return np.nan

            def get_min_es_for_n(N, pwr_val):
                """Sensitivity: the smallest effect size whose power at the fixed N reaches the target. Power is monotone in the
                effect size, so the root is bracketed on a fine grid (non-finite evaluations are skipped, never treated as 0 or 1)
                and then refined with Brent's method. For logistic regression the effect size is an odds ratio > 1."""
                if "Logistic" in t:
                    grid = np.exp(np.linspace(np.log(1.0001), np.log(100.0), 400))
                elif "Correlation" in t:
                    grid = np.linspace(1e-4, 0.9999, 400)
                else:
                    grid = np.exp(np.linspace(np.log(1e-4), np.log(10.0), 400))
                def pw(es_):
                    try:
                        v = get_power(N, float(es_))
                        return float(v) if v is not None and np.isfinite(v) else np.nan
                    except Exception:
                        return np.nan
                vals = np.array([pw(g) for g in grid])
                ok = np.isfinite(vals)
                hit = np.nonzero(ok & (vals >= pwr_val))[0]
                if len(hit) == 0:
                    return np.nan                 # even a very large effect cannot reach this power at this N
                j = int(hit[0])
                if j == 0:
                    return float(grid[0])
                below = np.nonzero(ok[:j] & (vals[:j] < pwr_val))[0]
                if len(below) == 0:
                    return float(grid[j])
                lo, hi = float(grid[below[-1]]), float(grid[j])
                try:
                    return brentq(lambda e: pw(e) - pwr_val, lo, hi, xtol=1e-10)
                except Exception:
                    return hi

            # ── G*Power-style results table helper ────────────────────────────
            def _nc_param(N, effect_size):
                """Noncentrality parameter λ (or δ for t-tests) — G*Power reports this."""
                if N is None or np.isnan(N): return np.nan
                if "Independent" in t:
                    # δ = d * sqrt(N/4)  for equal-n design
                    return effect_size * np.sqrt(N / 4)
                elif "Paired" in t:
                    return effect_size * np.sqrt(N)
                elif "One-Way" in t or "Two-Way" in t:
                    return effect_size**2 * N
                elif "Omnibus" in t or "Interaction" in t:
                    return effect_size * N
                elif "Correlation" in t:
                    return np.arctanh(effect_size) * np.sqrt(N - 3)
                elif "Chi-Square" in t:
                    return effect_size**2 * N
                elif "Logistic" in t:
                    if effect_size <= 0: return np.nan
                    p0 = self.p_logistic_p0.value(); r2o = self.p_logistic_r2.value()
                    return float(np.sqrt(max(0.0, N * p0 * (1 - p0) * np.log(effect_size) ** 2 * (1 - r2o))))
                return np.nan

            def _critical_val(N, effect_size):
                """Critical test statistic threshold — matches G*Power 'Critical t / F / χ²' output."""
                try:
                    if "Independent" in t:
                        tails_t = 2 if self.p_tails.currentIndex() == 0 else 1
                        df = N - 2
                        return stats.t.ppf(1 - a / tails_t, df) if df > 0 else np.nan
                    elif "Paired" in t:
                        tails_t = 2 if self.p_tails.currentIndex() == 0 else 1
                        df = N - 1
                        return stats.t.ppf(1 - a / tails_t, df) if df > 0 else np.nan
                    elif "One-Way" in t:
                        g = max(2, self.p_groups.value())
                        df1, df2 = g - 1, N - g
                        return stats.f.ppf(1 - a, df1, df2) if df2 > 0 else np.nan
                    elif "Omnibus" in t:
                        u = max(1, self.p_groups.value())
                        df1, df2 = u, N - u - 1
                        return stats.f.ppf(1 - a, df1, df2) if df2 > 0 else np.nan
                    elif "Two-Way" in t:
                        la, lb = max(2, self.p_factor_a.value()), max(2, self.p_factor_b.value())
                        eff = self.p_twoway_effect.currentText()
                        df1 = (la - 1) if "Factor A" in eff else (lb - 1) if "Factor B" in eff else (la - 1) * (lb - 1)
                        df2 = N - la * lb
                        return stats.f.ppf(1 - a, df1, df2) if df2 > 0 else np.nan
                    elif "Interaction" in t:
                        u_test = self.p_groups.value() or self.p_total_preds.value()
                        df2 = N - self.p_total_preds.value() - 1
                        return stats.f.ppf(1 - a, u_test, df2) if df2 > 0 else np.nan
                    elif "Correlation" in t:
                        # critical |r| of the exact test (G*Power reports the critical r)
                        tails_t = 2 if self.p_tails.currentIndex() == 0 else 1
                        df = N - 2
                        if df <= 0: return np.nan
                        tc = stats.t.ppf(1 - a / tails_t, df)
                        return tc / np.sqrt(tc ** 2 + df)
                    elif "Logistic" in t:
                        return stats.norm.ppf(1 - a / 2)
                    elif "Chi-Square" in t:
                        df = max(1, self.p_groups.value())
                        return stats.chi2.ppf(1 - a, df)
                except Exception:
                    pass
                return np.nan

            def _df_string(N, effect_size):
                """Degrees of freedom string for the G*Power table."""
                try:
                    if "Independent" in t:   return f"df = {int(N) - 2}"
                    elif "Paired" in t:       return f"df = {int(N) - 1}"
                    elif "One-Way" in t:
                        g = max(2, self.p_groups.value())
                        return f"df₁ = {g-1}, df₂ = {int(N)-g}"
                    elif "Two-Way" in t:
                        la, lb = max(2,self.p_factor_a.value()), max(2,self.p_factor_b.value())
                        eff = self.p_twoway_effect.currentText()
                        df1 = (la-1) if "Factor A" in eff else (lb-1) if "Factor B" in eff else (la-1)*(lb-1)
                        df2 = int(N) - la*lb
                        return f"df₁ = {df1}, df₂ = {df2}"
                    elif "Omnibus" in t:
                        u = max(1, self.p_groups.value())
                        return f"df₁ = {u}, df₂ = {int(N)-u-1}"
                    elif "Interaction" in t:
                        u_test = self.p_groups.value(); u_tot = self.p_total_preds.value()
                        return f"df₁ = {u_test}, df₂ = {int(N)-u_tot-1}"
                    elif "Correlation" in t:  return f"df = {int(N) - 2}"
                    elif "Chi-Square" in t:   return f"df = {max(1,self.p_groups.value())}"
                except Exception:
                    pass
                return "—"

            # ── Convention lookup (for G*Power-style ES table) ─────────────────
            _gp_conv = {
                "Independent": ("Cohen's d",  0.20, 0.50, 0.80, "d = (M₁−M₂) / SD_pooled"),
                "Paired":      ("Cohen's d",  0.20, 0.50, 0.80, "d = M_diff / SD_diff"),
                "One-Way":     ("Cohen's f",  0.10, 0.25, 0.40, "f = σ_means / σ_within"),
                "Two-Way":     ("Cohen's f",  0.10, 0.25, 0.40, "f = σ_means / σ_within"),
                "Omnibus":     ("Cohen's f²", 0.02, 0.15, 0.35, "f² = R² / (1 − R²)"),
                "Interaction": ("Cohen's f²", 0.02, 0.15, 0.35, "f² = ΔR² / (1 − R²_full)"),
                "Logistic":    ("Odds Ratio",  None, None, None, "OR = exp(β); enter per 1-SD change"),
                "Correlation": ("Pearson r",  0.10, 0.30, 0.50, "Fisher's Z transform: Z' = arctanh(r)"),
                "Chi-Square":  ("Cohen's w",  0.10, 0.30, 0.50, "w = √Σ[(p_obs−p_exp)²/p_exp]"),
            }
            conv_label, conv_sm, conv_md, conv_lg, conv_formula = ("", None, None, None, "")
            for key, val in _gp_conv.items():
                if key in t:
                    conv_label, conv_sm, conv_md, conv_lg, conv_formula = val
                    break

            out = self.get_apa_css() + self.apa_banner() + (
                f"<h2>Power Analysis — {t.split('(')[0].strip()}</h2>"
                f"<p style='color:#6B7280; font-size:13px; margin-top:0;'>"
                f"Analysis mode: <b>{mode.split('—')[0].strip()}</b> &nbsp;|&nbsp; "
                f"α = {a} &nbsp;|&nbsp; Tails: {self.p_tails.currentText().split('(')[0].strip() if hasattr(self,'p_tails') and self.lbl_tails.isVisible() else 'N/A'}"
                f"</p>"
            )

            graph_x_var = "n"
            es_class = ""          # Cohen category of the effect size (defined only for families with conventions)
            n_for_plot, p_for_plot = None, None
            mde = np.nan  # initialise so sensitivity mode can reference it later

            # ── Mode-specific computation & G*Power-style results block ──────────
            if mode.startswith("A Priori"):
                n = get_size_for_power(p)
                if pd.isna(n) or np.isnan(n):
                    out += "<p style='font-size:18px;font-weight:bold;color:#B85450;'>Calculation failed — effect size or design is out of computable range. Check that the selected effect size and design parameters are within the supported range.</p>"
                else:
                    n_int = int(n)
                    achieved_chk = get_power(n_int, es)
                    nc  = _nc_param(n_int, es)
                    crit = _critical_val(n_int, es)
                    dfs  = _df_string(n_int, es)
                    beta = 1.0 - p

                    out += (
                        "<div style='background:#EFF3F8;border:1px solid #C5C2BE;border-radius:6px;"
                        "padding:16px 20px;margin:12px 0;'>"
                        "<h3 style='margin:0 0 10px 0;color:#1B5E3B;'>📊 G*Power Results Summary</h3>"
                        "<table class='apa' style='width:100%;'>"
                        "<tr><th colspan='2' style='background:#F8F7F5;text-align:left;padding:6px 10px;'>Input Parameters</th></tr>"
                        f"<tr><td>Test family</td><td><b>{t}</b></td></tr>"
                        f"<tr><td>Effect size ({conv_label or 'ES'})</td><td><b>{es:.4f}</b></td></tr>"
                        f"<tr><td>α err prob</td><td><b>{a:.4f}</b></td></tr>"
                        f"<tr><td>Power (1−β err prob)</td><td><b>{p:.4f}</b></td></tr>"
                    )
                    if "ANOVA" in t and "One-Way" in t:
                        out += f"<tr><td>Number of groups</td><td><b>{self.p_groups.value()}</b></td></tr>"
                    if "Two-Way" in t:
                        out += (f"<tr><td>Factor A levels</td><td><b>{self.p_factor_a.value()}</b></td></tr>"
                                f"<tr><td>Factor B levels</td><td><b>{self.p_factor_b.value()}</b></td></tr>")
                    if "Omnibus" in t or "Interaction" in t:
                        out += f"<tr><td>Predictors (total)</td><td><b>{self.p_total_preds.value()}</b></td></tr>"

                    out += (
                        "<tr><th colspan='2' style='background:#F8F7F5;text-align:left;padding:6px 10px;'>Output Parameters</th></tr>"
                        f"<tr><td>Noncentrality parameter λ / δ</td><td><b>{nc:.4f}</b></td></tr>"
                        f"<tr><td>Critical value</td><td><b>{crit:.4f}</b></td></tr>"
                        f"<tr><td>Degrees of freedom</td><td><b>{dfs}</b></td></tr>"
                        f"<tr><td style='font-size:15px;font-weight:bold;color:#1B5E3B;'>Total sample size (N)</td>"
                        f"<td style='font-size:18px;font-weight:bold;color:#334155;'>{n_int}</td></tr>"
                        f"<tr><td>Actual achieved power</td><td><b>{achieved_chk:.4f}</b></td></tr>"
                        f"<tr><td>β err prob</td><td><b>{beta:.4f}</b></td></tr>"
                        "</table></div>"
                    )
                    n_for_plot, p_for_plot = n_int, p

            elif mode.startswith("Post-Hoc"):
                achieved = get_power(n_given, es)
                if pd.isna(achieved) or np.isnan(achieved):
                    out += "<p style='font-size:18px;font-weight:bold;color:#B85450;'>Calculation failed — N too small for this design.</p>"
                else:
                    nc   = _nc_param(n_given, es)
                    crit = _critical_val(n_given, es)
                    dfs  = _df_string(n_given, es)
                    beta = 1.0 - achieved
                    color_pow = "#334155" if achieved >= 0.80 else "#C89A4A" if achieved >= 0.50 else "#B85450"
                    pwr_verdict = ("Adequate" if achieved >= 0.80
                                   else "Marginal" if achieved >= 0.60
                                   else "Underpowered")

                    out += (
                        "<div style='background:#EFF3F8;border:1px solid #C5C2BE;border-radius:6px;"
                        "padding:16px 20px;margin:12px 0;'>"
                        "<h3 style='margin:0 0 10px 0;color:#1B5E3B;'>📊 G*Power Results Summary</h3>"
                        "<table class='apa' style='width:100%;'>"
                        "<tr><th colspan='2' style='background:#F8F7F5;text-align:left;padding:6px 10px;'>Input Parameters</th></tr>"
                        f"<tr><td>Test family</td><td><b>{t}</b></td></tr>"
                        f"<tr><td>Effect size ({conv_label or 'ES'})</td><td><b>{es:.4f}</b></td></tr>"
                        f"<tr><td>α err prob</td><td><b>{a:.4f}</b></td></tr>"
                        f"<tr><td>Total sample size (N)</td><td><b>{n_given}</b></td></tr>"
                        "<tr><th colspan='2' style='background:#F8F7F5;text-align:left;padding:6px 10px;'>Output Parameters</th></tr>"
                        f"<tr><td>Noncentrality parameter λ / δ</td><td><b>{nc:.4f}</b></td></tr>"
                        f"<tr><td>Critical value</td><td><b>{crit:.4f}</b></td></tr>"
                        f"<tr><td>Degrees of freedom</td><td><b>{dfs}</b></td></tr>"
                        f"<tr><td style='font-size:15px;font-weight:bold;color:#1B5E3B;'>Power (1−β err prob)</td>"
                        f"<td style='font-size:18px;font-weight:bold;color:{color_pow};'>"
                        f"{achieved:.4f} &nbsp; {pwr_verdict}</td></tr>"
                        f"<tr><td>β err prob</td><td><b>{beta:.4f}</b></td></tr>"
                        "</table></div>"
                    )
                    if achieved < 0.80:
                        n_needed = get_size_for_power(0.80, es)
                        extra = ""
                        if not np.isnan(n_needed):
                            extra = (f" To reach 80% power with this effect size, you would need "
                                     f"<b>N = {int(n_needed)}</b> (an additional {max(0, int(n_needed) - n_given)} participants).")
                        out += (
                            "<div style='background:#FDF4F4;border-left:2px solid #B85450;padding:10px 14px;"
                            "margin:10px 0;font-size:13px;color:#7F1D1D;'>"
                            f"⚠ <b>Underpowered study.</b> Achieved power ({achieved:.3f}) is below the conventional "
                            f"0.80 threshold (Cohen, 1988). A true effect of {conv_label} = {es:.2f} had a "
                            f"{beta*100:.1f}% chance of going undetected (Type II error) in this study.{extra}</div>"
                        )
                    n_for_plot, p_for_plot = n_given, achieved

            else:  # Sensitivity
                mde = get_min_es_for_n(n_given, p)
                if pd.isna(mde) or np.isnan(mde):
                    out += "<p style='font-size:18px;font-weight:bold;color:#B85450;'>Calculation failed — no detectable effect size found in range.</p>"
                else:
                    nc   = _nc_param(n_given, mde)
                    crit = _critical_val(n_given, mde)
                    dfs  = _df_string(n_given, mde)
                    # Classify MDE against conventions
                    if conv_sm is not None:
                        mde_class = (f"&lt; Small ({conv_sm})" if mde < conv_sm
                                     else f"Small–Medium" if mde < conv_md
                                     else f"Medium–Large" if mde < conv_lg
                                     else f"&gt; Large ({conv_lg})")
                    else:
                        mde_class = "—"

                    out += (
                        "<div style='background:#EFF3F8;border:1px solid #C5C2BE;border-radius:6px;"
                        "padding:16px 20px;margin:12px 0;'>"
                        "<h3 style='margin:0 0 10px 0;color:#1B5E3B;'>📊 G*Power Results Summary</h3>"
                        "<table class='apa' style='width:100%;'>"
                        "<tr><th colspan='2' style='background:#F8F7F5;text-align:left;padding:6px 10px;'>Input Parameters</th></tr>"
                        f"<tr><td>Test family</td><td><b>{t}</b></td></tr>"
                        f"<tr><td>α err prob</td><td><b>{a:.4f}</b></td></tr>"
                        f"<tr><td>Power (1−β err prob)</td><td><b>{p:.4f}</b></td></tr>"
                        f"<tr><td>Total sample size (N)</td><td><b>{n_given}</b></td></tr>"
                        "<tr><th colspan='2' style='background:#F8F7F5;text-align:left;padding:6px 10px;'>Output Parameters</th></tr>"
                        f"<tr><td>Noncentrality parameter λ / δ</td><td><b>{nc:.4f}</b></td></tr>"
                        f"<tr><td>Critical value</td><td><b>{crit:.4f}</b></td></tr>"
                        f"<tr><td>Degrees of freedom</td><td><b>{dfs}</b></td></tr>"
                        f"<tr><td style='font-size:15px;font-weight:bold;color:#1B5E3B;'>"
                        f"Minimum detectable effect ({conv_label or 'ES'})</td>"
                        f"<td style='font-size:18px;font-weight:bold;color:#334155;'>{mde:.4f}</td></tr>"
                        f"<tr><td>Effect size classification</td><td><b>{mde_class}</b></td></tr>"
                        "</table></div>"
                    )
                    if conv_sm is not None and mde > conv_md:
                        out += (
                            "<div style='background:#FDF4F4;border-left:2px solid #B85450;padding:10px 14px;"
                            "margin:10px 0;font-size:13px;color:#7F1D1D;'>"
                            f"⚠ <b>Limited sensitivity.</b> With N = {n_given}, you can only detect effects of "
                            f"{conv_label} ≥ {mde:.3f} (medium–large or larger) at {p*100:.0f}% power. "
                            f"Smaller effects — which are common in psychological research — would likely go undetected. "
                            f"Consider increasing your sample size.</div>"
                        )
                    n_for_plot = n_given
                    graph_x_var = "es"

            # ── Effect size convention table (G*Power Appendix style) ──────────
            if conv_sm is not None:
                # Determine where user's ES falls
                es_ref = es if not mode.startswith("Sensitivity") else (mde if not np.isnan(mde) else es)
                es_class = ("Small" if es_ref < conv_md else "Medium" if es_ref < conv_lg else "Large")
                highlight = {"Small": conv_sm, "Medium": conv_md, "Large": conv_lg}[es_class]
                out += (
                    "<h3 style='margin-top:18px;'>Effect Size Conventions — Cohen (1988)</h3>"
                    "<table class='apa' style='width:auto;'>"
                    "<tr><th>Label</th><th>{conv}</th><th>Context</th></tr>"
                    "<tr{hl_s}><td>Small</td><td>{sm}</td><td>Detectable only with large N</td></tr>"
                    "<tr{hl_m}><td>Medium</td><td>{md}</td><td>Visible to a careful observer</td></tr>"
                    "<tr{hl_l}><td>Large</td><td>{lg}</td><td>Obvious to a naked eye</td></tr>"
                    "</table>"
                    "<p style='font-size:12px;color:#6B7280;margin:4px 0;'>"
                    f"<i>Formula: {conv_formula}</i></p>"
                ).format(
                    conv=conv_label,
                    sm=conv_sm, md=conv_md, lg=conv_lg,
                    hl_s=" style='background:#EFF3F8;font-weight:bold;'" if es_class == "Small" else "",
                    hl_m=" style='background:#EFF3F8;font-weight:bold;'" if es_class == "Medium" else "",
                    hl_l=" style='background:#EFF3F8;font-weight:bold;'" if es_class == "Large" else "",
                )

            # ── APA-style write-up ─────────────────────────────────────────────
            apa_txt = ""
            if mode.startswith("A Priori") and not np.isnan(n_for_plot or np.nan):
                tails_lbl = "two-tailed" if (hasattr(self,'p_tails') and self.lbl_tails.isVisible()
                                              and self.p_tails.currentIndex() == 0) else "one-tailed"
                apa_txt = (
                    f"A priori power analysis (G*Power; Faul et al., 2007) indicated that to detect a "
                    f"{(es_class.lower() + ' ') if es_class else ''}effect ({conv_label} = {es:.2f}) with {p*100:.0f}% power "
                    f"using a {tails_lbl} {t.split('(')[0].strip()} at α = {a}, a total sample size of "
                    f"<b>N = {int(n_for_plot)}</b> was required."
                )
            elif mode.startswith("Post-Hoc") and not np.isnan(p_for_plot or np.nan):
                apa_txt = (
                    f"A post-hoc power analysis indicated that with N = {n_given} and an assumed "
                    f"effect size of {conv_label} = {es:.2f} at α = {a}, the study achieved a power of "
                    f"<b>1−β = {p_for_plot:.3f}</b> for a {t.split('(')[0].strip()}."
                )
            elif mode.startswith("Sensitivity") and not np.isnan(mde):
                apa_txt = (
                    f"A sensitivity analysis indicated that with N = {n_given} and {p*100:.0f}% power "
                    f"at α = {a}, the minimum detectable effect size was "
                    f"<b>{conv_label} = {mde:.3f}</b> for a {t.split('(')[0].strip()}."
                )
            if apa_txt:
                out += (
                    "<div style='background:#EFF3F8;border-left:2px solid #334155;padding:10px 14px;"
                    "margin:14px 0;font-size:13px;'>"
                    "<b>✏ APA 7th Edition Write-Up:</b><br>"
                    f"<i>{apa_txt}</i>"
                    "<br><br><span style='color:#6B7280;font-size:11.5px;'>"
                    "Reference: Faul, F., Erdfelder, E., Lang, A.-G., &amp; Buchner, A. (2007). "
                    "G*Power 3: A flexible statistical power analysis program for the social, "
                    "behavioral, and biomedical sciences. <i>Behavior Research Methods, 39</i>, 175–191.</span>"
                    "</div>"
                )

            # ── Legend / interpretation panel ─────────────────────────────────
            out += (
                "<div class='interpret'><i>Note.</i> <b>Key Definitions (G*Power / Cohen, 1988):</b><br>"
                "<b>α (alpha):</b> Probability of a false positive (Type I error). Convention: α = .05.<br>"
                "<b>β (beta):</b> Probability of a false negative (Type II error). Convention: β = .20 → Power = .80.<br>"
                "<b>Power (1−β):</b> Probability of correctly rejecting a false H₀. Cohen's (1988) convention: ≥ .80.<br>"
                "<b>Noncentrality parameter (λ/δ):</b> How far the true distribution is from H₀; larger = easier to detect.<br>"
                "<b>Critical value:</b> The threshold the test statistic must exceed to reject H₀ at the chosen α.<br>"
                "</div>"
            )

            tv = ResultView(); tv.setHtml(out)
            self.power_tabs.addTab(tv, f"Power Calculation ({timestamp})")
            
            if MATPLOTLIB_AVAILABLE:
                # ── G*Power-style dual-panel chart ────────────────────────────────
                # Top panel  : Power curve (main analysis)
                # Bottom panel: Effect-size comparison bar chart showing where the
                #               user's effect falls relative to Small/Medium/Large
                # conventions for this test family. This makes the result visually
                # self-explanatory without the user needing to look anything up.

                is_dark = self.is_dark_mode
                bg_fig  = '#1F2937' if is_dark else '#FFFFFF'
                bg_ax   = '#374151' if is_dark else '#F9FAFB'
                fg      = '#E5E7EB' if is_dark else '#111827'
                grid_c  = '#4B5563' if is_dark else '#D1D5DB'
                curve_c = '#334155' if is_dark else '#334155'
                mark_c  = '#F87171' if is_dark else '#B85450'
                fill_c  = '#334155' if is_dark else '#EFF3F8'
                thresh_c= '#34D399' if is_dark else '#059669'
                warn_c  = '#FBBF24' if is_dark else '#D97706'

                # Effect-size convention lookup for the bottom panel
                _conv_map = {
                    "Independent": ("Cohen's d", 0.20, 0.50, 0.80),
                    "Paired":      ("Cohen's d", 0.20, 0.50, 0.80),
                    "One-Way":     ("Cohen's f", 0.10, 0.25, 0.40),
                    "Two-Way":     ("Cohen's f", 0.10, 0.25, 0.40),
                    "Omnibus":     ("Cohen's f²", 0.02, 0.15, 0.35),
                    "Interaction": ("Cohen's f²", 0.02, 0.15, 0.35),
                    "Logistic":    ("Odds Ratio", None, None, None),
                    "Correlation": ("Pearson r", 0.10, 0.30, 0.50),
                    "Chi-Square":  ("Cohen's w", 0.10, 0.30, 0.50),
                }
                conv_label, conv_sm, conv_md, conv_lg = ("", None, None, None)
                for key, val in _conv_map.items():
                    if key in t:
                        conv_label, conv_sm, conv_md, conv_lg = val
                        break

                show_conv = (conv_sm is not None) and (graph_x_var == "n") and not mode.startswith("Sensitivity")
                n_rows = 2 if show_conv else 1
                fig = Figure(figsize=(8, 9 if show_conv else 5.5))
                fig.patch.set_facecolor(bg_fig)

                ax = fig.add_subplot(n_rows, 1, 1)
                ax.set_facecolor(bg_ax)
                for spine in ax.spines.values():
                    spine.set_edgecolor(grid_c)
                ax.tick_params(colors=fg)
                ax.xaxis.label.set_color(fg)
                ax.yaxis.label.set_color(fg)
                ax.title.set_color(fg)

                if graph_x_var == "n":
                    # ── Top panel: Power vs. N ─────────────────────────────────
                    powers_range = np.linspace(0.10, 0.995, 80)
                    sizes = [get_size_for_power(p_val) for p_val in powers_range]
                    valid_idx = [i for i, s in enumerate(sizes) if not (s is None or np.isnan(s))]
                    if valid_idx:
                        # Plot the ACHIEVED power at integer sample sizes (not the target power against a rounded-up N, which
                        # draws a staircase at small N): same N range, y = power(N, effect size).
                        _n_lo = max(3, int(np.floor(min(sizes[i] for i in valid_idx))))
                        _n_hi = int(np.ceil(max(sizes[i] for i in valid_idx)))
                        _grid = np.unique(np.round(np.linspace(_n_lo, _n_hi, 80)).astype(int))
                        _pw = [get_power(int(_n), es) for _n in _grid]
                        _ok = [k for k, v in enumerate(_pw) if v is not None and np.isfinite(v)]
                        xs = [float(_grid[k]) for k in _ok]
                        ys = [float(_pw[k]) for k in _ok]
                        ax.plot(xs, ys, color=curve_c, linewidth=2.5, zorder=3, label="Power curve")
                        # Shade the "acceptable power" zone (≥ 0.80)
                        xs_arr = np.array(xs); ys_arr = np.array(ys)
                        mask = ys_arr >= 0.80
                        if mask.any():
                            ax.fill_between(xs_arr, 0.80, ys_arr, where=mask,
                                            color=thresh_c, alpha=0.12, zorder=1, label="Power ≥ 0.80 zone")

                    # 0.80 reference line
                    ax.axhline(0.80, color=thresh_c, linewidth=1.5, linestyle='--', zorder=2, label="Power = 0.80 (conventional)")
                    # 0.50 reference line (minimum meaningful)
                    ax.axhline(0.50, color=warn_c, linewidth=1.0, linestyle=':', zorder=2, label="Power = 0.50")

                    # Mark the user's result with crosshairs + annotation bubble
                    if n_for_plot is not None and not (pd.isna(n_for_plot) or np.isnan(n_for_plot)) and p_for_plot is not None:
                        pf = float(p_for_plot); nf = float(n_for_plot)
                        ax.axvline(nf, color=mark_c, linewidth=1.4, linestyle='--', alpha=0.7, zorder=4)
                        ax.axhline(pf, color=mark_c, linewidth=1.4, linestyle='--', alpha=0.7, zorder=4)
                        ax.scatter([nf], [pf], color=mark_c, s=120, zorder=6, edgecolors='white', linewidths=1.5)
                        pwr_label = f"N = {int(nf)}, Power = {pf:.3f}"
                        # FIX: place annotation below the point when power>0.85
                        # to prevent it from overlapping the chart title
                        _y_off = -0.12 if pf > 0.85 else 0.08
                        _x_off = nf * 1.10 if nf < max(xs) * 0.75 else nf * 0.60
                        ax.annotate(pwr_label, xy=(nf, pf),
                                    xytext=(_x_off, min(0.90, pf + _y_off)),
                                    fontsize=9, color=fg, fontweight='bold',
                                    bbox=dict(boxstyle='round,pad=0.35', fc=bg_fig, ec=mark_c, alpha=0.9),
                                    arrowprops=dict(arrowstyle='->', color=mark_c, lw=1.3))

                    ax.set_xlabel("Total Sample Size (N)", fontsize=11)
                    ax.set_ylabel("Statistical Power (1 – β)", fontsize=11)
                    ax.set_ylim(0, 1.05)
                    ax.set_xlim(left=0)

                else:
                    # ── Top panel: Power vs. Effect Size (sensitivity mode) ─────
                    es_range = np.linspace(1e-3, 1.6, 120)
                    pw_at_es = [get_power(n_for_plot, ev2) for ev2 in es_range]
                    valid_idx = [i for i, pw in enumerate(pw_at_es) if not (pw is None or np.isnan(pw))]
                    if valid_idx:
                        xs = [es_range[i] for i in valid_idx]; ys = [pw_at_es[i] for i in valid_idx]
                        ax.plot(xs, ys, color=curve_c, linewidth=2.5, zorder=3, label=f"Power at N = {int(n_for_plot)}")
                        xs_arr = np.array(xs); ys_arr = np.array(ys)
                        mask = ys_arr >= 0.80
                        if mask.any():
                            ax.fill_between(xs_arr, 0.80, ys_arr, where=mask,
                                            color=thresh_c, alpha=0.12, zorder=1)

                    ax.axhline(0.80, color=thresh_c, linewidth=1.5, linestyle='--', zorder=2, label="Power = 0.80")
                    ax.axhline(0.50, color=warn_c, linewidth=1.0, linestyle=':', zorder=2, label="Power = 0.50")

                    if not (pd.isna(mde) or np.isnan(mde)):
                        ax.axvline(mde, color=mark_c, linewidth=1.4, linestyle='--', alpha=0.7, zorder=4)
                        ax.axhline(float(p), color=mark_c, linewidth=1.4, linestyle='--', alpha=0.7, zorder=4)
                        ax.scatter([mde], [p], color=mark_c, s=120, zorder=6, edgecolors='white', linewidths=1.5)
                        # FIX: single-line label; position below or above based on power level
                        _p_f = float(p)
                        _y2  = _p_f - 0.14 if _p_f > 0.75 else _p_f + 0.10
                        ax.annotate(f"MDE = {mde:.3f}, Power = {_p_f:.2f}", xy=(mde, _p_f),
                                    xytext=(mde + 0.06, min(0.88, _y2)),
                                    fontsize=9, color=fg, fontweight='bold',
                                    bbox=dict(boxstyle='round,pad=0.35', fc=bg_fig, ec=mark_c, alpha=0.9),
                                    arrowprops=dict(arrowstyle='->', color=mark_c, lw=1.3))

                    ax.set_xlabel(f"Effect Size ({conv_label or 'ES'})", fontsize=11)
                    ax.set_ylabel("Statistical Power (1 – β)", fontsize=11)
                    ax.set_ylim(0, 1.05); ax.set_xlim(left=0)

                mode_short = mode.split(':')[0].strip().replace('A Priori','A Priori').replace('Post-Hoc','Post-Hoc').replace('Sensitivity','Sensitivity')
                test_short = t.split('(')[0].strip()
                # FIX: use fig.suptitle (figure-level) with top padding to prevent overlap
                # ax.set_title is replaced by a tighter label that leaves room for the suptitle
                fig.suptitle(f"{mode_short} Power Analysis — {test_short}",
                             fontsize=11, fontweight='bold', color=fg,
                             y=0.995, va='top')
                ax.set_title("")   # clear any ax-level title to avoid double-rendering
                ax.grid(True, linestyle='--', alpha=0.4, color=grid_c)
                ax.legend(fontsize=9, facecolor=bg_fig, edgecolor=grid_c, labelcolor=fg,
                          loc='lower right', framealpha=0.9)

                # ── Bottom panel: Effect size ruler ───────────────────────────
                if show_conv:
                    ax2 = fig.add_subplot(n_rows, 1, 2)
                    ax2.set_facecolor(bg_ax)
                    for spine in ax2.spines.values():
                        spine.set_edgecolor(grid_c)
                    ax2.tick_params(colors=fg)
                    ax2.xaxis.label.set_color(fg)
                    ax2.title.set_color(fg)

                    # Draw three colour bands: small / medium / large
                    ranges = [
                        (0,          conv_sm, '#93C5FD', 'Small'),
                        (conv_sm,    conv_md, '#6EE7B7', 'Medium'),
                        (conv_md,    conv_lg, '#FDE68A', 'Large'),
                        (conv_lg,    conv_lg * 1.6, '#FCA5A5', '> Large'),
                    ]
                    for lo, hi, colour, lbl in ranges:
                        ax2.barh(0, hi - lo, left=lo, height=0.55,
                                 color=colour, alpha=0.75, edgecolor='none')
                        mid = (lo + hi) / 2
                        ax2.text(mid, 0, lbl, ha='center', va='center',
                                 fontsize=10, fontweight='bold', color='#1F2937')

                    # User's effect size marker
                    user_es_val = es if not mode.startswith("Post-Hoc") else es
                    ax2.axvline(user_es_val, color=mark_c, linewidth=3, zorder=5)
                    ax2.annotate(f"Your ES\n{conv_label} = {user_es_val:.3f}",
                                 xy=(user_es_val, 0.28), fontsize=9.5, ha='center',
                                 color=fg, fontweight='bold',
                                 bbox=dict(boxstyle='round,pad=0.35', fc=bg_fig, ec=mark_c, alpha=0.95))

                    # Threshold tick marks
                    for val, lbl in [(conv_sm, f"Small\n{conv_sm}"), (conv_md, f"Med\n{conv_md}"), (conv_lg, f"Large\n{conv_lg}")]:
                        ax2.axvline(val, color=grid_c, linewidth=1.0, linestyle=':', zorder=3)
                        ax2.text(val, -0.38, lbl, ha='center', va='top', fontsize=8.5, color=fg)

                    ax2.set_xlim(0, conv_lg * 1.6)
                    ax2.set_ylim(-0.5, 0.5)
                    ax2.set_yticks([])
                    ax2.set_xlabel(f"Effect Size Ruler — {conv_label} (Cohen, 1988)", fontsize=10)
                    ax2.set_title("Where does your effect fall?", fontsize=10, fontweight='bold', color=fg)
                    ax2.grid(False)

                # FIX: rect=[left,bottom,right,top] reserves room for suptitle
                fig.tight_layout(pad=1.2, h_pad=2.0 if show_conv else 1.0,
                                 rect=[0, 0, 1, 0.96])
                chart = self.make_zoomable_chart(fig)
                self.power_tabs.addTab(chart, f"Power Curve ({timestamp})")
                
            self.power_tabs.setCurrentIndex(self.power_tabs.count() - 1)
        except Exception as e:
            self.power_tabs.addTab(_make_err_tab(e), "⚠ Error")
