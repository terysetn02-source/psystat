"""Light and dark mode, APA mode and the styles of results."""
import os

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QTextEdit

from resources import resource_path
from psystat_lib.widgets import generate_nav_icon


class ThemeMixin:
    def toggle_theme(self):
        self.is_dark_mode = not self.is_dark_mode
        self.apply_modern_theme()
        self.refresh_nav_icons()
        self._notify_existing_tabs_changed("theme")

    def _notify_existing_tabs_changed(self, change_type="theme"):
        """Inject a one-line notification banner into every open QTextEdit result tab
        so users understand why their existing results look unchanged after toggling
        theme or APA mode.

        Approach: walk all known result QTabWidget attributes and, for each child
        QTextEdit, prepend a dismissible yellow banner explaining that this result
        was generated under the previous setting and a re-run will apply the new one.
        This is intentionally lightweight: we do NOT attempt to fully re-render
        HTML (it would require re-running the analysis), but we do NOT silently do
        nothing either. The banner self-describes the situation accurately.
        """
        if change_type == "theme":
            _mode = "Dark" if self.is_dark_mode else "Light"
            _banner = (
                f"<div style='background:#FEF3C7;border-left:4px solid #F59E0B;"
                f"padding:6px 14px;margin:0 0 8px 0;font-size:12px;"
                f"font-family:Arial,sans-serif;'>"
                f"&#127769; <b>Theme changed to {_mode} Mode.</b> "
                f"This result was generated in the previous theme — "
                f"<b>re-run the analysis</b> to draw its charts in the new colours."
                f"</div>"
            )
        else:
            _mode = "ON" if self.is_apa_mode else "OFF"
            _banner = (
                f"<div style='background:#FEF3C7;border-left:4px solid #F59E0B;"
                f"padding:6px 14px;margin:0 0 8px 0;font-size:12px;"
                f"font-family:Arial,sans-serif;'>"
                f"&#128196; <b>APA Mode is now {_mode}.</b> "
                f"This result was generated under the previous setting — "
                f"<b>re-run the analysis</b> to apply APA formatting to this output."
                f"</div>"
            )

        _result_tab_names = list(self.RESULT_TABS)
        _injected = 0
        for attr in _result_tab_names:
            tab_widget = getattr(self, attr, None)
            if tab_widget is None: continue
            for i in range(tab_widget.count()):
                w = tab_widget.widget(i)
                if w is None: continue
                # Direct QTextEdit tab
                if isinstance(w, QTextEdit):
                    _cur = w.toHtml()
                    if 'Theme changed' not in _cur and 'APA Mode is now' not in _cur:
                        w.setHtml(_banner + _cur)
                        _injected += 1
                else:
                    # Composite widget — find the first QTextEdit child
                    for child in w.findChildren(QTextEdit):
                        _cur = child.toHtml()
                        if 'Theme changed' not in _cur and 'APA Mode is now' not in _cur:
                            child.setHtml(_banner + _cur)
                            _injected += 1
                        break   # one banner per tab is enough

    def toggle_apa_mode(self):
        """Switch between Exploratory (colourful) and APA Publication output modes."""
        self.is_apa_mode = not self.is_apa_mode
        if hasattr(self, 'apa_mode_btn'):
            if self.is_apa_mode:
                self.apa_mode_btn.setText("📄 APA Mode: ON")
                self.apa_mode_btn.setStyleSheet(
                    "QPushButton { background:#334155; color:#ffffff; font-weight:600; "
                    "border:1px solid #334155; border-radius:5px; padding:2px 12px; font-size:12px; }"
                    "QPushButton:hover { background:#1E293B; }"
                )
                self.statusBar().showMessage(
                    "APA Mode ON — output is now journal-ready (black/white, bold p-values only, Times New Roman)", 5000)
            else:
                self.apa_mode_btn.setText("🎨 APA Mode: OFF")
                self.apa_mode_btn.setStyleSheet(
                    "QPushButton { background:#F8F7F5; color:#334155; font-weight:600; "
                    "border:1px solid #334155; border-radius:5px; padding:2px 12px; font-size:12px; }"
                    "QPushButton:hover { background:#EFF3F8; }"
                )
                self.statusBar().showMessage(
                    "APA Mode OFF — exploratory coloured output restored", 4000)
        self._notify_existing_tabs_changed("apa")

    def apa_banner(self):
        """Return a small mode-indicator strip prepended to every result HTML block.

        APA Mode ON  → subtle black bar: 'APA Publication Mode — 300 DPI export available'
        APA Mode OFF → subtle indigo bar: 'Exploratory Mode — switch to APA Mode for journal output'
        Always injected immediately after get_apa_css() so users see which mode produced the result.
        """
        if self.is_apa_mode:
            return (
                "<div style='background:#1a1a2e;color:#ffffff;font-size:11px;"
                "padding:4px 12px;border-radius:4px;margin-bottom:10px;"
                "font-family:Arial,sans-serif;'>"
                "&#128196; <b>APA Publication Mode</b> — black &amp; white, Times New Roman, "
                "bold <i>p</i>-values only. Use <b>Save 300 DPI</b> on any chart for journal submission."
                "</div>"
            )
        else:
            return (
                "<div style='background:#EFF3F8;color:#1B5E3B;font-size:11px;"
                "padding:4px 12px;border-radius:4px;margin-bottom:10px;"
                "font-family:Arial,sans-serif;border-left:3px solid #334155;'>"
                "&#127912; <b>Exploratory Mode</b> — toggle <b>APA Mode</b> (top-right) "
                "for journal-ready output."
                "</div>"
            )

    def refresh_nav_icons(self):
        """Regenerates the top nav bar's mini-graph icons with theme-appropriate
        accent colors after a dark/light mode switch."""
        if not hasattr(self, 'nav_buttons'):
            return
        for i, btn in enumerate(self.nav_buttons):
            try:
                pixmap = generate_nav_icon(self.nav_items[i], dark=self.is_dark_mode, size_px=48, dpi=100)
                if pixmap is not None and not pixmap.isNull():
                    scaled = pixmap.scaled(32, 32,
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation)
                    btn.icon_label.setPixmap(scaled)
            except Exception:
                pass

    def apply_modern_theme(self):
        # PERF: Cache the theme string; only rebuild if mode changed
        _mode_key = ('dark' if self.is_dark_mode else 'light')
        if getattr(self, '_last_theme_key', None) == _mode_key:
            return  # stylesheet unchanged — skip expensive setStyleSheet call
        self._last_theme_key = _mode_key

        # ── Sage palette constants ──────────────────────────────────────────
        # Light mode: warm white body (#FFFFFF) · panel bg (#F8F7F5)
        #   · text (#1A1A2E) · borders (#E0DDD8) · accent (#334155 forest green)
        # Dark mode: retained from original (slate/indigo) — unchanged
        # Rule: accent colour appears ONLY on:
        #   active nav underline, Run button, selected list items, active tab
        #   Everywhere else is greyscale or black.

        icons = os.path.dirname(resource_path("assets/ui/arrow_down.png")).replace(os.sep, "/")
        if self.is_dark_mode:
            self.setStyleSheet("""
                QMainWindow, QWidget { background-color: #111827; color: #F9FAFB; }
                QListWidget {
                    background-color: #1E293B; border-right: 1px solid #334155;
                    font-family: 'Segoe UI', -apple-system, 'Helvetica Neue', Arial; font-size: 14px; padding: 4px 0;
                }
                QListWidget::item { padding: 8px 14px; border-left: 3px solid transparent; color: #CBD5E1; }
                QListWidget::item:hover { background-color: #263448; }
                QListWidget::item:selected { background-color: #1B3A28; color: #6FCF97; border-left: 3px solid #2D9E5F; font-weight: 600; }
                QWidget#NavBarContainer { background-color: #1E293B; }
                QFrame#NavBarSeparator { background-color: #334155; border: none; }
                QGroupBox { font-weight: 600; font-size: 14px; border: 1px solid #374151; border-radius: 5px; margin-top: 14px; padding-top: 18px; background-color: #1E293B; }
                QLabel { font-size: 13px; font-weight: normal; color: #E2E8F0; }
                QLabel#InfoLabel { background-color: #1B3A28; border: 1px solid #2D9E5F; color: #A7F3C5; padding: 10px; border-radius: 5px; font-size: 12px; }
                QPushButton { background-color: #334155; color: white; padding: 9px 14px; border-radius: 5px; font-weight: 600; font-size: 13px; border: none; }
                QPushButton:hover { background-color: #1E293B; }
                QPushButton#RunBtn { background-color: #334155; }
                QPushButton#RunBtn:hover { background-color: #1E293B; }
                QPushButton#AdvBtn { background-color: #374151; padding: 3px 9px; font-size: 11px; }
                QPushButton#AdvBtn:hover { background-color: #4B5563; }
                QPushButton#ClearBtn { background-color: #374151; padding: 3px 7px; font-size: 11px; }
                QPushButton#ClearBtn:hover { background-color: #4B5563; }
                QSpinBox, QDoubleSpinBox, QLineEdit { min-width: 50px; padding: 7px 10px; border: 1px solid #4B5563; border-radius: 5px; background-color: #1E293B; color: #F1F5F9; font-size: 13px; }
                QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus { border: 1px solid #2D9E5F; }
                QComboBox { min-width: 50px; padding: 7px 12px; border: 1px solid #4B5563; border-radius: 5px; background-color: #1E293B; color: #F1F5F9; font-size: 13px; }
                QComboBox:hover { border: 1px solid #2D9E5F; }
                QComboBox:disabled { background-color: #111827; color: #6B7280; border-color: #374151; }
                QComboBox::drop-down { border: none; width: 24px; }
                QComboBox::down-arrow { image: url("@UI/arrow_down.png"); width: 12px; height: 12px; margin-right: 8px; }
                QAbstractSpinBox::up-button { subcontrol-origin: border; subcontrol-position: top right; width: 22px; border: none; }
                QAbstractSpinBox::down-button { subcontrol-origin: border; subcontrol-position: bottom right; width: 22px; border: none; }
                QAbstractSpinBox::up-arrow { image: url("@UI/arrow_up.png"); width: 10px; height: 10px; }
                QAbstractSpinBox::down-arrow { image: url("@UI/arrow_down.png"); width: 10px; height: 10px; }
                QComboBox QAbstractItemView { background-color: #1E293B; color: #F1F5F9; border: 1px solid #2D9E5F; selection-background-color: #334155; selection-color: white; font-size: 13px; }
                QTabWidget::pane { border: 1px solid #374151; background: #1F2937; }
                QTabBar::tab { background: #1E293B; border: 1px solid #374151; padding: 8px 16px; color: #94A3B8; font-size: 12px; }
                QTabBar::tab:selected { background: #1F2937; color: #6FCF97; border-bottom: 2px solid #2D9E5F; }
                QTableView { background-color: #1F2937; alternate-background-color: #273449; color: #F9FAFB; gridline-color: #374151; }
                QHeaderView::section { background-color: #1E293B; color: #94A3B8; border: 1px solid #374151; font-size: 12px; }
                QWidget#SectionBar { background-color: #1E293B; border-bottom: 1px solid #374151; }
                QPushButton#SectionJump { background-color: #334155; color: #E2E8F0; padding: 4px 12px; border-radius: 12px; font-size: 12px; font-weight: 500; }
                QPushButton#SectionJump:hover { background-color: #475569; }
                QWidget#ResultBody { background-color: #FFFFFF; }
                QLabel#SectionHeading { background-color: #FFFFFF; color: #1A1A2E; font-size: 16px; font-weight: 700; padding: 8px 10px 2px 10px; }
                QPushButton#SectionToggle { background-color: #FFFFFF; color: #1A1A2E; font-size: 14px; font-weight: 600; text-align: left; padding: 8px 10px; border: none; border-top: 1px solid #E0DDD8; border-radius: 0; }
                QPushButton#SectionToggle:hover { background-color: #F8F7F5; }
                QTextEdit { background-color: #1F2937; color: #F1F5F9; border: 1px solid #374151; font-size: 13px; }
                QListWidget#VarBank { background-color: #1B3A28; border: 1px solid #2D9E5F; border-radius: 4px; }
                QListWidget#VarBank::item { border-left: 2px solid #2D9E5F; margin: 2px 4px; background-color: #1E293B; color: #A7F3C5; }
                QListWidget#DropTarget { border: 1px dashed #2D9E5F; }
                QWidget#BankPanel { background-color: #1B3A28; border-right: 1px solid #2D9E5F; }
                QLabel#BankTitle { font-size: 13px; font-weight: 600; color: #6FCF97; background: transparent; border: none; }
                QLabel#DropHint { font-size: 11px; font-style: italic; color: #9CA3AF; background: transparent; border: none; }
                QScrollArea { border: none; }
                QSplitter::handle { background-color: #374151; width: 1px; }
                QCheckBox { font-size: 13px; color: #E2E8F0; }
                QCheckBox::indicator { border: 1px solid #4B5563; border-radius: 3px; background-color: #1E293B; width: 14px; height: 14px; }
                QCheckBox::indicator:checked { background-color: #34D399; border: 1px solid #A7F3D0;  image: url("@UI/check.png"); }
                QRadioButton { font-size: 13px; color: #E2E8F0; padding: 3px 4px; }
                QRadioButton:checked { color: #6FCF97; font-weight: 600; }
                QRadioButton::indicator { border: 1px solid #4B5563; border-radius: 7px; background-color: #1E293B; width: 14px; height: 14px; }
                QRadioButton::indicator:checked { background-color: #FFFFFF; border: 4px solid #2D9E5F; border-radius: 8px; width: 8px; height: 8px; }
                QToolButton { color: #E2E8F0; background-color: #1E293B; border: none; }
                QToolButton:checked { background-color: #263448; color: #6FCF97; }
                QToolButton:hover { background-color: #263448; }
                QScrollBar:vertical { background: #111827; width: 8px; border-radius: 4px; }
                QScrollBar::handle:vertical { background: #4B5563; border-radius: 4px; min-height: 30px; }
                QScrollBar::handle:vertical:hover { background: #6B7280; }
                QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
                QScrollBar:horizontal { background: #111827; height: 8px; border-radius: 4px; }
                QScrollBar::handle:horizontal { background: #4B5563; border-radius: 4px; min-width: 30px; }
                QScrollBar::handle:horizontal:hover { background: #6B7280; }
                QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }
                QStatusBar { background-color: #1E293B; color: #94A3B8; border-top: 1px solid #374151; }
                QMenuBar { background-color: #1E293B; color: #E2E8F0; border-bottom: 1px solid #374151; }
                QMenuBar::item:selected { background-color: #334155; color: #FFFFFF; }
                QMenu { background-color: #1E293B; color: #E2E8F0; border: 1px solid #374151; }
                QMenu::item:selected { background-color: #334155; color: #FFFFFF; }
                QMenu::separator { background: #374151; }
                QSlider::groove:horizontal { background: #374151; height: 4px; border-radius: 2px; }
                QSlider::handle:horizontal { background: #334155; width: 14px; height: 14px; margin: -5px 0; border-radius: 7px; }
                QProgressBar { background: #1E293B; border: 1px solid #374151; border-radius: 4px; color: #E2E8F0; }
                QProgressBar::chunk { background: #334155; border-radius: 3px; }
                QFrame { color: #E2E8F0; }
                QDialog { background-color: #111827; color: #F9FAFB; }
                QDialog QLabel { color: #E2E8F0; }
                QDialog QPushButton { background-color: #334155; color: white; }
                QLabel, QCheckBox, QRadioButton { background: transparent; }
                QTextEdit[readOnly="true"] { background-color: #FFFFFF; color: #1A1A2E; }
                QPushButton:focus { border: 2px solid #FBBF24; padding: 7px 12px; }
                QPushButton#NavTopButton { background-color: transparent; border: 2px solid transparent; border-radius: 6px; padding: 0; }
                QPushButton#NavTopButton:hover { background-color: #263448; }
                QPushButton#NavTopButton:checked { background-color: #1B3A28; border-bottom: 3px solid #2D9E5F; }
                QPushButton#NavTopButton:focus { border: 2px solid #FBBF24; }
                QListWidget:focus, QTableView:focus, QComboBox:focus { border: 2px solid #FBBF24; }
                QCheckBox:focus, QRadioButton:focus { border: 1px solid #FBBF24; border-radius: 3px; }
            """.replace("@UI", icons))
        else:
            # ── SAGE LIGHT THEME (Option B) ───────────────────────────────
            self.setStyleSheet("""
                QMainWindow, QWidget { background-color: #F8F7F5; color: #1A1A2E; }
                QListWidget {
                    background-color: #F8F7F5; border-right: 1px solid #E0DDD8;
                    font-family: 'Segoe UI', -apple-system, 'Helvetica Neue', Arial; font-size: 13px; padding: 4px 0;
                }
                QListWidget::item { padding: 8px 14px; border-left: 3px solid transparent; color: #4A4642; }
                QListWidget::item:hover { background-color: #EFF0EC; }
                QListWidget::item:selected { background-color: #EFF3F8; color: #1B5E3B; border-left: 3px solid #334155; font-weight: 600; }
                QWidget#NavBarContainer { background-color: #FFFFFF; }
                QFrame#NavBarSeparator { background-color: #E0DDD8; border: none; height: 1px; }
                QGroupBox { font-weight: 600; font-size: 13px; border: 1px solid #DDD9D2; border-radius: 5px; margin-top: 14px; padding-top: 16px; background-color: #FFFFFF; color: #1A1A2E; }
                QLabel { font-size: 13px; font-weight: normal; color: #1A1A2E; }
                QLabel#InfoLabel { background-color: #F0F7F2; border: 1px solid #B7D9C5; color: #1B5E3B; padding: 10px; border-radius: 5px; font-size: 12px; }
                QPushButton { background-color: #334155; color: #FFFFFF; padding: 9px 14px; border-radius: 5px; font-weight: 600; font-size: 13px; border: none; }
                QPushButton:hover { background-color: #1E293B; }
                QPushButton#RunBtn { background-color: #334155; }
                QPushButton#RunBtn:hover { background-color: #1E293B; }
                QPushButton#AdvBtn { background-color: #EFF0EC; color: #4A4642; padding: 3px 9px; font-size: 11px; border: 1px solid #DDD9D2; font-weight: normal; }
                QPushButton#AdvBtn:hover { background-color: #E0DDD8; }
                QPushButton#ClearBtn { background-color: #EFF0EC; color: #4A4642; padding: 3px 7px; font-size: 11px; border: 1px solid #DDD9D2; font-weight: normal; }
                QPushButton#ClearBtn:hover { background-color: #E0DDD8; }
                QSpinBox, QDoubleSpinBox, QLineEdit { min-width: 50px; padding: 7px 10px; border: 1px solid #DDD9D2; border-radius: 5px; background-color: #FFFFFF; color: #1A1A2E; font-size: 13px; }
                QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus { border: 1px solid #334155; }
                QComboBox { min-width: 50px; padding: 7px 12px; border: 1px solid #DDD9D2; border-radius: 5px; background-color: #FFFFFF; color: #1A1A2E; font-size: 13px; }
                QComboBox:hover { border: 1px solid #334155; }
                QComboBox:disabled { background-color: #F1EFEB; color: #9CA3AF; border-color: #E7E4DE; }
                QComboBox::drop-down { border: none; width: 24px; }
                QComboBox::down-arrow { image: url("@UI/arrow_down.png"); width: 12px; height: 12px; margin-right: 8px; }
                QAbstractSpinBox::up-button { subcontrol-origin: border; subcontrol-position: top right; width: 22px; border: none; }
                QAbstractSpinBox::down-button { subcontrol-origin: border; subcontrol-position: bottom right; width: 22px; border: none; }
                QAbstractSpinBox::up-arrow { image: url("@UI/arrow_up.png"); width: 10px; height: 10px; }
                QAbstractSpinBox::down-arrow { image: url("@UI/arrow_down.png"); width: 10px; height: 10px; }
                QComboBox QAbstractItemView { background-color: #FFFFFF; color: #1A1A2E; border: 1px solid #334155; selection-background-color: #EFF3F8; selection-color: #1B5E3B; font-size: 13px; }
                QTabWidget::pane { border: 1px solid #DDD9D2; background: #FFFFFF; }
                QTabBar::tab { background: #F8F7F5; border: 1px solid #E0DDD8; border-bottom: none; padding: 7px 15px; color: #5F5B56; font-size: 12px; }
                QTabBar::tab:selected { background: #FFFFFF; color: #1A1A2E; font-weight: 600; border-bottom: 2px solid #334155; }
                QTableView { background-color: #FFFFFF; alternate-background-color: #F6F5F2; color: #1A1A2E; gridline-color: #EFF0EC; border: 1px solid #DDD9D2; }
                QHeaderView::section { background-color: #F8F7F5; color: #5F5B56; border: 1px solid #E0DDD8; font-size: 12px; font-weight: 600; }
                QWidget#SectionBar { background-color: #F8F7F5; border-bottom: 1px solid #E0DDD8; }
                QPushButton#SectionJump { background-color: #FFFFFF; color: #334155; border: 1px solid #CBC7C0; padding: 4px 12px; border-radius: 12px; font-size: 12px; font-weight: 500; }
                QPushButton#SectionJump:hover { background-color: #EFF3F8; border: 1px solid #334155; }
                QWidget#ResultBody { background-color: #FFFFFF; }
                QLabel#SectionHeading { background-color: #FFFFFF; color: #1A1A2E; font-size: 16px; font-weight: 700; padding: 8px 10px 2px 10px; }
                QPushButton#SectionToggle { background-color: #FFFFFF; color: #1A1A2E; font-size: 14px; font-weight: 600; text-align: left; padding: 8px 10px; border: none; border-top: 1px solid #E0DDD8; border-radius: 0; }
                QPushButton#SectionToggle:hover { background-color: #F8F7F5; }
                QTextEdit { background-color: #FFFFFF; color: #1A1A2E; border: 1px solid #E0DDD8; font-size: 13px; }
                QListWidget#VarBank { background-color: #F0F7F2; border: 1px solid #B7D9C5; border-radius: 4px; }
                QListWidget#VarBank::item { border-left: 2px solid #334155; margin: 2px 4px; background-color: #FFFFFF; color: #1B5E3B; }
                QListWidget#VarBank::item:hover { background-color: #EFF3F8; }
                QListWidget#DropTarget { border: 1px dashed #334155; }
                QWidget#BankPanel { background-color: #F0F7F2; border-right: 1px solid #B7D9C5; }
                QLabel#BankTitle { font-size: 13px; font-weight: 600; color: #334155; background: transparent; border: none; }
                QLabel#DropHint { font-size: 11px; font-style: italic; color: #6B6660; background: transparent; border: none; }
                QCheckBox { font-size: 13px; color: #4A4642; }
                QCheckBox::indicator:checked { background-color: #334155; border: 1px solid #334155; border-radius: 3px;  image: url("@UI/check.png"); }
                QRadioButton { font-size: 13px; color: #4A4642; padding: 3px 4px; }
                QRadioButton:checked { color: #1B5E3B; font-weight: 600; }
                QRadioButton::indicator { border: 1px solid #7A7570; border-radius: 8px; background-color: #FFFFFF; width: 14px; height: 14px; }
                QCheckBox::indicator { border: 1px solid #7A7570; border-radius: 3px; background-color: #FFFFFF; width: 14px; height: 14px; }
                QRadioButton::indicator:checked { background-color: #FFFFFF; border: 4px solid #334155; border-radius: 8px; width: 8px; height: 8px; }
                QScrollArea { border: none; background: transparent; }
                QSplitter::handle { background-color: #E0DDD8; width: 1px; }
                QScrollBar:vertical { background: #F8F7F5; width: 8px; border-radius: 4px; }
                QScrollBar::handle:vertical { background: #C5C2BE; border-radius: 4px; min-height: 30px; }
                QScrollBar::handle:vertical:hover { background: #ABAAA6; }
                QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
                QScrollBar:horizontal { background: #F8F7F5; height: 8px; border-radius: 4px; }
                QScrollBar::handle:horizontal { background: #C5C2BE; border-radius: 4px; min-width: 30px; }
                QScrollBar::handle:horizontal:hover { background: #ABAAA6; }
                QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }
                QLabel, QCheckBox, QRadioButton { background: transparent; }
                QTextEdit[readOnly="true"] { background-color: #FFFFFF; color: #1A1A2E; }
                QPushButton:focus { border: 2px solid #2563EB; padding: 7px 12px; }
                QPushButton#NavTopButton { background-color: transparent; border: 2px solid transparent; border-radius: 6px; padding: 0; }
                QPushButton#NavTopButton:hover { background-color: #EFF0EC; }
                QPushButton#NavTopButton:checked { background-color: #EEF2F7; border-bottom: 3px solid #334155; }
                QPushButton#NavTopButton:focus { border: 2px solid #2563EB; }
                QListWidget:focus, QTableView:focus, QComboBox:focus { border: 2px solid #2563EB; }
                QCheckBox:focus, QRadioButton:focus { border: 1px solid #2563EB; border-radius: 3px; }
            """.replace("@UI", icons))

    def get_apa_css(self):
        """Return the HTML <style> block for result panels.

        Mode A  (self.is_apa_mode = False) — Exploratory / colourful:
            the existing indigo headings, green .sig highlights, grey table headers.
        Mode B  (self.is_apa_mode = True)  — APA Publication:
            black headings, white table headers with double-rule borders,
            bold-only .sig (no colour), subdued .interpret note style,
            larger body font matching APA manuscript norms.
        """
        if self.is_apa_mode:
            # ── APA Publication Mode ──────────────────────────────────────────
            # Palette: black text on white, no decorative colour.
            # Table style: APA 7th ed. — no vertical rules, double-rule at top
            # and bottom of header row, single rule under last data row.
            # .sig = bold only (no colour) — APA forbids colour in tables.
            # .warn = italic (no colour) — keep functional, lose distraction.
            return """
        <style>
            body {
                font-family: 'Times New Roman', Times, serif;
                color: #000000;
                background-color: #FFFFFF;
                font-size: 14px;
                line-height: 1.8;
                padding: 18px 22px;
            }
            h2 {
                font-family: 'Times New Roman', Times, serif;
                font-size: 16px;
                font-weight: bold;
                color: #000000;
                border-bottom: none;
                margin-top: 22px;
                margin-bottom: 4px;
                padding-bottom: 0;
            }
            h3 {
                font-family: 'Times New Roman', Times, serif;
                font-size: 14px;
                font-weight: bold;
                font-style: italic;
                color: #000000;
                margin-top: 14px;
                margin-bottom: 2px;
            }
            h4 {
                font-family: 'Times New Roman', Times, serif;
                font-size: 14px;
                font-weight: bold;
                color: #000000;
                margin-top: 10px;
                margin-bottom: 2px;
            }
            table.apa {
                border-collapse: collapse;
                width: 100%;
                margin-bottom: 6px;
                font-size: 13px;
                color: #000000;
                background: #FFFFFF;
            }
            table.apa th {
                background: #FFFFFF;
                font-weight: bold;
                font-style: normal;
                text-align: center;
                padding: 5px 10px;
            }
            table.apa td {
                border: none;
                text-align: center;
                padding: 3px 10px;
                background: #FFFFFF;
            }
            /* .sig = bold only — APA forbids colour in manuscript tables */
            .sig { font-weight: bold; color: #000000; }

            /* Warnings as italic notes — no colour */
            .warn { font-style: italic; color: #000000; font-weight: bold; }

            /* Interpretation block — APA Note. style */
            .interpret {
                margin-top: 4px;
                margin-bottom: 14px;
                font-size: 13px;
                color: #000000;
                font-style: italic;
                line-height: 1.6;
                border: none;
                background: none;
                padding: 0;
            }
            .interpret b { font-style: normal; font-weight: bold; color: #000000; }

            /* Info / warning boxes — reduced to plain note paragraphs */
            div[style*='background:#'] {
                background: none !important;
                border-left: none !important;
                border: none !important;
                padding: 0 !important;
                font-size: 13px;
                font-style: italic;
                color: #000000;
                margin: 4px 0;
            }

            pre.lavaan {
                background: #f8f8f8;
                color: #000;
                padding: 10px;
                border: 1px solid #ccc;
                font-size: 12px;
                font-family: Consolas, Menlo, 'DejaVu Sans Mono', monospace;
                white-space: pre-wrap;
            }

            /* APA p-value footnote placeholder */
            .apa-note {
                font-size: 12px;
                font-style: italic;
                margin-top: 2px;
                color: #000000;
            }
        </style>
        """
        else:
            # ── Exploratory Mode ──────────────────────────────────────────────
            # Results are a white page in the dark theme too: the highlight boxes inside them have light backgrounds,
            # and a result must stay readable when the theme is switched after it was made.
            bg, text, border, th_bg = "#FFFFFF", "#1A1A2E", "#E0DDD8", "#F8F7F5"
            t_sec, pre_bg, pre_text, pre_brd = "#6B6660", "#F8F7F5", "#4A4642", "#E0DDD8"
            return (
                "<style>"
                "body { font-family: 'Segoe UI', -apple-system, 'Helvetica Neue', system-ui, Arial, sans-serif;"
                " color: " + text + "; background: " + bg + ";"
                " line-height: 1.75; font-size: 14px; padding: 14px 20px; }"
                "h2 { color: " + text + "; font-size: 16px; font-weight: 600;"
                " border-bottom: 1.5px solid " + border + ";"
                " padding-bottom: 4px; margin: 18px 0 8px; }"
                "h3 { font-size: 14px; font-weight: 600; color: " + text + ";"
                " margin: 12px 0 4px; }"
                "h4 { font-size: 13px; font-weight: 600; color: " + t_sec + ";"
                " margin: 8px 0 3px; }"
                "table.apa { border-collapse: collapse; width: 100%;"
                " margin-bottom: 14px; font-size: 13px; color: " + text + "; }"
                "table.apa th {"
                " padding: 6px 11px; text-align: center;"
                " font-weight: 600; background: transparent;"
                " color: " + t_sec + "; }"
                "table.apa td { padding: 5px 11px; text-align: center; }"
                ".interpret { margin: 6px 0 14px; font-size: 12.5px; font-style: italic;"
                " color: " + t_sec + "; padding: 6px 10px;"
                " border-left: 2px solid " + border + "; line-height: 1.65; }"
                ".interpret b { font-style: normal; color: " + text + "; }"
                ".warn { color: #B85450; font-weight: 600; }"
                ".sig  { font-weight: 700; color: " + text + "; }"
                "pre.lavaan { background: " + pre_bg + "; color: " + pre_text + ";"
                " padding: 11px; border-radius: 4px;"
                " border: 1px solid " + pre_brd + ";"
                " font-family: Consolas, Menlo, 'DejaVu Sans Mono', monospace;"
                " font-size: 12px; white-space: pre-wrap; }"
                "code { background: " + th_bg + "; padding: 1px 4px; border-radius: 3px;"
                " font-size: 12px; font-family: Consolas, Menlo, 'DejaVu Sans Mono', monospace; }"
                "details summary { cursor: pointer; color: " + t_sec + "; font-size: 12px; }"
                "</style>"
            )
