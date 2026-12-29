"""Menus, documents and sample data."""
import os

import pandas as pd
from PyQt6.QtGui import QAction, QKeySequence
from PyQt6.QtWidgets import QDialog, QHBoxLayout, QLabel, QMessageBox, QPushButton, QVBoxLayout

from psystat_lib.helpers import _is_text_col
from psystat_lib import APP_VERSION


# Use a set (not a list) so window.discard(win) is O(1) and never raises
# if a window is closed more than once (e.g. via both menu and OS close button).
GLOBAL_WINDOWS = set()


class MenusMixin:
    def setup_menu(self):
        menubar = self.menuBar()
        menubar.setStyleSheet("""
            QMenuBar {
                background-color: #FFFFFF;
                color: #1A1A2E;
                font-size: 13px;
                font-weight: 500;
                border-bottom: 1px solid #E0DDD8;
                padding: 2px 4px;
            }
            QMenuBar::item {
                padding: 5px 12px;
                border-radius: 4px;
                background: transparent;
            }
            QMenuBar::item:selected {
                background-color: #334155;
                color: #FFFFFF;
                font-weight: 700;
            }
            QMenuBar::item:pressed {
                background-color: #1E293B;
                color: #FFFFFF;
            }
            QMenu {
                background-color: #FFFFFF;
                border: 1px solid #E0DDD8;
                border-radius: 6px;
                padding: 4px;
                font-size: 13px;
            }
            QMenu::item {
                padding: 7px 24px 7px 16px;
                border-radius: 4px;
                color: #1A1A2E;
            }
            QMenu::item:selected {
                background-color: #334155;
                color: #FFFFFF;
                font-weight: 600;
            }
            QMenu::item:pressed {
                background-color: #1E293B;
                color: #FFFFFF;
            }
            QMenu::separator {
                height: 1px;
                background: #E0DDD8;
                margin: 3px 8px;
            }
        """)
        file_menu = menubar.addMenu("File")
        
        new_win_action = QAction("New Window (Work on 2nd Dataset)", self)
        new_win_action.triggered.connect(self.open_new_window)
        file_menu.addAction(new_win_action)
        
        file_menu.addSeparator()
        
        def _add(text, slot, shortcut=None):
            act = QAction(text, self)
            act.triggered.connect(lambda _checked=False: slot())
            if shortcut:
                act.setShortcut(QKeySequence(shortcut))
            file_menu.addAction(act)

        _add("Open Project...", self.open_project, "Ctrl+Shift+O")
        _add("Save Project", self.save_project, "Ctrl+S")
        _add("Save Project As...", lambda: self.save_project(save_as=True), "Ctrl+Shift+S")
        file_menu.addSeparator()

        open_action = QAction("Open Dataset (CSV, Excel, SPSS)", self)
        open_action.setShortcut("Ctrl+O")
        open_action.triggered.connect(self.load_data)
        file_menu.addAction(open_action)
        
        sample_menu = file_menu.addMenu("Load Sample Data")
        load_exp = QAction("Experiment Example (N=300) — Contact Study", self)
        load_exp.triggered.connect(lambda: self.load_sample("experiment_example.csv"))
        sample_menu.addAction(load_exp)

        load_surv = QAction("Survey Example (N=250) — Psychometric Survey", self)
        load_surv.triggered.connect(lambda: self.load_sample("survey_example.csv"))
        sample_menu.addAction(load_surv)

        sample_menu.addSeparator()
        guide_action2 = QAction("Examples Guide (what to analyse with each dataset)", self)
        guide_action2.triggered.connect(lambda: self.open_document("guide"))
        sample_menu.addAction(guide_action2)

        save_action = QAction("Save Dataset As...", self)
        save_action.triggered.connect(self.save_dataset)
        file_menu.addAction(save_action)
        file_menu.addSeparator()
        _add("Export All Results (Word/HTML)...", self.export_all_results, "Ctrl+E")
        _add("Close Window", self.close, "Ctrl+W")
        
        edit_menu = menubar.addMenu("Edit")
        self.undo_action = QAction("Undo", self)
        self.undo_action.setShortcut("Ctrl+Z")
        self.undo_action.triggered.connect(self.undo_data)
        self.undo_action.setEnabled(False)
        edit_menu.addAction(self.undo_action)
        self.redo_action = QAction("Redo", self)
        self.redo_action.setShortcuts([QKeySequence("Ctrl+Y"), QKeySequence("Ctrl+Shift+Z")])
        self.redo_action.triggered.connect(self.redo_data)
        self.redo_action.setEnabled(False)
        edit_menu.addAction(self.redo_action)

        go_menu = menubar.addMenu("Analyze")
        run_action = QAction("Run Current Module", self)
        run_action.setShortcut("Ctrl+Return")
        run_action.triggered.connect(self.run_current_module)
        go_menu.addAction(run_action)
        go_menu.addSeparator()
        for i, item in enumerate(self.NAV_ITEMS):
            act = QAction(item.replace("&", "&&"), self)
            if i < 9:
                act.setShortcut(f"Ctrl+{i + 1}")
            act.triggered.connect(lambda _checked, index=i: self.display_tab(index))
            go_menu.addAction(act)

        settings_menu = menubar.addMenu("Settings")
        theme_action = QAction("Toggle Light/Dark Mode", self)
        theme_action.triggered.connect(self.toggle_theme)
        settings_menu.addAction(theme_action)
        
        dec_menu = settings_menu.addMenu("Decimal Formatting")
        for val in [2, 3, 4]:
            act = QAction(f"{val} Decimals", self)
            act.triggered.connect(lambda checked, v=val: self.set_decimals(v))
            dec_menu.addAction(act)
            
        help_menu = menubar.addMenu("Help")

        manual_action = QAction("User Manual", self)
        manual_action.triggered.connect(lambda: self.open_document("manual"))
        help_menu.addAction(manual_action)

        readme_action = QAction("README / About PsyStat", self)
        readme_action.triggered.connect(lambda: self.open_document("readme"))
        help_menu.addAction(readme_action)

        guide_action = QAction("Example Datasets Guide", self)
        guide_action.triggered.connect(lambda: self.open_document("guide"))
        help_menu.addAction(guide_action)

        help_menu.addSeparator()

        about_action = QAction("About", self)
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)

    def load_sample(self, filename):
        # Use resources.py loader — resolves correctly from both source and bundle
        try:
            from resources import load_example_dataset, get_example_dataset_info
            df    = load_example_dataset(filename)
            info  = get_example_dataset_info().get(filename, {})
            label = info.get("label", filename)
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to load sample dataset:\n{str(e)}")
            return
        scales = {c: ("Nominal" if _is_text_col(df[c]) else
                      "Ratio" if pd.api.types.is_float_dtype(df[c]) else "Interval") for c in df.columns}
        self._set_dataset(df, {c: "" for c in df.columns}, {c: "" for c in df.columns}, scales)

        QMessageBox.information(
            self, "Sample Dataset Loaded",
            f"Loaded: {label}\nRows: {len(self.df)} | Columns: {len(self.df.columns)}\n\n"
            "See  File → Load Sample Data → Examples Guide  for suggested analyses."
        )

    def open_document(self, doc_key):
        """
        Open a bundled document in the system's default viewer.

        doc_key can be:
          "manual"  → docs/USER_MANUAL.md   (opens as HTML in browser or PDF)
          "readme"  → README.md             (opens as HTML in browser)
          "guide"   → examples/EXAMPLES_GUIDE.md
        """
        try:
            from resources import open_user_manual, resource_path as rp
        except ImportError:
            QMessageBox.critical(self, "Error", "resources.py not found in bundle.")
            return

        if doc_key == "manual":
            # ── Ask the user which format they prefer ─────────────────────────
            dlg = QDialog(self)
            dlg.setWindowTitle("Open User Manual")
            dlg.setMinimumWidth(380)
            dlg_layout = QVBoxLayout(dlg)

            lbl = QLabel("<b>How would you like to open the User Manual?</b>")
            lbl.setWordWrap(True)
            dlg_layout.addWidget(lbl)

            desc = QLabel(
                "<ul>"
                "<li><b>Browser (HTML)</b> — Opens in your default web browser. "
                "Best for quick reference; fully interactive with hyperlinks.</li>"
                "<li><b>PDF</b> — Generates a print-ready PDF and opens it in your "
                "default PDF viewer. Best for offline reading or printing.</li>"
                "</ul>"
            )
            desc.setWordWrap(True)
            dlg_layout.addWidget(desc)

            btn_row = QHBoxLayout()
            btn_browser = QPushButton("🌐  Open in Browser (HTML)")
            btn_pdf     = QPushButton("📄  Open as PDF")
            btn_cancel  = QPushButton("Cancel")
            btn_row.addWidget(btn_browser)
            btn_row.addWidget(btn_pdf)
            btn_row.addWidget(btn_cancel)
            dlg_layout.addLayout(btn_row)

            chosen = [None]
            btn_browser.clicked.connect(lambda: (chosen.__setitem__(0, 'browser'), dlg.accept()))
            btn_pdf.clicked.connect(    lambda: (chosen.__setitem__(0, 'pdf'),     dlg.accept()))
            btn_cancel.clicked.connect(dlg.reject)

            if dlg.exec() != QDialog.DialogCode.Accepted or chosen[0] is None:
                return

            if chosen[0] == 'browser':
                open_user_manual()
                return

            # ── PDF path: try docs/USER_MANUAL.pdf first, then generate ──────
            import subprocess, platform, webbrowser, tempfile, pathlib
            pdf_candidates = ["docs/USER_MANUAL.pdf", "USER_MANUAL.pdf"]
            pdf_path = None
            for candidate in pdf_candidates:
                try:
                    resolved = rp(candidate)
                    if pathlib.Path(resolved).exists():
                        pdf_path = resolved
                        break
                except Exception:
                    pass

            if pdf_path is None:
                # Try to generate PDF from the HTML version using weasyprint or
                # pdfkit (optional deps). If neither is available, fall back to
                # generating a minimal PDF from the markdown source using reportlab.
                try:
                    html_path = rp("docs/USER_MANUAL.html")
                    try:
                        import weasyprint
                        tmp_pdf = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
                        tmp_pdf.close()
                        weasyprint.HTML(filename=html_path).write_pdf(tmp_pdf.name)
                        pdf_path = tmp_pdf.name
                    except ImportError:
                        try:
                            import pdfkit
                            tmp_pdf = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
                            tmp_pdf.close()
                            pdfkit.from_file(html_path, tmp_pdf.name)
                            pdf_path = tmp_pdf.name
                        except (ImportError, Exception):
                            # Last resort: open in browser and tell the user to print-to-PDF
                            QMessageBox.information(
                                self, "PDF Not Available",
                                "A pre-built PDF was not found, and the optional PDF-generation "
                                "libraries (weasyprint or pdfkit) are not installed.\n\n"
                                "The manual will open in your browser instead.\n"
                                "You can save it as a PDF using your browser's "
                                "File → Print → Save as PDF option."
                            )
                            open_user_manual()
                            return
                except Exception:
                    QMessageBox.information(
                        self, "PDF Not Available",
                        "Could not locate or generate a PDF version of the manual.\n"
                        "Opening in browser instead. Use File → Print → Save as PDF "
                        "in your browser to create a PDF copy."
                    )
                    open_user_manual()
                    return

            # Open the PDF with the system's default viewer
            try:
                if platform.system() == 'Darwin':
                    subprocess.call(('open', pdf_path))
                elif platform.system() == 'Windows':
                    os.startfile(pdf_path)
                else:
                    subprocess.call(('xdg-open', pdf_path))
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Could not open PDF: {e}")
            return

        # For other docs, resolve path and open with system viewer
        path_map = {
            "readme": "README.md",
            "guide":  "examples/EXAMPLES_GUIDE.md",
        }
        rel = path_map.get(doc_key, doc_key)
        titles = {"readme": "PsyStat README", "guide": "PsyStat Examples Guide"}
        # Render the Markdown to HTML and open it in the browser: a bare .md file has no default viewer on most
        # Windows machines, and opens in a text editor on macOS.
        try:
            from resources import open_markdown_document
            open_markdown_document(rel, titles.get(doc_key, rel))
        except FileNotFoundError as exc:
            QMessageBox.critical(self, "Error", str(exc))
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Could not open document: {str(e)}")

    def show_about(self):
        QMessageBox.about(
            self,
            "About PsyStat",
            f"<h2>PsyStat v{APP_VERSION}</h2>"
            "<p>A Comprehensive Statistical Analysis Tool<br>"
            "for Psychology &amp; Social Science Research</p>"
            "<p><b>Creator:</b> Tery Setiawan<br>"
            "<b>Affiliations:</b> Universitas Kristen Maranatha &amp; Radboud University</p>"
            "<p>PsyStat is released under the MIT License for academic and research purposes.<br>"
            "Please cite the creator if you use this tool in published empirical research.</p>"
            "<p><a href='https://github.com/terysetn02-source/psystat'>"
            "github.com/terysetn02-source/psystat</a></p>"
        )

    def open_new_window(self):
        new_win = type(self)()
        new_win.setGeometry(self.x() + 40, self.y() + 40, self.width(), self.height())
        GLOBAL_WINDOWS.add(new_win)   # set.add() — pairs with closeEvent discard()
        new_win.show()
