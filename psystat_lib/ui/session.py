"""Files of a session: projects, exports, unsaved work, autosave and crash recovery."""
import io
import os
import re
import time
from html import escape

import pandas as pd
from PyQt6.QtCore import QLockFile
from PyQt6.QtWidgets import QFileDialog, QMessageBox, QTextEdit, QWidget

from psystat_lib.libs import FigureCanvas
from psystat_lib.widgets import ResultView
from psystat_lib import APP_VERSION
from psystat_lib import files as pio
from psystat_lib import report
from psystat_lib.ui.result_page import ResultPage


class SessionMixin:
    def get_autosave_base(self):
        """Return a private, writable autosave directory (created if needed).

        Shared-machine safety (university labs):
        * The folder is a SINGLE directory named after the user, directly inside the temp dir. The previous
          layout (temp/psystat_autosave/<user>) kept a shared parent that the first user created; on
          Linux/macOS a second user then could not create their own sub-folder (PermissionError), and crash
          recovery was silently disabled.
        * The user id comes from getpass, then os.getuid(); it is sanitised for use in a path.
        * The folder is created with mode 0700 and is only used if it is writable and owned by the current
          user (so another account cannot pre-create it).
        * If no usable per-user folder exists, a private unique temp directory is used for this session
          (nothing is ever shared; autosave keeps working, only recovery of OLDER sessions is unavailable).
        """
        import tempfile, getpass, re
        ident = None
        try:
            ident = getpass.getuser()
        except Exception:
            ident = None
        if not ident:
            try:
                ident = f"uid{os.getuid()}"          # POSIX; not available on Windows
            except Exception:
                ident = None
        if ident:
            ident = re.sub(r"[^\w.\-]", "_", str(ident))[:64]
            base = os.path.join(tempfile.gettempdir(), f"psystat_autosave_{ident}")
            try:
                os.makedirs(base, mode=0o700, exist_ok=True)
                owned = True
                if hasattr(os, "getuid"):
                    owned = (os.stat(base).st_uid == os.getuid())
                if owned and os.access(base, os.W_OK | os.X_OK):
                    return base
            except Exception:
                pass
        if getattr(self, "_autosave_private_dir", None) is None or not os.path.isdir(self._autosave_private_dir):
            self._autosave_private_dir = tempfile.mkdtemp(prefix="psystat_")
        return self._autosave_private_dir

    def get_autosave_path(self):
        """Path stem of this window's autosave: the session is stem + ".psystat", its lock is stem + ".lock"."""
        return os.path.join(self.get_autosave_base(), f"session_{self._autosave_id}")

    def autosave_session(self):
        """Every two minutes: write unsaved work (data, labels, results, model syntax) to the private autosave folder, in the
        project format. A crash then loses at most the last minutes."""
        if not self._has_unsaved_work():
            return
        state = (self._change_count, self._result_ids())
        if state == self._autosaved_state:
            return
        try:
            pio.save_project(self.get_autosave_path() + ".psystat", self._project_content())
            self._autosaved_state = state
            self._autosave_warned = False        # succeeded again -> a later failure should be reported again

        except Exception as _autosave_err:
            # Status-bar message every time, plus ONE dialog per failure episode: students rarely notice
            # the status bar, and a silent failure means hours of data entry are unprotected.
            _msg = (f"Autosave failed ({type(_autosave_err).__name__}): your session is not protected. "
                    "Check disk space / temp-folder permissions, and save your data manually (File > Save).")
            try:
                self.statusBar().showMessage("⚠ " + _msg, 15000)
            except Exception:
                pass
            if not getattr(self, '_autosave_warned', False):
                self._autosave_warned = True
                try:
                    QMessageBox.warning(self, "Autosave not working", _msg)
                except Exception:
                    pass

    def _hold_autosave_lock(self):
        """Mark this window's autosave file as in use. The operating system knows when the process is gone, so a file whose
        lock can be taken belongs to a session that ended without closing."""
        self._autosave_lock = QLockFile(self.get_autosave_path() + ".lock")
        self._autosave_lock.setStaleLockTime(0)
        self._autosave_lock.tryLock(0)

    def check_for_crash_recovery(self):
        """Offer the newest session of this user that ended without closing, and forget sessions older than a week."""
        import glob
        found = []
        for path in glob.glob(os.path.join(self.get_autosave_base(), "session_*.psystat")):
            stem = path[:-len(".psystat")]
            if stem == self.get_autosave_path():
                continue
            lock = QLockFile(stem + ".lock")
            lock.setStaleLockTime(0)
            if not lock.tryLock(0):
                continue                         # another PsyStat window is still working on it
            lock.unlock()
            age = time.time() - os.path.getmtime(path)
            if age > 7 * 86400:
                os.remove(path)
            else:
                found.append((age, path))
        for age, path in sorted(found)[:1]:
            minutes = round(age / 60)
            ago = f"{minutes} minutes" if minutes < 120 else f"{round(minutes / 60)} hours"
            reply = QMessageBox.question(
                self, "Recover Previous Session?",
                f"PsyStat closed unexpectedly. Your data and results from {ago} ago are available.\n\n"
                "Recover them? If you choose No, they are deleted.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
            if reply == QMessageBox.StandardButton.Yes:
                try:
                    self._load_project_content(pio.load_project(path))
                except (OSError, ValueError) as e:
                    QMessageBox.critical(self, "Could Not Recover the Session", f"{e}\n\nThe file was kept: {path}")
                    return
                self._mark_dirty()
                self.autosave_session()          # protected again before the old copy goes
            os.remove(path)

    _change_count = 0
    _autosaved_state = None
    RESULT_TABS = {
        'viz_tabs': "Data Visualization", 'desc_tabs': "Descriptives & Crosstabs", 'ia_tabs': "Item Analysis & CVI",
        'corr_tabs': "Correlation", 't_tabs': "Compare Means", 'anova_tabs': "Analysis of Variance",
        'reg_tabs': "Regression", 'med_tabs': "Mediation Analysis", 'mix_tabs': "Mixed Models",
        'catpca_tabs': "Categorical PCA",
        'lca_tabs': "Cluster & Profile Analysis", 'fore_tabs': "Forecasting", 'efa_tabs': "Exploratory Factor Analysis",
        'cfa_tabs': "Confirmatory Factor Analysis", 'sem_out_tabs': "Structural Equation Modeling",
        'sna_tabs': "Network Analysis", 'power_tabs': "Power Analysis", 'bayes_tabs': "Bayesian Analysis",
        'imp_tabs': "Multiple Imputation",
    }

    @staticmethod
    def _result_html(widget):
        """A result tab as HTML: its text and tables, with every chart embedded as an image."""
        if isinstance(widget, ResultPage):
            body = []
            for title, content in widget.sections:
                if not isinstance(content, ResultView):          # tables bring their own headings
                    body.append(f"<h2>{escape(title)}</h2>")
                body.append(re.sub(r"(?s)^.*?<body[^>]*>|</body>.*$", "", SessionMixin._result_html(content)))
            return "".join(body)
        parts = []
        for w in [widget] + widget.findChildren(QWidget):
            if isinstance(w, QTextEdit) and w.isReadOnly():
                parts.append(w.toHtml())
            elif isinstance(w, FigureCanvas):
                buf = io.BytesIO()
                w.figure.savefig(buf, format="png", dpi=200, bbox_inches="tight", facecolor=w.figure.get_facecolor())
                parts.append(report.image_html(buf.getvalue()))
        if len(parts) == 1:
            return parts[0]
        return "".join(re.sub(r"(?s)^.*?<body[^>]*>|</body>.*$", "", p) for p in parts)

    def _result_sections(self, tab_widget):
        return [(tab_widget.tabText(i), self._result_html(tab_widget.widget(i))) for i in range(tab_widget.count())]

    def _result_ids(self):
        return [id(t.widget(i)) for t in (getattr(self, a, None) for a in self.RESULT_TABS) if t is not None
                for i in range(t.count())]

    def _export_sections(self, sections):
        if not sections:
            return QMessageBox.warning(self, "Export Empty", "No results to export. Run an analysis first.")
        path = self._ask_save_path("Export Results", [("Word Document", ".docx"), ("HTML Document", ".html")])
        if not path:
            return
        try:
            if path.lower().endswith(".docx"):
                report.write_docx(path, sections)
            else:
                report.write_html(path, sections, self.get_apa_css())
            QMessageBox.information(self, "Success", f"Results exported to:\n{path}")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Could not export the results:\n{e}")

    def export_all_results(self):
        """One document with the results of every module."""
        self._export_sections([(f"{label}: {title}", html) for attr, label in self.RESULT_TABS.items()
                               if getattr(self, attr, None) is not None
                               for title, html in self._result_sections(getattr(self, attr))])

    def _update_title(self):
        name = os.path.splitext(os.path.basename(self.project_path))[0] if self.project_path else "PsyStat"
        self.setWindowTitle(f"{name}[*] - {'PsyStat' if self.project_path else 'Statistical Environment'}")
        self.setWindowModified(self._dirty)

    def _mark_dirty(self):
        self._dirty = True
        self._change_count += 1
        self._update_title()

    def _has_unsaved_work(self):
        ids = self._result_ids()
        return self._dirty or bool(ids and ids != self._saved_result_ids)

    def _confirm_unsaved(self):
        """Offer to save before work would be lost. False means: stay here."""
        if not self._has_unsaved_work():
            return True
        B = QMessageBox.StandardButton
        answer = QMessageBox.question(
            self, "Save Your Work?",
            "You have changes or results that are not saved in a project.\n\nSave them before continuing?",
            B.Save | B.Discard | B.Cancel, B.Save)
        if answer == B.Save:
            return self.save_project()
        return answer == B.Discard

    def _project_content(self):
        return {
            "df": self.df if self.df is not None else pd.DataFrame(),
            "app_version": APP_VERSION,
            "var_labels": self.var_labels, "var_value_labels": self.var_value_labels, "var_scales": self.var_scales,
            "results": {a: self._result_sections(getattr(self, a)) for a in self.RESULT_TABS
                        if getattr(self, a, None) is not None},
            "syntax": {a: getattr(self, a).toPlainText() for a in ("cfa_syntax", "sem_syntax") if hasattr(self, a)},
        }

    def save_project(self, save_as=False):
        """Save data, labels, results and model syntax to a .psystat file. True when it was saved."""
        path = self.project_path
        if save_as or not path:
            path = self._ask_save_path("Save Project", [("PsyStat Project", ".psystat")], self.project_path or "")
        if not path:
            return False
        try:
            pio.save_project(path, self._project_content())
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Could not save the project:\n{e}")
            return False
        self.project_path = path
        self._dirty = False
        self._saved_result_ids = self._result_ids()
        self._update_title()
        self.statusBar().showMessage(f"Project saved: {path}", 6000)
        return True

    def open_project(self, path=None):
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "Open Project", "", "PsyStat Project (*.psystat)")
        if not path or not self._confirm_unsaved():
            return
        try:
            project = pio.load_project(path)
        except (OSError, ValueError) as e:
            QMessageBox.critical(self, "Could Not Open Project", str(e))
            return
        self._load_project_content(project)
        self.project_path = path
        self._dirty = False
        self._saved_result_ids = self._result_ids()
        self._update_title()
        self.statusBar().showMessage(f"Project opened: {path}", 6000)

    def _load_project_content(self, project):
        df = project["df"]
        self.df = df if len(df.columns) else None
        self.var_labels = project.get("var_labels", {})
        self.var_value_labels = project.get("var_value_labels", {})
        self.var_scales = project.get("var_scales", {})
        self.history.clear()
        self.redo_stack.clear()
        self._sync_history_controls()
        self.update_global_dropdowns()
        self.populate_data_tables()
        for attr in self.RESULT_TABS:
            tabs = getattr(self, attr, None)
            if tabs is None:
                continue
            while tabs.count():
                tabs.removeTab(0)
            for title, html in project.get("results", {}).get(attr, []):
                view = ResultView()
                view.setHtml(html)
                tabs.addTab(view, title)
        for attr, text in project.get("syntax", {}).items():
            if attr in ("cfa_syntax", "sem_syntax") and hasattr(self, attr):
                getattr(self, attr).setPlainText(text)
