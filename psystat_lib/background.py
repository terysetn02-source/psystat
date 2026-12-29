"""Slow computations outside the window's thread, with a progress dialog and Cancel."""
import ctypes
import functools
import threading
import time

from PyQt6.QtCore import QEventLoop, Qt, QThread, QTimer
from PyQt6.QtWidgets import QApplication, QProgressDialog


class AnalysisCancelled(BaseException):
    """The user pressed Cancel. Not an Exception, so that 'except Exception' inside an analysis cannot swallow it."""


class AnalysisWorker(QThread):
    """Runs one computation outside the window's thread (see PsyStat._compute). The function may only use plain Python,
    numpy and pandas values, never widgets, because Qt objects belong to the window's thread."""

    def __init__(self, fn, args, kwargs):
        super().__init__()
        self._call = (fn, args, kwargs)
        self._ident = None
        self.result = self.error = None

    def run(self):
        fn, args, kwargs = self._call
        self._ident = threading.get_ident()
        try:
            self.result = fn(*args, **kwargs)
        except BaseException as exc:
            self.error = exc
        finally:
            self._ident = None

    def cancel(self):
        """Raise AnalysisCancelled inside the computation, at its next Python instruction."""
        if self._ident is not None:
            ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(self._ident), ctypes.py_object(AnalysisCancelled))


def _cancellable(run):
    """For run_... methods that call _compute: Cancel ends the run quietly and adds no result tab."""
    @functools.wraps(run)
    def wrapper(self):
        try:
            run(self)
        except AnalysisCancelled:
            self.statusBar().showMessage("Analysis cancelled. No results were added.", 6000)
    return wrapper


class BackgroundMixin:
    def _compute(self, label, fn, *args, progress=False, **kwargs):
        """Return fn(*args, **kwargs), computed in a background thread so that the window keeps responding. After a short
        delay a dialog with a Cancel button appears. With progress=True, fn receives progress_cb(done, total)."""
        done_total = [0, 0]
        if progress:
            def report_progress(done, total):
                done_total[:] = done, total
                return True
            kwargs['progress_cb'] = report_progress
        worker = AnalysisWorker(fn, args, kwargs)
        loop = QEventLoop()
        worker.finished.connect(loop.quit)
        clock = QTimer()                         # first the delay before the dialog, then its updates
        clock.timeout.connect(loop.quit)
        dialog = None
        started = time.monotonic()
        worker.start()
        try:
            # Input is held back until the dialog is there, so that a second click cannot start another analysis.
            clock.start(self.BUSY_DIALOG_DELAY_MS)
            if not worker.isFinished():
                loop.exec(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
            if not worker.isFinished():
                dialog = QProgressDialog(label, "Cancel", 0, 0, self)
                dialog.setWindowTitle("Working")
                dialog.setWindowModality(Qt.WindowModality.ApplicationModal)
                dialog.setAutoClose(False)
                dialog.setAutoReset(False)
                dialog.canceled.connect(loop.quit)
                dialog.show()
                clock.start(250)
                while not worker.isFinished() and not dialog.wasCanceled():
                    done, total = done_total
                    if total:
                        dialog.setMaximum(total)
                        dialog.setValue(done)
                    dialog.setLabelText(f"{label}\n{int(time.monotonic() - started)} s elapsed")
                    loop.exec()
        finally:
            clock.stop()
            cancelled = dialog is not None and dialog.wasCanceled() and not worker.isFinished()
            if dialog is not None:
                dialog.canceled.disconnect()
                dialog.hide()
                dialog.deleteLater()
        if cancelled:
            worker.cancel()
            # The thread stops by itself once the current numerical step returns; keep it alive until then.
            self._stopping_workers = [w for w in self._stopping_workers if not w.isFinished()] + [worker]
            raise AnalysisCancelled()
        worker.wait()
        if worker.error is not None:
            raise worker.error
        return worker.result

    # ── Run-button lock helpers ────────────────────────────────
    def _lock_run_btn(self, attr, label):
        """Disable a run button and grey it out while a computation runs."""
        btn = getattr(self, attr, None)
        if btn is None:
            return
        btn.setEnabled(False)
        btn.setText(f"⏳ {label}…")
        btn.setStyleSheet(
            "QPushButton { background-color: #6B7280; color: #D1D5DB; "
            "border: 1px solid #4B5563; border-radius: 4px; padding: 4px 8px; }"
        )
        QApplication.processEvents()

    def _unlock_run_btn(self, attr, original_label):
        """Re-enable a run button after computation finishes."""
        btn = getattr(self, attr, None)
        if btn is None:
            return
        btn.setEnabled(True)
        btn.setText(original_label)
        btn.setStyleSheet("")   # revert to theme stylesheet

    # ── Projects: data, labels and results in one file ────────────────────────
    BUSY_DIALOG_DELAY_MS = 400
    _stopping_workers = ()
