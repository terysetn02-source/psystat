"""Slow computations run outside the window's thread and can be cancelled."""
import threading
import time

import numpy as np
import pandas as pd
import pytest
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QApplication, QProgressDialog

from psystat_lib import background
from psystat_lib.engines import mediation
from psystat_lib.ui import clusters




def _dialog():
    return next((d for d in QApplication.topLevelWidgets() if isinstance(d, QProgressDialog) and d.isVisible()), None)


def _when_dialog_opens(action):
    timer = QTimer()

    def look():
        d = _dialog()
        if d is not None:
            timer.stop()
            action(d)
    timer.timeout.connect(look)
    timer.start(20)
    return timer


def _slow(progress_cb=None):
    for i in range(10_000):
        time.sleep(0.005)
        if progress_cb:
            progress_cb(i, 10_000)


def test_result_arguments_and_errors_pass_through(window):
    assert window._compute("Adding", lambda a, b: (a + b, threading.current_thread() is threading.main_thread()), 1, b=2) == (3, False)
    with pytest.raises(ZeroDivisionError):
        window._compute("Dividing", lambda: 1 / 0)


def test_window_keeps_running_while_computing(window):
    ticks = []
    timer = QTimer()
    timer.timeout.connect(lambda: ticks.append(1))
    timer.start(20)
    window._compute("Waiting", time.sleep, 1.0)
    timer.stop()
    assert len(ticks) > 15 and _dialog() is None


def test_cancel_stops_the_computation(window):
    keep = _when_dialog_opens(lambda d: d.canceled.emit())
    started = time.monotonic()
    with pytest.raises(background.AnalysisCancelled):
        window._compute("Working", _slow, progress=True)
    assert time.monotonic() - started < 5
    assert all(w.wait(3000) for w in window._stopping_workers)
    del keep


def test_cancelled_analysis_adds_no_tab_and_can_run_again(load, dialogs, monkeypatch):
    rng = np.random.default_rng(3)
    w = load(pd.DataFrame({"a": rng.normal(size=90), "b": rng.normal(size=90)}))
    w.lca_vars.selectAll()
    before = w.lca_tabs.count()
    fit = clusters._fit_lpa
    monkeypatch.setattr(clusters, "_fit_lpa", lambda *a, **k: _slow())
    keep = _when_dialog_opens(lambda d: d.canceled.emit())
    w.run_lca()
    assert w.lca_tabs.count() == before and "cancelled" in w.statusBar().currentMessage()
    del keep
    monkeypatch.setattr(clusters, "_fit_lpa", fit)
    w.run_lca()
    assert w.lca_tabs.count() > before and not dialogs


def test_bootstrap_of_the_indirect_effect_matches_least_squares():
    """The bootstrap mean of a*b agrees with the full-sample estimate, with a covariate in both equations."""
    rng = np.random.default_rng(1)
    x, c = rng.normal(size=(2, 400))
    m = 0.5 * x + 0.3 * c + rng.normal(size=400)
    y = 0.4 * m + 0.2 * x + 0.3 * c + rng.normal(size=400)
    one = np.ones(400)
    a = np.linalg.lstsq(np.column_stack([one, x, c]), m, rcond=None)[0][1]
    b = np.linalg.lstsq(np.column_stack([one, x, m, c]), y, rcond=None)[0][2]
    boot = mediation._bootstrap_indirect(np.column_stack([x, m, c, y]), 1500, np.random.default_rng(2))
    assert boot.mean() == pytest.approx(a * b, abs=0.01)
