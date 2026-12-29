"""One run gives one tab: its tables, charts and syntax are sections of the same page."""
import pytest
from PyQt6.QtGui import QTextTable
from PyQt6.QtWidgets import QApplication

from test_plots_correct import load, setv


def _regression(w):
    setv(w.reg_type, "Linear")
    setv(w.reg_dv, "prejudice_post")
    setv(w.reg_block1, ["prejudice_pre", "age"])
    w.run_regression()
    return w.reg_tabs


def _correlation(w):
    setv(w.corr_vars, ["age", "prejudice_post", "contact_quality_post"])
    w.run_correlation()
    return w.corr_tabs


def _anova(w):
    setv(w.anova_dv, ["prejudice_post"])
    setv(w.anova_iv, ["condition"])
    w.run_anova()
    return w.anova_tabs


def _chart(w):
    setv(w.viz_type, "Histogram")
    setv(w.viz_x, "prejudice_post")
    w.run_viz()
    return w.viz_tabs


RUNS = [(_regression, ["Results", "Assumptions", "Obs vs Pred", "Residuals", "Q-Q Plot", "Cook's D", "Syntax"]),
        (_correlation, ["Correlations", "95% CIs", "Heatmap"]),
        (_anova, ["Results", "Raincloud", "Syntax"]),
        (_chart, ["Graph", "Chart Guide"])]


@pytest.mark.parametrize("run, sections", RUNS)
def test_one_run_is_one_tab(window, examples, run, sections):
    load(window, examples["experiment"].copy())
    tabs = run(window)
    assert tabs.count() == 1 and [t for t, _ in tabs.widget(0).sections] == sections
    run(window)
    assert tabs.count() == 2 and tabs.currentIndex() == 1                      # the new run is in front
    title, html = window._result_sections(tabs)[0]
    assert "data:image/png" in html and all(t in html for t in sections if t in ("Heatmap", "Raincloud", "Graph"))


def test_the_page_scrolls_as_a_whole(window, examples):
    load(window, examples["experiment"].copy())
    window.resize(1300, 900)
    window.show()
    window.display_tab(7)
    page = _regression(window).widget(0)
    for _ in range(3):
        QApplication.processEvents()
    parts = dict(page.sections)
    for name in ("Results", "Assumptions"):                                    # nothing is hidden behind an inner scroll bar
        assert parts[name].verticalScrollBar().maximum() == 0
        assert parts[name].height() >= parts[name].document().size().height()
    assert parts["Obs vs Pred"].parent().y() == parts["Residuals"].parent().y()
    assert not parts["Syntax"].isVisible() and page.scroll.verticalScrollBar().maximum() > 0
    jump = [page._bar_layout.itemAt(i).widget() for i in range(len(page.sections))]
    jump[-1].click()
    for _ in range(3):
        QApplication.processEvents()
    assert parts["Syntax"].isVisible() and "lm(prejudice_post" in parts["Syntax"].toPlainText()


def test_tables_have_apa_rules(window, examples):
    load(window, examples["experiment"].copy())
    view = _regression(window).widget(0).sections[0][1]
    tables = [f for f in view.document().rootFrame().childFrames() if isinstance(f, QTextTable) and f.rows() > 3]
    for t in tables:
        borders = [t.cellAt(r, 1).format().toTableCellFormat().bottomBorder() for r in range(t.rows())]
        assert borders[0] > 0 and borders[-1] > 0 and not any(borders[1:-1])


def test_empty_module_says_what_to_do(window, examples):
    assert not window.corr_tabs._empty.isHidden()
    load(window, examples["experiment"].copy())
    _correlation(window)
    assert window.corr_tabs._empty.isHidden()
    window.corr_tabs.removeTab(0)
    assert not window.corr_tabs._empty.isHidden()
