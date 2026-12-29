"""Regenerate the figures embedded in docs/USER_MANUAL.md (docs/images/*.png).

Runs the real PsyStat modules headlessly on the example datasets and saves the figures they produce, so the manual always
shows what the installed version draws.     Usage:  python tools/make_manual_figures.py
"""
import importlib.util
import os
import sys
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "docs", "images")
SHOTS = os.path.join(ROOT, "assets", "screenshots")      # shown in the README
os.makedirs(OUT, exist_ok=True)

import pandas as pd
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from PyQt6.QtWidgets import QComboBox, QListWidget, QMessageBox

sys.path.insert(0, ROOT)   # psystat_lib sits next to psystat.py
spec = importlib.util.spec_from_file_location("psystat_app", os.path.join(ROOT, "psystat.py"))
ps = importlib.util.module_from_spec(spec); spec.loader.exec_module(ps)
app = ps.QApplication.instance() or ps.QApplication(sys.argv[:1])
tempfile.tempdir = tempfile.mkdtemp()                                   # isolated autosave folder
for _n in ("warning", "critical", "information", "question"):
    setattr(QMessageBox, _n, staticmethod(lambda *a, **k: (_ for _ in ()).throw(AssertionError("dialog: %s" % (a[1:3],)))))
W = ps.PsyStat(); W.resize(1500, 950); W.is_dark_mode = False

EX = os.path.join(ROOT, "examples")
exp = pd.read_csv(os.path.join(EX, "experiment_example.csv"))
sur = pd.read_csv(os.path.join(EX, "survey_example.csv")); sur["si5"] = 6 - sur["si5"]      # si5 is reverse-keyed
ts = pd.read_csv(os.path.join(EX, "timeseries_example.csv"))
ITEMS = [c for c in sur.columns if c[:2] in ("si", "ic", "pr", "wb") and c[2:].isdigit()]
LPA_VARS = ["prejudice_post", "contact_quality_post", "intergroup_anxiety_post", "cooperation_post"]


def setv(w, v):
    if isinstance(w, QComboBox):
        w.setCurrentIndex(next(k for k in range(w.count()) if str(v).lower() in w.itemText(k).lower()))
    elif isinstance(w, QListWidget):
        names = v if isinstance(v, (list, tuple)) else [v]
        w.clearSelection()
        for k in range(w.count()):
            if w.item(k).text() in names:
                w.item(k).setSelected(True)
    else:
        w.setValue(v)


def load(df):
    W.df = df; W.populate_data_tables(); W.update_global_dropdowns()


def go(tabs, fn):
    n = tabs.count(); getattr(W, fn)()
    got = {}
    for i in range(n, tabs.count()):
        for title, section in tabs.widget(i).sections:
            for c in section.findChildren(FigureCanvasQTAgg):
                c.draw(); got[title] = c.figure
    return got


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=110, bbox_inches="tight", facecolor=fig.get_facecolor())
    print("saved", name)


def shot(widget, name):
    app.processEvents(); widget.grab().save(os.path.join(OUT, name + ".png")); print("saved", name)


def ui(index, name, out=OUT):
    """Screenshot of the whole window on the module with this position in the navigation bar."""
    W.show(); W.display_tab(index); app.processEvents(); app.processEvents()
    W.grab().save(os.path.join(out, name + ".png")); print("saved", name)


load(exp)
# ---- 6 Data Visualization
for pt, x, y, m, nm in [("Histogram", "prejudice_post", "", "", "viz_histogram"), ("Bar Chart", "condition", "", "", "viz_bar"),
                        ("Scatterplot", "prejudice_pre", "prejudice_post", "", "viz_scatter"),
                        ("Line Plot", "prejudice_pre", "prejudice_post", "", "viz_line"),
                        ("Moderation", "contact_quality_post", "prejudice_post", "group_identification_pre", "viz_moderation")]:
    setv(W.viz_type, pt); setv(W.viz_x, x)
    if y: setv(W.viz_y, y)
    if m: setv(W.viz_m, m)
    f = go(W.viz_tabs, "run_viz"); save(f["Graph"], nm)
    if nm == "viz_moderation": ui(1, "ui_visualization")
# ---- 9 Correlation
setv(W.corr_vars, ["age", "prejudice_post", "contact_quality_post", "intergroup_anxiety_post", "cooperation_post"]); setv(W.corr_method, "Pearson")
f = go(W.corr_tabs, "run_correlation"); print("corr:", list(f)); save(f["Heatmap"], "corr_heatmap")
# ---- 10 Compare means
W.r_indep.setChecked(True); W.r_param.setChecked(True); setv(W.t_dv, "prejudice_post"); setv(W.t_iv, "condition")
f = go(W.t_tabs, "run_compare"); print("compare:", list(f)); save(f["Raincloud"], "compare_raincloud"); ui(5, "02_compare_means", SHOTS)
# ---- 11 Repeated measures
setv(W.rm_vars, ["prejudice_pre", "prejudice_post", "prejudice_followup"])
f = go(W.anova_tabs, "run_repeated_measures"); print("rm:", list(f)); save(list(f.values())[0], "rm_raincloud")
# ---- 12 Regression
setv(W.reg_type, "Linear"); setv(W.reg_dv, "prejudice_post"); setv(W.reg_block1, ["prejudice_pre", "age"]); setv(W.reg_block2, ["contact_quality_post"])
f = go(W.reg_tabs, "run_regression"); print("reg:", list(f)); ui(7, "ui_regression")
for k, nm in [("Obs vs Pred", "reg_obs_pred"), ("Residuals", "reg_residuals"), ("Q-Q Plot", "reg_qq"), ("Cook's D", "reg_cooks")]:
    save(f[k], nm)
exp2 = exp.assign(high_prejudice=(exp.prejudice_post > exp.prejudice_post.median()).astype(int)); load(exp2)
setv(W.reg_type, "Logistic"); setv(W.reg_dv, "high_prejudice"); setv(W.reg_block1, ["prejudice_pre", "age", "contact_quality_post"])
f = go(W.reg_tabs, "run_regression"); print("logit:", list(f)); save(list(f.values())[-1], "reg_roc")
load(exp)
# ---- 13 Mediation
setv(W.med_ivs, ["contact_quality_post"]); setv(W.med_m, "intergroup_anxiety_post"); setv(W.med_y, "prejudice_post"); W.med_n_boot.setValue(1000)
f = go(W.med_tabs, "run_mediation"); print("med:", list(f)); ks = list(f)
save(f[ks[0]], "med_path"); save(f[ks[1]], "med_bootstrap")
# ---- 23 Mixed models
setv(W.mix_layout, "Wide"); setv(W.mix_wide, ["prejudice_pre", "prejudice_post", "prejudice_followup"]); setv(W.mix_fixed, ["condition"])
setv(W.mix_inter, "All two-way")
f = go(W.mix_tabs, "run_mixed"); print("mixed:", list(f)); save(f["Fitted Lines"], "mixed_lines"); ui(9, "ui_mixed")
# ---- 24 Multiple imputation
setv(W.imp_vars, LPA_VARS + ["prejudice_pre"]); setv(W.imp_y, "prejudice_post"); setv(W.imp_x, ["prejudice_pre", "contact_quality_post"])
f = go(W.imp_tabs, "run_imputation"); print("imputation:", list(f)); save(f["Trace Plot"], "imp_trace")
# ---- 17 EFA, 14 CATPCA (survey)
load(sur)
W.cfa_syntax.setPlainText("SI =~ si1 + si2 + si3 + si4 + si5\nIC =~ ic1 + ic2 + ic3 + ic4\nPR =~ pr1 + pr2 + pr3\nWB =~ wb1 + wb2 + wb3")
go(W.cfa_tabs, "run_cfa"); ui(14, "03_cfa_results", SHOTS)
setv(W.efa_vars, ITEMS); setv(W.efa_fac, 4)
f = go(W.efa_tabs, "run_efa"); print("efa:", list(f)); save(list(f.values())[0], "efa_scree")
setv(W.catpca_vars, ITEMS); W.catpca_k.setValue(3)
f = go(W.catpca_tabs, "run_catpca"); print("catpca:", list(f)); save(list(f.values())[0], "catpca_biplot")
# ---- 20 Network
setv(W.sna_vars, ITEMS); setv(W.sna_method, "EBICglasso")
f = go(W.sna_tabs, "run_sna"); print("sna:", list(f)); ks = list(f)
save(f[ks[0]], "sna_network"); save(f["Centrality Charts"], "sna_centrality"); ui(16, "ui_network"); ui(16, "04_network_window", SHOTS)
for k in ks:
    if k.startswith("Bridge"): save(f[k], "sna_bridge")
# ---- 15 LPA
load(exp)
setv(W.lca_vars, LPA_VARS); setv(W.lca_method, "Latent Profile"); W.lca_k.setValue(3)
f = go(W.lca_tabs, "run_lca"); print("lca:", list(f)); save(f["Profile Plot"], "lpa_profile"); save(f["PCA View"], "lpa_pca")
# ---- 16 Latent growth / forecasting
setv(W.fore_method_combo, "Latent Growth"); setv(W.lgcm_vars, ["prejudice_pre", "prejudice_post", "prejudice_followup"])
f = go(W.fore_tabs, "run_forecast"); print("lgcm:", list(f)); save(list(f.values())[0], "lgcm")
load(ts)
setv(W.fore_method_combo, "Exponential"); setv(W.fore_y, "counselling_visits"); W.fore_steps.setValue(12)
f = go(W.fore_tabs, "run_forecast"); print("forecast:", list(f)); save(list(f.values())[0], "forecast")
# ---- 21 Power
f = go(W.power_tabs, "run_power"); print("power:", list(f)); save(list(f.values())[0], "power_curve")
print("DONE")
