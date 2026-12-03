exec(open('rt.py').read())
def show(t, a=0, n=1500): print(t[a:a+n].replace("\n"," | "))
load('plantgrowth.csv'); w.anova_design_bw.setChecked(True); sel(w.anova_dv,['weight']); sel(w.anova_iv,['grp']); sel(w.anova_covar,[]); w.anova_interact.setChecked(False); w.anova_kw.setChecked(True)
t = run(w.run_anova, w.anova_tabs); print("## anova PG"); i=t.find('ANOVA / ANCOVA Results'); show(t,i,3300)
load('sleepstudy_wide.csv'); sel(w.rm_vars,['d0','d1','d2','d3']); w.anova_design_rm.setChecked(True)
for k in range(w.rm_test_type.count()):
    w.rm_test_type.setCurrentIndex(k); t = run(w.run_repeated_measures, w.anova_tabs); print("## rm", k); show(t,0,2600)
load('haireye.csv'); print([a for a in dir(w) if a.startswith('chk_xtab')])
sel(w.xtab_v1,['Hair']); sel(w.xtab_v2,['Eye']); w.chk_xtab_chi.setChecked(True); t = run(w.run_crosstab, w.desc_tabs); print("## xtab"); i=t.find('Chi-Square'); show(t,i-100,900)
