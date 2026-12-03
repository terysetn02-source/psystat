exec(open('rt.py').read())
def show(t, a=0, n=1500): print(t[a:a+n].replace("\n"," | "))
# t-tests
load('toothgrowth.csv'); w.r_indep.setChecked(True); w.r_param.setChecked(True); combo(w.t_dv,'len'); combo(w.t_iv,'suppn'); t = run(w.run_compare, w.t_tabs); print("## ttest tooth"); show(t, t.find('Levene') - 600, 1700)
load('mtcars.csv'); w.r_nonparam.setChecked(True); combo(w.t_dv,'mpg'); combo(w.t_iv,'am'); t = run(w.run_compare, w.t_tabs); print("## MWU"); show(t, 0, 1800)
load('sleep_wide.csv'); w.r_paired.setChecked(True); w.r_param.setChecked(True); combo(w.t_dv,'g1'); combo(w.t_iv,'g2'); t = run(w.run_compare, w.t_tabs); print("## paired"); show(t, 0, 1800)
w.r_nonparam.setChecked(True); t = run(w.run_compare, w.t_tabs); print("## wilcoxon"); show(t, 0, 1500)
