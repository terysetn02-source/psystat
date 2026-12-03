exec(open('rt.py').read())
R = json.load(open('ref_b2.json'))
def evid(t, nth=0, n=10):
    L = lines(t); i = [k for k,x in enumerate(L) if x=='Evidence'][nth]; return L[i+1:i+1+n]
def bf(s): 
    return float(s.replace(',','')) if s and re.match(r'^[\d.,e+-]+$', s) else None
load('sleep_wide.csv'); w.bayes_type.setCurrentIndex(1); w.bayes_r.setValue(0.707); sel(w.bayes_dv,['g1']); sel(w.bayes_iv,['g2']); t = run(w.run_bayes, w.bayes_tabs)
check('Bayes paired t (sleep)','BF10',bf(evid(t)[5]),R['bf_sleep_paired'],tol=0.0015*R['bf_sleep_paired'])
load('toothgrowth.csv'); w.bayes_type.setCurrentIndex(0); sel(w.bayes_dv,['len']); sel(w.bayes_iv,['suppn']); t = run(w.run_bayes, w.bayes_tabs)
check('Bayes independent t (ToothGrowth)','BF10',bf(evid(t)[5]),R['bf_tooth_ind'],tol=0.0015*R['bf_tooth_ind'])
load('mtcars.csv'); w.bayes_type.setCurrentIndex(2); w.bayes_kappa.setValue(1.0); sel(w.bayes_dv,['mpg']); sel(w.bayes_iv,['wt']); sel(w.bayes_covs,[]); t = run(w.run_bayes, w.bayes_tabs)
check('Bayes correlation (mtcars, kappa=1)','BF10',bf(evid(t)[5]),R['bf_cor_mtcars_k1'],tol=0.01*R['bf_cor_mtcars_k1'])
load('plantgrowth.csv'); w.bayes_type.setCurrentIndex(4); sel(w.bayes_dv,['weight']); sel(w.bayes_iv,['grp']); t = run(w.run_bayes, w.bayes_tabs)
check('Bayes one-way ANOVA (PlantGrowth)','BF10 (JZS)',bf(evid(t)[4]),R['bf_anova_pg'],tol=0.0015*R['bf_anova_pg'])
load('mtcars.csv'); w.bayes_type.setCurrentIndex(3); sel(w.bayes_dv,['mpg']); sel(w.bayes_iv,['wt']); sel(w.bayes_covs,['hp']); t = run(w.run_bayes, w.bayes_tabs)
check('Bayes regression (mtcars)','overall BF10 (JZS)',float(re.search(r'Overall BF10 \(JZS\) = ([\d.]+)',t).group(1)),R['bf_reg_mt'],tol=1e-6*R['bf_reg_mt'])
e = evid(t,1,16); check('Bayes regression (mtcars)','BF10 wt | hp',bf(e[4]),R['bf_reg_wt_given_hp'],tol=0.0015*R['bf_reg_wt_given_hp']); check('Bayes regression (mtcars)','BF10 hp | wt',bf(e[11]),R['bf_reg_hp_given_wt'],tol=0.0015*R['bf_reg_hp_given_wt'])
df = report(); print(df.to_string()); print(df.status.value_counts().to_dict())
