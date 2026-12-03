exec(open('rt.py').read())
R = json.load(open('ref_b1.json'))
def rx(t, pat, g=1, cast=float):
    m = re.search(pat, t.replace('\u2212','-'))
    return cast(m.group(g).rstrip('.')) if m else None
def rxp(t, pat):   # p-value in a sentence: "p = .060" or "p < .001"
    m = re.search(pat + r"\s*p\s*([=<])\s*(\.\d+)", t); 
    if not m: return None
    return (float(m.group(2)) if m.group(1)=='=' else -1.0)
def chkp(mod, key, v, ref):
    if v is None: return check(mod,key,None,ref)
    if v == -1.0: RESULTS.append((mod,key,'<.001',ref,np.nan,'OK' if ref<0.001 else 'DIFF')); return
    return check(mod,key,v,ref,tol=0.0011,kind='p')
# ======== t-tests
d = load('toothgrowth.csv'); w.r_indep.setChecked(True); w.r_param.setChecked(True); combo(w.t_dv,'len'); combo(w.t_iv,'suppn')
for welch in (False, True):
    w.t_welch.setChecked(welch); t = run(w.run_compare, w.t_tabs); r = R['t_tooth']
    m = 'ttest ToothGrowth (Levene ok -> Student)'
    check(m,'|t|',abs(rx(t,r't\(([\d.]+)\) = (-?[\d.]+)',2)),abs(r['stud_t'])); chkp(m,'p',rxp(t,r't\([\d.]+\) = -?[\d.]+,'),r['stud_p'])
    check(m,'Levene W (median)',rx(t,r"Levene's Test[^:]*: W = ([\d.]+)"),r['lev_F']); break
load('mtcars.csv'); w.r_indep.setChecked(True); w.r_nonparam.setChecked(True); combo(w.t_dv,'mpg'); combo(w.t_iv,'am'); t = run(w.run_compare, w.t_tabs)
check('Mann-Whitney mtcars','U (app: group 1; R: group 0 -> n1*n2-W)',rx(t,r'U = ([\d.]+)'),13*19-R['mw_mtcars']['W']); chkp('Mann-Whitney mtcars','p',rxp(t,r'U = [\d.]+,'),R['mw_mtcars']['p'])
load('sleep_wide.csv'); w.r_paired.setChecked(True); w.r_param.setChecked(True); combo(w.t_dv,'g1'); combo(w.t_iv,'g2'); t = run(w.run_compare, w.t_tabs); r = R['paired_sleep']
check('paired t sleep','|t|',abs(rx(t,r't\((\d+)\) = (-?[\d.]+)',2)),abs(r['t'])); chkp('paired t sleep','p',rxp(t,r't\(\d+\) = -?[\d.]+,'),r['p']); check('paired t sleep','|dz|',abs(rx(t,r'dz = (-?[\d.]+)')),abs(r['dz']))
w.r_nonparam.setChecked(True); t = run(w.run_compare, w.t_tabs); check('Wilcoxon sleep','V/W',rx(t,r'W = ([\d.]+)'),r['V']); chkp('Wilcoxon sleep','p',rxp(t,r'W = [\d.]+,'),r['wp'])
# ======== One-way ANOVA PlantGrowth
load('plantgrowth.csv'); w.anova_design_bw.setChecked(True); sel(w.anova_dv,['weight']); sel(w.anova_iv,['grp']); sel(w.anova_covar,[]); w.anova_interact.setChecked(False); w.anova_kw.setChecked(True)
t = run(w.run_anova, w.anova_tabs); r = R['aov_pg']; m='ANOVA one-way PlantGrowth'
c = cells(t,'grp',5,after_marker='ANOVA / ANCOVA Results'); check(m,'F',fnum(c[2]),r['F']); checkp(m,'p',c[3],r['p']); check(m,'partial eta2',fnum(c[4]),r['pes'])
check(m,'Levene W',rx(t,r"W = ([\d.]+), p"),r['lev_F']); check(m,'Welch F',rx(t,r'Welch\'s ANOVA[^F]*F\(\d+, [\d.]+\) = ([\d.]+)'),r['welch_F']); check(m,'Welch df2',rx(t,r'Welch\'s ANOVA[^F]*F\(\d+, ([\d.]+)\)'),r['welch_df2'])
check(m,'Kruskal H',rx(t,r'H\(2\) = ([\d.]+)'),r['kw'])
for (a,b,key) in [('ctrl','trt1','tukey_trt1_ctrl'),('ctrl','trt2','tukey_trt2_ctrl'),('trt1','trt2','tukey_trt2_trt1')]:
    cc = cells(t,a,4,after_marker='Post-Hoc Pairwise'); 
    L = lines(t); j=[i for i,l in enumerate(L) if l=='Post-Hoc Pairwise Comparisons'][0]
    # locate the p-value column from the table header instead of a fixed offset (the table has Group 1, Group 2, Mean Diff, SE, p, ...)
    h0 = next(i for i in range(j,len(L)) if L[i]=='Group 1')
    po = next(i for i in range(h0,len(L)) if L[i].startswith('p-value')) - h0
    for i in range(j,len(L)-po):
        if L[i]==a and L[i+1]==b: checkp(m,'Tukey p '+a+'-'+b,L[i+po],r[key]); break
# ======== Two-way ToothGrowth
d = pd.read_csv('toothgrowth.csv'); d['dosef'] = d['dose'].astype(str); w.df = d; w.update_global_dropdowns()
sel(w.anova_dv,['len']); sel(w.anova_iv,['supp','dosef']); sel(w.anova_covar,[]); w.anova_interact.setChecked(True); w.anova_kw.setChecked(False)
t = run(w.run_anova, w.anova_tabs); r = R['aov_tg2']; m='ANOVA two-way ToothGrowth (Type III)'
for lab,key,pk in [('supp','F_supp',None),('dosef','F_dose',None),('supp × dosef','F_int','p_int')]:
    c = cells(t,lab,5,after_marker='ANOVA / ANCOVA Results'); check(m,'F '+lab,fnum(c[2]),r[key])
    if pk: checkp(m,'p '+lab,c[3],r[pk])
for lab,key in [('supp','pes_supp'),('dosef','pes_dose'),('supp × dosef','pes_int')]:
    c = cells(t,lab,5,after_marker='ANOVA / ANCOVA Results'); check(m,'pes '+lab,fnum(c[4]),r[key])
# ======== ANCOVA mtcars
d = pd.read_csv('mtcars.csv'); d['cylf'] = d['cyl'].astype(str); w.df = d; w.update_global_dropdowns()
sel(w.anova_dv,['mpg']); sel(w.anova_iv,['cylf']); sel(w.anova_covar,['wt']); w.anova_interact.setChecked(False)
t = run(w.run_anova, w.anova_tabs); r = R['ancova_mt']; m='ANCOVA mtcars (mpg~cyl+wt)'
c = cells(t,'cylf',5,after_marker='ANOVA / ANCOVA Results'); check(m,'F cyl',fnum(c[2]),r['F_cyl']); checkp(m,'p cyl',c[3],r['p_cyl'])
c = cells(t,'wt',5,after_marker='ANOVA / ANCOVA Results'); check(m,'F wt',fnum(c[2]),r['F_wt'])
L = lines(t); j=[i for i,l in enumerate(L) if 'emmeans' in l or 'Model-based' in l]
for (a,b,key) in [('4','6','p4_6'),('4','8','p4_8'),('6','8','p6_8')]:
    for i in range(len(L)-4):
        if L[i]==a and L[i+1]==b and re.match(r'^-?\d', L[i+2]) and i>(j[0] if j else 0): chkp(m,f'Tukey-adj p {a}-{b}',pnum(L[i+5]),r[key]); break
# ======== RM-ANOVA
load('sleepstudy_wide.csv'); sel(w.rm_vars,['d0','d1','d2','d3']); w.anova_design_rm.setChecked(True); r = R['rm_ss']; m='RM-ANOVA sleepstudy'
w.rm_test_type.setCurrentIndex(0); t = run(w.run_repeated_measures, w.anova_tabs)
c = cells(t,'d0, d1, d2, d3',6,after_marker='Repeated-Measures ANOVA'); check(m,'F',fnum(c[0]),r['F']); checkp(m,'p',c[3],r['p']); check(m,'partial eta2',fnum(c[4]),r['pes']); check(m,'generalised eta2',fnum(c[5]),r['ges'])
check(m,'Mauchly W',rx(t,r"Mauchly's Test of Sphericity: W = ([\d.]+)"),r['mauchly_W']); chkp(m,'Mauchly p',rxp(t,r"Mauchly's Test of Sphericity: W = [\d.]+,"),r['mauchly_p'])
chkp(m,'GG p',rxp(t,r'GG-corrected'),r['gg_eps'])
w.rm_test_type.setCurrentIndex(1); t = run(w.run_repeated_measures, w.anova_tabs)
check(m+' Friedman','chi2',rx(t,r'χ²\(3, N = 18\) = ([\d.]+)'),r['fr_chi']); chkp(m+' Friedman','p',rxp(t,r'χ²\(3, N = 18\) = [\d.]+,'),r['fr_p'])
# ======== Crosstab
load('haireye.csv'); sel(w.xtab_v1,['Hair']); sel(w.xtab_v2,['Eye']); w.chk_xtab_chi.setChecked(True); t = run(w.run_crosstab, w.desc_tabs); r = R['xt_haireye']; m='Crosstab Hair x Eye'
c = cells(t,'Pearson Chi-Square (N = 592)',4); check(m,'X2',fnum(c[0]),r['X2']); check(m,'df',fnum(c[1]),r['df'],tol=0); checkp(m,'p',c[2],r['p']); check(m,'Cramer V',fnum(c[3]),r['V'])
load('mtcars.csv'); sel(w.xtab_v1,['am']); sel(w.xtab_v2,['vs']); t = run(w.run_crosstab, w.desc_tabs); r = R['xt_amvs']; m='Crosstab am x vs (2x2)'
c = cells(t,'Pearson Chi-Square (N = 32)',4); check(m,'X2 Pearson',fnum(c[0]),r['X2']); checkp(m,'p',c[2],r['p']); check(m,'phi',fnum(c[3]),r['phi'])
c = cells(t,'Continuity Correction (Yates)',4); check(m,'X2 Yates',fnum(c[0]),r['yates']); checkp(m,'p Yates',c[2],r['yates_p'])
c = cells(t,"Fisher's Exact Test (two-sided)",4); checkp(m,'Fisher p',c[2],r['fisher_p'])
df = report(); pd.set_option('display.width',200); pd.set_option('display.max_rows',500)
print(df.to_string()); print("\nSUMMARY:", df.status.value_counts().to_dict())
df.to_csv('res_b1.csv', index=False)
