exec(open('rt.py').read())
R = json.load(open('ref_b2.json'))
def rx(t, pat, g=1, cast=float):
    m = re.search(pat, t.replace('\u2212','-'))
    return cast(m.group(g).rstrip('.')) if m else None
def after_line_gen(L, label, off=1):
    for i,l in enumerate(L):
        if label in l: return L[i+off]
def rowcells(t, label, n, marker=None, nth=0): return cells(t, label, n, nth=nth, after_marker=marker)
# ================= Linear hierarchical regression: Boston
load('boston.csv'); combo(w.reg_type,"Linear Regression"); combo(w.reg_dv,'medv'); sel(w.reg_block1,['lstat','rm']); sel(w.reg_block2,['crim']); sel(w.reg_block3,[])
t = run(w.run_regression, w.reg_tabs); r = R['reg_boston']; m='Linear reg Boston (hier.)'
mk = 'Coefficients (Model 2 (Block 1+2))'
names = {'const':'(Intercept)','lstat':'lstat','rm':'rm','crim':'crim'}
for lab,rn in names.items():
    c = rowcells(t,lab,8,marker=mk)
    check(m,f'B {lab}',fnum(c[0]),r['coef'][rn]); check(m,f'SE {lab}',fnum(c[3]),r['se'][rn]); check(m,f't {lab}',fnum(c[4]),r['t'][rn]); checkp(m,f'p {lab}',c[5],r['p'][rn])
    if lab!='const': check(m,f'std beta {lab}',fnum(c[2]),r['beta'][lab])
c = rowcells(t,'Model 1 (Block 1)',8,marker='Target / Dependent'); check(m,'R2 model1',fnum(c[0]),r['r2_1'])
c = rowcells(t,'Model 2 (Block 1+2)',8,marker='Target / Dependent'); check(m,'R2 model2',fnum(c[0]),r['r2_2']); check(m,'adj R2',fnum(c[1]),r['adjr2']); check(m,'F change',fnum(c[5]),r['dF']); checkp(m,'F change p',c[6],r['dFp'])
check(m,'overall F',rx(t,r'F\(3, 502\) = ([\d.]+)'),r['F'])
# ================= Polynomial cars
load('cars.csv'); combo(w.reg_type,"Polynomial"); combo(w.reg_dv,'dist'); sel(w.reg_block1,['speed']); sel(w.reg_block2,[]); t = run(w.run_regression, w.reg_tabs); r = R['poly_cars']; m='Polynomial reg cars'
for lab,rn in {'const':'(Intercept)','speed':'speed'}.items():
    c = rowcells(t,lab,4,marker='Coefficients'); check(m,f'B {lab}',fnum(c[0]),r['coef'][rn]); checkp(m,f'p {lab}',c[3],r['p'][rn])
c = rowcells(t,'speed^2',4,marker='Coefficients'); check(m,'B speed^2',fnum(c[0]),r['coef']['I(speed^2)']); checkp(m,'p speed^2',c[3],r['p']['I(speed^2)'])
check(m,'R2',rx(t,r'R² = ([\d.]+)'),r['r2']); check(m,'F',rx(t,r'F\(2, 47\) = ([\d.]+)'),r['F'])
# ================= Logistic birthwt
load('birthwt.csv'); combo(w.reg_type,"Logistic Regression (Binary"); combo(w.reg_dv,'low'); sel(w.reg_block1,['age','lwt','smoke']); sel(w.reg_block2,[]); t = run(w.run_regression, w.reg_tabs); r = R['logit_bw']; m='Logistic reg birthwt'
for lab,rn in {'const':'(Intercept)','age':'age','lwt':'lwt','smoke':'smoke'}.items():
    c = rowcells(t,lab,6,marker='Coefficients')
    check(m,f'B {lab}',fnum(c[0]),r['coef'][rn]); check(m,f'SE {lab}',fnum(c[1]),r['se'][rn]); checkp(m,f'p {lab}',c[3],r['p'][rn]); check(m,f'OR {lab}',fnum(c[4]),r['OR'][rn])
check(m,'-2LL null',rx(t,r'null model[^|\n]*\n?\s*([\d.]+)') ,r['m2ll0']) if False else None
L = lines(t)
def after_line(label, off=1):
    for i,l in enumerate(L):
        if label in l: return L[i+off]
check(m,'-2LL0',fnum(after_line('null model')),r['m2ll0']); check(m,'-2LL',fnum(after_line('fitted model')),r['m2ll'])
check(m,'Nagelkerke',fnum(after_line('Nagelkerke')),r['nagelkerke']); check(m,'Cox-Snell',fnum(after_line('Cox')),r['coxsnell']); check(m,'McFadden',fnum(after_line('McFadden')),r['mcfadden'])
check(m,'Hosmer-Lemeshow chi2',rx(after_line('Hosmer'),r'([\d.]+), p'),r['hl']); chkp0 = None; check(m,'Hosmer-Lemeshow p',rx(after_line('Hosmer'),r'p = (\.\d+)'),r['hl_p'],tol=0.0011,kind='p'); check(m,'AUC',rx(t,r'AUC[^\d]*([\d.]+)'),r['auc'])
# ================= Multinomial birthwt race
load('birthwt.csv'); combo(w.reg_type,"Multinomial"); combo(w.reg_dv,'race'); sel(w.reg_block1,['age','lwt','bwt']); sel(w.reg_block2,[]); t = run(w.run_regression, w.reg_tabs); r = R['multinom_bw']; m='Multinomial reg birthwt'
Lm = lines(t); k2 = [i for i,l in enumerate(Lm) if l.startswith('2 vs')][0]; k3 = [i for i,l in enumerate(Lm) if l.startswith('3 vs')][0]
for tag,k0,cf,sef in [('2 vs 1',k2,'coef2','se2'),('3 vs 1',k3,'coef3','se3')]:
    seg = Lm[k0:k0+40]
    for lab,rn in {'const':'(Intercept)','age':'age','lwt':'lwt','bwt':'bwt'}.items():
        i = seg.index(lab); check(m,f'B {lab} [{tag}]',fnum(seg[i+1]),r[cf][rn],tol=0.0011); check(m,f'SE {lab} [{tag}]',fnum(seg[i+3]),r[sef][rn],tol=0.0011)
check(m,'-2LL null (deviance)',-2*rx(t,r'null model\)\s*\n?\s*([-\d.]+)') if False else -2*fnum(after_line_gen(Lm,'Log-Likelihood (null model)')),r['dev0']); check(m,'-2LL fitted (deviance)',-2*fnum(after_line_gen(Lm,'Log-Likelihood (fitted model)')),r['dev'])
# ================= Ordinal housing
load('housing.csv'); combo(w.reg_type,"Ordinal Logistic"); combo(w.reg_dv,'SatN'); sel(w.reg_block1,['InflN','ContN']); sel(w.reg_block2,[]); t = run(w.run_regression, w.reg_tabs); r = R['polr_hs']; m='Ordinal reg housing'
Lo = lines(t)
for lab,key in [('InflN','InflN'),('ContN','ContN')]:
    c = rowcells(t,lab,5,marker='Coefficients (Proportional'); check(m,f'B {lab}',fnum(c[0]),r['b_'+key]); check(m,f'SE {lab}',fnum(c[2]),r['se_'+key])
ith = [i for i,l in enumerate(Lo) if l=='Threshold (Cutpoint) Parameters'][0]
check(m,'threshold 1|2',fnum(Lo[ith+5]),r['th1']); check(m,'threshold 2|3',fnum(Lo[ith+8]),r['th2'])
check(m,'deviance (-2LL)',-2*fnum(after_line_gen(Lo,'Log-Likelihood (fitted)')),r['dev'])
df = report(); pd.set_option('display.width',200); pd.set_option('display.max_rows',500); print(df.to_string()); print("\nSUMMARY:", df.status.value_counts().to_dict())
