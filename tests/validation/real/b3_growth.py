exec(open('rt.py').read())
F = dict(pd.read_csv('ref_growth_fit.csv').values); pe = pd.read_csv('ref_growth_pe.csv')
load('demogrowth.csv'); w.fore_method_combo.setCurrentIndex(1); sel(w.lgcm_vars,['t1','t2','t3','t4'])
t = run(w.run_forecast, w.fore_tabs); L = lines(t); m='LGCM Demo.growth (MLR+FIML) vs lavaan::growth'
i0 = [k for k,x in enumerate(L) if x=='Model Fit Indices'][0]
def row(lbl, n, exact=False):
    for k in range(i0, len(L)):
        if (L[k]==lbl if exact else L[k].startswith(lbl)): return L[k+1:k+1+n]
c = row('χ²(df',2); check(m,'chisq',fnum(c[0]),F['chisq']); check(m,'chisq scaled',fnum(c[1]),F['chisq.scaled'])
c = row('CFI',3,True); check(m,'CFI robust',fnum(c[2]),F['cfi.robust']); c = row('TLI',3,True); check(m,'TLI robust',fnum(c[2]),F['tli.robust']); c = row('RMSEA',3,True); check(m,'RMSEA robust',fnum(c[2]),F['rmsea.robust'])
c = row('SRMR',1,True); check(m,'SRMR',fnum(c[0]),F['srmr']); c = row('Log-likelihood (H0)',1); check(m,'logLik',fnum(c[0]),F['logl'],tol=0.0025); c = row('AIC',1,True); check(m,'AIC',fnum(c[0]),F['aic'],tol=0.005); c = row('BIC',1,True); check(m,'BIC',fnum(c[0]),F['bic'],tol=0.005)
check(m,'free parameters',float(re.search(r'Free Parameters\\n(\\d+)', t).group(1)) if re.search(r'Free Parameters\\n(\\d+)', t) else None, F['npar'], tol=0)
# means / variances of intercept and slope
for k,x in enumerate(L):
    pass
def find_param(lhs, op, rhs):
    for k in range(i0, len(L)-6):
        if L[k]==lhs and L[k+1]==op and L[k+2]==rhs and fnum(L[k+3]) is not None: return L[k+3:k+7]
for _, r in pe[(pe.op=='~~')&(pe.lhs.isin(['i','s']))].iterrows():
    v = find_param(r.lhs,'~~',r.rhs)
    if v: check(m,f'cov/var {r.lhs}~~{r.rhs}',fnum(v[0]),r.est); 
    if v and fnum(v[1]) is not None and r.se>0: check(m,f'SE {r.lhs}~~{r.rhs}',fnum(v[1]),r.se)
for _, r in pe[(pe.op=='~1')&(pe.lhs.isin(['i','s']))].iterrows():
    v = find_param(r.lhs,'~1','1') or find_param(r.lhs,'~1','')
    if v: check(m,f'mean {r.lhs}',fnum(v[0]),r.est); check(m,f'SE mean {r.lhs}',fnum(v[1]),r.se)
print([x for x in L if x.startswith(('i','s')) and len(x)<4][:12])
df = report(); df = df[df.module.str.startswith('LGCM')]; pd.set_option('display.width',200); print(df.to_string())
