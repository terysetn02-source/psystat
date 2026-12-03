exec(open('rt.py').read())
def getfit(tag):
    d = pd.read_csv(f'ref_hs_{tag}_fit.csv'); return dict(zip(d.name,d.value))
syn = "visual =~ x1 + x2 + x3\ntextual =~ x4 + x5 + x6\nspeed =~ x7 + x8 + x9"
load('hs.csv'); w.cfa_syntax.setPlainText(syn)
for est_i, miss_i, tag, label in [(1,1,'MLR_fiml','MLR + FIML'),(1,0,'MLR_lw','MLR listwise'),(0,0,'ML_lw','ML listwise')]:
    w.cfa_estimator_combo.setCurrentIndex(est_i); w.cfa_metric_combo.setCurrentIndex(1); w.cfa_missing_combo.setCurrentIndex(miss_i)
    t = run(w.run_cfa, w.cfa_tabs); L = lines(t); F = getfit(tag); m = f'CFA HolzingerSwineford ({label})'
    i0 = [k for k,x in enumerate(L) if x=='Model Fit Indices'][0]
    def row(lbl, n, start='x', exact=False):
        for k in range(i0, len(L)):
            if (L[k]==lbl if exact else L[k].startswith(lbl)): return L[k+1:k+1+n]
    rob = est_i==1
    c = row('χ²(df', 2); check(m,'chisq',fnum(c[0]),F['chisq']); 
    if rob: check(m,'chisq scaled (Yuan-Bentler)',fnum(c[1]),F['chisq.scaled'])
    c = row('Baseline', 2); check(m,'baseline chisq',fnum(c[0]),F['baseline.chisq'])
    c = row('CFI', 3, exact=True); check(m,'CFI',fnum(c[0]),F['cfi'])
    if rob: check(m,'CFI scaled',fnum(c[1]),F['cfi.scaled']); check(m,'CFI robust',fnum(c[2]),F['cfi.robust'])
    c = row('TLI', 3, exact=True); check(m,'TLI',fnum(c[0]),F['tli'])
    if rob: check(m,'TLI robust',fnum(c[2]),F['tli.robust'])
    c = row('RMSEA', 3, exact=True); check(m,'RMSEA',fnum(c[0]),F['rmsea'])
    if rob: check(m,'RMSEA robust',fnum(c[2]),F['rmsea.robust'])
    c = row('SRMR', 1, exact=True); check(m,'SRMR',fnum(c[0]),F['srmr'])
    c = row('Log-likelihood (H0)', 1); check(m,'logLik H0',fnum(c[0]),F['logl'],tol=0.0025); c = row('AIC', 1, exact=True); check(m,'AIC',fnum(c[0]),F['aic'],tol=0.005); c = row('BIC', 1, exact=True); check(m,'BIC',fnum(c[0]),F['bic'],tol=0.005)
    c = row('NFI / GFI / AGFI', 1); nf,gf,ag = [float(x) for x in c[0].split('/')]; check(m,'GFI',gf,F['gfi']); check(m,'AGFI',ag,F['agfi'])
    # parameters
    pe = pd.read_csv(f'ref_hs_{tag}_pe.csv'); j = [k for k,x in enumerate(L) if x.startswith('Latent Variables')][0]
    for _, r in pe[pe.op=='=~'].iterrows():
        for k in range(j, len(L)-8):
            if L[k]==r.lhs and L[k+1]=='=~' and L[k+2]==r.rhs:
                check(m,f'est {r.lhs}=~{r.rhs}',fnum(L[k+3]),r.est)
                if r.se>0 and fnum(L[k+4]) is not None: check(m,f'SE {r.lhs}=~{r.rhs}',fnum(L[k+4]),r.se)
                check(m,f'Std.all {r.lhs}=~{r.rhs}',fnum(L[k+8]),r['std.all']); break
df = report(); df = df[df.module.str.startswith('CFA')]; pd.set_option('display.width',200); pd.set_option('display.max_rows',500)
print(df[df.status!='OK'].to_string()); print(df.groupby('module').status.value_counts().to_string())
