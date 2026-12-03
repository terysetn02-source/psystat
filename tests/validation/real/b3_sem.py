exec(open('rt.py').read())
syn = """ind60 =~ x1 + x2 + x3
dem60 =~ y1 + y2 + y3 + y4
dem65 =~ y5 + y6 + y7 + y8
dem60 ~ ind60
dem65 ~ ind60 + dem60
y1 ~~ y5
y2 ~~ y4 + y6
y3 ~~ y7
y4 ~~ y8
y6 ~~ y8"""
load('polidem.csv'); w.sem_syntax.setPlainText(syn)
for est_i, est in [(0,'ML'),(1,'MLR')]:
    w.sem_estimator_combo.setCurrentIndex(est_i); w.sem_missing_combo.setCurrentIndex(0)
    t = run(w.run_sem, w.sem_out_tabs); L = lines(t); F = dict(pd.read_csv(f'ref_sem_{est}_fit.csv').values); pe = pd.read_csv(f'ref_sem_{est}_pe.csv'); m=f'SEM PoliticalDemocracy ({est}) vs lavaan::sem'
    i0 = [k for k,x in enumerate(L) if x=='Model Fit Indices'][0]
    def row(lbl, n, exact=False):
        for k in range(i0, len(L)):
            if (L[k]==lbl if exact else L[k].startswith(lbl)): return L[k+1:k+1+n]
    rob = est=='MLR'
    c = row('χ²(df',2); check(m,'chisq',fnum(c[0]),F['chisq']); 
    if rob: check(m,'chisq scaled',fnum(c[1]),F['chisq.scaled'])
    c = row('CFI',3,True); check(m,'CFI',fnum(c[0]),F['cfi']); 
    if rob: check(m,'CFI robust',fnum(c[2]),F['cfi.robust'])
    c = row('TLI',3,True); check(m,'TLI',fnum(c[0]),F['tli']); c = row('RMSEA',3,True); check(m,'RMSEA',fnum(c[0]),F['rmsea'])
    if rob: check(m,'RMSEA robust',fnum(c[2]),F['rmsea.robust'])
    c = row('SRMR',1,True); check(m,'SRMR',fnum(c[0]),F['srmr']); c = row('Log-likelihood (H0)',1); check(m,'logLik',fnum(c[0]),F['logl'],tol=0.0025); c = row('AIC',1,True); check(m,'AIC',fnum(c[0]),F['aic'],tol=0.005); c = row('BIC',1,True); check(m,'BIC',fnum(c[0]),F['bic'],tol=0.005)
    ndone=0
    for _, r in pe[pe.op.isin(['=~','~','~~'])].iterrows():
        for k in range(i0, len(L)-9):
            if (L[k]==r.lhs and L[k+1]==r.op and L[k+2]==r.rhs) or (r.op=='~~' and L[k]==r.rhs and L[k+1]=='~~' and L[k+2]==r.lhs):
                if fnum(L[k+3]) is None: continue
                check(m,f'est {r.lhs}{r.op}{r.rhs}',fnum(L[k+3]),r.est)
                if r.se>0 and fnum(L[k+4]) is not None: check(m,f'SE {r.lhs}{r.op}{r.rhs}',fnum(L[k+4]),r.se)
                if r.op in ('=~','~') and fnum(L[k+8]) is not None: check(m,f'Std.all {r.lhs}{r.op}{r.rhs}',fnum(L[k+8]),r['std.all'])
                ndone+=1; break
df = report(); df = df[df.module.str.startswith('SEM')]; pd.set_option('display.width',200); pd.set_option('display.max_rows',300)
print(df[df.status!='OK'].to_string()); print(df.groupby('module').status.value_counts().to_string())
