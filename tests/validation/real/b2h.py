exec(open('rt.py').read())
import subprocess
R = json.load(open('ref_b2h.json'))
def rx(t, pat, g=1, cast=float):
    m = re.search(pat, t.replace('\u2212','-')); return cast(m.group(g).rstrip('.')) if m else None
# ================= CATPCA (numeric -> PCA) USArrests
load('usarrests.csv'); sel(w.catpca_vars,['Murder','Assault','UrbanPop','Rape']); w.catpca_k.setValue(2); w.catpca_missing.setCurrentIndex(0)
t = run(w.run_catpca, w.catpca_tabs); r = R['pca_us']; m='CATPCA (numeric) USArrests vs prcomp'
for i in (1,2):
    c = cells(t,f'Dimension {i}',5,after_marker='Model Summary'); check(m,f'eigenvalue dim{i}',fnum(c[0]),r['eig'][i-1]); check(m,f'% variance dim{i}',fnum(c[1].replace('%','')),r['eig'][i-1]/4*100)
L = lines(t); j = [k for k,x in enumerate(L) if x=='Component Loadings'][0]
for v,k in [('Murder',0),('Assault',1),('UrbanPop',2),('Rape',3)]:
    i = L.index(v, j); check(m,f'|loading| {v} dim1',abs(fnum(L[i+1].replace('**',''))),r['load1'][k]); check(m,f'|loading| {v} dim2',abs(fnum(L[i+2].replace('**',''))),r['load2'][k])
# ================= Forecast (R reference: forecast::ets with parameters fixed at the true optimum; default ets stops at a worse local optimum on WWWusage)
RF = json.load(open('ref_ets_fixed.json'))
for nm,key in [('wwwusage','WWWusage'),('nile','Nile')]:
    load(nm+'.csv'); w.fore_method_combo.setCurrentIndex(0); combo(w.fore_y,'y'); combo(w.fore_t,'t'); w.fore_steps.setValue(6)
    t = run(w.run_forecast, w.fore_tabs); r = RF[key]; m=f'Holt/ETS(A,A,N) {nm} vs forecast::ets'
    check(m,'alpha',rx(t,r'Smoothing Level \(α\)\s*\n\s*([\d.]+)'),r['alpha'],tol=0.0011); check(m,'beta (R ets)',rx(t,r'as R ets\)\s*\n\s*([\d.]+)'),r['beta'],tol=0.0011)
    L = lines(t); j = [k for k,x in enumerate(L) if x=='Forecast'][0]
    for h in range(6):
        i = [k for k in range(j,len(L)) if L[k]==str(h+1)][0]
        lo,hi = re.findall(r'-?[\d.]+', L[i+2].replace('\u2212','-'))[:2]
        tl = lambda v: max(0.02, 5e-4*abs(v)); check(m,f'forecast h={h+1}',fnum(L[i+1]),r['fc'][h],tol=tl(r['fc'][h])); check(m,f'PI lo h={h+1}',float(lo),r['lo'][h],tol=tl(r['lo'][h])); check(m,f'PI hi h={h+1}',float(hi),r['hi'][h],tol=tl(r['hi'][h]))
    mm = re.search(r'RMSE / MAE / MAPE \(%\) / MASE\s*\n\s*([\d.]+) / ([\d.]+) / [\d.]+ / ([\d.]+)', t)
    check(m,'RMSE',float(mm.group(1)),r['rmse'],tol=0.01); check(m,'MAE',float(mm.group(2)),r['mae'],tol=0.02); check(m,'MASE',float(mm.group(3)),r['mase'],tol=0.002)
    lbm = re.search(r'Ljung-Box test on residuals \(lag 10\)\s*\n\s*Q = [\d.]+, p ([=<]) (\.\d+)', t)
    if lbm: chkp_v = (float(lbm.group(2)) if lbm.group(1)=='=' else -1.0); 
    if lbm and lbm.group(1)=='<': RESULTS.append((m,'Ljung-Box p','<.001',r['lb_p'],np.nan,'OK' if r['lb_p']<0.001 else 'DIFF'))
    elif lbm: check(m,'Ljung-Box p',float(lbm.group(2)),r['lb_p'],tol=0.0011,kind='p')
# ================= Ridge / Lasso (mtcars) : compare with glmnet at the app's own lambda
load('mtcars.csv'); preds = ['wt','hp','disp','qsec','drat']
for typ,alpha in [("Ridge Regression",0),("Lasso Regression",1)]:
    combo(w.reg_type,typ); combo(w.reg_dv,'mpg'); sel(w.reg_block1,preds); sel(w.reg_block2,[]); sel(w.reg_block3,[]); t = run(w.run_regression, w.reg_tabs)
    lam_min = rx(t, r'λmin / λ1se[^\n]*\n\s*([\d.]+) / ([\d.]+)', 1) or rx(t, r'selected by 10-fold cross-validation[^\n]*\n\s*([\d.]+) / ([\d.]+)', 1)
    mm = re.search(r'([\d.]+) / ([\d.]+)\s*\n\s*CV mean squared error', t); lam_min, lam_1se = float(mm.group(1)), float(mm.group(2))
    open('lam.txt','w').write(f"{lam_min}\n{lam_1se}\n{alpha}\n")
    out = subprocess.run(['Rscript','-e','suppressMessages(library(glmnet)); l<-as.numeric(readLines("lam.txt")); d<-mtcars; X<-as.matrix(d[,c("wt","hp","disp","qsec","drat")]); y<-d$mpg; for (lam in l[1:2]) { f<-glmnet(X,y,alpha=l[3],lambda=lam,thresh=1e-14); cat(as.numeric(coef(f)),"\n") }'],capture_output=True,text=True).stdout.strip().split("\n")
    m = f'{typ} mtcars vs glmnet (app lambda)'
    Lq = lines(t); i0 = [k for k,x in enumerate(Lq) if x=='Constant (Intercept)'][0]
    for tag,ro,off in [('lambda_min',out[0],1),('lambda_1se',out[1],3)]:
        rv = [float(v) for v in ro.split()]
        check(m,f'intercept [{tag}]',fnum(Lq[i0+off]),rv[0],tol=0.002)
        for k,p in enumerate(preds):
            i = Lq.index(p, i0); check(m,f'B {p} [{tag}]',fnum(Lq[i+off]),rv[k+1],tol=0.002)
# ================= SNA (bfi 25, complete cases): direct call of the estimator vs qgraph
import scipy.stats as stats
src = open('/home/claude/work/psystat_new.py', encoding='utf-8').read(); nsx={'np':np,'pd':pd,'stats':stats}
for nmf in ['_sna_corr_matrix','_sna_ebic_glasso','_sna_adjust_p','_sna_estimate']:
    a_ = src.index(f"def {nmf}("); b_ = src.index("\ndef ", a_+5); exec(src[a_:b_], nsx)
X = pd.read_csv('bfi25_complete.csv').values
Wb,info = nsx['_sna_estimate'](X, 0, 0, gamma=0.5); Rw = np.loadtxt('r_bfi_ebic_0.5.csv',delimiter=','); m='Network EBICglasso bfi25 vs qgraph'
check(m,'max |edge weight diff|',float(np.abs(Wb-Rw).max()),0.0,tol=0.002); check(m,'edge sets identical (1=yes)',float(((Wb!=0)==(Rw!=0)).all()),1.0,tol=0)
check(m,'lambda',float(info.get('lambda')),R['sna']['lambda'],tol=0.0005)
Wp,_ = nsx['_sna_estimate'](X, 2, 0); Rp = np.loadtxt('r_bfi_pcor.csv',delimiter=','); check('Partial correlations bfi25 vs R','max |diff|',float(np.abs(Wp-Rp).max()),0.0,tol=1e-6)

# ================= LPA vs mclustBIC (real data: iris, banknote)
mods = ['EII','VII','EEI','VVI','EEE','VVV']
for nm, cols, kk in [('iris',['Sepal.Length','Sepal.Width','Petal.Length','Petal.Width'],3),('banknote',None,2)]:
    d = pd.read_csv(nm+'_z.csv'); d.columns = [c.replace('.','_') for c in d.columns]; w.df = d; w.update_global_dropdowns()
    sel(w.lca_vars, list(d.columns)); w.lca_method.setCurrentIndex(0); w.lca_k.setValue(kk); w.lca_compare_all.setChecked(True)
    import time; t0=time.time()
    for mdl in ['VVV']:
        w.lca_cov.setCurrentIndex(_i:=[i for i in range(w.lca_cov.count()) if w.lca_cov.itemText(i).startswith(mdl)][0])
        t = run(w.run_lca, w.lca_tabs)
    Lq = lines(t); j = [k for k,x in enumerate(Lq) if x.startswith('BIC by Covariance')][0]
    ks = [int(x.split('=')[1]) for x in Lq[j+2:j+8] if x.startswith('k =')]
    B = pd.DataFrame(R[f'bic_{nm}']); 
    best_py, best_r = -np.inf, -np.inf; ge = 0; tot = 0; worse = []
    for mdl in mods:
        i = Lq.index(mdl, j)
        for kcol, kv in enumerate(ks):
            cell = Lq[i+1+kcol].replace('*','')
            v = fnum(cell)
            rv = float(B.loc[B.k==kv, mdl].values[0]) if not B.loc[B.k==kv, mdl].isna().all() else None
            if v is None or rv is None: continue
            tot += 1; ge += (v >= rv - 0.01)
            if v < rv - 0.01: worse.append((mdl,kv,v,rv))
    RESULTS.append((f'LPA {nm}: BIC cells where app >= mclust (within 0.01)', f'{ge}/{tot} cells', ge, tot, tot-ge, 'OK' if ge==tot else 'CHECK'))
    # best model by BIC (non-degenerate) vs mclust best over same grid
    Bm = B.copy(); cand = [(float(Bm.loc[Bm.k==kv, mdl].values[0]), mdl, kv) for mdl in mods for kv in ks if not np.isnan(Bm.loc[Bm.k==kv, mdl].values[0])]
    rbest = max(cand)
    pyb = []
    for mdl in mods:
        i = Lq.index(mdl, j)
        for kcol, kv in enumerate(ks):
            cell = Lq[i+1+kcol]
            if cell.endswith('*') or fnum(cell.replace('*','')) is None: continue
            pyb.append((fnum(cell), mdl, kv))
    pbest = max(pyb)
    RESULTS.append((f'LPA {nm}: best BIC (model,k)', f'app {pbest[1]},k={pbest[2]}', pbest[0], rbest[0], abs(pbest[0]-rbest[0]), 'OK' if pbest[0] >= rbest[0]-0.01 else 'DIFF'))
    print(nm, "worse cells:", worse, "| best app", pbest, "| best mclust", rbest, round(time.time()-t0,1),'s')

df = report(); df = df[df.module.str.startswith(('CATPCA','Holt','Ridge','Lasso','Network','Partial','LPA'))]; pd.set_option('display.width',200); pd.set_option('display.max_rows',200); print(df.to_string()); print(df.status.value_counts().to_dict())
