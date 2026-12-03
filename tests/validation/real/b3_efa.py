exec(open('rt.py').read())
R3 = json.load(open('ref_b3.json'))
load('bfi25_complete.csv'); items = list(w.df.columns)
sel(w.efa_vars, items); w.efa_fac.setValue(5); w.efa_sup.setValue(0.0)
for ext, rot in [('minres','oblimin'),('ml','promax'),('pa','varimax'),('minres','varimax')]:
    combo(w.efa_ext, ext); w.efa_rot.setCurrentText(rot); t = run(w.run_efa, w.efa_tabs); L = lines(t); m = f'EFA bfi25 {ext}+{rot} vs psych::fa'
    if ext=='minres' and rot=='oblimin':
        a = R3['efa_assump']; mm = re.search(r'KMO \(Sampling Adequacy\): ([\d.]+)', t); check(m,'KMO',float(mm.group(1)),a['kmo'])
        mb = re.search(r'Approx\. Chi-Square = ([\d.]+)', t); check(m,'Bartlett chi2',float(mb.group(1)),a['bart_chi'],tol=0.0015*a['bart_chi'])
    ref = pd.read_csv(f'ref_efa_{ext}_{rot}.csv'); j = [k for k,x in enumerate(L) if x=='3. Factor Matrix & Communalities'][0]
    # app sorts rows?  locate by item name
    maxd_L = 0; maxd_h = 0; bad = []
    for _, r in ref.iterrows():
        k = L.index(r['item'], j)
        vals = [fnum(re.sub(r'[A-Za-z]+$','',x)) for x in L[k+1:k+6]]
        # psych factor order: names MR1..MR5/ML1../PA1.. ; same order as sorted by SS in both
        fcols = [c for c in ref.columns if c not in ('item','h2')]
        rv = [r[c] for c in fcols]
        d = max(abs(a-b) for a,b in zip(vals,rv)); maxd_L = max(maxd_L,d)
        maxd_h = max(maxd_h, abs(fnum(L[k+6])-r['h2']))
    check(m,'max |loading diff| (125 loadings)',maxd_L,0.0,tol=0.0011); check(m,'max |communality diff| (25 items)',maxd_h,0.0,tol=0.0011)
    ss = pd.read_csv(f'ref_efass_{ext}_{rot}.csv')['ss'].values; v = [k for k,x in enumerate(L) if x=='2. Total Variance Explained'][0]
    mx = 0
    for f in range(5):
        kk = L.index(f'Factor {f+1}', v); mx = max(mx, abs(fnum(L[kk+2])-ss[f]))
    check(m,'max |SS loadings diff| (5 factors)',mx,0.0,tol=0.0011)
df = report(); df = df[df.module.str.startswith('EFA')]; pd.set_option('display.width',200); print(df.to_string())
