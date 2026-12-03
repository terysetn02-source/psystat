exec(open('rt.py').read())
R = json.load(open('ref_b2.json'))
def rx(t, pat, g=1, cast=float):
    m = re.search(pat, t.replace('\u2212','-'))
    return cast(m.group(g).rstrip('.')) if m else None
# ================= Mediation mtcars
load('mtcars.csv'); sel(w.med_ivs,['wt']); combo(w.med_m,'hp'); combo(w.med_y,'mpg'); sel(w.med_covs,[]); w.med_n_boot.setValue(10000)
t = run(w.run_mediation, w.med_tabs); r = R['med_mt']; m='Mediation mtcars (wt->hp->mpg)'
L = lines(t); i = [k for k,x in enumerate(L) if x=='Path Coefficients'][0]
for lab,key in [('a','a'),('b','b'),('c','c')]:
    j = L.index(lab, i); check(m,f'B path {lab}',fnum(L[j+2]),r[key]); check(m,f'SE path {lab}',fnum(L[j+3]),{'a':r['a_se'],'b':r['b_se'],'c':None}[lab] if lab!='c' else None)
j = L.index('c′', i); check(m,"B path c'",fnum(L[j+2]),r['cprime'])
jj = [k for k,x in enumerate(L) if x.startswith('INDIRECT EFFECT')][0]; check(m,'indirect a*b',fnum(L[jj+1]),r['ab'])
ci = re.search(r'Bootstrap CI: \[(-?[\d.]+), (-?[\d.]+)\]', t.replace('\u2212','-')); check(m,'boot CI lo (MC error)',float(ci.group(1)),r['boot_lo'],tol=0.03); check(m,'boot CI hi (MC error)',float(ci.group(2)),r['boot_hi'],tol=0.03)
check(m,'Sobel z',rx(t,r'z = (-?[\d.]+)'),r['sobel_z']); check(m,'Sobel p',rx(t,r'SOBEL TEST[^\n]*\n[^\n]*\np = (\.\d+)') or rx(t,r'p = (\.\d+)\s*\n\s*Note\. The bootstrap'),r['sobel_p'],tol=0.0011,kind='p')
# ================= Item analysis bfi N1-N5
load('bfi_na.csv'); sel(w.item_vars,['N1','N2','N3','N4','N5']); t = run(w.run_item_analysis, w.ia_tabs); r = R['alpha_bfiN']; m='Item analysis bfi N1-N5'
check(m,"Cronbach alpha",rx(t,r"CRONBACH'S α\s*\n\s*([\d.]+)"),r['raw']); check(m,'Feldt CI lo',rx(t,r'95% CI \[([\d.]+),'),r['feldt_lo'][0]['raw_alpha']); check(m,'Feldt CI hi',rx(t,r'95% CI \[[\d.]+, ([\d.]+)\]'),r['feldt_hi'][0]['raw_alpha'])
check(m,'omega (1-factor)',rx(t,r"McDONALD'S ω \(OMEGA\)\s*\n\s*([\d.]+)"),r['omega']); 
for k,it in enumerate(['N1','N2','N3','N4','N5']):
    c = cells(t, it, 5, after_marker='Item-Rest'); check(m,f'item-rest r {it}',fnum(c[2]),r['rdrop'][k]); check(m,f'alpha if deleted {it}',fnum(c[3]),r['adrop'][k])
df = report(); df = df[df.module.str.startswith(('Mediation','Item'))]; pd.set_option('display.width',200); print(df.to_string()); print(df.status.value_counts().to_dict())
