exec(open('rt.py').read())
R = json.load(open('ref_b1.json')); R2 = json.load(open('ref_b1b.json'))
# ---------------- Descriptives (airquality)
load('airquality.csv'); sel(w.desc_list, ['Ozone','Solar.R','Wind','Temp']); w.chk_freq.setChecked(False)
t = run(w.run_descriptives, w.desc_tabs)
for v in ['Ozone','Solar.R','Wind','Temp']:
    c = cells(t, v, 14, after_marker='Descriptive Statistics')
    r = R['desc_'+v]; m='Descriptives/'+v
    check(m,'n',fnum(c[0]),r['n'],tol=0); check(m,'mean',fnum(c[1]),r['mean']); check(m,'sd',fnum(c[4]),r['sd']); check(m,'skew(type2)',fnum(c[8]),r['skew']); check(m,'kurt(type2)',fnum(c[9]),r['kurt'])
    check(m,'Shapiro W',fnum(c[10]),r['sw_W']); checkp(m,'Shapiro p',c[11],r['sw_p']); check(m,'Lilliefors D',fnum(c[12]),r['lil_D']); checkp(m,'Lilliefors p',c[13],r['lil_p'])
# ---------------- Correlation (mtcars)
load('mtcars.csv'); vs = ['drat','qsec','wt','hp']; sel(w.corr_vars, vs); w.corr_missing.setCurrentIndex(1); w.corr_correction.setCurrentIndex(0)
for meth, key in [("Pearson (Parametric)","pearson"),("Spearman (Non-Parametric)","spearman")]:
    combo(w.corr_method, meth); t = run(w.run_correlation, w.corr_tabs); L = lines(t)
    i0 = [i for i,l in enumerate(L) if 'Correlation Matrix' in l][0]; order = [x for x in L[i0+2:i0+10] if x in vs]; order = order[:4]
    # parse rows: label, then for each other var: 'r***', '(p ...)', '(n=..)'
    i = i0+2+4; mat = {}
    while i < len(L) and L[i] in vs:
        row = L[i]; i += 1; j = 0
        for col in order:
            if col == row: i += 1; continue      # '-'
            rr = L[i]; pp = L[i+1]; i += 3
            mat[(row,col)] = (float(rr.replace('*','').replace('\u2212','-')), pp)
    for a in range(4):
        for b in range(a+1,4):
            ref = R2['corr'][f'{key}_{vs[a]}_{vs[b]}']
            if (vs[a],vs[b]) in mat:
                rr, pp = mat[(vs[a],vs[b])]; check('Correlation/'+key, f'r {vs[a]}-{vs[b]}', rr, ref['r'])
                pv = re.findall(r'=\s*(\.\d+)', pp); 
                if pv: check('Correlation/'+key, f'p {vs[a]}-{vs[b]}', float(pv[0]), ref['p'], tol=0.0011, kind='p')
                else: RESULTS.append(('Correlation/'+key, f'p {vs[a]}-{vs[b]}','<.001',ref['p'],np.nan,'OK' if ref['p']<0.001 else 'DIFF'))
print(report().to_string())
