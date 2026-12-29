import os, sys, json, re, warnings
os.environ['QT_QPA_PLATFORM'] = 'offscreen'; warnings.filterwarnings("ignore")
import pandas as pd, numpy as np, importlib.util
PSY = os.environ.get("PSY","/home/claude/work/psystat_new.py")
sys.path.append(os.path.dirname(os.path.abspath(PSY)))   # psystat_io and psystat_report sit next to psystat.py
spec = importlib.util.spec_from_file_location("psy", PSY); psy = importlib.util.module_from_spec(spec); spec.loader.exec_module(psy)
from PyQt6.QtWidgets import QApplication, QTextEdit, QMessageBox
app = QApplication([])
MSGS = []
for nm in ('warning','critical','information','question'):
    setattr(QMessageBox, nm, staticmethod(lambda *a, _n=nm, **k: (MSGS.append((_n, [str(x) for x in a[1:3]])), QMessageBox.StandardButton.Ok)[1]))
w = psy.PsyStat()
RESULTS = []
def load(csv, **kw):
    df = pd.read_csv(csv, **kw); w.df = df; w.update_global_dropdowns(); return df
def texts(tabs):
    out = []
    for i in range(tabs.count()):
        wd = tabs.widget(i)
        for te in ([wd] if isinstance(wd, QTextEdit) else wd.findChildren(QTextEdit)):
            out.append((tabs.tabText(i), te.toPlainText()))
    return out
def sel(lst, names):
    lst.clearSelection()
    for i in range(lst.count()):
        it = lst.item(i); it.setSelected(it.text() in names)
def combo(c, text):
    ix = c.findText(text)
    if ix < 0: ix = [i for i in range(c.count()) if c.itemText(i).startswith(text)][0]
    c.setCurrentIndex(ix)
def run(fn, tabs):
    tabs.clear(); MSGS.clear(); fn(); r = texts(tabs)
    if any('Error' in n for n,_ in r): print("   !! error tab:", r[-1][1][:300].replace("\n"," "))
    return "\n".join(t for _,t in r)
def lines(text): return [l.strip() for l in text.split("\n") if l.strip()]
def num(s):
    s = s.strip().replace('\u2212','-').replace('−','-')
    m = re.match(r'^[<=\s]*p?\s*[<=]?\s*(-?\d*\.?\d+)', s)
    if s.startswith('p <') or s.startswith('< ') or s.startswith('<'): 
        return float(re.findall(r'\d*\.\d+|\d+', s)[0]) if re.findall(r'\d*\.\d+|\d+', s) else None
    try: return float(s.replace(',',''))
    except: 
        mm = re.match(r'^(?:p\s*=\s*)?(-?\.?\d+\.?\d*)', s.replace('✅','').replace('⚠','').strip())
        return float(mm.group(1)) if mm else None
def after(text, label, k=1, skip=0, nth=0, exact=False):
    """k numeric values from the lines following the nth line that starts with label."""
    L = lines(text); hits = [i for i,l in enumerate(L) if (l==label if exact else l.startswith(label))]
    if len(hits) <= nth: return [None]*k
    out=[]; i = hits[nth]+1+skip
    while len(out)<k and i < len(L):
        v = num(L[i]); out.append(v) if v is not None else None
        i += 1
    return out + [None]*(k-len(out))
def check(module, key, py, ref, tol=None, kind='stat'):
    if py is None or ref is None or (isinstance(ref,float) and np.isnan(ref)):
        status='NA'; d=np.nan
    else:
        d = abs(py-ref)
        t = tol if tol is not None else (0.0011 if kind=='p' else max(0.0011, 0.0015*abs(ref)))
        status = 'OK' if d <= t else 'DIFF'
    RESULTS.append((module,key,py,ref,d,status))
    return status
def report(title=None):
    df = pd.DataFrame(RESULTS, columns=['module','stat','app','R','absdiff','status'])
    try: df.to_csv('allres_'+os.path.basename(sys.argv[0]).replace('.py','')+'.csv', index=False)
    except Exception: pass
    return df
def cells(text, label, n, nth=0, after_marker=None, exact=True):
    L = lines(text); st = 0
    if after_marker:
        idx = [i for i,l in enumerate(L) if after_marker in l]; st = idx[0] if idx else 0
    hits = [i for i in range(st, len(L)) if (L[i]==label if exact else L[i].startswith(label))]
    if len(hits) <= nth: return [None]*n
    return (L[hits[nth]+1: hits[nth]+1+n] + [None]*n)[:n]
def pnum(s):
    """parse a p-value-like cell: '< .001' -> 0.0005 (treated specially by caller), '.118' -> .118"""
    if s is None: return None
    s = s.replace('✅','').replace('⚠','').replace('p =','').replace('p','').strip()
    if s.startswith('<'): return -1.0   # sentinel for < .001
    try: return float(s)
    except: return None
def fnum(s):
    if s is None: return None
    try: return float(s.replace('\u2212','-').replace('−','-'))
    except: return None
def checkp(module, key, cell, ref, tol=0.0011):
    v = pnum(cell)
    if v is None or ref is None: return check(module,key,None,ref)
    if v == -1.0:
        status = 'OK' if ref < 0.001 else 'DIFF'; RESULTS.append((module,key,'<.001',ref,np.nan,status)); return status
    return check(module,key,v,ref,tol=tol,kind='p')
