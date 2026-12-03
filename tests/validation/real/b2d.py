exec(open('rt.py').read())
def show(t, a=0, n=1500): print(t[a:a+n].replace("\n"," | "))
load('boston.csv'); combo(w.reg_type,"Linear Regression"); combo(w.reg_dv,'medv'); sel(w.reg_block1,['lstat','rm']); sel(w.reg_block2,['crim']); sel(w.reg_block3,[])
t = run(w.run_regression, w.reg_tabs); i=t.find('Model Summary'); show(t,i,3800)
