from pathlib import Path
s=Path('twist/comparison35.py').read_text().replace('from summary35 import *','from rank import *').replace('from disk import basis','')
s=s[:s.index('keys=')]+'''keys='IBTCK'
names=['Frozen 39.25°','Frozen 34°','Ta3','Smooth three-start','Kresling-inspired']
cols=['#007d70','#3578bc','#243543','#bd3060','#cb6518']
def folder(k):
 if k in 'IB':return D/'runs'/('cycleedge17' if k=='I' else 'cyclepath32_34')
 return Path('twist/runs')/(k+'cycle21')
def load(k):return np.loadtxt(folder(k)/'data.csv',delimiter=',',skiprows=1)
'''+s[s.index('def close'):]
s=s.replace("D/'runs'/(k+'cycle21')/'025.npz'","folder(k)/'025.npz'").replace("ncol=8","ncol=7").replace("subplots(3,6,figsize=(16.5,9))","subplots(3,5,figsize=(14.6,9))").replace('12 if i<2 else 10.5','10 if i<2 else 7.5').replace("range(-3,4,.5)","range(-3,4,.4)").replace("Twist and extension of a single 0.32 mm diaphragm","Pressure response of five 0.32 mm diaphragms").replace("Nonlinear shell FEM    /    Fixed outer rim, freely rotating and translating hub    /    Prescribed gauge pressure","Nonlinear shell FEM    /    Fixed rim, torque-free hub    /    Angles in the legend refer to forming, before the stress reset.").replace("pdf.close()","diagnostics(pdf);pdf.close()")
s=s.replace("if __name__=='__main__':sheet()","")
Path('inverse35/figures.py').write_text(s)
