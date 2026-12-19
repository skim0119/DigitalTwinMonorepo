from disk import *
from pathlib import Path
from scipy.interpolate import PchipInterpolator
import csv
base=Path('trio');orig=Path('freeze')
full=[base/'s3_40_40_2.95',Path('opt/v40_20_3.3_2.5_0.32_0.65')]
match=[base/f's{i}_30_20_2.5' for i in [3,5]]
spring=[base/f'spring{i}' for i in [3,5]]
pure=[base/f'pure{i}' for i in [3,5]]
raw=[orig/'preP',orig/'postP']
def read(f,fn='data.csv'):return np.loadtxt(f/fn,delimiter=',',skiprows=1,ndmin=2)
def load(f):
 a=read(f);return a[:a[:,0].argmax()+1]
def metrics(r):
 return np.c_[r[:,0],r[:,1],r[:,2],r[:,10],r[:,9],100*r[:,9]/np.maximum(1e-14,r[:,9]+r[:,10]),r[:,4],r[:,5],r[:,6]]
def write(name,head,rows):
 with open(base/(name+'.csv'),'w') as f:
  w=csv.writer(f);w.writerow(head.split(','));w.writerows(rows)
def screen():
 rows=[];paired=[{},{}]
 for i,root,stage in [(0,base,j) for j in ['grid','dome','round','fine']]+[(1,Path('opt'),'fine'),(1,base,'add')]:
  for p in sorted(root.glob(stage+'_*/data.csv')):
   f=p.parent;a=read(f);assert len(a)==3
   k=tuple(map(float,f.name.split('_')[1:]));k=k if len(k)>4 else (*k,0)
   if stage in ['fine','add']:paired[i][k]=a
   for v in metrics(a):rows.append([3+2*i,stage,*k,*v])
 write('screen','crests,stage,seed_deg,depth_mm,blend,wall_mm,rise_mm,psi,lift_mm,rotation_deg,stretch_mJ,bend_mJ,bend_pct,torque_Nmm,strain_pct,stress_MPa',rows)
 both=sorted(paired[0].keys()&paired[1].keys());print('pairs',len(both))
 for j,p in enumerate([1,2,5]):
  diff=np.array([metrics(paired[1][k])[j]-metrics(paired[0][k])[j] for k in both]);print(p,(diff>0).sum(0)[2:6],np.median(diff,0)[2:6])
 return paired
def stiffness(f):
 a=read(f,'perturb.csv').reshape(-1,4,5)
 return np.c_[a[:,0,0],(a[:,2,2]-a[:,1,2])/np.radians(.5),(a[:,3,2]-a[:,0,2])/np.radians(1.)]
if __name__=='__main__':
 screen()
 for pair in [spring,full,pure]:
  for f in pair:
   a=read(f);print(f,len(a),metrics(a[np.isin(a[:,2 if pair==pure else 0],[5,10,15,20] if pair==pure else [1,2,5])][:4])[:,:7].round(3))
