"""Sanity checks of path geometry, virtual work, reduced constraints and full FE axial equilibria."""
from contact import Arm
import numpy as np,glob,csv
rng=np.random.default_rng(17);err=0;gerr=0;minsep=1e3;n=0
for f in glob.glob('run[0-9]*-*.npz'):
 run=np.load(f);m=Arm(run['data'][0,0])
 for d,q in zip(run['data'],run['q']):
  n+=1
  paths=m.paths(q)
  L,G,h=m.route(q)
  err=max(err,np.abs(L-np.linalg.norm(np.diff(paths,axis=1),axis=2).sum(1)).max())
  assert min(m.pose(q)[:,:,1].min(),m.gap(q).min(),h.min())>=-1.1e-5
  minsep=min(minsep,m.sat(q,np.array(np.triu_indices(m.N,2)).T).min())
  if h.min()>.1:
   v=rng.normal(size=q.shape);v/=np.linalg.norm(v)
   dl=(m.route(q+1.e-6*v)[0]-m.route(q-1.e-6*v)[0])/2.e-6
   gerr=max(gerr,np.abs(G.T@v-dl).max())
 assert d[1]==4
print(n,'states, max path discrepancy (mm)',err,'max directional derivative error',gerr,'min regularized separation (mm)',minsep)
assert n==384 and err<1e-5 and gerr<1e-5 and minsep>=-1e-4
D=np.genfromtxt('damage.csv',delimiter=',',skip_header=1)
assert np.all(D[:,3]>=0) and len(D)==35
for p in [0,10,23.445707,40]:
 v=D[(D[:,0]==p)&(D[:,1]==.1)][0]
 b=np.loadtxt('branch%g.csv'%p,delimiter=',',skiprows=1)
 j=np.where(b[:,1]>=5.88399)[0][0]
 assert abs(v[5]-np.interp(5.88399,b[:j+1,1],b[:j+1,3]))<.02
print('Axial preload and displacement-controlled solutions agree within 0.02 percentage points')
a=np.loadtxt('compensation.csv',delimiter=',',skiprows=1)
assert max(a[:,3])<1e-6 and max(a[:,4])==0
print('Peak inverse-equilibrium residual',max(a[:,3]))
