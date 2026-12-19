import sys,os,numpy as np
from pathlib import Path
sys.path[:0]=['r5','../folds']
from solver import Model
from profile_r3 import *
hsize=float(sys.argv[6])
exec(Path('../fusion16/solid.py').read_text().split('def mass')[0].replace('from profile import *','').split('    result=occ.revolve')[0]+'    return (2,face)\n')
blank,outer,inner,vent=section()
arm=occ.cut([turn(blank[0])],[turn(v) for v in outer+inner+vent])[0]
assert len(arm)==1
occ.synchronize()
mesh=gm.model.mesh
mesh.setSize(gm.model.getEntities(0),hsize)
gm.option.setNumber('Mesh.MinimumCircleNodes',16)
mesh.generate(2)
tags,xyz,_=mesh.getNodes()
ts=mesh.getElementsByType(2)[1].reshape(-1,3)
used,idx=np.unique(ts,return_inverse=True)
t=idx.reshape(-1,3)
p=xyz.reshape(-1,3)[np.argsort(tags)[np.searchsorted(np.sort(tags),used)],:2]
gm.finalize()
from skfem import MeshTri
m0=MeshTri(p.T,t.T)
def walk(edges,start):
 adj={}
 for v in edges:
    for i,j in (v,v[::-1]):adj.setdefault(i,[]).append(j)
 out=[start]
 while True:
    q=next(j for j in adj[out[-1]] if len(out)==1 or j!=out[-2])
    if q==start:break
    out.append(q)
 if out[1]<len(p) and p[out[1],1]<1e-7:out=[start]+out[:0:-1]
 return np.array(out)
start=np.argmin(np.linalg.norm(p-[1.75,0],axis=1))
order=walk(m0.facets[:,m0.boundary_facets()].T,start)
wetpath=order[:np.where(p[order,0]<1e-6)[0][0]+1]
wet={tuple(sorted(v)) for v in zip(wetpath,wetpath[1:])}
m=Model(p,t,wet)
X=m.X
loop=walk(np.vstack([m.outline[:,:2],m.outline[:,1:]]),start)
L=LENGTH
def near(y,r):return np.argmin(np.linalg.norm(X-[r,y],axis=1))
m.tip=near(L,BODIES[-1][-1][1])
assert abs(X[m.tip,1]-L)<1e-7
ii=np.array([[near(*v[0]),near(*v[-1])] for v in BODIES])
active=np.ones(5,bool)
def points(i):
 a,b,c,d=BODIES[i];sy=(d[0]-a[0])/17.19581;sr=b[1]/16.37309
 return [near(a[0]+sy*z,sr*r) for z,r in [(9.35,10.95+.45*(4-i)/4/sr),(9.35-DEP*sr/sy,HUB)]]
print('mesh',len(t),len(X),X[m.edges[0,0]],X[m.edges[-1,-1]],X[m.tip],flush=True)
assert X[m.edges[-1,-1],0]<1e-6
exec('import os,sys,numpy as np, pickle,ctypes as ct,time\nimport scipy.sparse as sp\nfrom skfem import MeshTri,ElementTriP2,Basis, BilinearForm,asm\nrho='+Path('solve.py').read_text().split('rho=')[1].split('def test')[0])
name=sys.argv[1]
Path(name).mkdir(exist_ok=True)
pickle.dump(m,open(name+'/fem.pkl','wb'))
exec(Path('cycle.py').read_text().replace('40.','20.').replace('from solve import *','').replace('range(20)','range(5)').replace('gap3 {row[40]','gap1 {row[23]'))
