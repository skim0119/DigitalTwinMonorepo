from geom import *
import sys
h=float(sys.argv[1])
mm=m.mesh
g.option.setNumber("Mesh.MeshSizeExtendFromBoundary",0)
g.option.setNumber("Mesh.MeshSizeFromPoints",0)
mm.setSizeCallback(lambda dim,tag,x,y,z,lc: min(h*3.6,h+.38*max(0,abs(y-49.6)-3.2,np.hypot(x,z)-10.5)))
mm.generate(3)
tags,pts,_=mm.getNodes()
p=pts.reshape(-1,3)[tags.argsort()]
def ids(i):return mm.getElements(2,i)[2][0].reshape(-1,3)-1
t=mm.getElements(3)[2][0].reshape(-1,4)-1
tr=np.vstack([ids(i) for i in range(6,18)])
print(h,p.shape,t.shape,flush=True)
g.finalize()
from skfem import MeshTet,Basis,ElementTetP2
from scipy import sparse as S
mesh=MeshTet(p.T,t.T.astype(int))
B=Basis(mesh,ElementTetP2(),intorder=2)
N=B.N
idx=B.element_dofs.T
A=np.stack([b[0].grad for b in B.basis],axis=2)
E=20.;nu=.47;mu=E/(2*(1+nu));lam=E*nu/((1+nu)*(1-2*nu))
def block(i,j):
 q=np.einsum('eik,ejk,ek->eij',A[i],A[j],B.dx)
 return S.coo_matrix((q.ravel(),(np.repeat(idx,10,axis=1).ravel(),np.tile(idx,(1,10)).ravel())),shape=(N,N)).tocsr()
D=[[block(i,j) for j in range(3)] for i in range(3)]
L=sum(D[i][i] for i in range(3))
K=S.bmat([[lam*D[i][j]+mu*D[j][i]+(mu*L if i==j else 0) for j in range(3)] for i in range(3)],format='csr')
x,y,z=B.doflocs
# rotate unknowns into radial, axial, circumferential components
ang=np.arctan2(x,z)
s,c=S.diags(np.sin(ang)),S.diags(np.cos(ang))
R=S.bmat([[s,None,c],[None,S.eye(N),None],[c,None,-s]],format='csr')
axis=np.hypot(x,z)<1e-7
fixed=np.tile(y<a+1e-6,3)|np.r_[axis,np.zeros(N,bool),axis|(abs(x)<1e-6)|(abs(x*np.sqrt(3)-z)<1e-6)]
R=R[:,~fixed]
# outward oriented gmsh boundary facets, inward traction on solid. P2 face weights at edge mids
edges={tuple(e):k for k,e in enumerate(mesh.edges.T)}
def pressure(tr):
 f=np.zeros((3,N))
 w=-.010*np.cross(p[tr[:,1]]-p[tr[:,0]],p[tr[:,2]]-p[tr[:,0]])/6
 for i in range(3):
  ii=[edges[tuple(sorted(pair))]+len(p) for pair in tr[:,[i,i-1]]]
  for j in range(3):np.add.at(f[j],ii,w[:,j])
 return f
f=pressure(tr)
print('load',f.sum(1)*12,'dofs',R.shape,flush=True)
assert abs(f.sum(1)[1]*12-.102)<.01
u=(R@S.linalg.spsolve((R.T@K@R).tocsc(),R.T@f.ravel(),permc_spec='MMD_AT_PLUS_A')).reshape(3,N)
grad=np.einsum('ceq,ieqk->ecik',u[:,idx],A)
eps=np.linalg.eigvalsh(((grad+grad.swapaxes(1,2))/2).mean(-1))[:,-1]
print('tip',u[1,y>b-.0001].mean(),'strain',eps.max(),'max radial',np.max(u[0]*np.sin(ang)+u[2]*np.cos(ang)))
np.savez('sol'+str(h),p=p,t=t,xyz=B.doflocs,u=u,eps=eps,vol=B.dx.sum(1),force=f)
