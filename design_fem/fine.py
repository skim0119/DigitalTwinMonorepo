import numpy as np
from skfem import *
from skfem.helpers import dot
a=np.load('sol0.36.npz')
p,t=a['p'],a['t']
s=abs(p[:,0]*np.sqrt(3)-p[:,2])<1e-6
w=t[s[t].sum(1)==3]
ix,tt=np.unique(w[s[w]],return_inverse=True)
m=MeshTri(np.stack([np.hypot(p[ix,0],p[ix,2]),p[ix,1]]),tt.reshape(-1,3).T)
m.p[0,m.p[0]<1e-7]=0
nu=.47
mu=20/(2*(1+nu));lam=2*mu*nu/(1-2*nu)
@BilinearForm
def stiff(u,v,w):
 r=w.x[0]
 def e(q):return q.grad[0,0],q.grad[1,1],q[0]/r,q.grad[1,0]+q.grad[0,1]
 a,b,c,d=e(u);i,j,k,l=e(v)
 return r*(lam*(a+b+c)*(i+j+k)+mu*(2*(a*i+b*j+c*k)+d*l))
@LinearForm
def force(v,w):return -.01*w.x[0]*dot(v,w.n)
for j in range(3):
 if j:m=m.refined()
 el=ElementVector(ElementTriP2())
 B=Basis(m,el,intorder=5)
 # track connected inner boundary from base inlet to the blind seal
 edges=m.facets[:,m.boundary_facets()]
 start=np.argmin(np.linalg.norm(m.p.T-[1.801,21.28],axis=1))
 prev=-1;ids=[]
 while m.p[0,start]>1e-7:
  choices=[(i,k) for i in np.where((edges==start).any(0))[0] for k in edges[:,i] if k!=start and k!=prev and (prev!=-1 or m.p[1,k]>21.281)]
  i,k=choices[0];ids.append(m.boundary_facets()[i]);prev,start=start,k
 assert abs(m.p[1,start]-58.04)<.001
 F=asm(force,FacetBasis(m,el,facets=np.array(ids)))
 D=np.union1d(B.get_dofs(lambda x:x[1]<21.281).all(),B.get_dofs(lambda x:x[0]<1e-7).all(['u^1']))
from scipy.sparse.linalg import eigsh,spsolve
@BilinearForm
def mass(u,v,w):return 1.2e-9*w.x[0]*dot(u,v)
I=B.complement_dofs(D)
K=asm(stiff,B)[I][:,I]
M=asm(mass,B)[I][:,I]
f=F[I]
us=spsolve(K,f)
w2,V=eigsh(K,32,M=M,sigma=0,which='LM')
w=np.sqrt(w2)
q=V.T@f/w2
tip=np.searchsorted(I,B.get_dofs(lambda x:x[1]>78.319).all(['u^2']))
print(w[:10]/(2*np.pi),us[tip].mean(),(V[tip].mean(0)*q)[:10],flush=True)
np.savez('modesfine.npz',w=w,V=V,q=q,tip=tip,us=us,I=I,xy=B.doflocs[:,::2],tri=m.t,edges=m.facets[:,m.boundary_facets()],nd=B.nodal_dofs)
