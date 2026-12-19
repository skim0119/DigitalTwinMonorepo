import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from skfem import MeshTri,Basis,ElementTriP2
class Model:
 def __init__(self,p,t,wet,E=20,nu=.47):
  self.mu=E/(2*(1+nu));self.la=2*self.mu*nu/(1-2*nu)
  m=MeshTri(p.T,t.T.astype(int));B=Basis(m,ElementTriP2(),intorder=2)
  self.X=B.doflocs.T.copy();r,y=self.X.T
  self.free=np.flatnonzero(np.c_[(r>1e-6)&(y>y.min()+1e-7),y>y.min()+1e-7].ravel())
  self.tip=y.argmax()
  self.edges=np.array([[i,len(p)+k,j] for k,(i,j) in enumerate(m.facets.T) if (i,j) in wet])
  # order boundary from inlet to cap
  adj={}
  for i,k,j in self.edges:
   adj.setdefault(i,[]).append((k,j));adj.setdefault(j,[]).append((k,i))
  i=min((k for k in adj if len(adj[k])==1),key=lambda k:y[k]);seq=[i]
  while len(seq)<2*len(wet)+1:
   k,j=next((k,j) for k,j in adj[i] if len(seq)==1 or j!=seq[-3])
   seq.extend([k,j]);i=j
  self.edges=np.array(seq[:-1]).reshape(-1,2);self.edges=np.c_[self.edges,seq[2::2]]
  bd=m.boundary_facets()
  self.outline=np.array([[i,len(p)+k,j] for k in bd for i,j in [m.facets[:,k]]])
  self.t=t
  x=B.global_coordinates()[0];self.W=x*B.dx
  self.ids=(B.element_dofs.T[:,:,None]*2+np.arange(2)).reshape(-1,12)
  G=np.zeros((*x.shape,5,12))
  for j,(b,) in enumerate(B.basis):
   G[:,:,0,2*j]=G[:,:,2,2*j+1]=b.grad[0]
   G[:,:,1,2*j]=G[:,:,3,2*j+1]=b.grad[1]
   G[:,:,4,2*j]=b/x
  self.G=G
 def load(self,X):
  f=np.zeros_like(X);edges=self.edges
  for s,w in zip([-.7745966692414834,0,.7745966692414834],[5/9,8/9,5/9]):
   N=np.array([s*(s-1)/2,1-s*s,s*(s+1)/2]);D=np.array([s-.5,-2*s,s+.5])
   v=X[edges];r=v[:,:,0]@N;dr=v[:,:,0]@D;dz=v[:,:,1]@D
   np.add.at(f,edges,(w*r[:,None]*N)[:,:,None]*np.stack([dz,-dr],1)[:,None,:])
  return f.ravel()
 def state(self,u,P,tangent=True):
  G=self.G;ids=self.ids
  A=(G@u[ids][:,None,:,None])[...,0]+[1,0,0,1,1]
  a,b,c,d,e=np.moveaxis(A,-1,0);det=a*d-b*c
  if np.min(det)<=0 or np.min(e)<=0:raise ValueError('inverted')
  g=np.stack([d,-c,-b,a],-1)/det[...,None]
  l=np.concatenate([g,(1/e)[...,None]],-1)
  k=self.la*np.log(det*e)-self.mu
  S=self.mu*A+k[...,None]*l
  f=np.bincount(ids.ravel(),(G.swapaxes(-1,-2)@(S*self.W[...,None])[...,None]).sum(1).ravel(),minlength=len(u))
  f-=P*self.load(self.X+u.reshape(-1,2))
  if not tangent:
   stretch=np.maximum(e,np.sqrt(((a+d)**2+(b-c)**2))/2+np.sqrt((a-d)**2+(b+c)**2)/2)
   return f,stretch-1
  H=self.la*l[...,None]*l[...,None,:]+self.mu*np.eye(5)
  H[...,:4,:4]+=k[...,None,None]*(np.array([[0,0,0,1],[0,0,-1,0],[0,-1,0,0],[1,0,0,0]])/det[...,None,None]-g[...,None]*g[...,None,:])
  H[...,4,4]-=k/e**2
  K=(G.swapaxes(-1,-2)@(H*self.W[...,None,None])@G).sum(axis=1)
  mat=coo_matrix((K.ravel(),(ids.repeat(12,axis=1).ravel(),np.tile(ids,(1,12)).ravel())),shape=(len(u),len(u))).tocsr()
  return f,mat
 def solve(self,pressures):
  I=self.free;u=np.zeros(self.X.size);old=u.copy();last=0;prev=0
  for psi in pressures:
   P=psi*.006894757293
   if last>prev:u,old=u+(u-old)*(psi-last)/(last-prev),u.copy()
   else:old=u.copy()
   for it in range(32):
    f,K=self.state(u,P)
    err=np.linalg.norm(f[I])
    if err<1e-6:break
    u[I]-=spsolve(K[I][:,I],f[I])
   else:raise ValueError(('residual',err))
   prev,last=last,psi
   strain=self.state(u,P,False)[1]
   yield psi,u.reshape(-1,2).copy(),strain,it
 def tangent(self,u,P):
  X=self.X+u.reshape(-1,2)
  f,K=self.state(u,P)
  ed=self.edges;v=X[ed]
  H=np.zeros((len(v),3,2,3,2))
  for s,w in zip([-.7745966692414834,0,.7745966692414834],[5/9,8/9,5/9]):
   N=np.array([s*(s-1)/2,1-s*s,s*(s+1)/2]);D=np.array([s-.5,-2*s,s+.5])
   r=v[:,:,0]@N;dr=v[:,:,0]@D;dz=v[:,:,1]@D
   H[:,:,:, :,0]+=w*np.einsum('i,ej,k->eijk',N,np.stack([dz,-dr],1),N)
   H[:,:,0,:,1]+=w*np.einsum('i,e,k->eik',N,r,D)
   H[:,:,1,:,0]-=w*np.einsum('i,e,k->eik',N,r,D)
  ids=(ed[:,:,None]*2+np.arange(2)).reshape(-1,6)
  mat=coo_matrix((H.ravel(),(ids.repeat(6,axis=1).ravel(),np.tile(ids,(1,6)).ravel())),shape=K.shape).tocsr()
  return f,K-P*mat
 def trace(self,step=.25):
  I=self.free;u=np.zeros(self.X.size);P=0.;old=u.copy();prev=0
  ctrl=self.tip*2+1
  for travel in np.arange(step,14,step):
   u,old=2*u-old,u.copy();P,prev=2*P-prev,P
   for it in range(30):
    f,K=self.tangent(u,P)
    if np.linalg.norm(f[I])<1e-6 and abs(u[ctrl]-travel)<1e-7:break
    F=self.load(self.X+u.reshape(-1,2))
    a,b=spsolve(K[I][:,I],np.c_[-f[I],F[I]]).T
    j=np.searchsorted(I,ctrl)
    inc=(travel-u[ctrl]-a[j])/b[j]
    u[I]+=a+b*inc;P+=inc
   else:raise ValueError('trace')
   yield P/.006894757293,u.reshape(-1,2).copy(),self.state(u,P,False)[1],it
   if P>.276 and travel>2:break
