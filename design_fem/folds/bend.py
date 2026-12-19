import numpy as np,sys
from skfem import MeshTri,Basis,ElementTriP2
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
def calc(name,psi):
 a=np.load(name+'.npz')
 X=a['X'];t=a['t'];links=a['links']
 u=a['U'][np.argmin(abs(a['P']-psi))] if psi else X*0
 if psi: assert min(abs(a['P']-psi))<.0001
 P=psi*.006894757293
 m=MeshTri(X[:t.max()+1].T,t.T.astype(int));B=Basis(m,ElementTriP2(),intorder=2)
 assert np.max(abs(X-B.doflocs.T))<1e-6
 # Fourier perturbation [A cos(theta), C cos(theta), B sin(theta)] in r,z,theta.
 E=20;nu=.47;mu=E/(2*(1+nu));la=E*nu/(1+nu)/(1-2*nu)
 r,z=X.T;Y=X+u
 n=len(r)*3
 jac=B.global_coordinates()[0]
 def asm(ids,H):
  k=ids.shape[1]
  return coo_matrix((H.ravel(),(ids.repeat(k,axis=1).ravel(),np.tile(ids,(1,k)).ravel())),shape=(n,n)).tocsr()
 K=0
 for start in range(0,len(t),1600):
  l=slice(start,start+1600)
  nodes=B.element_dofs.T[l]
  ids=(nodes[:,:,None]*3+np.arange(3)).reshape(-1,18)
  G=np.zeros((*jac[l].shape,3,3,18))
  for j,(v,) in enumerate(B.basis):
   for k in range(3):
    G[:,:,k,0,3*j+k]=v.grad[0,l]
    G[:,:,k,1,3*j+k]=v.grad[1,l]
   w=v[l]/jac[l]
   G[:,:,0,2,3*j]=G[:,:,0,2,3*j+2]=G[:,:,1,2,3*j+1]=-w
   G[:,:,2,2,3*j]=G[:,:,2,2,3*j+2]=w
  F=np.eye(3)+np.einsum('eqijk,ek->eqij',G,np.c_[u,np.zeros(len(u))][nodes].reshape(-1,18))
  F[:,:,0:2,2]=0
  L=np.einsum('eqijk,eqja->eqiak',G,np.linalg.inv(F))
  tr=L.trace(axis1=2,axis2=3)
  k=la*np.log(np.linalg.det(F))-mu
  M=G.reshape(*jac[l].shape,9,18);A=L.reshape(M.shape)
  H=mu*(M.swapaxes(-1,-2)@M)+la*tr[...,None]*tr[...,None,:]-k[...,None,None]*(A.swapaxes(-1,-2)@L.swapaxes(2,3).reshape(M.shape))
  K+=asm(ids,(H*(jac[l]*B.dx[l])[:,:,None,None]).sum(1))
 if P:
  adj={}
  for i,k,j in a['bd']:
   adj.setdefault(i,[]).append((k,j));adj.setdefault(j,[]).append((k,i))
  seq=[np.argmin(np.linalg.norm(X-[1.875,0],axis=1))]
  while r[seq[-1]]>1e-7:
   k,j=next((k,j) for k,j in adj[seq[-1]] if (len(seq)==1 and z[j]>0) or (len(seq)>1 and j!=seq[-3]))
   seq.extend([k,j])
  ed=np.stack([seq[:-1:2],seq[1::2],seq[2::2]],1)
  Q=np.zeros((len(ed),3,3,3,3))
  for s,w in zip([-.7745966692414834,0,.7745966692414834],[5/9,8/9,5/9]):
   N=np.array([s*(s-1)/2,1-s*s,s*(s+1)/2]);D=np.array([s-.5,-2*s,s+.5])
   v=Y[ed];R=v[:,:,0]@N;dr=v[:,:,0]@D;dz=v[:,:,1]@D
   mat=lambda val,d=N:w*np.einsum('i,e,k->eik',N,val,d)
   for col in [0,2]:
    Q[:,:,0,:,col]+=mat(dz);Q[:,:,1,:,col]-=mat(dr);Q[:,:,2,:,col]+=mat(dz)
   Q[:,:,2,:,1]-=mat(dr);Q[:,:,0,:,1]+=mat(R,D);Q[:,:,1,:,0]-=mat(R,D)
  K-=P*asm((ed[:,:,None]*3+np.arange(3)).reshape(-1,9),Q)
 # base clamped, regularity on axis
 idx=np.arange(n);axis=np.flatnonzero(r<1e-7)
 idx[axis*3+2]=axis*3
 mask=np.repeat(z>1e-6,3);mask[axis*3+1]=False
 keep,cols=np.unique(idx[mask],return_inverse=True)
 coef=np.ones(n);coef[axis*3+2]=-1
 T=coo_matrix((coef[mask],(np.flatnonzero(mask),cols)),shape=(n,len(keep))).tocsr()
 A=(T.T@K@T).tocsc()
 assert abs(A-A.T).max()<1e-6
 lu=splu(A,permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0,options=dict(SymmetricMode=True))
 neg=sum(lu.U.diagonal()<0);assert np.all(lu.perm_r==lu.perm_c)
 tip=np.argmax(z)
 # F=1 mN distributed around free rim. M=0.1 N mm transverse couple.
 f=np.zeros((n,2));f[tip*3,0]=.001/(2*np.pi);f[tip*3+2,0]=-f[tip*3,0]
 f[tip*3+1,1]=-.1/(np.pi*Y[tip,0])
 V=(T@lu.solve(T.T@f)).reshape(-1,3,2)
 dx=(V[:,0]-V[:,2])/2
 angle=-V[:,1]/np.maximum(Y[:,0,None],1e-9)
 rims=np.argmin(np.linalg.norm(X[:,None,None,:]-links[None,:,[0,3],::-1],axis=-1),axis=0)
 print(name,psi,'negative',neg,'mm',dx[tip], 'deg',np.rad2deg(angle[tip]),'body fraction',np.diff(angle[rims,1],axis=1).sum()/angle[tip,1],flush=True)
 np.savez('bend-'+name+str(psi),X=X,Y=Y,V=V,angle=angle,rims=rims,dx=dx,tip=tip,neg=neg,links=links)
if __name__=='__main__':
 for k in sys.argv[1:]:
  name,psi=k.split(':');calc(name,float(psi))
