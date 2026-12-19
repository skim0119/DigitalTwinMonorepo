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
 # Projection onto guide rings at lower and upper land (one midway on passive links).
 from solver import Model
 adj={}
 for i,k,j in a['bd']:
  adj.setdefault(i,[]).append((k,j));adj.setdefault(j,[]).append((k,i))
 seq=[np.argmin(np.linalg.norm(X-[1.875,0],axis=1))]
 while r[seq[-1]]>1e-7:
  k,j=next((k,j) for k,j in adj[seq[-1]] if (len(seq)==1 and z[j]>0) or (len(seq)>1 and j!=seq[-3]))
  seq.extend([k,j])
 wet=set(tuple(sorted(e)) for e in zip(seq[::2],seq[2::2]))
 mod=Model(m.p.T,t,wet)
 assert np.allclose(X,mod.X)
 I=mod.free
 res,K0=mod.tangent(u.ravel(),P)
 lu0=splu(K0[I][:,I].tocsc(),permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0,options=dict(SymmetricMode=True))
 active=list(range(13))+[14,16,18]
 rows=[];weights=[]
 for j,(aa,bb,cc,dd) in enumerate(links):
  scale=(dd[0]-aa[0])/17.19581
  for pos in ([5.48,14.65] if j in active else [10.]):
   zz=aa[0]+pos*scale;rr=15-zz/27
   dst=((z-zz)/(scale*.34))**2+((r-rr)/(scale*.7))**2
   w=np.exp(-dst);w[dst>6]=0
   assert w.sum()>0
   w/=w.sum()
   weights.append(w)
   rows.append([j,zz,rr,zz+w@u[:,1],rr+w@u[:,0],bb[1]])
 rows=np.array(rows);w=np.array(weights);N=len(w)
 # motions of individual cross sections, using axial cosine to recover angle
 B0=np.zeros((N,len(X)*2));B0[:,1::2]=w
 B1=np.zeros((N*2,n))
 B1[:N,0::3]=w*.5;B1[:N,2::3]=-w*.5
 B1[N:,1::3]=-w/np.maximum(1e-7,Y[:,0])
 diff=np.eye(N)-np.eye(N,k=-1)
 H=np.diff(np.r_[0,rows[:,3]])
 L=H*.5
 piv=np.zeros(N)
 gap=np.zeros(N)
 for i in range(N):
  j=int(rows[i,0])
  if i==0:
   piv[i]=links[0,0,0]/2;gap[i]=99
  elif j==rows[i-1,0]:
   piv[i]=(rows[i-1,3]+rows[i,3])/2
   scale=(links[j,3,0]-links[j,0,0])/17.19581
   gap[i]=H[i]-scale*(.32+.45)
  else:
   # rim locations from original CAD and pressure deformation
   def new(q):return Y[np.argmin(np.linalg.norm(X-q[::-1],axis=1)),1]
   piv[i]=(new(links[j-1,3])+new(links[j,0]))/2
   gap[i]=new(links[j,1])-new(links[j-1,2])
 L=rows[:,3]-piv
 prev=H-L
 J=np.vstack((diff@B1[N:],diff@B1[:N]-L[:,None]*B1[N:]-prev[:,None]*(np.eye(N,k=-1)@B1[N:])))
 J0=diff@B0
 # angles, transverse shifts and stretches, in local frame
 from scipy.linalg import block_diag
 M1=T@lu.solve((J@T).T/np.pi)
 M0=np.zeros((len(X)*2,N));M0[I]=lu0.solve(J0[:,I].T/(2*np.pi))
 C=block_diag(J@M1,J0@M0)
 print(psi,'res',np.linalg.norm(res[I]),'neg',neg,'eig',np.linalg.eigvalsh(C)[0],'gap',gap.min(),'sum rot',C[:N,:N].sum(),flush=True)
 assert neg==0 and np.allclose(C,C.T,atol=1e-6)
 np.savez('C%g'%psi,C=(C+C.T)/2,rows=rows,H=H,L=L,prev=prev,gap=gap,links=links,Y=Y,X=X,P=psi,t=t,bd=a['bd'],seq=seq)
 if psi in [0,10,23.445707,40]:
  np.savez('modes%g'%psi,M1=M1,M0=M0)
if __name__=='__main__':
 for p in map(float,sys.argv[1:]):calc('target16' if p==23.445707 else 'plus',p)
