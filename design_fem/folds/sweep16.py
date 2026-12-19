import pickle,numpy as np,sys
from scipy.sparse.linalg import spsolve
model,paths,links=pickle.load(open('target16.cache','rb'))
def guess(psi):
 U=np.zeros_like(model.X);ax=0
 for pp,xx,idx,tip in paths:
  n=np.where(pp>=psi)[0][0]
  w=(psi-pp[n-1])/(pp[n]-pp[n-1])
  U[idx]=xx[n-1]*(1-w)+w*xx[n]+[0,ax]
  ax=U[idx[tip],1]
 return U.ravel()
U=[];S=[];P=[]
for psi in [40,35,30,25,20,15,10,5]:
 u=guess(psi)
 print("init",psi,u[2*model.tip+1],len(model.outline),flush=True)
 I=model.free
 for it in range(28):
  f,K=model.tangent(u,psi*.006894757293)
  err=np.linalg.norm(f[I])
  print(it,err,flush=True)
  if err<1e-6:break
  du=spsolve(K[I][:,I],f[I])
  for alpha in [1,.5,.25,.125,.0625,.03125,.015625,.0078125]:
   trial=u.copy();trial[I]-=alpha*du
   try:err2=np.linalg.norm(model.state(trial,psi*.006894757293,False)[0][I])
   except ValueError:continue
   if err2<err:break
  u=trial
 else:raise RuntimeError(err)
 s=model.state(u,psi*.006894757293,False)[1]
 print('FULL',psi,u[2*model.tip+1],s.max(),it,err,flush=True)
 P.append(psi);U.append(u.reshape(-1,2));S.append(s.max(axis=1))
 order=np.argsort(P)
 np.savez(sys.argv[1],P=np.array(P)[order],U=np.array(U)[order],S=np.array(S)[order],X=model.X,t=model.t,bd=model.outline,links=links)
