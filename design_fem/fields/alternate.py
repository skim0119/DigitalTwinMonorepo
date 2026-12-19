"""Diagnostic pressure continuation from the lower, preloaded equilibrium."""
from fields import *
sys.path.insert(0,str(T))
from solver import Model
from scipy.sparse.linalg import splu
a=np.load(T/'C10.npz')
seq=a['seq'];X=a['X'];t=a['t']
wet=set(tuple(sorted(e)) for e in zip(seq[::2],seq[2::2]))
model=Model(X[:t.max()+1],t,wet)
I=model.free
r,z=X.T
w=np.exp(-((r-5.12)/.62)**2-((z-267.4)/.46)**2);w[w<1e-5]=0;w/=w.sum()
F=np.zeros(X.size);F[1::2]=-w/(2*np.pi)
u=np.load(D/'ax-10-0.1.npz')['U'].ravel()
M=Meridian(X,t)
for psi in np.linspace(10,15,11):
    for it in range(30):
        f,K=model.tangent(u,psi*.006894757293)
        err=(f-5.88399*F)[I]
        lu=splu(K[I][:,I].tocsc(),permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0,options=dict(SymmetricMode=True))
        if np.linalg.norm(err)<1e-6:break
        u[I]-=lu.solve(err)
    print(psi,it,np.linalg.norm(err),sum(lu.U.diagonal()<=0),u[model.tip*2+1],flush=True)
    if np.linalg.norm(err)>1.e-6 or np.min(lu.U.diagonal())<=0:break
    if psi==15:
        np.savez(D/'lower15.npz',X=X,t=t,U=u.reshape(-1,2))
