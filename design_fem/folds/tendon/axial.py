from chain import *
from solver import Model
from scipy.sparse.linalg import splu
import sys
def run(psi):
 m=Chain(psi)
 a=m.a
 X=a['X'];Y=a['Y'];t=a['t'];seq=a['seq']
 wet=set(tuple(sorted(e)) for e in zip(seq[::2],seq[2::2]))
 mod=Model(X[:t.max()+1],t,wet)
 I=mod.free
 u=(Y-X).ravel()
 # axisymmetric projection of axial compression distributed across distal tendon anchoring ring
 r,z=X.T
 w=np.exp(-((r-5.12)/.62)**2-((z-267.4)/.46)**2);w[w<1e-5]=0;w/=w.sum()
 ref=u.copy()
 F=np.zeros_like(u);F[1::2]=-w/(2*np.pi)
 J=F[I]*2*np.pi
 P=psi*.006894757293
 A=0.;out=[];states=[]
 for newton in np.r_[0,.5,1.,2,3,4,5,5.88399,6.86,8,10,12,15,20,25,30,35,39.2266,44.129925]:
  step=.5
  while True:
   nxt=min(newton,A+step)
   v=u.copy()
   for it in range(20):
    f,K=mod.tangent(v,P)
    g=(f-nxt*F)[I];err=np.linalg.norm(g)
    lu=splu(K[I][:,I].tocsc(),permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0,options=dict(SymmetricMode=True))
    neg=np.sum(lu.U.diagonal()<=0)
    if err<1e-6:break
    du=lu.solve(g)
    for j in range(10):
     trial=v.copy();trial[I]-=du/2**j
     try:r2=np.linalg.norm((mod.state(trial,P,False)[0]-nxt*F)[I])
     except ValueError:continue
     if r2<err:break
    if j>=9:break
    v=trial
   if err>=1e-6 or neg:
    step*=.5
    if step<.04:
     print(psi,'branch lost or failed to converge',A,nxt,err,neg,flush=True);return
    continue
   u=v;A=nxt
   s=mod.state(u,P,False)[1]
   length=mod.X[mod.tip,1]+u[mod.tip*2+1]
   out.append([psi,A,length,(length/268.29943-1)*100,s.max(),err,neg])
   states.append(u.reshape(-1,2))
   print(np.round(out[-1],5),flush=True)
   np.savetxt('axial%g.csv'%psi,out,delimiter=',',header='psi,total_N,length,extension_pct,max_strain,residual,negative_pivots',comments='')
   np.savez('axial%g.npz'%psi,U=states,out=out)
   if A>=newton-1e-10:break
for p in sys.argv[1:]:run(float(p))
