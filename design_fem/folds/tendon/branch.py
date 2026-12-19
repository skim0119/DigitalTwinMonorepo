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
 prev=0;step=1.5;target=0
 while target<36:
  goal=target+step
  v=u.copy();force=A
  for it in range(18):
   try:f,K=mod.tangent(v,P)
   except ValueError:break
   g=(f-force*F)[I];err=np.linalg.norm(g)
   lu=splu(K[I][:,I].tocsc(),permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0,options=dict(SymmetricMode=True))
   neg=np.sum(lu.U.diagonal()<=0)
   dx=goal-J@(v-ref)[I]
   if err<1e-6 and abs(dx)<1e-7:break
   d,b=lu.solve(np.c_[-g,F[I]]).T
   inc=(dx-J@d)/(J@b)
   force+=inc;v[I]+=d+b*inc
  if err>1e-6 or abs(dx)>1e-7:
   step*=.5
   if step<.10: print('lost branch',psi,A,target);return
   continue
  u=v;target=goal;A=force
  s=mod.state(u,P,False)[1]
  length=mod.X[mod.tip,1]+u[mod.tip*2+1]
  out.append([psi,A,length,(length/268.29943-1)*100,s.max(),err,neg])
  states.append(u.reshape(-1,2))
  print(np.round(out[-1],5),flush=True)
  np.savetxt('branch%g.csv'%psi,out,delimiter=',',header='psi,total_N,length,extension_pct,max_strain,residual,negative_pivots',comments='')
  np.savez('branch%g.npz'%psi,U=states,out=out)
  if neg or A>=10:return
for p in sys.argv[1:]:run(float(p))
