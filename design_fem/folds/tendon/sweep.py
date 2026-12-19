from contact import *
import csv,sys
def run(p,pre):
 m=Arm(p)
 q=None
 data=[];A=[];F=[]
 file='run%g-%g'%(p,pre)
 grid=np.unique(np.round(np.r_[np.arange(.1,.401,.02),.11,.13,.15,.17,.19,.21,.25,.45,.5,.6,.7,.8,1,1.2,1.5,2,2.5,3,3.5,4],3))
 if not pre:grid=np.r_[0,.01,.02,.04,.06,.08,grid]
 baseline=None
 for tt in grid:
  T=np.r_[tt,np.full(5,pre)]*kg
  try:q,Q,c=m.solve(T,q)
  except RuntimeError as exc:
   print(file,'fail',tt,exc,flush=True)
   continue
  x,z,alpha,tip=m.shape(q)
  lens,G,free=m.route(q)
  g=m.paths(q)
  ds=np.diff(g,axis=1);norm=np.linalg.norm(ds,axis=2)
  assert np.max(abs(lens-norm.sum(1)))<1e-5
  direction=ds/np.maximum(norm[:,:,None],1e-8)
  reactions=np.diff(direction,axis=1)*T[:,None,None]
  mx=np.linalg.norm(reactions,axis=-1)
  if baseline is None:baseline=lens
  data.append([p,tt,pre,T.sum(),*tip,np.rad2deg(alpha[-1]),m.H.sum()+m.tail+sum(q[2*m.N:]),lens[0]-m.straight,baseline[0]-lens[0],lens[3]-baseline[3],c,sum(free.min(1)<.001),np.min(free),np.max(mx),np.unravel_index(mx.argmax(),mx.shape)[1]//2+1,np.max(abs(q[:m.N])),max(abs(q[2*m.N:]/m.H))])
  A.append(q);F.append(Q)
  np.savez(file,q=A,Q=F,data=data)
 print(file,'done',len(A),data[-1][:8],flush=True)
if __name__=='__main__':
 for k in sys.argv[1:]:
  a,b=k.split(':');run(float(a),float(b))
