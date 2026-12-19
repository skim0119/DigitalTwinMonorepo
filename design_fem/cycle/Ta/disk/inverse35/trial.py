from solver import *
import json
D=Path('inverse35')
def shape(Q,sub=4):
 n,m=Q.shape[0]-3,Q.shape[1]
 r=np.linspace(ri,ro,n*sub+1);t=np.arange(sub*m)*2*np.pi/(sub*m);R,T=basis(n,m,r,t)
 def ev(i,j):return np.stack([R[i]@v@T[j].T for v in Q.transpose(2,0,1)],axis=-1)
 def dot(x,y):return (x*y).sum(-1)
 a,b=ev(1,0),ev(0,1)
 N=np.cross(a,b);J=np.linalg.norm(N,axis=-1);N/=J[:,:,None]
 E,F,G=dot(a,a),dot(a,b),dot(b,b)
 L,M,O=[dot(N,v) for v in (ev(2,0),ev(1,1),ev(0,2))]
 H=(L*G-2*M*F+O*E)/(2*J*J);K=(L*O-M*M)/(J*J)
 k=abs(H)+np.sqrt(np.maximum(0,H*H-K))
 return [float(.16*k.max()),float(N[:,:,2].min()),float(np.trapezoid(J.mean(1)*2*np.pi,r)),float((J/r[:,None]).min())]
up=[0,.25,.5,.75,1,1.25,1.5,1.75,2,2.5,3,4,5,6,8,10,12.5,15,17.5,20,22.5,25,27.5,30,32.5,35]
cycle=up+up[-2::-1]
def one(p,tag,n=12,seed=27,inc=12,steps=[2,8,20,35],detail=False,pn=None):
 ang,dz,lam=p
 m=6*round(n*5/6)
 Q,hist=form(.32,n,m,3,seed,tag,np.linspace(0,ang,max(3,int(np.ceil(ang/inc)))+1)[1:],lam,dz)
 sh=shape(Q)
 np.savez(D/(tag+'.npz'),p=p,Q=Q,hist=hist)
 pn=pn or n
 if sh[3]>.05 and hist[-1,2]<.002:
  a=test(tag,Q,steps,pn,6*round(pn*5/6),detail=detail,verify=detail)
  score=a[:,2].tolist();stats=[a[:,1].tolist(),float(a[:,5].max()),float(a[:,11].max())]
 else:score=[];stats=[[],0,99]
 res=[tag,p,sh,hist[-1].tolist(),score,*stats]
 print(json.dumps(res),flush=True)
 return res
if __name__=='__main__':
 if sys.argv[1]=='start':
  from scipy.stats import qmc
  pts=qmc.LatinHypercube(3,seed=725).random(72)
  jobs=[[round(18+a*94,2),round((b-.5)*7,3),round(1+.15*c**2,5)] for a,b,c in pts]+[[a,b,1.] for a in [30,45,60,75,90,105] for b in [-3,-1,0,2]]
  json.dump(jobs,open(D/'first.json','w'))
 else:
  stage=sys.argv[1]
  for i,p in list(enumerate(json.load(open(D/(stage+'.json')))))[int(sys.argv[2])::6]:
   one(p,stage+str(i),int(sys.argv[3]),inc=float(sys.argv[4]))
