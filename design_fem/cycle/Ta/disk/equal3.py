from compare3 import *
import three,sweep
j=int(sys.argv[1]);m=three if j==3 else sweep
m.param=(40,3.3,2.95,.65) if j==3 else (20,3.3,2.5,.65)
m.detail=True
s=m.s.split('if __name__')[0].replace('maxiter=1600','maxiter=4000')
s=s.replace('  q0=q.copy();x=',"""  state=np.load(seed)
  q[:]=state['q'].reshape(q.shape);last=np.array([state['row'][1]*6,np.radians(state['row'][2])*25])
  q0=q.copy();x=""")
exec(s,m.__dict__)
if j==3:
 m.seed=full[0]/'003.npz';m.steps=[1.]
 m.run(str((base/'recheck').resolve()),0,'P',40,200,h=.32,verify=False)
for angle in [10,15]:
 f=spring[j//2-1];a=load(f);b=a[:,2];i=abs(b-angle).argmin()
 m.seed=f/('%03d.npz'%i);d=(a[i+1,0]-a[i-1,0])/(b[i+1]-b[i-1]);p0=a[i,0];t0=b[i]
 path=(base/f'equal{j}_{angle}').resolve()
 for it in range(6):
  p=p0+d*(angle-t0);m.steps=[p]
  m.run(str(path),0,'P',24,120,h=.32,verify=False)
  t=read(path)[0,2]
  if abs(t-angle)<.0001:break
  d=(p-p0)/(t-t0);p0=p;t0=t;m.seed=path/'000.npz'
