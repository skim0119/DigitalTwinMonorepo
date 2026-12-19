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
 m.seed=full[0]/'012.npz';m.steps=[.5]
 m.run(str((base/'backcheck').resolve()),0,'P',40,200,h=.32,verify=False)
