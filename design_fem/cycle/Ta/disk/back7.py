import sevenf as m
from pathlib import Path
m.param=(20,1.95,2.3,1.);m.detail=True
s=m.s.split('if __name__')[0].replace('maxiter=1600','maxiter=4200')
s=s.replace('  q0=q.copy();x=',"""  state=np.load(seed)
  q[:]=state['q'].reshape(q.shape);last=np.array([state['row'][1]*6,np.radians(state['row'][2])*25])
  q0=q.copy();x=""")
exec(s,m.__dict__)
for i,p in [(13,.25),(14,0),(1,.25)]:
 m.seed=next(Path('seven').glob('v40_*'))/('%03d.npz'%i);m.steps=[p]
 m.run('check%d'%i,0,'P',40,200,h=.32,verify=False)
