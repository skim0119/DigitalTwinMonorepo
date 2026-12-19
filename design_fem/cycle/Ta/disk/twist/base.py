import sys,os
from pathlib import Path
sys.path.insert(0,os.getcwd())
import three as m,numpy as np,json
D=Path('twist')
original=m.profile
src=m.s.split('if __name__')[0].replace('Q[[0,1,-2,-1],:,2]=0.', 'Q[:2,:,2]=param[3];Q[-2:,:,2]=0.').replace("Path('trio')/tag","Path('twist/runs')/tag").replace("  print(tag,np.round(row,6),flush=True)","  if detail:print(tag,np.round(row,6),flush=True)").replace('maxiter=1600','maxiter=2300').replace('maxcor=12','maxcor=20')
exec(src,m.__dict__)
def run(p,tag,n,steps,detail=False,g=3):
 m.param=p;m.steps=steps;m.detail=detail
 m.run(tag,0,'P',n,6*round(n*5/6),g=g,h=.32,free=True,verify=detail)
 return np.loadtxt(D/'runs'/tag/'data.csv',delimiter=',',skiprows=1,ndmin=2)
if __name__=='__main__' and sys.argv[1]=='baseline':
 n=int(sys.argv[2]);a=[0,.5,1,1.5,2,3,4,5,6,8,10,12.5,15,17.5,20,22.5,25,27.5,30,32.5,35]
 run([40,3.3,2.95,.65],'Ta3_'+str(n),n,a+a[-2::-1],True)
