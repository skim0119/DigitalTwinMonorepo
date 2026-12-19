from disk import *
import three,sweep,curve,curve3
from pathlib import Path
params={0:(20,0.,2.5,0.),3:(40,3.3,2.95,.65),5:(20,3.3,2.5,.65)}
def solve(j,h,n,mode='free'):
 m=three if j in (3,33) else sweep
 m.param=params[j]
 if mode=='reverse':
  old=m.profile
  m.profile=lambda a,d,b,l,r,t:old(a,d,b,l,r,-t)
 m.detail=True
 src=m.s.split('if __name__')[0].replace('Q[[0,1,-2,-1],:,2]=0.', 'Q[:2,:,2]=param[3];Q[-2:,:,2]=0.').replace("Path('trio')/tag","Path('pairs')/tag").replace("Path('opt')/tag","Path('pairs')/tag")
 exec(src,m.__dict__)
 u=[0,.25,.5,1,1.5,2,2.5,3,3.5,4,4.5,5]
 if mode=='reverse':u=[0,1,2,3,4,5]
 m.steps=u+u[-2::-1] if mode=='free' else u
 m.run(f'{j}_{h}_{n}_{mode}',0,'P',n,n*5,h=h,free=mode!='lock',verify=True)
if __name__=='__main__':solve(int(sys.argv[1]),float(sys.argv[2]),int(sys.argv[3]),sys.argv[4])
