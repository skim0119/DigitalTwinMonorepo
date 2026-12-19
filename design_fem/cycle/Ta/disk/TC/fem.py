import sys,os
sys.path.insert(0,os.getcwd())
import three as m,curve3 as c,numpy as np
from pathlib import Path
profile0=m.profile
# a, depth, skew, inner rise, crown, radius, length
base=[40,3.3,2.95,.65,0,0,8]
def profile(a,d,b,h,v,r,t):
 x=(r-2.65)/8.05
 return profile0(a,d,b,h,r,t)+v*(np.sin(np.pi*x[:,None])**2)
m.profile=c.profile=profile
def geom(p,n=121,M=180):
 c.profile=lambda a,d,b,h,r,t:profile(a,d,b,h,p[4],r,t)
 return c.geom(*p[:3],.32,p[3],n,M)
src=m.s.split('if __name__')[0].replace('Q[[0,1,-2,-1],:,2]=0.', 'Q[:2,:,2]=param[3];Q[-2:,:,2]=0.').replace("Path('trio')/tag","Path('TC')/tag")
src=src.replace('  return en,np.r_', '''  if rad>0:
   # compliant solid tie, linear stiffness in extension and twist
   en+=.5*(kz*dh**2+kt*ang**2)
   force+=kz*dh;torque+=kt*ang
  return en,np.r_''').replace('  print(tag,np.round(row,6),flush=True)','  if detail:print(tag,np.round(row,5),flush=True)')
exec(src,m.__dict__)
def run(tag,p,n,ps,detail=False):
 m.param=p[:5];m.steps=ps;m.detail=detail
 m.rad=r=p[5];ll=p[6]
 m.kz=20*np.pi*r*r/ll;m.kt=20/3*np.pi*r**4/(2*ll)
 if r<0:tag='fixed'+tag
 m.run(tag,0,'P',n,3*round(n*5/3),h=.32,free=True,verify=detail)
 return np.loadtxt('TC/'+tag+'/data.csv',delimiter=',',skiprows=1,ndmin=2)
if __name__=='__main__':
 i=int(sys.argv[1])
 for k,r in enumerate([0,-1,.65,1,1.25,1.5]):
  if k%6!=i:continue
  p=base.copy();p[5]=r
  d=run('r'+str(k),p,15,[0,1,2,3,4,5,4,3,2,1,0])
  print(k,d[:,[0,1,2,3,5,12]].round(3))
