import sys,os
from pathlib import Path
sys.path.insert(0,os.getcwd())
import three as m,curve3 as cg,numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import brentq
import json
root=Path('patterns')
ri,ro=2.65,10.7
base=[40,2.9,2.,.65]
# Numerical fundamental forms, including normal-offset volume correction
def surface(n=121,M=240):
 x,w,k=cg.geom(40,2.9,2.,.72,.65,n,M);w[[0,-1]]=[0,0,1]
 def dr(x):return np.gradient(x,(ro-ri)/(n-1),axis=0,edge_order=2)
 def dt(x):return (np.roll(x,-1,1)-np.roll(x,1,1))*M/(4*np.pi)
 dot=lambda a,b:np.sum(a*b,axis=2)
 u,v=dr(x),dt(x);J=np.linalg.norm(np.cross(u,v),axis=2)
 K=(dot(w,dr(u))*dot(w,dt(v))-dot(w,dt(u))**2)/J**2
 wt=J*((ro-ri)/(n-1))*2*np.pi/M;wt[[0,-1]]*=.5
 return x,w,k,K,wt
def mask(p,r,t):
 name,phase,lean,wave,off,width,count=p
 u=(r-ri)/(ro-ri)
 fade=np.sin(np.clip(np.minimum(r-ri,ro-r)/.85,0,1)*np.pi/2)**2
 if name in 'AB':
  z=phase+lean*np.log(r/ri)
  arms=[]
  for b in range(2):
   z1=z+b*2*np.pi/count
   if b and name=='B':z1=z1+wave*np.sin(4*np.pi*u+off)*np.sin(np.pi*u)
   ang=(t-z1+2*np.pi/count)%(4*np.pi/count)-2*np.pi/count
   ds=np.gradient(z1,r[:,0],axis=0,edge_order=2)
   arms.append(np.exp(-2.773*(r*ang/np.hypot(1,r*ds)/width)**2))
  return fade*(1-(1-arms[0])*(1-arms[1]))
 # six circular pads with four curling ligaments per pad
 a=(t-phase+np.pi/count)%(2*np.pi/count)-np.pi/count
 q=r*np.exp(1j*a)-(6.65+off);d=abs(q)
 phi=(np.angle(q)-wave-lean*(d-.92)+np.pi/4)%(np.pi/2)-np.pi/4
 rib=np.exp(-2.773*(phi*d/np.hypot(1,d*lean)/width)**2)
 pad=np.exp(-.69*(d/.97)**6)
 return fade*(1-(1-pad)*(1-rib))*np.exp(-.69*(d/2.85)**12)
def thickness(p,n=121,M=240):
 global surf
 if (n,M) not in surf:surf[n,M]=surface(n,M)
 x,w,k,K,wt=surf[n,M]
 def vol(h):return np.sum(wt*(h+K*h**3/12))
 r=np.linspace(ri,ro,n)[:,None];t=np.arange(M)[None,:]*(2*np.pi/M)
 if p[0]=='U':h=np.full_like(k,.78)
 elif p[0]=='R':h=np.full_like(k,.72)
 else:
  shape=mask(p[:7],r,t)
  if len(p)>7:
   u=(r-ri)/(ro-ri);shape*=np.exp(p[7]*(u-.5)+p[8]*np.cos(3*t-4.20004*u+1.25916+p[9]))
  cap=np.minimum(.50,1.78/np.maximum(.01,k)-.72)
  height=lambda a:.72+cap*np.tanh(a*shape/cap)
  h=height(brentq(lambda a:vol(height(a))-vol(.78),0,30))
 return h,vol(h),float((h*k*.5).max())
surf={}
src=m.s.split('if __name__')[0].replace('Q[[0,1,-2,-1],:,2]=0.', 'Q[:2,:,2]=param[3];Q[-2:,:,2]=0.').replace("Path('trio')/tag","Path('patterns/runs')/tag")
src=src.replace('./freeze/load.dylib','./patterns/shell.dylib').replace(' args=[',' Hmap=mapH(r,t)\n args=[').replace('*ptr(out))','*ptr(out,Hmap))').replace('  print(tag,np.round(row,6),flush=True)','  if detail:print(tag,np.round(row,6),flush=True)').replace('np.savez(output','np.savez(output')
exec(src,m.__dict__)
def run(p,tag,n,steps,detail=False):
 m.param=base;m.steps=steps;m.detail=detail
 if p[0]=='O':
  m.param=[40,3.3,2.95,.65];h=np.full((121,240),.32)
 else:h,vol,eta=thickness(p)
 def lookup(r,t):
  rr,tt=np.meshgrid((r-ri)/(ro-ri)*(h.shape[0]-1),t/(2*np.pi)*h.shape[1],indexing='ij')
  return np.ascontiguousarray(map_coordinates(h,[rr,tt],order=1,mode='grid-wrap').ravel())
 m.mapH=lookup
 m.run(tag,0,'P',n,3*round(n*5/3),h=h.mean(),free=True,verify=detail)
 return np.loadtxt(root/'runs'/tag/'data.csv',delimiter=',',skiprows=1,ndmin=2)
if __name__=='__main__':
 from scipy.stats import qmc
 jobs=[]
 for kind in 'ABC':
  for i,(ph,le,wa,off,wid) in enumerate(qmc.LatinHypercube(5,seed=ord(kind)).random(40)):
   if kind=='C':p=[kind,ph*np.pi/3,np.sign(le-.5)*(.23+abs(le-.5)*.98),wa*np.pi/2,off*.85-.425,.66+wid*.38,6]
   else:p=[kind,ph*np.pi*2/3,le*2.8-1.4,.075+wa*.13 if kind=='B' else 0,off*6.28 if kind=='B' else 0,.76+wid*.58,6]
   jobs.append((kind+str(i),p))
 for tag,p in jobs[int(sys.argv[1])::7]:
  d=run(p,tag,11,[.5,1,2])
  print(json.dumps([tag,p,d[:,2].tolist(),d[:,1].tolist(),d[:,11].max()]),flush=True)
