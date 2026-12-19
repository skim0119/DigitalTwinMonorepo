from curve3 import *
from scipy.spatial import cKDTree
import re
def paths(fn):
 x=y=z=0;w=.42;h=.1;ft='Custom';S=[]
 for line in open(fn):
  if line.startswith('; Z_HEIGHT:'):z=float(line.split()[-1])
  if line.startswith('; LAYER_HEIGHT:'):h=float(line.split()[-1])
  if line.startswith('; FEATURE:'):ft=line.strip()[11:]
  if line.startswith('; LINE_WIDTH:'):w=float(line.split()[-1])
  if line.startswith(('G1 ','G0 ')):
   d={k:float(v) for k,v in re.findall('([XYE])([-0-9.]+)',line.split(';')[0])};a,b=d.get('X',x),d.get('Y',y)
   if (a,b)!=(x,y) and d.get('E',0)>0 and z and ft!='Custom':S.append((x,y,a,b,z,h,w,int(ft.startswith('Support'))))
   x,y=a,b
 S=np.array(S);S[:,:4]-=[122.5,120,122.5,120]
 return S
def check(label,d,h=.32,lh=.1):
 folder=Path('opt')/label;S=paths(folder/'plate_1.gcode')
 obj=S[S[:,7]==0];print('bounds',obj[:,:2].min(0),obj[:,:2].max(0),'object layers',len(set(obj[:,4])),'support',len(set(S[S[:,7]==1,4])))
 print('wall width',np.percentile(obj[(np.linalg.norm(obj[:,:2],axis=1)>2.8)&(np.linalg.norm(obj[:,:2],axis=1)<10.5),6],[0,5,50,95,100]))
 p,w,k=geom(40,d,2.95,h,.65,161,360);p[:,:,2]-=np.floor(((p-w*h/2)[:,:,2].min()-.55)*10)/10
 D=np.full(p.shape[:2],np.inf)
 for z in sorted(set(obj[:,4])):
  ii=np.where(abs(p[:,:,2]-z+lh/2)<=lh/2+.00001);u=p[ii][:,:2]
  if not len(u):continue
  lines=obj[obj[:,4]==z];a=lines[:,:2];v=lines[:,2:4]-a;ns=np.ceil(np.linalg.norm(v,axis=1)/.06).astype(int)
  ix=np.repeat(np.arange(len(ns)),ns);t=(np.arange(len(ix))-np.repeat(np.cumsum(ns)-ns,ns)+.5)/ns[ix]
  pts=a[ix]+v[ix]*t[:,None]
  dist,j=cKDTree(pts).query(u,k=8);D[ii]=np.minimum(D[ii],(dist-lines[ix[j],6]/2).min(1))
 print('miss frac >0,.05,.1',[(D>q).mean() for q in [0,.05,.1]],'worst',D.max(),p[D==D.max()][:2])
 np.savez(folder/'path.npz',S=S,D=D,p=p)
if __name__=='__main__':
 check('A',3.3);check('B',2.4)
