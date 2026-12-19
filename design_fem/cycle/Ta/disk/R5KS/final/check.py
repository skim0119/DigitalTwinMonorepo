import numpy as np,ctypes as ct,sys,re
from pathlib import Path
from scipy import ndimage as ndi
D=Path('R5KS/final');L=ct.CDLL('./R5KS/preview/trace.dylib')
def parse():
 x=y=z=0;w=.42;h=.1;feat='Custom';S=[]
 for line in open(D/'plate_1.gcode'):
  if line.startswith('; Z_HEIGHT:'):z=float(line.split()[-1])
  if line.startswith('; LAYER_HEIGHT:'):h=float(line.split()[-1])
  if line.startswith('; FEATURE:'):feat=line.strip()[11:]
  if line.startswith('; LINE_WIDTH:'):w=float(line.split()[-1])
  if line.startswith(('G1 ','G0 ')):
   d={k:float(v) for k,v in re.findall('([XYE])([-0-9.]+)',line.split(';')[0])};a,b=d.get('X',x),d.get('Y',y)
   if (a,b)!=(x,y) and d.get('E',0)>0 and z and feat!='Custom':S.append((x,y,a,b,z,h,w,int(feat.startswith('Support') or feat=='Brim')))
   x,y=a,b
 S=np.array(S);S[:,[1,3]]-=120
 for k,i in [('K',96.5),('S',148.5)]:
  a=S[abs(S[:,0]-i)<25].copy();a[:,[0,2]]-=i
  print(k,len(a),a.min(0),a.max(0),flush=True)
  np.save(D/f'{k}-path.npy',a)
def audit(k,f):
 a=np.load(D/f'{k}-path.npy');b=np.zeros((465,761,1441),'u1')
 status=L.trace(len(a),ct.c_void_p(a.ctypes.data),ct.c_void_p(b.ctypes.data),ct.c_double(f),1)
 x=np.arange(-380,381)*.05;y=np.arange(465)*.08+.16-18.966575;z=25.3-np.arange(-720,721)*.05
 c=np.cos(np.radians(2.55));s=np.sin(np.radians(2.55))
 print(k,f,'leak status',status,'support inside',np.count_nonzero(b==6),flush=True)
 q=np.arange(-8.58,50.1,.025);core=b[np.rint((18.966575-s*q-.16)/.08).astype(int),380,np.rint((25.3-c*q)*20+720).astype(int)]
 print('axis obstruction excluding test plug',np.round(q[core!=4][:10],3),'three chambers',[core[np.argmin(abs(q-h))] for h in [7,27,47]],flush=True)
 if f!=1:return
 def xyz(i):
  v=a[:,4]-a[:,5]/2-18.966575; u=25.3-a[:,i+1]
  return np.c_[a[:,i],c*v+s*u,c*u-s*v]
 p=xyz(0);q=xyz(2)
 for g in np.arange(6)*np.pi/3:
  b0=np.array([15*np.cos(g),15*np.sin(g),0])
  w=np.array([-np.cos(g)/27,-np.sin(g)/27,1]);w=w/np.linalg.norm(w)
  x0=p-b0;u=q-p
  x0=x0-(x0@w)[:,None]*w;u=u-(u@w)[:,None]*w
  t=np.clip(-(u*x0).sum(1)/np.maximum((u*u).sum(1),1e-12),0,1)
  dist=np.linalg.norm(x0+t[:,None]*u,axis=1)-np.hypot(a[:,6]/2,a[:,5]/2)
  print('guide',round(np.degrees(g)),'diameter model / supports',*[round(2*dist[a[:,7]==j].min(),4) for j in [0,1]],flush=True)
 iy=np.arange(1441);iz=np.rint((18.966575-.16-z*s/c)/.08).astype(int);np.save(D/f"{k}-guide.npy",b[iz,:,iy].T)
 np.savez_compressed(D/f'{k}-section.npz',ax=b[:,380],side=b[222],cut=b[:,:,np.argmin(abs(z-9.5))],x=x,y=y,z=z)
 islands=[]
 for i in range(1,465):
  lab,n=ndi.label(b[i]&1)
  good=set(np.unique(lab[((b[i-1]&1)>0)|((b[max(i-3,0):i]&2).any(0))]))
  for u in set(range(1,n+1))-good:
   q,v=np.where(lab==u);islands.append((i+1,len(q)*.0025,x[q].mean(),z[v].mean()))
 print('floating',len(islands),np.round(sorted(islands,key=lambda p:-p[1])[:7],3),flush=True)
if __name__=='__main__':
 if 'parse' in sys.argv:parse()
 for k in 'KS':
  if k in sys.argv:
   for f in (1.,.95):audit(k,f)
