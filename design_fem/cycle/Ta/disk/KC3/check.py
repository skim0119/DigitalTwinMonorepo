import numpy as np,ctypes as ct,sys,re
from pathlib import Path
from scipy import ndimage as ndi
D=Path('KC3');L=ct.CDLL('./KC3/trace.dylib')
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
 a=np.load(D/f'{k}-path.npy');b=np.zeros((410,701,1341),'u1')
 status=L.trace(len(a),ct.c_void_p(a.ctypes.data),ct.c_void_p(b.ctypes.data),ct.c_double(f),1)
 x=np.arange(-350,351)*.05;y=np.arange(410)*.08+.16-16;z=32.3-np.arange(-670,671)*.05
 print(k,f,'leak status',status,'support inside',np.count_nonzero(b==6),flush=True)
 core=b[198,350]
 print('axis obstruction excluding test plug',np.round(z[(z>8.9)&(z<64.31)&(core!=4)][:10],3),'three chambers',[core[np.argmin(abs(z-h))] for h in [12,29.4,46.8]],flush=True)
 if f!=1:return
 for ang in np.arange(6)*np.pi/3:
  dx=x-13.65*np.cos(ang);dy=y-13.65*np.sin(ang)
  rr=np.hypot(np.maximum(abs(dx[None,:])-.025,0),np.maximum(abs(dy[:,None])-.04,0));q=rr<2.7;r=rr[q];m=b[q]
  print('tendon',round(np.degrees(ang)),'clear_diameter_model_support',*[round(2*r[np.any(m&bit,axis=1)].min(initial=2.7),3) for bit in [1,2]],'support pixels within 1.1 radius',np.count_nonzero(m[r<1.1]&2),flush=True)
 np.savez_compressed(D/f'{k}-section.npz',ax=b[:,350],side=b[198],cut=b[:,:,np.argmin(abs(z-11.7))],x=x,y=y,z=z)
 islands=[]
 for i in range(1,404):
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
