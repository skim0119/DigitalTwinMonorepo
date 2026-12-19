import re,numpy as np,sys,json,trimesh as tm
from scipy.spatial import cKDTree
a=np.load('target16.npz');X=a['X'];r,y=X.T
adj={}
for i,k,j in a['bd']:
 adj.setdefault(i,[]).append((k,j));adj.setdefault(j,[]).append((k,i))
seq=[np.argmin(np.linalg.norm(X-[1.875,0],axis=1))]
while r[seq[-1]]>1e-7:
 k,j=next((k,j) for k,j in adj[seq[-1]] if (len(seq)==1 and y[j]>0) or (len(seq)>1 and j!=seq[-3]))
 seq.extend([k,j])
wet=X[seq]
t=cKDTree(np.concatenate([wet[:-1]*(1-w)+wet[1:]*w for w in np.arange(0,1,.1)]))
for name in sys.argv[1:]:
 d=name+'-slice/'
 stats=json.load(open(d+'result.json'))['sliced_plates'][0]
 box=stats['objects'][0]['bbox']
 alpha={'side':np.pi/2+np.arctan(11.46/260.514),'lean':np.deg2rad(32),'tip':np.deg2rad(148)}[name]
 R=tm.transformations.rotation_matrix(alpha,[0,1,0])
 if name=='side':R=tm.transformations.rotation_matrix(-np.pi/4,[0,0,1])@R
 M=tm.load('target16-study.stl');M.apply_transform(R)
 shift=np.array([box['x'],box['y'],0])-M.bounds[0]
 out=[];z=0;feature='';x=y=0
 pat=re.compile('([XYE])([-0-9.]+)')
 for line in open(d+'plate_1.gcode'):
  if line.startswith('; Z_HEIGHT:'):z=float(line.split()[-1])
  if line.startswith('; FEATURE:'):feature=line[11:].strip()
  if z and line.startswith(('G1 ','G2 ','G3 ')) and (' X' in line or ' Y' in line):
   args=dict(pat.findall(line))
   xx=float(args.get('X',x));yy=float(args.get('Y',y))
   if float(args.get('E',0))>0 and feature in ['Bridge','Overhang wall','Support','Support interface','Support transition']:
    out.append([x,y,xx,yy,z,1 if feature=='Bridge' else 2 if feature=='Overhang wall' else 3])
   x,y=xx,yy
 p=np.array(out)
 length=np.linalg.norm(p[:,2:4]-p[:,:2],axis=1)
 mid=np.c_[(p[:,:2]+p[:,2:4])/2,p[:,4]-.1]
 q=(mid-shift)@R[:3,:3]
 dist=t.query(np.c_[np.linalg.norm(q[:,:2],axis=1),q[:,2]])[0]
 print(name,'time',stats['main_predication'])
 for kind in (1,2,3):
  ok=p[:,5]==kind;near=ok&(dist<.45)
  print(kind,ok.sum(),length[ok].max(initial=0),near.sum(),length[near].max(initial=0),length[near].sum(),np.unique(p[near,4]).size)
 np.savez(name+'-paths',p=p,q=q,dist=dist,length=length)
