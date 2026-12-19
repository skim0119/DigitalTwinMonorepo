from inspect_path import *
import scipy.ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
lib2=ct.CDLL('./seven/fill.dylib');lib2.paint.restype=None
d=Path('seven')/sys.argv[1]
def build(S,j,f,dx):
 w=int(23.4/dx);h=w//2
 def paint(a):
  buf=np.zeros((371,w,w),np.uint8);lib2.paint(len(a),*ptr(a),w,ct.c_double(dx),*ptr(buf),ct.c_double(f));return buf
 m=paint(S[S[:,7]==0]);sup=paint(S[S[:,7]==1])
 if f==1:np.savez_compressed(d/f'membrane{j}.npz',m=m[:,:,h],s=sup[:,:,h],dx=dx)
 # trace connected voids one layer at a time, cap open end computationally
 prev=None;links=[];ids=[];inside=[];outside=[];count=0;bad=[];contacts=[]
 for i in range(len(m)):
  lab,n=ndi.label(1-m[i]);ix=lab>0;lab[ix]+=count;count+=n
  if prev is not None:
   p=np.unique(np.stack([prev.ravel(),lab.ravel()],1)[::max(1,w//40)],axis=0) if False else np.unique(prev.astype(np.int64)*(count+1)+lab)
   links.append(np.stack([p//(count+1),p%(count+1)],1))
  prev=lab;outside.append(lab[0,0]);ids.append(lab[h,h])
  if i<2:outside.extend(list(np.unique(lab)[1:]))
  if sup[i].any():contacts.extend(np.unique(lab[sup[i]>0]))
  if i and f==1:
   x,nx=ndi.label(m[i]);ok=np.unique(x[(m[i-1]>0)|(sup[max(0,i-3):i].max(0)>0)])
   for k in set(range(1,nx+1))-set(ok):
    v=np.argwhere(x==k);bad.append((round(.2+.08*i,2),round(len(v)*dx**2,4),((v.mean(0)-h)*dx).round(2).tolist()))
 e=np.vstack(links);e=e[(e>0).all(1)]
 graph=coo_matrix((np.ones(len(e)),e.T),shape=(count+1,count+1));nc,L=connected_components(graph,directed=False)
 core=L[ids[165]];leak=core in L[outside];supports=core in L[contacts];bore=np.all(L[ids[135:]]==core)
 print('part',j,'scale',f,'spacing',dx,'leak',leak,'support inside',supports,'open bore',bore,'axis_start',np.where(L[ids]==core)[0][:1],'floating',len(bad),bad[:12],flush=True)
if __name__=='__main__':
 if not (d/'b3.npy').exists():
  S=paths(d/'plate_1.gcode')
  for j in [7,5,3]:
   x=(j-5)*22;R=S[abs(S[:,0]-x)<20].copy();R[:,[0,2]]-=x;np.save(d/f'b{j}.npy',R)
 for j in [7,5,3]:
  R=np.load(d/f'b{j}.npy')
  for f in ([1.,.95] if len(sys.argv)==3 else [1.]):build(R,j,f,float(sys.argv[2]))
