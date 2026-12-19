from inspect_path import *
import scipy.ndimage as ndi
lib2=ct.CDLL('./opt/paint.dylib');lib2.paint.restype=None
def audit(label,f=1.,dx=.04):
 w=int(23/dx);S=np.load('opt/'+label+'/path.npz')['S'];S[:,4]=.2+.1*np.round((S[:,4]-.2)/(.08 if label not in "AB" else .1));Z=np.zeros((96,w,w),'uint8')
 def paint(a):
  Z.fill(0);lib2.paint(len(a),*ptr(a),w,ct.c_double(dx),*ptr(Z),ct.c_double(f));return Z.copy()
 m=paint(S[S[:,7]==0]);sup=paint(S[S[:,7]==1]);r=np.hypot(*np.ogrid[-(w//2):w-w//2,-(w//2):w-w//2])*dx
 gaps=0;islands=[]
 for i in range(1,len(m)):
  lab,n=ndi.label(m[i]);ok=set(lab[(m[i-1]>0)|(sup[max(0,i-3):i].max(0)>0)])
  for k in set(range(1,n+1))-ok:
   islands.append((i,round((lab==k).sum()*dx**2,3)))
 empty=(m==0)&(r<11.15)
 L,n=ndi.label(empty);leak=bool(np.intersect1d(np.unique(L[0])[1:],np.unique(L[-1])[1:]).size)
 print(label,dx,f,'leak',leak,'unsupported islands',len(islands),islands[:6],flush=True)
 if f==1:np.savez_compressed('opt/'+label+'/section.npz',m=m[:,:,w//2],sup=sup[:,:,w//2],dx=dx)
if __name__=='__main__':
 for label in sys.argv[1:]:
  for f in [1.,.9]:audit(label,f)
