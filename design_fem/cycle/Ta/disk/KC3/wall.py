from check import *
from scipy.spatial import cKDTree
for k in 'KS':
 a=np.load(D/f'{k}-path.npy');b=np.zeros((410,701,1341),'u1')
 idx=L.trace(len(a),ct.c_void_p(a.ctypes.data),ct.c_void_p(b.ctypes.data),ct.c_double(1.),1)
 assert not idx
 z=32.3-np.arange(-670,671)*.05
 # Radius of the longest straight clear hose path without counting the artificial plug
 rr=np.hypot((np.arange(701)[None,:]-350)*.05,np.arange(410)[:,None]*.08+.16-16)
 w=rr<2.9
 for start,end in [(9,54.8),(54.8,64.65)]:
  mask=(z>=start)&(z<=end)&(abs(z-64.35)>.01)
  print(k,'bore',start,end,2*(rr[w][np.any(b[w][:,mask]&3,axis=1)].min()-.048),flush=True)
 for stage in range(3):
  # Within the diaphragm band, fill the exterior independently from the distal side.
  jj=np.flatnonzero((z>3.55+stage*17.4)&(z<13.7+stage*17.4))
  v=b[55:343,120:581,jj[0]:jj[-1]+1]
  air=v&4>0
  lab,_=ndi.label((v&1)==0)
  ext=lab==lab[143,230+105,-2]
  assert lab[143,335,-2]!=0 and not np.any(air&ext)
  def surface(u):
   coords=np.column_stack(np.where(u&~ndi.binary_erosion(u)))
   return (coords-[143,230,0])*[.08,.05,.05]
  x=surface(air);x=x[(np.hypot(x[:,0],x[:,1])<10.56)&(np.hypot(x[:,0],x[:,1])>2.8)]
  dist,_=cKDTree(surface(ext)).query(x)
  print(k,stage+1,'external/pneumatic void center distance, mm',np.round(np.percentile(dist,[0,.1,1,50]),3),'closest',x[dist.argmin()],[len(x),sum(dist<.76)],flush=True)
