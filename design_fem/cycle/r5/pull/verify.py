import numpy as np,shapely as sh
from profile_r3 import BODIES
for p in [0,20]:
 a=np.load(f'fine_{p}.npz')
 X,ii,tri,loop,loads,qs,fields=[a[k] for k in ['X','ii','tri','loop','load','q','field']]
 print(p,len(loads))
 for j,q in enumerate(qs):
  x,y,A,B,C=q.reshape(-1,5).T
  plus,minus=[np.c_[y+s*B,x+s*A][loop] for s in [1,-1]]
  # full meridian contour, allow mirrored edges on sealed axis
  pts=np.array([v for v in plus])
  if abs(loads[j]-.10)==min(abs(loads-.10)) or j==len(qs)-1:
   ang=np.unwrap(np.arctan2(-B,A)[ii.ravel()])*180/np.pi
   print(loads[j],ang,np.diff(ang),np.diff(ang)/np.diff(X[ii.ravel(),1]))
   for b in BODIES:
    u=[np.linalg.norm(X-v[::-1],axis=1).argmin() for v in b]
    print(np.round(np.diff(np.unwrap(np.arctan2(-B,A)[u]))*180/np.pi,2))
   for col in [0,1]:
    k,s=np.unravel_index(fields[j,:,:,col].argmax(),fields[j,:,:,col].shape)
    print('peak',col,fields[j,k,s,col],X[tri[k]].mean(0),s)
   print('tip',np.array([y,x])[:,ii[-1,-1]])
  # cross side overlap
  if sh.Polygon(plus).intersection(sh.Polygon(minus)).area>1e-5:print('cross',loads[j]);break
