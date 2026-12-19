import numpy as np,glob
for fname in sorted(glob.glob('sol*.npz')):
 a=np.load(fname);globals().update(a)
 x,y,z=xyz
 rad=np.hypot(x,z)
 print(fname,vol.sum()*12,eps.max(),p[t[eps.argmax()]].mean(0))
 for val in [21.28,40.557,42.39,47.95,56.279,59.586,61.329,78.32]:
  mask=abs(y-val)<.002
  if mask.any(): print(val,mask.sum(),u[1,mask].mean(),u[1,mask].min(),u[1,mask].max())
 print('work',np.sum(u*force),'expansion mm3',np.sum(u*force)*1200)
