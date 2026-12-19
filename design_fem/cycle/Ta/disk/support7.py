from pathlib import Path
import numpy as np,curve3,curve,curve7,sys
from scipy.ndimage import map_coordinates
for j in (3,5,7):
 d,p={3:(curve3,(40,3.3,2.95,.32,.65)),5:(curve,(20,3.3,2.5,.32,.65)),7:(curve7,(20,1.95,2.3,.32,1.))}[j]
 x,w,k=d.geom(*p,201,420)
 a=np.load('seven/'+sys.argv[1]+'/b%d.npy'%j);a=a[a[:,7]==1];s=np.vstack([a[:,:2],a[:,2:4],(a[:,:2]+a[:,2:4])/2]);r=np.linalg.norm(s,axis=1)
 t=(-np.arctan2(s[:,1],s[:,0])%(2*np.pi))*420/(2*np.pi)
 z=9-map_coordinates(x[:,:,2],np.array([np.clip((r-2.65)*200/8.05,0,200),t]),order=1,mode='grid-wrap')
 diff=np.tile(a[:,4],3)-z
 ix=(r<10.71)&(diff>0)
 print(np.percentile(r[ix],[0,50,100]), np.percentile(np.tile(a[:,4],3)[ix],[0,50,100]),s[ix][:3])
 print(j,'inside',sum(ix),'max dz',np.max(diff[r<10.7]),'worst',s[np.argmax(np.where(ix,diff,-100))])
