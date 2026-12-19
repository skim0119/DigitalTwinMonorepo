from scipy.spatial import cKDTree
import numpy as np
from pathlib import Path
D=Path('R5KS')
for k in 'KS':
 for i in range(3):
  a=np.load(D/f'{k}{i}.npz')
  def grid(z):
   r=a['r'][:,None];t=np.arange(z.shape[1])*2*np.pi/z.shape[1]
   g=np.stack((r*np.cos(t),r*np.sin(t),z),-1)
   f=np.stack([g,np.roll(g,-1,1)],2).reshape(len(g),-1,3)
   f[:,1::2]=(f[:,::2]+f[:,1::2])/2
   return np.concatenate([f,(f[1:]+f[:-1])/2]).reshape(-1,3)
  hi,lo=map(grid,(a['hi'],a['lo']))
  print(k,i+1,'nearest sampled face distances mm (min, median, max)',np.percentile(cKDTree(hi).query(lo)[0],[0,50,100]))
