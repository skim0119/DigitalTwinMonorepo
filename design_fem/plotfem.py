import numpy as np,matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection,LineCollection
from matplotlib.colors import Normalize
a=np.load('sol0.36.npz');globals().update(a)
sel=abs(p[:,0]*np.sqrt(3)-p[:,2])<1e-6
ok=sel[t].sum(1)==3
tri=t[ok][sel[t[ok]]].reshape(-1,3)
X=np.c_[p[:,1],np.hypot(p[:,0],p[:,2])]
U=np.c_[u[1,:len(p)],u[0,:len(p)]*.5+u[2,:len(p)]*np.sqrt(.75)]
edges=np.sort(np.vstack([tri[:,[0,1]],tri[:,[0,2]],tri[:,[1,2]]]),axis=1)
ed,n=np.unique(edges,axis=0,return_counts=True)
fig,axs=plt.subplots(1,2,figsize=(14,6),gridspec_kw={'width_ratios':[1.6,1]})
fig.subplots_adjust(left=.035,right=.97,bottom=.22,top=.78,wspace=.14)
fig.text(.04,.908,'SpiRob R2    /    Pressure response at 10 kPa',fontsize=22,weight='bold',color='#153349')
fig.text(.04,.843,'Links 02–04    •    Base fixed at left, distal end free    •    Linear elastic TPU assumption    •    E = 20 MPa, ν = 0.47',fontsize=12)
for i,ax in enumerate(axs):
 for sign in [-1,1]:
  ax.add_collection(LineCollection(X[ed[n==1]]*[1,sign],colors='#78909c',linewidths=1,linestyles=':'))
  pc=PolyCollection((X+U*50)[tri]*[1,sign],array=eps[ok]*100 if i else U[tri,0].mean(1)*1000,cmap='inferno' if i else 'viridis',norm=Normalize(0,eps.max()*100 if i else U[:,0].max()*1000),edgecolors='face',linewidths=.25)
  ax.add_collection(pc)
 ax.set_aspect('equal');ax.set_xlim((20,82) if not i else (41,61));ax.set_ylim((-18,18) if not i else (0,13))
 ax.set_axis_off()
 ax.set_title(['Axial displacement  (µm)','L1 maximum principal strain  (%)'][i],loc='left',fontsize=13,pad=10)
 fig.colorbar(pc,ax=ax,orientation='horizontal',fraction=.055,pad=.06,aspect=42)
fig.text(.04,.075,'Deformation magnified 50×   •   Dotted outline shows original shape   •   Section between tendon holes   •   Strain at element centers',fontsize=11)
fig.savefig('R2-FEM.png',dpi=165)
fig.savefig('thumb.png',dpi=60)
