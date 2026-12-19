import numpy as np,matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
fig,axes=plt.subplots(1,3,figsize=(8,2))
for ax,j in zip(axes,[3,5,7]):
 a=np.load(f'seven/labeled/b{j}.npy');x,y,u,v,h=a[:,:5].T
 sel=(abs(x)<4.7)&(abs(y+1.06)<1.25)&(np.hypot(x,h-16.373)>16.373+1.612*(y-1.9)+.18)&(h>20)&(np.hypot(u,h-16.373)>16.373+1.612*(v-1.9)+.12)
 ax.add_collection(LineCollection(a[sel,:4].reshape(-1,2,2)*[1,1.89],color='#155279',lw=2.6,capstyle='round'))
 ax.set(xlim=(-4.4,4.4),ylim=(-4.4,.4),aspect='equal');ax.axis('off')
fig.tight_layout();fig.savefig('seven/labeled/labels.png',dpi=120)
