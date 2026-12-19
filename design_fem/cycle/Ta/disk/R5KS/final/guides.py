import numpy as np, matplotlib.pyplot as plt, matplotlib as mpl
from matplotlib.patches import Patch
from scipy.ndimage import map_coordinates
from pathlib import Path
D=Path('R5KS/final')
fig=plt.figure(figsize=(12.8,5.65),facecolor='white')
ink='#162e44';cyan='#8cdded';orange='#e2a252'
fig.text(.04,.915,'SpiRob   /   Links 1–3',weight='bold',fontsize=20,color=ink)
fig.text(.04,.861,'QIDI Studio toolpaths through the centerline   •   Dimensions in mm',fontsize=11,color='#495e70')
fig.legend(handles=[Patch(color=c,label=l) for c,l in [(ink,'TPU'),(cyan,'Connected air'),(orange,'Support / brim')]],loc='upper right',ncol=3,frameon=False,bbox_to_anchor=(.98,.975),fontsize=10)
for i,(k,title) in enumerate(zip('KS',['K   /   Kresling-inspired','S   /   Smooth three-start'])):
 a=np.load(D/f'{k}-guide.npy');ca,sa=np.cos(np.radians(2.55)),np.sin(np.radians(2.55))
 y,z=np.mgrid[-20:20:.025,-11:62:.025]
 v=map_coordinates(a,[y*20+380,(25.3-ca*z)*20+720],order=0)
 rgb=np.ones(v.shape+(3,));rgb[:]=mpl.colors.to_rgb('#f5f8fa')
 for mask,col in [(v&4,cyan),(v&1,ink),(v&2,orange)]:rgb[mask>0]=mpl.colors.to_rgb(col)
 ax=fig.add_axes([.035+i*.487,.105,.461,.66]);ax.set_title(title,loc='left',fontsize=14,weight='bold',color=ink,pad=10)
 ax.imshow(rgb,extent=(-11,62,-20,20),origin='lower',interpolation='hanning')
 for j,(x1,x2,d) in enumerate([(1.40337,20.50598,36.36),(22.43297,40.55723,34.51),(42.3898,59.58561,32.75)]):
  ax.plot([x1,x2],[20.2,20.2],color='#7292a6',marker='|',lw=1)
  ax.text((x1+x2)/2,21.7,f'L{j+1}   Ø{d:.2f}',fontsize=10,color=ink,ha='center',weight='bold')
 for sign in (-1,1): ax.plot([0,59.59],[sign*15,sign*(15-59.59/27)],color="#c03b67",lw=1.4,ls="--")
 ax.set_ylim(-20,25);ax.set_xlim(-11,62);ax.set_yticks([]);ax.set_xticks([0,10,20,30,40,50,59.58561],['0','10','20','30','40','50','59.59']);ax.tick_params(colors='#52667a',labelsize=9)
 for sp in ['left','right','top']:ax.spines[sp].set_visible(False)
 ax.spines['bottom'].set_color('#b0c2ce')
fig.text(.5,.038,'Dashed lines show two of the six tapering tendon paths   •   Plane through the center of the guides at 0° and 180°',ha='center',fontsize=10,color='#495e70')
fig.savefig(D/'tendons.png',dpi=190);fig.savefig(D/'small.png',dpi=83)
