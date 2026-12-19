from pathlib import Path
D=Path('KC3')
import matplotlib.pyplot as plt,numpy as np
from matplotlib.patches import Circle
ink='#153650';teal='#008478'
fig,axs=plt.subplots(2,2,figsize=(14.5,8.4),gridspec_kw={'width_ratios':[2.15,1]})
fig.subplots_adjust(left=.045,right=.965,top=.836,bottom=.097,hspace=.26,wspace=.075)
fig.text(.054,.931,'Three-link TPU prototypes   /   QIDI layer review',fontsize=21,color=ink,weight='bold')
fig.text(.055,.88,'Blue shows the printed part, cyan the connected air space, orange the support and brim. Green marks the six tendon routes.',fontsize=12,color=ink)
for i,k in enumerate('KS'):
 d=np.load(D/f'{k}-section.npz')
 for j in range(2):
  ax=axs[i,j];a=d['ax' if j==0 else 'cut']
  rgb=np.zeros(a.shape+(3,),dtype='uint8')+248;rgb[a&4>0]=[154,222,236];rgb[a&1>0]=[31,71,111];rgb[a&2>0]=[239,147,59];rgb[a==6]=[230,32,52]
  ax.imshow(rgb if j else rgb[:,::-1],origin='lower',extent=((-17.525,17.525) if j else (-1.225,65.825))+(-15.88,16.92))
  ax.axis('off')
  if not j:
   ax.set_title(['K    Kresling-inspired folds','S    Smooth three-start spiral'][i],loc='left',color=ink,weight='bold',fontsize=14,pad=6)
   ax.plot([55,65],[-12,-12],color=ink,lw=1.7);ax.text(60,-11,'10 mm',fontsize=9,color=ink,ha='center')
  else:
   for g in np.arange(6)*np.pi/3:
    x,y=np.array([np.cos(g),np.sin(g)])*13.65
    ax.add_patch(Circle((x,y),1.04,facecolor=teal,edgecolor='white',lw=.7))
   ax.set_title('Tendon guides at the first rim',color=ink,pad=6,fontsize=12)
fig.text(.055,.038,'Axial section from sealed end to hose barb   •   Q1 Pro, 0.4 mm nozzle   •   0.08 mm layers   •   Sections reconstructed from sliced extrusion paths',fontsize=11,color=ink)
fig.savefig(D/'sections.png',dpi=150)
