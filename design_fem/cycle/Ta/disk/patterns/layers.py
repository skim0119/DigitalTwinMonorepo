import numpy as np,matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.collections import LineCollection
D=Path('patterns/review')
ink='#172e46';blue='#1d618d';orange='#e89326'
fig,axs=plt.subplots(2,3,figsize=(13,8),gridspec_kw={'height_ratios':[1,.62]})
fig.subplots_adjust(left=.04,right=.96,top=.82,bottom=.085,wspace=.08,hspace=.19)
fig.text(.046,.924,'Sideways layer review   /   Ta3',fontsize=21,color=ink,weight='bold')
fig.text(.047,.873,'Q1 Pro   •   0.4 mm nozzle   •   TPU 95A-HF   •   0.08 mm layers   •   Blue model, orange support',color=ink,fontsize=13)
for idx,j in enumerate([3,5,7]):
 q=np.load(D/f'section{j}.npz');v=np.full((*q['m'].shape,3),249,dtype='uint8');v[q['s']>0]=[230,141,43];v[q['m']>0]=[29,83,128]
 a=axs[0,idx];a.imshow(v[:408],origin='lower',extent=(-17.5,17.5,0,32.76));a.axis('off');a.set_title(['A    Spiral ribs','B    Wavy ribs','C    Chiral pads'][idx],color=ink,weight='bold')
 a.axhline(16.36,color='#00897d',lw=1,ls='--')
 a=axs[1,idx];S=np.load(D/f'b{j}.npy');S=S[np.isclose(S[:,4],16.36)]
 for sup,c in [(0,blue),(1,orange)]:
  s=S[S[:,7]==sup];v=s[:,:4].reshape(-1,2,2)[:,:,::-1].copy();v[:,:,1]*=-1
  a.add_collection(LineCollection(v,colors=c,linewidths=s[:,6]*8.1,capstyle='round'))
 a.set(xlim=(-4,16),ylim=(-6.55,6.55),aspect='equal',facecolor='#f7f9fb');a.axis('off')
 a.set_title('Membrane detail   /   Layer 203',fontsize=11,color=ink)
fig.text(.046,.035,'Top row shows the central section along the hose. Bottom row shows a single horizontal slice, turned so the inlet is on the left.',color=ink,fontsize=11)
fig.savefig(D/'layers.png',dpi=145)
