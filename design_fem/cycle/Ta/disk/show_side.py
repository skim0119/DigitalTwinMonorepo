import numpy as np,matplotlib.pyplot as p,sys
from pathlib import Path
D=Path('seven')/sys.argv[1]
fig,axs=p.subplots(1,3,figsize=(10,4))
for j,ax in zip([3,5,7],axs):
 q=np.load(D/f'section{j}.npz');v=np.full((*q['m'].shape,3),250,dtype='uint8');v[q['s']>0]=[230,141,43];v[q['m']>0]=[29,83,128]
 ax.imshow(v[:408],origin='lower',extent=(-17.5,17.5,0,32.76));ax.axis('off');ax.set_title(f'Ta{j}',weight='bold')
fig.suptitle('Sideways build   /   Center sections through hose and membrane',weight='bold',fontsize=15)
fig.text(.5,.05,'Blue   TPU body      •      Orange   support      •      Hose at left      •      Bed below',ha='center')
fig.tight_layout(rect=(0,.07,1,.96));fig.savefig(D/'sections.png',dpi=130)
