from pathlib import Path
import matplotlib.pyplot as plt,numpy as np,csv
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import sys
sys.path.insert(0,'.')
from disk import basis
D=Path('TC')
ink='#142e47';teal='#00796e';slate='#63788e';blue='#1963aa';red='#ca5a1b'
plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'text.color':ink,'axes.labelcolor':ink,'axes.titlecolor':ink,'xtick.color':ink,'ytick.color':ink,'axes.edgecolor':'#90a0b4','axes.titleweight':'bold','font.size':12,'pdf.fonttype':42,'svg.fonttype':'none'})
def read(folder):
 d=np.loadtxt(D/folder/'data.csv',delimiter=',',skiprows=1)
 assert len(d)==21,(folder,len(d))
 return d
cases={'Ta3': 'ref0','Ta3 fixed':'fixedref1','Ta3 + tie':'iterNHTa21_1.67','TC3':'iterNHE27','TC3 free':'iterNHE21_0','TC3 fixed':'fixediterE21_-1','TC3 Ø2.5':'iterNHE21_1.25','TC3 Ø3.8':'iterNHE21_1.9','TC3 Ø4.2':'iterNHE21_2.1','TC3 coarse':'iterNHE21'}
data={k:read(v) for k,v in cases.items()}
with open(D/'curves.csv','w') as f:
 w=csv.writer(f);w.writerow('design branch psi lift_mm twist_deg peak_membrane_strain_pct peak_vm_MPa axial_reaction_or_residual_N residual_norm'.split())
 for k,d in data.items():
  err=np.max(abs(d[:,2]-d[10,2]*d[:,0]/5))
  print(k,np.round([*d[10,[1,2,5,6]],err,err/d[10,2]*100,abs(d[:11,2]-d[::-1][:11,2]).max(),abs(d[-1,2]),max(d[:,11])],6))
  for i,row in enumerate(d):w.writerow([k,'up' if i<10 else 'peak' if i==10 else 'down',*row[[0,1,2,5,6,3,11]]])
fig,axs=plt.subplots(2,2,figsize=(12.6,8.6))
fig.subplots_adjust(left=.078,right=.966,bottom=.116,top=.766,wspace=.2,hspace=.41)
fig.text(.047,.93,'TC3 limits axial motion while retaining 9.9° of twist',size=22,weight='bold')
fig.text(.048,.884,'Nonlinear shell FEM    /    0.32 mm wall    /    Fixed outer rim    /    8 mm long TPU tie, Ø3.34 mm    /    No external torque',size=12)
for ax,j,title,keys in zip(axs.flat,[2,1,2,1],['Hub rotation (°)','Axial travel (mm)','Rotation with the same tie (°)','Axial travel with the same tie (mm)'],[['Ta3','TC3']]*2+[['Ta3 + tie','TC3']]*2):
 ax.set_title(title,loc='left',pad=9);ax.set_xlim(0,5.06);ax.grid(color='#e2e9ee');ax.set_axisbelow(True)
 for key in keys:
  a=data[key];col={'Ta3':slate,'TC3':teal,'Ta3 + tie':red}[key]
  ax.plot(a[:11,0],a[:11,j],'-o',lw=2.7,c=col,ms=5,label=key)
  ax.plot(a[10:,0],a[10:,j],ls=(0,(4,3)),c=col,lw=2.1)
  ax.plot(a[10:,0],a[10:,j],ls='None',marker='o',mfc='white',mec=col,ms=3.2)
 ax.set_ylim(bottom=0);ax.legend(frameon=True,edgecolor='none',loc='upper left' if keys[0]!='Ta3' else "center right",fontsize=10)
 ax.set_xlabel('Pressure (psi)')
for a in axs[1]:
 a.get_legend().set_loc('upper left')
fig.text(.05,.834,'Solid with dots    Loading          Dashed with rings    Unloading          Overlapping branches appear as a single curve.',size=11,color=slate)
fig.text(.05,.025,'Axial travel is measured from the vented hub position. The tie is modeled analytically. Material viscosity and assembly contact are excluded.',size=10)
for ext in ('png','pdf','svg'):fig.savefig(D/('response.'+ext),dpi=165)
plt.close(fig)
keys=['Ta3','Ta3 + tie','TC3']
fig,axs=plt.subplots(2,3,figsize=(11,7))
fig.subplots_adjust(top=.83,bottom=.105,left=.035,right=.86,wspace=.05,hspace=.15)
fig.text(.05,.927,'Membrane fields at 5 psi',weight='bold',size=22)
fig.text(.05,.87,'Deformed plan view    /    Same color scale across each row    /    White line tracks the hub from 12 o’clock',size=11)
for k,key in enumerate(keys):
 obj=np.load(D/cases[key]/'010.npz');r,t=obj['r'],obj['t'];Q=obj['q'];a,b=basis(Q.shape[0]-3,Q.shape[1],r,t)
 x,y=[a[0]@w@b[0].T for w in Q.transpose(2,0,1)[:2]]
 for i in [0,1]:
  ax=axs[i,k];ax.axis('off');ax.set_aspect('equal')
  if not i:ax.set_title(key)
  close=lambda q:np.c_[q,q[:,0]]
  z=obj['out'][:,:,i]*[100,1][i]
  im=ax.pcolormesh(close(x),close(y),close(z),shading='gouraud',cmap=['inferno','viridis'][i],vmin=0,vmax=[12,3][i],rasterized=True)
  ax.add_patch(plt.Circle((0,0),2.66,color=ink));th=np.radians(obj['row'][2])
  ax.plot([0,-2.4*np.sin(th)],[0,2.4*np.cos(th)],lw=2.5,c='white')
  ax.text(.95,.03,f'{z.max():.2f}',transform=ax.transAxes,ha='right',size=10)
  if k==2:
   cb=fig.colorbar(im,cax=fig.add_axes([.88,.52-i*.39,.016,.29]));cb.set_label(['Principal strain (%)','von Mises stress (MPa)'][i])
fig.text(.05,.032,'Numbers show peak mid-surface values. The hub and tie are excluded. Bending can increase surface strain.',size=11)
fig.savefig(D/'fields.png',dpi=155)
