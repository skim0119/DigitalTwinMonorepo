from summary35 import *
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt,csv
from disk import basis
from matplotlib.backends.backend_pdf import PdfPages
ink='#172e46';muted='#536a80'
plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'text.color':ink,'axes.labelcolor':ink,'axes.titlecolor':ink,'xtick.color':ink,'ytick.color':ink,'axes.edgecolor':'#90a0b4','axes.titleweight':'bold','font.size':11,'pdf.fonttype':42})
keys='TLKSHC';names=['Ta3','Helical ligaments','Kresling folds','Rolling spiral','Hybrid','Smooth 3-start']
cols=['#253748','#3677c4','#be5924','#9356a6','#008471','#c23763']
def close(a):return np.c_[a,a[:,0]]
def sheet():
 pdf=PdfPages(D/'comparison35.pdf')
 with open(D/'cycles35.csv','w') as f:
  w=csv.writer(f);w.writerow('design branch pressure_psi axial_lift_mm hub_deg peak_principal_strain_pct peak_vm_MPa bending_mJ stretching_mJ gradient_norm iterations'.split())
  for k,name in zip(keys,names):
   d=load(k);assert len(d)==51
   for direction,rows in zip(['load','unload'],[d[:26],d[25:]]):
    for row in rows:w.writerow([name,direction,*row[[0,1,2,5,6,9,10,11,12]]])
 fig,axs=plt.subplots(2,2,figsize=(13.6,9));fig.subplots_adjust(top=.799,bottom=.11,left=.065,right=.97,hspace=.42,wspace=.155)
 fig.text(.048,.936,'Twist and extension of a single 0.32 mm diaphragm',weight='bold',size=21)
 fig.text(.05,.89,'Nonlinear shell FEM    /    Fixed outer rim, freely rotating and translating hub    /    Prescribed gauge pressure',size=12,color=muted)
 fig.legend([Line2D([],[],color=c,lw=3) for c in cols]+[Line2D([],[],color=ink,lw=1.8,ls=s) for s in ['-','--']],names+['Loading','Unloading'],ncol=8,frameon=False,bbox_to_anchor=(.5,.85),loc='center',columnspacing=1.10,fontsize=10.4)
 for i,ax in enumerate(axs.flat):
  j=2-i%2
  y=['Hub rotation (°)','Axial extension (mm)'][i%2]
  ax.set_title(y+('    /    Full cycle' if i<2 else '    /    Low pressure'),loc='left',pad=9)
  ax.grid(color='#e1e7ed',linewidth=.7);ax.set_axisbelow(True)
  ax.set(xlim=(0,35 if i<2 else 6),ylim=([-.5,37] if j==2 else [-.1,12 if i<2 else 10.5]),xlabel='Pressure (psi)')
  for k,c in zip(keys,cols):
   d=load(k)
   ax.plot(d[:26,0],d[:26,j],c=c,lw=2,marker='o',ms=3.3)
   ax.plot(d[25:,0],d[25:,j],c='white',lw=2.8,ls=(0,(3,2.5)))
   ax.plot(d[25:,0],d[25:,j],c=c,lw=1.6,ls=(0,(5.25,4.375)))
 fig.text(.048,.025,'Dots mark loading equilibria. Steep segments connect discrete pressure steps. The model excludes leakage and TPU viscoelasticity.',color=muted,size=10.8)
 fig.savefig(D/'comparison35.png',dpi=155);pdf.savefig(fig);plt.close(fig)
 fig,axs=plt.subplots(3,6,figsize=(16.5,9));fig.subplots_adjust(left=.024,right=.91,top=.81,bottom=.101,wspace=.045,hspace=.18)
 fig.text(.03,.933,'Fold geometry and deformation at 35 psi',weight='bold',fontsize=22)
 fig.text(.032,.884,'Plan view    /    Top row shows unloaded height. Lower rows show peak-pressure fields with local maxima under each disk.',color=muted,size=11.5)
 for j,(k,name) in enumerate(zip(keys,names)):
  obj=np.load(D/'runs'/(k+'cycle21')/'025.npz')
  Q=obj['q'];a,b=basis(Q.shape[0]-3,Q.shape[1],obj['r'],obj['t'])
  for i in range(3):
   x,y,z=[a[0]@w@b[0].T for w in (obj['ref'] if i==0 else Q).transpose(2,0,1)]
   ax=axs[i,j];ax.set_aspect('equal');ax.axis('off')
   if i==0:ax.set_title(name,fontsize=12,pad=6)
   val=z if i==0 else obj['out'][:,:,i-1]*[1,100,1][i]
   im=ax.pcolormesh(close(x),close(y),close(val),shading='gouraud',cmap=['RdBu_r','inferno','viridis'][i],vmin=[-3.8,0,0][i],vmax=[3.8,80,18][i],rasterized=True)
   if i==0:ax.contour(close(x),close(y),close(z),levels=np.arange(-3,4,.5),linestyles='solid',linewidths=.45,colors='#384d5e',alpha=.5)
   ax.add_patch(plt.Circle((0,0),2.66,color=ink))
   th=np.radians(obj['row'][2]) if i else 0
   ax.plot([0,-2.4*np.sin(th)],[0,2.4*np.cos(th)],lw=2.5,c='white')
   ax.set(xlim=(-10.85,10.85),ylim=(-10.85,10.85))
   if i:ax.text(.5,-.068,f'{val.max():.1f}'+['','%',' MPa'][i],ha='center',transform=ax.transAxes,weight='bold',fontsize=10.5)
   if j==0:
    cb=fig.colorbar(im,cax=fig.add_axes([.923,.625-i*.248,.01,.154]),extend='max' if i else 'neither');cb.set_label(['Rest height (mm)','Principal strain (%)','von Mises (MPa)'][i],fontsize=10)
 fig.text(.03,.021,'The hub marker starts at 12 o’clock. Mid-surface strain and stress exclude bending stresses on the two faces and local print defects.',color=muted,size=11)
 fig.savefig(D/'fields35.png',dpi=150);pdf.savefig(fig);pdf.close()
if __name__=='__main__':sheet()
