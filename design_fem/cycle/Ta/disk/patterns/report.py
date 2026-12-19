from ref import *
import matplotlib.pyplot as plt,matplotlib as mpl,csv
from matplotlib.lines import Line2D
from disk import basis
ink='#172e46';muted='#536a80'
plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'text.color':ink,'axes.labelcolor':ink,'axes.titlecolor':ink,'xtick.color':ink,'ytick.color':ink,'axes.edgecolor':'#90a0b4','axes.titleweight':'bold','font.size':11.5,'pdf.fonttype':42,'svg.fonttype':'none'})
keys='ORUABC';names=['Original 0.32','Bare 0.72','Uniform 0.78','A   Spiral','B   Wavy','C   Islands']
cols=['#778ba0','#192e45','#a75183','#2476ba','#d56513','#008273']
def load(k):return np.loadtxt(root/'runs'/k/'data.csv',delimiter=',',skiprows=1)
with open(root/'cycles.csv','w') as f:
 w=csv.writer(f);w.writerow('case direction pressure_psi lift_mm twist_deg peak_membrane_strain_pct peak_vm_MPa bending_mJ stretching_mJ residual iterations'.split())
 for k in keys:
  d=load(k);assert len(d)==25
  print(k,'branch gap deg mm',abs(d[:13,2]-d[12:,2][::-1]).max(),abs(d[:13,1]-d[12:,1][::-1]).max(),'maxres',d[:,11].max())
  if k!='O': print(k,'mesh',load(k+'mesh')[:,2])
  for i,a in enumerate(d):w.writerow([k,'load' if i<12 else 'peak' if i==12 else 'vent',*a[[0,1,2,5,6,9,10,11,12]]])
fig,axs=plt.subplots(2,2,figsize=(12.5,8.4));fig.subplots_adjust(top=.78,left=.08,right=.962,bottom=.113,hspace=.42,wspace=.19)
fig.text(.044,.932,'Ta3   /   Twist and axial travel under pressure',weight='bold',size=22)
fig.text(.046,.887,'Single diaphragm, free hub    •    Nominal wall thicknesses in mm    •    Solid loading, dashed unloading    •    0 → 5 → 0 psi',color=muted)
fig.legend([Line2D([],[],color=c,lw=3) for c in cols],names,ncol=6,frameon=False,loc='center',bbox_to_anchor=(.502,.842),fontsize=11)
for i,ax in enumerate(axs.flat):
 j=[2,1][i%2]; y=['Twist (°)','Axial travel (mm)'][i%2];ax.set_title(y+('   /   Full cycle' if i<2 else '   /   Low pressure, thicker walls'),loc='left',pad=8)
 ax.grid(color='#e3e9ee');ax.set_axisbelow(True);ax.set_xlim(0,5.015 if i<2 else 2.005);ax.set_ylim(0,[23,5,1.27,1][i]);ax.set_xlabel('Gauge pressure (psi)')
 for k,c in zip(keys,cols):
  if i>=2 and k=='O':continue
  d=load(k)
  ax.plot(d[:13,0],d[:13,j],color=c,lw=1.9,marker='o',ms=3.6)
  ax.plot(d[12:,0],d[12:,j],color=c,lw=1.9,ls='--')
fig.text(.048,.025,'Loading and unloading overlap for the thicker designs. The original thin diaphragm was modeled without leakage.',color=muted,size=11)
for ext in ['png','pdf','svg']:fig.savefig(root/('cycles.'+ext),dpi=165)
plt.close(fig)
s=json.load(open(root/'selected.json'))
fig,axs=plt.subplots(1,3,figsize=(12,5.5));fig.subplots_adjust(top=.79,bottom=.23,wspace=.1,left=.03,right=.97)
fig.text(.04,.90,'Where each design adds TPU',weight='bold',size=22)
fig.text(.042,.838,'Plan view of the curved diaphragm   /   Symmetric relief on both faces   /   Same total membrane volume',color=muted)
for i,k in enumerate('ABC'):
 ax=axs[i];ax.axis('off');ax.set_aspect('equal');ax.set_title(['A    Spiral ribs','B    Alternating wavy ribs','C    Six chiral pads'][i])
 h,V,eta=thickness(s[k],193,432);x,w,*_=surf[193,432]
 def close(a):return np.c_[a,a[:,0]]
 X,Y,Z=[close(z) for z in x.transpose(2,0,1)]
 im=ax.pcolormesh(X,Y,close(h),cmap='YlGnBu',vmin=.72,vmax=1.22,shading='gouraud',rasterized=True)
 ax.contour(X,Y,Z,levels=np.arange(-2,3.2,.5),linewidths=.46,colors='#415265',alpha=.4,linestyles='solid')
 ax.add_patch(plt.Circle((0,0),2.65,fc=ink));ax.add_patch(plt.Circle((0,0),10.7,fill=False,ec=ink))
 ax.set(xlim=(-11,11),ylim=(-11,11))
cb=fig.colorbar(im,cax=fig.add_axes([.23,.139,.54,.035]),orientation='horizontal',ticks=np.arange(.72,1.23,.1))
cb.set_label('Local wall thickness (mm)    /    Gray contours show fold elevation')
fig.savefig(root/'patterns.png',dpi=160);plt.close(fig)
fig,axs=plt.subplots(2,6,figsize=(15,6));fig.subplots_adjust(top=.795,bottom=.118,wspace=.06,hspace=.2,left=.018,right=.91)
fig.text(.032,.9,'Ta3   /   Peak pressure, 5 psi',weight='bold',size=21)
fig.text(.032,.835,'Deformed plan view   •   Numbers show peak mid-surface values   •   The white marker starts at 12 o’clock',color=muted)
for k,(name,lab) in enumerate(zip(keys,names)):
 obj=np.load(root/'runs'/name/'012.npz');r,t=obj['r'],obj['t'];Q=obj['q'];a,b=basis(Q.shape[0]-3,Q.shape[1],r,t)
 x,y=[a[0]@w@b[0].T for w in Q.transpose(2,0,1)[:2]]
 for i in range(2):
  ax=axs[i,k];ax.axis('off');ax.set_aspect('equal')
  if i==0:ax.set_title(lab,fontsize=12)
  z=obj['out'][:,:,i]*[100,1][i];im=ax.pcolormesh(close(x),close(y),close(z),shading='gouraud',cmap=['inferno','viridis'][i],vmin=0,vmax=[12,3][i],rasterized=True)
  ax.add_patch(plt.Circle((0,0),2.66,color=ink));th=np.radians(obj['row'][2])
  ax.plot([0,-2.4*np.sin(th)],[0,2.4*np.cos(th)],lw=2.5,c='white')
  ax.text(.94,.025,f'{z.max():.2f}',transform=ax.transAxes,ha='right',size=10)
  if k==0:
   cb=fig.colorbar(im,cax=fig.add_axes([.925,.536-i*.378,.011,.242]));cb.set_label(['Principal strain (%)','von Mises (MPa)'][i],fontsize=10)
fig.text(.03,.04,'The shell model omits print defects and through-thickness peaks from bending. These are comparative estimates for the diaphragm alone.',color=muted)
fig.savefig(root/'fields.png',dpi=160)
