from rank import *
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt,csv

from matplotlib.backends.backend_pdf import PdfPages
ink='#172e46';muted='#536a80'
plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'text.color':ink,'axes.labelcolor':ink,'axes.titlecolor':ink,'xtick.color':ink,'ytick.color':ink,'axes.edgecolor':'#90a0b4','axes.titleweight':'bold','font.size':11,'pdf.fonttype':42})
keys='IBTCK'
names=['Frozen 39.25°','Frozen 34°','Ta3','Smooth three-start','Kresling-inspired']
cols=['#007d70','#3578bc','#243543','#bd3060','#cb6518']
def folder(k):
 if k in 'IB':return D/'runs'/('cycleedge17' if k=='I' else 'cyclepath32_34')
 return Path('twist/runs')/(k+'cycle21')
def load(k):return np.loadtxt(folder(k)/'data.csv',delimiter=',',skiprows=1)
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
 fig.text(.048,.936,'Pressure response of five 0.32 mm diaphragms',weight='bold',size=21)
 fig.text(.05,.89,'Nonlinear shell FEM    /    Fixed rim, torque-free hub    /    Angles in the legend refer to forming, before the stress reset.',size=12,color=muted)
 fig.legend([Line2D([],[],color=c,lw=3) for c in cols]+[Line2D([],[],color=ink,lw=1.8,ls=s) for s in ['-','--']],names+['Loading','Unloading'],ncol=7,frameon=False,bbox_to_anchor=(.5,.85),loc='center',columnspacing=1.10,fontsize=10.4)
 for i,ax in enumerate(axs.flat):
  j=2-i%2
  y=['Hub rotation (°)','Axial extension (mm)'][i%2]
  ax.set_title(y+('    /    Full cycle' if i<2 else '    /    Low pressure'),loc='left',pad=9)
  ax.grid(color='#e1e7ed',linewidth=.7);ax.set_axisbelow(True)
  ax.set(xlim=(0,35 if i<2 else 6),ylim=([-.5,37] if j==2 else [-.1,10 if i<2 else 7.5]),xlabel='Pressure (psi)')
  for k,c in zip(keys,cols):
   d=load(k)
   ax.plot(d[:26,0],d[:26,j],c=c,lw=2,marker='o',ms=3.3)
   ax.plot(d[25:,0],d[25:,j],c='white',lw=2.8,ls=(0,(3,2.5)))
   ax.plot(d[25:,0],d[25:,j],c=c,lw=1.6,ls=(0,(5.25,4.375)))
 fig.text(.048,.025,'Dots mark loading equilibria. Steep segments connect discrete pressure steps. The model excludes leakage and TPU viscoelasticity.',color=muted,size=10.8)
 fig.savefig(D/'comparison35.png',dpi=155);pdf.savefig(fig);plt.close(fig)
 fig,axs=plt.subplots(3,5,figsize=(14.6,9));fig.subplots_adjust(left=.024,right=.91,top=.81,bottom=.101,wspace=.045,hspace=.18)
 fig.text(.03,.933,'Fold geometry and deformation at 35 psi',weight='bold',fontsize=22)
 fig.text(.032,.884,'Plan view    /    Top row shows unloaded height. Lower rows show peak-pressure fields with local maxima under each disk.',color=muted,size=11.5)
 for j,(k,name) in enumerate(zip(keys,names)):
  obj=np.load(folder(k)/'025.npz')
  Q=obj['q'];a,b=basis(Q.shape[0]-3,Q.shape[1],obj['r'],obj['t'])
  for i in range(3):
   x,y,z=[a[0]@w@b[0].T for w in (obj['ref'] if i==0 else Q).transpose(2,0,1)]
   ax=axs[i,j];ax.set_aspect('equal');ax.axis('off')
   if i==0:ax.set_title(name,fontsize=12,pad=6)
   val=z if i==0 else obj['out'][:,:,i-1]*[1,100,1][i]
   im=ax.pcolormesh(close(x),close(y),close(val),shading='gouraud',cmap=['RdBu_r','inferno','viridis'][i],vmin=[-3.8,0,0][i],vmax=[3.8,80,18][i],rasterized=True)
   if i==0:ax.contour(close(x),close(y),close(z),levels=np.arange(-3,4,.4),linestyles='solid',linewidths=.45,colors='#384d5e',alpha=.5)
   ax.add_patch(plt.Circle((0,0),2.66,color=ink))
   th=np.radians(obj['row'][2]) if i else 0
   ax.plot([0,-2.4*np.sin(th)],[0,2.4*np.cos(th)],lw=2.5,c='white')
   ax.set(xlim=(-10.85,10.85),ylim=(-10.85,10.85))
   if i:ax.text(.5,-.068,f'{val.max():.1f}'+['','%',' MPa'][i],ha='center',transform=ax.transAxes,weight='bold',fontsize=10.5)
   if j==0:
    cb=fig.colorbar(im,cax=fig.add_axes([.923,.625-i*.248,.01,.154]),extend='max' if i else 'neither');cb.set_label(['Rest height (mm)','Principal strain (%)','von Mises (MPa)'][i],fontsize=10)
 fig.text(.03,.021,'The hub marker starts at 12 o’clock. Mid-surface strain and stress exclude bending stresses on the two faces and local print defects.',color=muted,size=11)
 fig.savefig(D/'fields35.png',dpi=150);pdf.savefig(fig);diagnostics(pdf);pdf.close()

def diagnostics(pdf):
 sweeps={int(row[0][5:]):row for row in read('sweep')}
 fig,axes=plt.subplots(2,3,figsize=(14,8.4));fig.subplots_adjust(left=.065,right=.966,top=.81,bottom=.155,wspace=.28,hspace=.58)
 fig.text(.045,.931,'What limited the direct freeze?',size=21,weight='bold')
 fig.text(.046,.875,'Top row varies one forming input at a time around 40°, zero offset and zero prestretch. Hollow points exceed the curvature screen.',color=muted)
 for i,(xlab,inds) in enumerate(zip(['Forming rotation (°)','Axial offset (mm)','Biaxial prestretch (%)'],[list(range(8)),[8,9,10,3,11,12,13],[3,14,15,16,17,18,19]])):
  a=axes[0,i];rows=[sweeps[j] for j in inds]
  x=np.array([r[1][i] for r in rows])
  if i==2:x=(x-1)*100
  y=np.array([peak(r) for r in rows]);bad=np.array([r[2][0]>=1 for r in rows])
  a.plot(x,y,ls='--',color='#869aab',lw=1.5)
  for flag,face,edge in [(True,'white',cols[-1]),(False,cols[0],cols[0])]:
   a.scatter(x[bad==flag],y[bad==flag],s=44,fc=face,ec=edge,lw=1.6,zorder=3)
  a.set_title(xlab,loc='left');a.set_ylim(-.35,9.25)
  if not i:a.set_ylabel('Max. rotation (°)')
 for i,lab in enumerate(['Fold amplitude (mm)','Membrane area (mm²)']):
  a=axes[1,i];a.set_title(lab,loc='left')
  for j,k in enumerate(keys):
   Q=np.load(folder(k)/'000.npz')['ref'];r=np.linspace(ri,ro,128);t=np.linspace(0,2*np.pi,360,endpoint=False)
   R,T=basis(Q.shape[0]-3,Q.shape[1],r,t);z=R[0]@Q[:,:,2]@T[0].T
   value=np.ptp(z,axis=1).max()*.5 if i==0 else shape(Q)[2]
   a.bar(j,value,width=.67,color=cols[j]);a.text(j,value+.026*[4,650][i],f'{value:.2f}' if i==0 else f'{value:.0f}',ha='center',size=10)
  a.set_xticks(range(5),['39.25°','34°','Ta3','3-start','Kresling'],fontsize=9);a.set_ylim(0,[4,700][i])
 a=axes[1,2];a.set_title('Curvature near the hub',loc='left')
 for n,c in zip([21,27,32],[cols[0],cols[1],cols[3]]):
  if n==21:
   x=[sweeps[i][1][0] for i in range(8)];y=[sweeps[i][2][0] for i in range(8)]
  else:
   r=np.loadtxt(D/f'path{n}.log');x,y=r[:,0],r[:,1]
  a.plot(x,y,'o-',ms=3,lw=1.6,label=f'{n} radial spans',color=c)
 a.axhline(1,c=ink,ls=':',lw=1.3);a.set(xlabel='Forming rotation (°)',ylabel='Half-wall / min. radius',xlim=(31.5,44.3),ylim=(.53,1.43))
 a.legend(frameon=False,fontsize=8,loc='upper left')
 for a in axes.flat:
  a.set_axisbelow(True);a.grid(axis='y',color='#e2e9f0')
 fig.text(.047,.061,'Hollow points indicate a local bend radius at or below the 0.16 mm half-wall. The exact limit shifts as the forming mesh is refined.',size=11,color=muted)
 fig.text(.047,.029,'Amplitude is half the largest circumferential peak-to-valley height. Area is measured on the unloaded mid-surface, excluding the hub.',size=11,color=muted)
 fig.savefig(D/'forming.png',dpi=150);pdf.savefig(fig);plt.close(fig)
def export():
 rows=[]
 with open(D/'search.csv','w') as f:
  w=csv.writer(f);w.writerow('id forming_spans rotation_deg offset_mm lambda halfwall_over_radius min_normal_z area_mm2 min_jac form_grad dominant_mode theta2 theta8 theta20 theta35 z2 z8 z20 z35 peak_strain_pct max_grad'.split())
  for stage,n in zip(['first','second','third','fourth','sweep','edge'],[12,13,16,21,21,21]):
   db=read(stage);rows.extend(db)
   for tag,p,vals,hist,ang,z,eps,res in db:w.writerow([tag,n,*p,*vals,hist[2],hist[4],*(ang or ['']*4),*(z or ['']*4),eps,res])
 print(len(rows),len(set(tuple(r[1]) for r in rows)),len([r for r in rows if len(r[4])]),len(top(rows)))
 for k in keys:
  d=load(k);print(k,np.round(d[[8,12,25,42,50]][:,[0,1,2,5,6]],4),'gap',np.max(abs(d[:26,2]-d[25:,2][::-1])),np.max(abs(d[:26,1]-d[25:,1][::-1])),d[:,11].max())
if __name__=='__main__':export();sheet()
