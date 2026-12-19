from showcase import *
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':ink,'axes.labelcolor':ink,'axes.edgecolor':light,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','axes.titlesize':13,'axes.grid':True,'grid.color':'#e3eaf0','axes.axisbelow':True,'xtick.color':gray,'ytick.color':gray,'pdf.fonttype':42})
pdf=PdfPages(root/'diagnostics.pdf')
tags=['pre','post'];colors=[blue,orange]
def page(title,sub,labels=True):
 global fig
 fig=plt.figure(figsize=(13,9))
 fig.text(.055,.943,title,fontsize=21,weight='bold')
 fig.text(.055,.899,sub,fontsize=11.5,color=gray)
 if labels:
  for x,t,c in zip([.727,.846],['3 crests','5 crests'],colors):fig.text(x,.947,'●  '+t,color=c,weight='bold')
def save(file,foot):
 fig.text(.055,.043,foot,color=gray,fontsize=10.5,linespacing=1.55)
 fig.savefig(root/(file+'.png'),dpi=155);pdf.savefig(fig,dpi=180);plt.close(fig)
def grid():
 ax=fig.subplots(2,2);fig.subplots_adjust(left=.08,right=.958,bottom=.172,top=.815,hspace=.55,wspace=.21);return ax
page('How much does the rod unwind?','Both shells start stress-free. Positive rotation is counterclockwise from above. The forming twist was 40° clockwise.')
ax=grid()
for j,mode in enumerate('RP'):
 for s,c in zip(tags,colors):
  a=read(s+mode);b=read('block'+s+mode);i=a[:,0].argmax()
  ax[0,j].plot(*a[:i+1,[0,2]].T,'o-',color=c,lw=2,ms=4)
  ax[0,j].plot(*a[i:,[0,2]].T,'s--',mfc='white',color=c,ms=5,lw=1.2)
  ax[1,j].plot(b[:,0],-b[:,4],'o-',color=c,lw=2,ms=4)
  for k,y in enumerate([a[i,2],-b[-1,4]]):ax[k,j].annotate(f'{y:.2f}',(a[i,0],y),xytext=(6,0),textcoords='offset points',va='center',color=c,weight='bold')
 for k in range(2):
  p=ax[k,j];p.set_title(['Free rotation (°)','Torque on a locked rod (N mm)'][k],loc='left',pad=9)
  p.set(xlim=(0,[45,22.5][j]),ylim=(0,[11,30][k]),xlabel=['Total outward radial load (N)','Gauge pressure (psi)'][j],xticks=np.arange(0,21,5)*(2-j))
ax[0,0].legend(['Loading','Unloading'],loc='lower right',frameon=False)
save('response','The rim is clamped. The rod can move axially in both tests. Free rotation and blocked torque are separate solves.\nEach symbol is an equilibrium. The three-crest jump lies between samples. Pressure loading and unloading overlap at shared points.')
page('Two snapshots at the same hub angle','The secondary transition occurred during a hold at 40°. Only the surface coordinates were retained for each new shell.',False)
a=np.loadtxt('transient/d.csv',delimiter=',',skiprows=1)
ax=fig.add_axes([.085,.644,.856,.164])
for k,c in zip([3,5],colors):ax.plot(a[:,0],a[:,6+k],color=c,lw=2,label=f'Mode {k}')
for t in [.81,2.4]:ax.axvline(t,ls=':',c=ink)
ax.set(xlim=(0,2.45),xlabel='Time in final forming step (ms)',ylabel='Amplitude (mm)');ax.legend(loc='center left',bbox_to_anchor=(.04,.3),frameon=False)
for j,s in enumerate(tags):
 b=np.load(root/(s+'P_000_map.npz'));p=b['p'];k=b['k']
 z=fig.add_axes([.052+j*.462,.145,.425,.395]);z.grid(False);z.axis('off')
 z.set_title(['Before    /    0.81 ms    /    3 crests','After    /    2.40 ms    /    5 crests'][j],color=colors[j])
 h=z.scatter(*p[...,:2].reshape(-1,2).T,c=p[...,2].ravel(),s=2,vmin=-.8,vmax=.8,cmap='RdBu_r',rasterized=True)
 z.scatter(*p[k*.12>=1,:2].T,s=5,c='#18181b',rasterized=True)
 z.set(aspect='equal',xlim=(-11,11),ylim=(-11,11))
 z.text(0,0,'%.3f mm'%(1/k.max()),ha='center',va='center',fontsize=9,weight='bold')
fig.colorbar(h,cax=fig.add_axes([.92,.2,.012,.27]),label='Rest height (mm)')
save('shapes','Black marks flag local curvature radii below the 0.120 mm half-thickness. The center labels give minimum radii. Round these folds before fabrication.\nThe modal amplitudes summarize the angular Fourier components of the forming control net. The five-crest snapshot still has some motion.')
page('Rod travel and radial dynamics','Top row shows quasi-static equilibria. Bottom row shows a transient radial load ramp from 0 to 40 N in 5 ms, hold, then release.')
ax=grid()
for j,mode in enumerate('RP'):
 for s,c in zip(tags,colors):
  a=read(s+mode);i=a[:,0].argmax()
  ax[0,j].plot(*a[:i+1,:2].T,'o-',color=c,ms=4);ax[0,j].plot(*a[i:,:2].T,'s--',color=c,mfc='white',ms=5)
  b=read('dyn'+s+'R');ax[1,j].plot(b[:,0],b[:,2+j],color=c,lw=2)
 ax[0,j].set(xlabel=['Total outward radial load (N)','Gauge pressure (psi)'][j],ylim=(-2,6))
 ax[0,j].set_title('Axial displacement (mm)',loc='left')
 ax[1,j].set_title(['Axial displacement (mm)','Rotation (°)'][j],loc='left')
 ax[1,j].set(xlim=(0,12),xlabel='Time (ms)')
 for l,r in [(5,6),(11,12)]:ax[1,j].axvspan(l,r,color=gray,alpha=.10)
save('dynamics','Shaded windows are the 40 N and zero-load holds. The rod is still moving at 12 ms. The radial direction does not prescribe the sign of axial motion.\nInertia delays the transition. This fast ramp uses assumed mass and damping, so its timing and overshoot are illustrative.')
for mode,num in [('R','018'),('P','015')]:
 page('Peak load   /   '+('40 N radial traction' if mode=='R' else '20 psi pressure'),'Free rod at maximum load. Each map uses the deformed shell’s material coordinates to keep the tight folds visible.',False)
 for j,s in enumerate(tags):
  v=np.load(root/(s+mode)/(num+'.npz'));r,t=np.meshgrid(v['r'],v['t'],indexing='ij')
  for l in range(2):
   z=fig.add_axes([.066+.44*j,.52-.365*l,.39,.29]);z.axis('off');z.grid(False)
   vals=v['out'][...,1-l]*[1,100][l]
   h=z.scatter((r*np.cos(t)).ravel(),(r*np.sin(t)).ravel(),c=vals.ravel(),s=4,vmin=0,vmax=[10,50][l],cmap='inferno',rasterized=True)
   z.set(aspect='equal',xlim=(-11,11),ylim=(-11,11))
   z.set_title(['3 crests','5 crests'][j]+'    /    peak %.2f'%(vals.max())+[' MPa','%'][l],color=colors[j])
   if j:fig.colorbar(h,cax=fig.add_axes([.87,.545-.365*l,.014,.24]),label=['von Mises stress (MPa)','Max principal strain (%)'][l])
 save('fields_'+mode,'Material radius runs from 2.65 to 10.70 mm. Maps show membrane stress and principal engineering strain including thickness stretch.\nThe shell model omits through-wall bending stress, local self-contact, print defects and damage. Peak values are mesh sensitive.')
page('Sensitivity to restraint and mesh','Solid lines allow axial travel. Dotted lines hold the rod at its original height. Both allow free rotation.')
ax=grid()
for j,mode in enumerate('RP'):
 for s,c in zip(tags,colors):
  v=read(s+mode);v=v[:v[:,0].argmax()+1];b=read('fixed'+s+mode);r=read('refine'+s+mode)
  ax[0,j].plot(v[:,0],v[:,2],color=c,lw=2);ax[0,j].plot(b[:,0],b[:,2],'o:',color=c,ms=4)
  ax[1,j].plot(v[:,0],v[:,5],color=c,lw=2);ax[1,j].plot(r[:,0],r[:,5],'^--',mfc='white',color=c)
 for l in range(2):
  ax[l,j].set(xlabel=['Total outward radial load (N)','Gauge pressure (psi)'][j],ylim=(0,[11,50][l]))
  ax[l,j].set_title(['Rotation (°)','Peak principal strain (%)   /   free rod'][l],loc='left')
save('sensitivity','Bottom row compares 24 × 120 spline spans (solid) with 32 × 162 (triangles). The coarser transient calculation uses 18 × 90 spans.\nAt 20 psi mesh refinement shifts rotation by less than 0.05°, but raises peak strain from 42.4 to 47.2% and from 36.3 to 37.9%.')
pdf.close()
