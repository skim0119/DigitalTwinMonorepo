from map3 import *
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import PowerNorm
import matplotlib as mpl
ink='#152d45';gray='#465f74';blue='#166cb2';orange='#c04d16';cols=[blue,orange];labels=['Three crests','Five crests']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':ink,'axes.labelcolor':ink,'axes.edgecolor':'#c7d6df','axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','axes.titlesize':13,'axes.titlecolor':ink,'axes.grid':True,'grid.color':'#e3eaf0','axes.axisbelow':True,'xtick.color':gray,'ytick.color':gray,'pdf.fonttype':42})
pdf=PdfPages(base/'Torsion.pdf')
def page(title,sub,legend=True):
 global fig
 fig=plt.figure(figsize=(13,9));fig.text(.055,.943,title,weight='bold',size=20);fig.text(.055,.90,sub,size=11.5,color=gray)
 if legend:
  for i in range(2):fig.text(.70+.144*i,.946,'●  '+labels[i],color=cols[i],weight='bold')
def close(name,note):
 fig.text(.055,.041,note,fontsize=10.5,linespacing=1.55,color=gray)
 fig.savefig(base/(name+'.png'),dpi=160);pdf.savefig(fig,dpi=170);plt.close(fig)
def layout():
 a=fig.subplots(2,2);fig.subplots_adjust(top=.815,left=.08,right=.96,bottom=.174,hspace=.53,wspace=.205);return a.ravel()
def style(ax,head,y=None,x='Gauge pressure (psi)'):
 ax.set_title(head,loc='left',pad=9);ax.set_xlabel(x)
 if y:ax.set_ylim(y)
def series(ax,family,index,cyc=False):
 for f,c in zip(family,cols):
  a=metrics(read(f));k=a[:,0].argmax();ax.plot(a[:k+1,0],a[:k+1,index],'o-',lw=2,ms=5,c=c)
  if cyc:ax.plot(a[k:,0],a[k:,index],'s--',lw=1.5,ms=5,mfc='white',c=c)
dense=base/'s3_24_40_2.95_dense'
page('Rotation depends on what we hold fixed','Both optimized diaphragms have 3.3 mm amplitude, 0.65 mm initial rise and a 0.32 mm wall. The hub can lift and rotate.')
axs=layout()
for i,(family,name) in enumerate([(match,'Matched settings   /   hub rotation (°)'),(full,'Independent optima   /   hub rotation (°)')]):
 series(axs[i],family,2,i==1);style(axs[i],name,(0,24))
axs[1].legend(['Loading','Unloading'],loc='lower right',frameon=False)
for f,c in zip([dense,spring[1]],cols):
 a=read(f);k=a[:,0].argmax();axs[2].plot(a[:k+1,0],a[:k+1,2],'o-',lw=2,ms=4,c=c)
 if f==dense:axs[2].plot(a[k:,0],a[k:,2],'s--',mfc='white',c=c,ms=4)
style(axs[2],'Finer pressure steps   /   rotation (°)',(0,24));axs[2].set_xlim(0,1.6)
series(axs[3],full,5);style(axs[3],'Bending share of elastic energy (%)',(25,75))
for ln in axs[3].lines:ln.set_data(ln.get_xdata()[1:],ln.get_ydata()[1:])
close('comparison','Matched cases use the 20° seed and identical envelope settings. Each family retains its own angular phase. Independent optima prioritize rotation at 1 psi.\nSquares show unloading. The three-crest solution follows a different return branch. Curves connect static equilibria and do not resolve snap timing.')
def maps(fams,ids,title,subtitle,name,foot,stress=False):
 page(title,subtitle,False)
 arrays=[field(f,i) for f,i in zip(fams,ids)]
 if stress:limits=[40,10]
 else:
  peak=max(a[3].max() for a in arrays)*1000
  limits=[next(k for k in [25,60,75,100,150,200,250,300,400,500,750,1000] if k>=peak)]*2
 for j,(x,y,area,rho,v,r) in enumerate(arrays):
  cy=.675-.356*j
  fig.text(.055,cy+.036,labels[j],size=15,color=cols[j],weight='bold')
  fig.text(.055,cy-.006,'%.2f° rotation'%r[2],size=12)
  fig.text(.055,cy-.048,'%.1f%% bending'%(100*r[9]/(r[9]+r[10])),size=12)
  for k in range(2):
   ax=fig.add_axes([.23+.332*k,cy-.153,.303,.306]);ax.set_aspect('equal');ax.axis('off')
   X=(v[:,:,k]*[100,1][k] if stress else rho[:,:,k]*1000)
   radii=np.hypot(x[:,0],y[:,0]);t=np.unwrap(np.arctan2(y[0],x[0]))
   rr,tt=np.meshgrid(np.r_[ri,(radii[1:]+radii[:-1])/2,ro],np.r_[0,(t[1:]+t[:-1])/2,2*np.pi],indexing='ij')
   ax.pcolormesh(rr*np.cos(tt),rr*np.sin(tt),X,cmap='inferno',norm=PowerNorm(.5,vmin=0,vmax=limits[k]),rasterized=True,shading='flat')
   ax.set(xlim=(-10.85,10.85),ylim=(-10.85,10.85))
   if not j:ax.set_title((['Principal strain (%)','von Mises stress (MPa)'] if stress else ['Stretching','Bending'])[k],pad=8)
   st=('%.2f'%X.max() if stress else '%.3f\nmJ'%r[10-k]);ax.text(0,0,st,ha='center',va='center',weight='bold',fontsize=10.4)
 for k in range(2 if stress else 1):
  bar=fig.add_axes(([.515+.338*k,.237,.013,.5] if stress else [.904,.222,.016,.545]))
  sm=mpl.cm.ScalarMappable(norm=PowerNorm(.5,vmin=0,vmax=limits[k]),cmap='inferno')
  fig.colorbar(sm,cax=bar,ticks=np.array([0,.01,.04,.16,.36,.64,1])*limits[k],label='' if stress else 'Elastic energy density (µJ/mm²)')
 close(name,foot)
footer='Maps use the material coordinates of the annulus. Colors show energy per true reference area on a common square-root scale. Centers give integrated energies.\nEnergy density is thickness-integrated. The bending fraction is bending energy divided by the sum of bending and stretching energies.'
for p,i in [(1,3),(2,4),(5,7)]:
 maps(full,[i,i],f'Energy distribution at {p} psi','Independently optimized shells on the loading path   /   40 × 200 spline spans   /   free rotation and axial travel',f'energy{p}',footer)
maps(pure,[10,10],'Energy distribution at 10° imposed twist','Independent optima   /   no pressure   /   free axial travel   /   24 × 120 spans','pure10',footer)
maps([base/'equal3_10',base/'equal5_10'],[0,0],'Energy at 10° of pressure-driven rotation','Pressure was adjusted separately to reach 10° with zero applied hub torque. Three crests required 1.035 psi and five required 1.163 psi.','equal10',footer)
maps(full,[7,7],'Membrane strain and stress at 5 psi','Independent optima   /   peak values at the center of each map   /   common limits within each column','stress','Principal engineering strain includes thickness stretch. The plane-stress von Mises result excludes bending stresses through the wall.\nStress peaks are mesh sensitive. The simulation does not include printed anisotropy, material damage or self-contact.',True)
page('Testing the spring analogy','The first three panels impose rotation at zero pressure. The last panel perturbs the pressure-driven equilibrium at fixed pressure.')
axs=layout()
for f,c in zip(pure,cols):
 a=metrics(read(f))
 for ax,k in zip(axs[:3],[6,3,5]):ax.plot(a[1:,2],a[1:,k],'o-',ms=4,c=c,lw=2)
for i,title in enumerate(['Applied torque (N mm)','Stretching energy (mJ)','Bending share (%)']):style(axs[i],title,None,'Imposed rotation (°)')
for f,c in zip(spring,cols):
 a=stiffness(f);axs[3].plot(a[:,0],a[:,1],'o-',lw=2,c=c)
style(axs[3],'Tangent torsional stiffness (N mm/rad)',(0,160))
close('spring','Stiffness is the central difference of holding torque for ±0.25° perturbations with free lift. The ±0.50° check agrees within 0.1 N mm/rad.\nAt 10° and zero pressure, five crests reduce torque from 12.83 to 9.10 N mm. Pressure-driven rotation also depends on how the surface couples to pressure.')
page('Why the optimized ranking changes','Matched designs share seed angle, fold depth, envelope coefficient, wall and initial rise. The phase progression comes from each family.')
pairs=screen();both=sorted(pairs[0].keys()&pairs[1].keys())
axs=layout()
for j,ax in enumerate(axs[:3]):
 vals=np.array([[p[k][j,2] for k in both] for p in pairs])
 lim=2+np.ceil(vals.max())
 ax.plot([0,lim],[0,lim],c=gray,ls='--',lw=1.2)
 ax.scatter(*vals,c=orange,s=22,alpha=.74,edgecolors='white',lw=.3)
 ax.set(xlim=(0,lim),ylim=(0,lim),ylabel='Five crests (°)')
 style(ax,f'{[1,2,5][j]} psi    /    90 matched pairs',None,'Three crests (°)')
ax=axs[3]
for grp,c in zip(pairs,cols):
 vals=np.array([[k[0],v[0,2]] for k,v in grp.items()])
 g=np.unique(vals[:,0]);ax.plot(g,[vals[vals[:,0]==x,1].max() for x in g],'-o',c=c,lw=2)
style(ax,'Best screened rotation at 1 psi',None,'Forming angle (°)');ax.set_ylabel('Rotation (°)')
close('selection','In all 90 matched pairs, five crests gave more rotation at 1, 2 and 5 psi. The curvature screen admitted more aggressive three-crest geometries.\nThe three-crest optimum sits at the edge of the search. The five-crest screen also included higher seed angles. No global optimum is established.')
maps(match,[2,2],'Matched geometry parameters at 1 psi','Same seed angle, envelope and amplitude   /   30 × 150 spans   /   7.93° versus 8.78°', 'matched1',footer)
maps(raw,[3,3],'Original 40° snapshots at 1 psi','Before geometric smoothing   /   0.24 mm wall   /   both original shapes rotated about 5.25°', 'raw1','The original surfaces have tight folds that cannot be directly thickened. These are idealized shell comparisons only.\nThe later design families change amplitude, phase, hub elevation and thickness. The family comparison cannot isolate bifurcation as the sole cause.')
page('What the energy balance tells us','The hub can lift freely in all these tests. Bending share is a fraction of stored elastic energy, not mechanical efficiency.',False)
def table(y,title,header,rows):
 fig.text(.062,y,title,weight='bold',size=13);ax=fig.add_axes([.055,y-.197,.89,.179]);ax.axis('off')
 t=ax.table(cellText=rows,colLabels=header,loc='center',cellLoc='center');t.auto_set_font_size(False);t.set_fontsize(10.7);t.scale(1,1.55)
 for (i,j),v in t.get_celld().items():
  v.set_edgecolor('white');v.set_facecolor('#dae7f3' if not i else ('#f2f6fa' if i%2 else '#fbf4ee'))
table(.835,'Pressure adjusted to match rotation   /   24 × 120 spans',['Target','Crests','Pressure','Axial lift','Stretch','Bend','Bending share'],[[f'{a}°',j,'%.3f psi'%v[0],'%.2f mm'%v[1],'%.3f mJ'%v[3],'%.3f mJ'%v[4],'%.1f%%'%v[5]] for a in [10,15] for j in [3,5] for v in metrics(read(base/f'equal{j}_{a}'))])
table(.597,'Equal imposed rotation without pressure   /   24 × 120 spans',['Twist','Crests','Torque','Axial lift','Stretch','Bend','Bending share'],[[f'{a}°',j,'%.2f N mm'%v[6],'%.2f mm'%v[1],'%.3f mJ'%v[3],'%.3f mJ'%v[4],'%.1f%%'%v[5]] for a in [10,15] for j,f in zip([3,5],pure) for v in [metrics(read(f))[a]]])
table(.357,'Rotation sensitivity to mesh density   /   loading',['Spans','3 at 1 psi','5 at 1 psi','3 at 2 psi','5 at 2 psi','3 at 5 psi','5 at 5 psi'],[[name]+['%.2f°'%v[v[:,0]==p,2][0] for p in [1,2,5] for v in map(load,fs)] for name,fs in [('24 × 120',spring),('30 × 150',[base/'s3_30_40_2.95',match[1]]),('40 × 200',full)]])
close('tables','The curves are quasi-static local equilibria. A jump between samples can be sensitive to pressure step, mesh and initial conditions.\nModel inputs include an assumed 20 MPa modulus, incompressible neo-Hookean membrane response and quadratic curvature energy.')
pdf.close()
