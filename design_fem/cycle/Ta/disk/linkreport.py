from map3 import *
import matplotlib as mpl,matplotlib.pyplot as plt,trimesh as tm
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap,PowerNorm
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.colors import to_rgb
import zipfile
s=Path('seven');folder=s/'kit';seven=next(s.glob('v40_*'));families=full+[seven];controls=[s/('same'+str(n)) for n in [3,5,7]]
labels=['Ta3','Ta5','Ta7'];colors=['#146aaa','#cb571f','#007c72'];ink='#1a3447';gray='#456173'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':ink,'axes.labelcolor':ink,'axes.edgecolor':'#c7d6df','axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','axes.titlesize':13,'axes.titlecolor':ink,'axes.grid':True,'grid.color':'#e3eaf0','axes.axisbelow':True,'xtick.color':gray,'ytick.color':gray,'pdf.fonttype':42})
pdf=PdfPages(s/'SpiRob-Ta357.pdf')
def page(title,sub):
 global fig
 fig=plt.figure(figsize=(13,8.3));fig.text(.055,.936,title,weight='bold',size=21);fig.text(.055,.888,sub,size=11.5,color=gray)
def close(name,foot):
 fig.text(.055,.043,foot,fontsize=10.5,linespacing=1.55,color=gray)
 fig.savefig(s/(name+'.png'),dpi=143);pdf.savefig(fig,dpi=170);plt.close(fig)
page('SpiRob   /   Three independent pneumatic links','One TPU plate, left to right. Sealed face down, hose connector up. Each link is 32.75 mm wide and 29.8 mm tall.')
def scene(ax,m,c,cut):
 ax.set_axis_off();ax.view_init(16 if not cut else 28,-78);ax.set_box_aspect([33,33,30],zoom=1.35);ax.set(xlim=(-16.4,16.4),ylim=(-16.4,16.4),zlim=(0,30))
 x,y,z=m.triangles_center.T;r=np.hypot(x,y);sel=(y>0)|(z<3.4)|((r<10.68)&(z<12.92)) if cut else z>=0
 skin=(r<10.72)&(z>3.35)&(z<12.92)
 rgb=np.where(skin[:,None],to_rgb(c),to_rgb('#7896af') if cut else to_rgb(c))
 rgb=(.23+.77*rgb)*(.47+.53*np.clip(m.face_normals@[-.41,-.51,.75],0,1))[:,None]
 ax.add_collection3d(Poly3DCollection(m.triangles[sel],facecolors=rgb[sel],edgecolors='none',rasterized=True))
for i,(name,c) in enumerate(zip(labels,colors)):
 m=tm.load(s/'links'/('SpiRob-'+name+'.stl'))
 for k in range(2):scene(fig.add_axes([.024+.32*i,.501-.349*k,.308,.328],projection='3d'),m,c,k)
 fig.text(.177+.32*i,.821,name+'   •   '+str(3+i*2)+' crests',color=c,weight='bold',ha='center',size=14)
fig.text(.055,.478,'Cutaway views reveal the diaphragm, sealed central stem and common chamber profile.',color=gray,size=11)
close('link-views','All three designs use the previous hose barb, an L3-scale tapered body, six tendon guides and a small reference notch on the moving rim.\nColors identify the designs. Each link prints as a single piece. The lower views hide part of the shell for inspection.')
page('Pressure response   /   Free hub rotation','The 7-crest design has the greatest rotation at 0.25 psi. Its shallower folds limit travel at higher pressures.')
for j,group in enumerate([families,controls]):
 ax=fig.add_axes([.078+j*.487,.49,.39,.312]);ax.set_title(['Optimized diaphragm per link','Matched amplitude and rise'][j],loc='left',pad=10)
 for f,c,lab in zip(group,colors,labels):
  a=load(f);ax.plot(a[:,0],a[:,2],'-o',c=c,lw=2,ms=4,label=lab);ax.text(5.13,a[-1,2],'%.1f°'%a[-1,2],va='center',color=c,weight='bold')
 ax.set(xlim=(0,5.94),ylim=(0,24),xticks=range(6),ylabel='Rotation (°)',xlabel='Gauge pressure (psi)');ax.legend(loc='lower right',frameon=False,ncol=3,fontsize=9,columnspacing=.8,handlelength=1.45)
ax=fig.add_axes([.06,.191,.88,.184]);ax.axis('off')
rows=[]
for i,f in enumerate(families):
 a=load(f);rows.append([labels[i],['40°','20°','20°'][i],['3.30','3.30','1.95'][i],['0.65','0.65','1.00'][i],*['%.2f°'%v for v in a[[1,2,3,4,7],2]]])
tab=ax.table(cellText=rows,colLabels=['Design','Seed','Fold (mm)','Rise (mm)','0.25 psi','0.5 psi','1 psi','2 psi','5 psi'],cellLoc='center',loc='center');tab.scale(1,1.85)
for (i,j),cell in tab.get_celld().items():cell.set_edgecolor('white');cell.set_facecolor('#dbe9f3' if not i else '#f2f6fa')
close('link-curves','Left plot and table use 40 × 200 spline spans. On the right, all modes use the Ta7 envelope, 1.95 mm amplitude, 1.00 mm rise and 20° seed on 28 × 140 spans.\nThe hub can rotate and lift. The physical link shell and hose are excluded. Ta3 shows a different unloading branch. These curves show loading only.')
page('QIDI Studio   /   Check of the combined slice','Q1 Pro   •   0.4 mm nozzle   •   QIDI TPU 95A-HF   •   0.08 mm layers after a 0.20 mm first layer   •   371 layers   •   25.94 g   •   9 h 27 min')
for j,(name,c) in enumerate(zip(labels,colors)):
 p=s/'m4';v=3+j*2;sec=np.load(p/f'section{v}.npz');a=fig.add_axes([.063+j*.315,.502,.26,.303]);a.grid(False)
 a.imshow(sec['m']+sec['s']*2,aspect='equal',origin='lower',extent=[-17.5,17.5,.12,29.8],cmap=ListedColormap(['white',c,'#ebb645',ink]),vmin=0,vmax=3,interpolation='nearest')
 a.set(xticks=[-15,0,15],yticks=[0,10,20,30]);a.set_title(name,color=c)
 if j==0:a.set_ylabel('Height (mm)')
 S=np.load(p/f'b{v}.npy');a=fig.add_axes([.055+j*.315,.135,.277,.288]);a.axis('off');a.set(aspect='equal',xlim=(-17,17),ylim=(-17,17))
 for flag,color in [(1,'#ebb645'),(0,c)]:
  q=S[(S[:,7]==flag)&(abs(S[:,4]-8.36)<.001)]
  a.add_collection(LineCollection(q[:,:4].reshape(-1,2,2),colors=color,lw=q[:,6]*4.7,rasterized=True))
fig.text(.06,.454,'Center sections above, horizontal paths at Z = 8.36 mm below. Gold denotes supports in the external gap and guide openings.',color=gray)
close('link-slice','No connected leak or internal support was found in the nominal-width toolpath reconstruction. QIDI completed slicing and logged wall-direction reversals.\nClear the external support through the side gap and check all six guides. Physical sealing, support release and printed motion still require testing.')
page('Mechanical response   /   5 psi loading','Color shows membrane quantities on the reference annulus. Values in each hub give the maximum. The top row excludes through-wall bending stress.')
for i,f in enumerate(families):
 x,y,area,rho,v,r=field(f,7);rad=np.hypot(x[:,0],y[:,0]);t=np.unwrap(np.arctan2(y[0],x[0]));rr,tt=np.meshgrid(np.r_[ri,(rad[1:]+rad[:-1])/2,ro],np.r_[0,(t[1:]+t[:-1])/2,2*np.pi],indexing='ij')
 for k in range(2):
  ax=fig.add_axes([.03+.283*i,.526-.362*k,.28,.292]);ax.axis('off');ax.set_aspect('equal')
  X=v[:,:,1-k]*[1,100][k]
  pl=ax.pcolormesh(rr*np.cos(tt),rr*np.sin(tt),X,cmap='inferno',norm=PowerNorm(.5,vmin=0,vmax=[8,36][k]),rasterized=True)
  ax.text(0,0,'%.2f'%X.max(),ha='center',va='center',size=11,weight='bold')
  if not k:ax.set_title(labels[i],color=colors[i])
  if i==2:fig.colorbar(pl,cax=fig.add_axes([.89,.55-.362*k,.012,.24]),label=['von Mises stress (MPa)','Max principal strain (%)'][k])
close('link-fields','Incompressible neo-Hookean membrane, assumed E = 20 MPa, quadratic bending. These are local equilibria. Peak values are mesh-sensitive.\nThe shell model omits self-contact, damage, print anisotropy, viscoelasticity and the fixture. The applied pressures are simulation inputs only.')
pdf.close()
