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
pdf=PdfPages(s/'Ta357.pdf')
def page(title,sub):
 global fig
 fig=plt.figure(figsize=(13,8.3));fig.text(.055,.936,title,weight='bold',size=21);fig.text(.055,.888,sub,size=11.5,color=gray)
def close(name,foot):
 fig.text(.055,.043,foot,fontsize=10.5,linespacing=1.55,color=gray)
 fig.savefig(s/(name+'.png'),dpi=143);pdf.savefig(fig,dpi=170);plt.close(fig)
def render(ax,m,col):
 ax.set_axis_off();ax.view_init(36,-66);ax.set_box_aspect([25,25,8],zoom=1.42);ax.set(xlim=(-12.6,12.6),ylim=(-12.6,12.6),zlim=(0,8))
 r=np.linalg.norm(m.triangles_center[:,:2],axis=1)
 rgb=np.where(((r<10.698)&(r>2.651))[:,None],to_rgb(col),to_rgb('#768ca2'))
 rgb=(.18+.82*rgb)*(.42+.58*np.clip(m.face_normals@[-.35,-.52,.78],0,1))[:,None]
 ax.add_collection3d(Poly3DCollection(m.triangles,facecolors=rgb,edgecolors='none',rasterized=True))
page('Three single-piece diaphragms   /   Ta3, Ta5 and Ta7','All three have a 25 mm clamping diameter. The flexible annulus spans radii 2.65–10.70 mm and has a nominal 0.32 mm wall.')
for i,(lab,c) in enumerate(zip(labels,colors)):
 ax=fig.add_axes([.025+i*.32,.505,.304,.33],projection='3d');render(ax,tm.load(folder/(lab+'.stl')),c)
 fig.text(.177+.32*i,.821,lab+'   /   '+['3.30 mm','3.30 mm','1.95 mm'][i]+' amplitude',ha='center',weight='bold',color=c,size=13)
for j,group in enumerate([families,controls]):
 ax=fig.add_axes([.079+j*.488,.185,.39,.285]);ax.set_title(['Individually optimized coupons','Same Ta7 envelope and wall'][j],loc='left',pad=8)
 for f,c,lab in zip(group,colors,labels):
  a=load(f);ax.plot(a[:,0],a[:,2],'-o',c=c,lw=2,ms=4,label=lab);ax.text(5.15,a[-1,2],'%.1f°'%a[-1,2],va='center',color=c,weight='bold')
 ax.set(xlim=(0,5.93),ylim=(0,24),xticks=range(6),ylabel='Free rotation (°)',xlabel='Gauge pressure (psi)');ax.legend(loc='lower right',frameon=False,ncol=3,fontsize=9,columnspacing=.8,handlelength=1.45)
close('three','The left plot shows the three files on the plate, on 40 × 200 spline spans. The right is a numerical control on 28 × 140 spans, with 1.95 mm amplitude,\n1.00 mm rise and a 20° seed for each crest count. These controls retain each mode’s angular phase and are not the three printed geometries.')
page('QIDI Studio   /   Combined plate','Q1 Pro   •   0.4 mm nozzle   •   QIDI TPU 95A-HF   •   0.08 mm layers after a 0.20 mm first layer   •   4.56 g   •   2 h 14 min')
for j,(name,c) in enumerate(zip(labels,colors)):
 p=s/'plate'/name.lower().replace('ta','t');S=np.load(p/'path.npz')['S'];a=fig.add_axes([.038+j*.32,.454,.284,.35]);a.axis('off');a.set(aspect='equal',xlim=(-13,13),ylim=(-13,13))
 for flag,color in [(1,'#e8b85f'),(0,c)]:
  q=S[(S[:,7]==flag)&(abs(S[:,4]-2.28)<.001)]
  a.add_collection(LineCollection(q[:,:4].reshape(-1,2,2),colors=color,lw=q[:,6]*6.7,rasterized=True))
 a.set_title(name+'   /   '+str(len(np.unique(S[S[:,7]==0,4])))+' layers',color=c)
 sec=np.load(p/'section.npz');a=fig.add_axes([.06+j*.32,.222,.246,.148]);a.grid(False)
 a.imshow(sec['m']+sec['sup']*2,aspect='auto',origin='lower',extent=[-11.5,11.5,.12,7.8],cmap=ListedColormap(['white',c,'#e8b85f',ink]),vmin=0,vmax=3,interpolation='nearest')
 a.set(xticks=[-10,-5,0,5,10],xlabel='Across center (mm)',yticks=[0,2,4,6,8])
 if not j:a.set_ylabel('Height (mm)')
fig.text(.058,.407,'Top views at Z = 2.28 mm   /   Gold shows support material. The sections below cut through the center of each coupon.',size=11,color=gray)
close('slice','The combined slice passed the nominal and 95% width continuity screens at 0.025 mm XY sampling. QIDI reported nine wall-direction reversals.\nSupports are accessible from below. Thin TPU folds can tear during removal. No physical test of the seal, supports or pressure capacity has been performed.')
page('Fixture assembly   /   One coupon at a time','The optional rigid fixture uses the earlier hose connector. The retainer contacts the outer rim and leaves the hub free to rise and turn.')
ax=fig.add_axes([.04,.175,.54,.65],projection='3d');ax.set_axis_off();ax.computed_zorder=False;ax.view_init(18,-57);ax.set_box_aspect([40,40,49],zoom=1.14);ax.set(xlim=(-20,20),ylim=(-20,20),zlim=(-17,32))
for f,he,col in [(s/'fixture/Port.stl',0,'#647f98'),(folder/'Ta5.stl',8,colors[1]),(s/'fixture/Retainer.stl',24,'#6d8ba0')]:
 m=tm.load(f)
 if he==0:m.apply_transform(tm.transformations.rotation_matrix(np.pi,[1,0,0]))
 m.apply_translation([0,0,he]);rgb=(.15+.85*np.array(to_rgb(col)))*(.45+.55*np.clip(m.face_normals@[-.35,-.52,.78],0,1))[:,None]
 ax.add_collection3d(Poly3DCollection(m.triangles,facecolors=rgb,edgecolors='none',rasterized=True))
for y,title,body in [(.76,'1    Retainer','40 mm OD, 21.86 mm opening.\nThe flat ring bears on the top rim.'),(.55,'2    Selected coupon','Center the 25 mm rim over the port.\nThe projecting hub faces the retainer.\nMark the hub and rim for optical tracking.'),(.32,'3    Port plate','Place the flat underside against the plate.\nThe hose barb points away from the coupon.\nFour Ø3.4 mm holes on a 32 mm bolt circle\naccept M3 hardware.')]:
 fig.text(.60,y,title,weight='bold',size=14);fig.text(.60,y-.035,body,va='top',linespacing=1.5)
close('fixture','Exploded view with Ta5. The separate fixture files are intended for rigid material. They are excluded from the TPU plate. The rim heights differ by design.\nThe CAD includes clearance for the underside of the moving hub. The assembly is a test concept with no certified pressure rating.')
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
close('fields','Incompressible neo-Hookean membrane, assumed E = 20 MPa, quadratic bending. These are local equilibria. Peak values are mesh-sensitive.\nThe shell model omits self-contact, damage, print anisotropy, viscoelasticity and the fixture. The applied pressures are simulation inputs only.')
pdf.close()
