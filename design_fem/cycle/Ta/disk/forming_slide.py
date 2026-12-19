from disk import *
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle
from pathlib import Path
from scipy.interpolate import PchipInterpolator
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'svg.fonttype':'none','font.size':14})
ink='#182f46';muted='#485e72';blue='#136ab0';red='#c34c16';green='#007967'
fig=plt.figure(figsize=(16,9));ax=fig.add_axes([.081,.18,.883,.668])
fig.text(.045,.932,'Twisting a flat annulus produces three crests, then five',size=28,weight='bold',color=ink)
fig.text(.046,.881,'SpiRob diaphragm forming   •   Nonlinear shell FEM   •   0.24 mm wall   •   Outer rim fixed   •   No pressure',size=15,color=muted)
ax.set(xlim=(0,57),ylim=(0,108),xticks=np.arange(0,56,5),yticks=np.arange(0,101,20))
ax.set_xlabel('Imposed hub rotation (°)',size=17,labelpad=10,color=ink);ax.set_ylabel('Forming torque (N·mm)',size=17,labelpad=11,color=ink)
ax.tick_params(colors=muted,length=0,pad=9);ax.spines[['top','right']].set_visible(False)
for sp in ax.spines.values():sp.set_color('#aabac9')
ax.grid(axis='y',color='#e0e6ec');ax.set_axisbelow(True)
a=np.loadtxt('twist/thin.csv',delimiter=',',skiprows=1);a=a[(a[:,0]==30)&(a[:,1]<=39)]
d=np.loadtxt('transient/d.csv',delimiter=',',skiprows=1)
b=np.array([list(map(float,l.split()[1:])) for l in open('opt/form.log') if l.startswith('torque ')]);b=b[b[:,0].argsort()]
def curve(x,y,c,ls='-',lw=3.6):
 t=np.linspace(x[0],x[-1],401);ax.plot(t,PchipInterpolator(x,y)(t),color=c,lw=lw,ls=ls,solid_capstyle='round')
crit=3.3115;tc=a[0,2]*crit/2
curve([0,2,crit],[0,a[0,2],tc],ink)
curve(np.r_[crit,a[1:,1],40],np.r_[tc,a[1:,2],d[270,2]],blue)
curve(*b[b[:,0]<=40].T,red,'--',2.5);curve(*b[(b[:,0]>=40)&(b[:,0]<=55)].T,red)
ax.plot([40,40],[d[270,2],b[b[:,0]==40,1][0]],c=ink,lw=2.7)
def label(x,y,s,c=ink,sz=15,ha='left',bold=True):
 ax.text(x,y,s,color=c,fontsize=sz,ha=ha,va='center',weight='bold' if bold else 'normal')
def connect(x,y,u,v,c):
 ax.plot([x,u],[y,v],color=c,lw=1.55)
def marker(x,y,c,sz=118):
 ax.scatter(x,y,s=sz,facecolors=c,edgecolors='white',linewidths=1.6,zorder=8,clip_on=False)
marker(crit,tc,ink,80);connect(crit,tc,3.31,22,ink)
label(3.31,26,'3.31°',ink,14,'center');label(3.31,32,'First buckle',ink,14,'center')
label(5,3.9,'Flat',ink,14);connect(1.5,3.9,4.65,3.9,ink)
label(11.7,48,'Three crests',blue,17,'center');connect(12,44.4,14,32,blue)
label(50,80,'Five crests',red,17,'center');connect(49,83,48,88.7,red)
marker(40,d[270,2],blue,105);marker(40,77.01,red,78)
connect(40,80.17,36.9,96,blue);label(36.4,99,'Ta3   •   40°',blue,17,'right')
label(36.4,93.4,'Just before crest splitting',muted,13,'right',False)
connect(40,77,42,61,ink);label(42.3,60,'3 → 5 at fixed rotation',ink,14)
label(42.3,54.5,'80.2 → 77.0 N·mm',muted,13,'left',False)
marker(20,42.63,red,135);connect(20,42.63,23.5,25,red)
label(23.9,24,'Ta5   •   20°',red,17)
label(23.9,18.5,'Five-crest branch traced back',muted,13,'left',False)
ax.annotate('',xy=(28,57.15),xytext=(30,60.5),arrowprops=dict(arrowstyle='-|>',color=red,mutation_scale=18,lw=2))
cmap=LinearSegmentedColormap.from_list('height',['#124d85','#65a9d2','#f4f7fa','#f9b080','#ae391b'])
def disc(x,y,Q,rad=.061):
 cx,cy=fig.transFigure.inverted().transform(ax.transData.transform([x,y]))
 a=fig.add_axes([cx-rad*9/16,cy-rad,2*rad*9/16,2*rad]);a.set(aspect='equal',xlim=(-11,11),ylim=(-11,11));a.axis('off')
 rr=np.linspace(ri,ro,146);tt=np.linspace(0,2*np.pi,721)
 R,T=basis(Q.shape[0]-3,Q.shape[1],rr,tt);X,Y,Z=[R[0]@v@T[0].T for v in Q.transpose(2,0,1)]
 a.pcolormesh(X,Y,Z[:-1,:-1],cmap=cmap,vmin=-abs(Z).max(),vmax=abs(Z).max(),shading='flat',rasterized=True)
 a.add_patch(Circle((0,0),ri,fc=ink));a.add_patch(Circle((0,0),ro,fc='none',ec='#adbdca',lw=.7))
disc(24.1,92,np.memmap('transient/d.bin',dtype='f',mode='r').reshape(-1,33,150,3)[270])
disc(19.8,21.5,np.load('opt/a_20.npz')['Q'])
disc(41.2,20,np.load('seven/a_20.npz')['Q'])
label(44.6,23,'Ta7   •   20°',green,16);label(44.6,17,'Seeded separately',green,13,'left',False)
fig.text(.046,.036,'Markers identify the source shapes before smoothing and thickness changes. Color shows relative height within each annulus.',color=muted,fontsize=13)
for ext in ['png','pdf','svg']:fig.savefig('SpiRob-forming.'+ext,dpi=190)
