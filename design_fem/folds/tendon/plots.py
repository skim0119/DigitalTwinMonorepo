import numpy as np, csv
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
from matplotlib.colors import Normalize
from matplotlib.tri import Triangulation
ink='#172e49';muted='#4a6076';blue='#12649f';warm='#c64f1b';teal='#087e73';cols=[blue,teal,warm]
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':11.5,'text.color':ink,'xtick.color':muted,'ytick.color':muted,'axes.labelcolor':ink,'axes.titleweight':'bold','axes.titlepad':12,'axes.titlesize':14,'axes.edgecolor':'#bdcbd7','axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'axes.axisbelow':True,'grid.color':'#e5eaf1','legend.frameon':False,'legend.fontsize':10.5,'lines.linewidth':2.25,'savefig.dpi':175,'pdf.fonttype':42})
P=[0,23.445707,40]
def tit(fig,title,sub):
 fig.text(.066,.944,title,fontsize=23,weight='bold')
 fig.text(.067,.902,sub,fontsize=12.3,color=muted)
def save(f,name):
 f.savefig(name+'.png');f.savefig(name+'.pdf')
 f.savefig(name+'-preview.png',dpi=85)
 plt.close(f)
def text(f,y,msg):f.text(.067,y,msg,color=muted,fontsize=10.5)
fig,axs=plt.subplots(2,2,figsize=(14,10))
fig.subplots_adjust(left=.083,right=.964,top=.819,bottom=.135,wspace=.245,hspace=.54)
tit(fig,'SpiRob   /   Pulling a tendon also shortens the arm','20 bodies, 16 inverted cones   ·   268.3 mm reference length   ·   One tendon pulled, five held at 0.10 kgf each')
A,B,C,D=axs.ravel()
a=np.genfromtxt('tendon-sweep.csv',delimiter=',',skip_header=1)
dm=np.genfromtxt('damage.csv',delimiter=',',skip_header=1)
for pressure,c in zip(P,cols):
 d=a[(a[:,0]==pressure)&(a[:,2]==.1)]
 lab=('%g'%round(pressure,2))+' psi'
 k=d[:,1]<=.2
 A.plot(d[k,1],d[k,6],'.-',c=c,label=lab,ms=8)
 C.plot(d[:,1],d[:,12],'.-',c=c,label=lab,ms=6)
 v=dm[(dm[:,0]==pressure)&(dm[:,1]>=.1)&(dm[:,1]<=.15)]
 D.plot(v[:,1],v[:,11]*100,'.-',c=c,ms=9)
 D.plot(v[:,1],v[:,21]*100,'--',c=c,lw=1.9)
A.set_title('A    Bending before guide closure',loc='left')
A.set(xlabel='Selected tension (kgf)',ylabel='Cumulative turn (°)',xticks=np.arange(.1,.201,.02),ylim=(-5,281))
A.legend(loc='upper left')
i=np.loadtxt('compensation.csv',delimiter=',',skiprows=1)
B.plot(i[:,0]/(9.80665*6),i[:,1],'o-',color=teal,ms=6)
B.axhline(40,ls='--',lw=1.3,c=warm)
B.text(.002,40.55,'40 psi study ceiling',color=warm,fontsize=10.5)
B.set_title('B    Pressure to reach 25% straight extension',loc='left')
B.set(xlabel='Equal preload per tendon (kgf)',ylabel='Pressure (psi)',ylim=(21,42.4),xlim=(-.003,.104))
B.text(.001,24.95,'23.45',weight='bold',color=teal)
B.text(.097,35.52,'38.35',weight='bold',ha='right',color=teal)
C.set_title('C    Contact dominates the high-load sweep',loc='left')
C.set(xlabel='Selected tension (kgf)',ylabel='Closed guide spans (of 36)',xticks=range(5),ylim=(-.6,29))
C.legend(loc='lower right',ncol=3,columnspacing=1.1,handlelength=1.4)
D.set_title('D    Local tensile strain by region',loc='left')
D.set(xlabel='Selected tension (kgf)',ylabel='Peak principal strain (%)',ylim=(0,56))
D.legend(handles=[Line2D([0],[0],c=ink,label='Air-side wall'),Line2D([0],[0],ls='--',c=ink,label='Joint necks')],loc='center left',bbox_to_anchor=(.0,.758),ncol=2,handlelength=1.5,columnspacing=1)
D.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
text(fig,.052,'A, C and D share the same pressure colors. B uses an axisymmetric end-load approximation. Closed spans are geometric constraints.')
text(fig,.028,'The simulation assumes frictionless guides and uncalibrated 95A TPU. Strain estimates do not establish yield, fatigue life or a pressure rating.')
save(fig,'Study')
fig,ax=plt.subplots(2,2,figsize=(14,10),gridspec_kw={'height_ratios':[1.3,.85]})
fig.subplots_adjust(left=.078,right=.955,top=.817,bottom=.137,wspace=.25,hspace=.61)
tit(fig,'Where to inspect the printed pressure wall','Selected tension 0.15 kgf   ·   Other five tendons 0.10 kgf each   ·   Reference sections in mm, with strain projected onto the undeformed mesh')
A,B,C,D=ax.ravel()
a=np.load('C0.npz');X=a['X'];t=a['t'];wet=X[a['seq']]
mov=np.load('wetmoves.npz');q=mov['q'];p=mov['p'];R=np.linalg.norm(q[:,:2],axis=1)
for panel,pr,bounds,title in [(A,40,(47,57.5,3,12.3),'A    Body 3 fold at 40 psi'),(B,23.445707,(250.8,255.2,.4,4.3),'B    Joint 18–19 at 23.45 psi')]:
 data=np.load('field%g-0.15.npz'%pr);v=data['field'].max(0)*100
 x0,x1,r0,r1=bounds
 panel.grid(False)
 f=panel.tripcolor(X[:,1],X[:,0],t,facecolors=v,cmap='magma',norm=Normalize(0,50),edgecolors='face',lw=.18,rasterized=True)
 panel.plot(wet[:,1],wet[:,0],lw=1.2,color='#2b83bd')
 panel.set_title(title,loc='left')
 panel.set(xlim=(x0,x1),ylim=(r0,r1),xlabel='Axial position (mm)',ylabel='Radius (mm)')
 panel.set_aspect('equal',adjustable='box')
 # Feature midpoints on the meridian
 for code,marker,colour in [(1,'o','#19a791'),(2,'+','#296dad')]:
  take=(p[:,5]==code)&(q[:,2]>x0)&(q[:,2]<x1)&(R>r0)&(R<r1)
  panel.scatter(q[take,2],R[take],s=18,marker=marker,c=colour,linewidths=.9,alpha=.85)
 if panel==A:
  panel.annotate('48.9%',xy=(53.49,9.59),xytext=(48.3,10.9),bbox=dict(facecolor='white',edgecolor='white',pad=2),fontsize=13,color=ink,weight='bold',arrowprops=dict(arrowstyle='->',color=ink,lw=1.5))
 else:
  panel.annotate('24.4%',xy=(252.96,1.51),xytext=(252.4,3.65),fontsize=13,color=ink,weight='bold',arrowprops=dict(arrowstyle='->',color=ink,lw=1.5))
cb=fig.colorbar(f,cax=fig.add_axes([.472,.513,.014,.291]))
cb.set_label('Principal strain (%)',labelpad=6)
C.set_title('C    Bridge moves near the air channel',loc='left')
D.set_title('D    Nominal material around the air path',loc='left')
rows=list(csv.DictReader(open('leak-screen.csv')))
ids=np.arange(1,20)
lengths=[max([float(r['chord_mm']) for r in rows if int(r['body'])==i and r['toolpath']=='bridge'],default=0) for i in ids]
C.bar(ids,lengths,color=[warm if i==3 else teal for i in ids],width=.74)
C.set(xlabel='Body number from base',ylabel='Longest chord (mm)',xticks=ids[::2],ylim=(0,7.2),xlim=(.2,19.8))
C.text(3,6.36,'6.04',ha='center',fontsize=10.5,weight='bold',color=warm)
g=np.loadtxt('geometry.csv',delimiter=',',skiprows=1)
D.plot(g[:,0],g[:,1],'o-',ms=4,c=blue,label='Neck before body')
active=np.isin(g[:,0],[*range(1,14),15,17,19])
D.plot(g[active,0],g[active,2],'o-',ms=4,c=warm,label='Tendon to chamber')
D.set(xlabel='Body number from base',ylabel='Radial wall (mm)',xticks=ids[::2],ylim=(.35,2.45))
D.legend(loc='upper right')
text(fig,.058,'A and B show the greater strain of two meridians. Blue line = air boundary. Green circles = bridges. Blue crosses = overhang walls.')
text(fig,.032,'Toolpath midpoints within 0.45 mm of the boundary are projected from all azimuths. Local strain and toolpaths identify inspection sites only.')
save(fig,'Walls')
