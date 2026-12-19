import sys,pickle,numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
sys.path.insert(0,'../folds')
D=lambda name: np.genfromtxt('five/'+name+'/states.csv',delimiter=',',skip_header=1)
d=D('fine');w=D('wide')
t,p,x,e=d[:,[1,4,5,6]].T
assert abs(t[-1]-2.48)<1e-6 and d[:,17].min()==1
s=np.loadtxt('five/equilibrium.csv',delimiter=',',skiprows=1)[:120,:2]
a=np.linspace(0,40,161)
np.savetxt('five/R4-results.csv',np.c_[a,np.interp(a/40,t,x),np.interp(2.16-a/40,t,x),np.interp(a,*s.T)],delimiter=',',header='pressure_psi,inflating_mm,deflating_mm,equilibrium_mm',comments='',fmt='%.5f')
i=np.argmin(abs(t-1.16))
print('peak',d[i,:18],'end',x[-1],'max ramp error',abs(x-np.interp(t,w[:,1],w[:,5]))[t<=2.16].max())
print('inflation',np.interp(np.array([2,5,10,20,30,40])/40,t,x))
m=pickle.load(open('five/fine/fem.pkl','rb'))
u=np.memmap('five/fine/u.f32',dtype='f',mode='r').reshape(len(t),-1,2)[i].astype(float)
exec('def fields'+Path('viz.py').read_text().split('def fields')[1].split('def colors')[0])
strain,stress=fields(u,slice(None))
blue='#1463a4';red='#c24e16';ink='#17344c'
plt.rcParams.update({'font.size':11,'text.color':ink,'axes.labelcolor':ink,'axes.edgecolor':'#9caebf','xtick.color':ink,'ytick.color':ink,'pdf.fonttype':42})
f=plt.figure(figsize=(12,9))
f.text(.07,.94,'SpiRob R4   /   Five-link pressure cycle',size=20,weight='bold')
f.text(.07,.899,'Links 1–5   •   94.78 mm unloaded   •   0.72 mm flat diaphragms   •   40 psi/s ramps and 0.16 s hold')
ax=f.add_axes([.07,.566,.405,.28]);b=f.add_axes([.565,.566,.396,.28])
for panel in [ax,b]:panel.grid(color='#e3eaf1');panel.set_axisbelow(True)
ax.plot(p[t<=1.00001],x[t<=1.00001],color=blue,lw=3,label='Inflation')
down=(t>=1.15999)&(t<=2.16001)
ax.plot(p[down],x[down],color=red,ls='--',lw=1.7,label='Deflation')
ax.plot(*s[::7].T,'o',ms=4,mfc='white',mec=ink,label='Static')
ax.set(xlim=(-.3,41),ylim=(-1,28),xlabel='Gauge pressure (psi)',ylabel='Extension (mm)')
ax.legend(frameon=False,loc='lower right')
b.plot(t,x,color=blue);b.axvspan(2.16,2.48,color='#cdebe6',alpha=.8);b.text(2.32,17,'Vented',rotation=90,ha='center')
b.set(xlim=(0,2.48),ylim=(-2,28),xlabel='Time (s)',ylabel='Extension (mm)')
b.text(1.08,19.5,f'{x[i]:.1f} mm',ha='center',weight='bold')
verts=(m.X+u)[(m.ids[:,::2]//2)[:,[0,3,1,4,2,5]],::-1]
for y,v,title,unit in [(.294,stress,'von Mises stress','MPa'),(.075,strain,'Maximum principal strain','%')]:
 ax=f.add_axes([.07,y,.815,.152])
 pc=PolyCollection(verts,cmap='viridis',edgecolors='face',lw=.25,array=v,clim=(0,v.max()))
 ax.add_collection(pc);ax.set(xlim=(-1,122),ylim=(-.5,19),aspect='equal',ylabel='Radius (mm)')
 ax.set_title(f'{title} at 40 psi   /   Peak {v.max():.1f} {unit}',loc='left',size=12)
 f.colorbar(pc,cax=f.add_axes([.896,y,.012,.152]),label=unit)
ax.set_xlabel('Axial position (mm)')
for ext in ['png','pdf']:f.savefig('five/R4-cycle.'+ext,dpi=165)
f.savefig('/private/tmp/r4.png',dpi=75)
