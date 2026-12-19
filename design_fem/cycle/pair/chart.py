import numpy as np,sys,pickle
sys.path.insert(0,'../folds')
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import csv
D=lambda s:np.genfromtxt('pair/'+s+'/states.csv',delimiter=',',skip_header=1)
d=D('fine');c=D('base')
t,p,x,e=d[:,[1,4,5,6]].T
assert abs(t[-1]-2.48)<1e-6 and d[:,17].min()==1
L=40.55723
i=np.argmin(abs(t-1.16))
up=t<1.000001;down=(t>=1.159999)&(t<=2.1600001)
print('peak hold',d[i],'25%',np.interp(25,e[up],p[up]),'max diff',abs(x-np.interp(t,c[:,1],c[:,5])).max())
P=np.arange(161)/4
a,b=[np.interp(z,t,x) for z in (P/40,2.16-P/40)]
with open('out/pair-comparison.csv','w') as f:
 w=csv.writer(f); w.writerow('pressure_psi FEM_inflation_mm FEM_deflation_mm measured_inflation_mm measured_deflation_mm'.split())
 for v in zip(P,a,b):w.writerow([*np.round(v,4),'',''])
blue='#1463a4';red='#c24e16';ink='#17344c'
plt.rcParams.update({'font.size':12,'text.color':ink,'axes.labelcolor':ink,'axes.edgecolor':'#9caebf','xtick.color':ink,'ytick.color':ink,'pdf.fonttype':42})
f,ax=plt.subplots(figsize=(10,6));f.subplots_adjust(left=.1,right=.89,bottom=.2,top=.8)
f.text(.1,.91,'Two-link prototype   /   Pressure vs. extension',size=19,weight='bold')
f.text(.1,.845,'Dynamic FEM   •   40.56 mm resting length   •   40 psi/s in both directions   •   0.16 s hold')
ax.set(xlim=(-.35,40.6),ylim=(-.4,18.5),xlabel='Gauge pressure (psi)',ylabel='Axial extension (mm)')
ax.set_yticks(range(0,19,2));ax.grid(color='#e3eaf1');ax.set_axisbelow(True)
ax.secondary_yaxis('right',functions=(lambda z:z*100/L,lambda z:z*L/100)).set_ylabel('Extension (% of resting length)')
ax.axhline(L/4,ls='--',color='#728798',lw=1.3)
ax.text(28,10.55,'25% extension',fontsize=11)
for mask,col,label in [(up,blue,'Inflation'),(down,red,'Deflation')]:
 ax.plot(p[mask],x[mask],lw=2.7,color=col,label=label)
 ax.scatter([10],[np.interp(.25 if col==blue else 1.91,t,x)],s=45,color=col,edgecolor='white',zorder=4)
ax.text(4,13.45,'12.85 mm',color=red)
ax.text(10.8,2.4,'3.07 mm',color=blue)
ax.annotate(f'{x[i]:.2f} mm',xy=(40,x[i]),xytext=(32,13.5),arrowprops=dict(arrowstyle='->',color=ink))
ax.legend(loc='lower right',frameon=False)
f.text(.1,.045,'At 0 psi the model continues to recoil after venting. The curves show the ramps only.',fontsize=11)
def save(f,s):
 for ext in ('png','pdf'):f.savefig('out/pair-'+s+'.'+ext,dpi=180)
 f.savefig('/private/tmp/pair-'+s+'.png',dpi=80)
save(f,'curve')
m=pickle.load(open('pair/fine/fem.pkl','rb'))
u=np.memmap('pair/fine/u.f32',dtype='f',mode='r').reshape(len(t),-1,2)[i].astype(float)
exec('def fields'+Path('viz.py').read_text().split('def fields')[1].split('def colors')[0])
strain,stress=fields(u,slice(None))
print(strain.max(),stress.max(),a[40],b[40],x[-1],x[down][-1])
f,axs=plt.subplots(2,1,figsize=(10,7.4));f.subplots_adjust(left=.09,right=.98,top=.84,bottom=.1,hspace=.38)
f.text(.09,.93,'Two-link prototype   /   End of the 40 psi hold',size=18,weight='bold')
f.text(.09,.88,'Axisymmetric half-section   •   True deformation scale   •   Element maxima at integration points')
verts=(m.X+u)[(m.ids[:,::2]//2)[:,[0,3,1,4,2,5]],::-1]
for ax,v,label,unit in zip(axs,[stress,strain],['von Mises stress','Maximum principal engineering strain'],['MPa','%']):
 pc=PolyCollection(verts,cmap='viridis',edgecolors='face',lw=.25,array=v,clim=(0,v.max()))
 ax.add_collection(pc);ax.set(xlim=(-1,59),ylim=(-.5,19),aspect='equal',ylabel='Radius (mm)')
 ax.set_title(f'{label}   /   {v.max():.1f} {unit} peak',loc='left',fontsize=12)
 f.colorbar(pc,ax=ax,pad=.02,label=unit)
axs[1].set_xlabel('Axial position (mm)')
save(f,'fields')
