import sys,pickle,numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.backends.backend_pdf import PdfPages
sys.path.insert(0,'../folds')
exec('def fields'+Path('viz.py').read_text().split('def fields')[1].split('def colors')[0])
blue='#1166ac';red='#c04d13';ink='#18354a'
plt.rcParams.update({'font.size':11,'text.color':ink,'axes.labelcolor':ink,'axes.edgecolor':'#9caebf','xtick.color':ink,'ytick.color':ink,'pdf.fonttype':42,'axes.spines.right':False,'axes.spines.top':False})
f=plt.figure(figsize=(12,8))
f.text(.07,.94,'SpiRob   /   Reaching 25% extension at lower pressure',weight='bold',size=19)
f.text(.07,.89,'Five links, 94.78 mm at rest   •   0.72 mm diaphragms   •   Dynamic FEM, 40 psi/s in both directions, 0.16 s hold')
a=f.add_axes([.07,.47,.43,.35]);b=f.add_axes([.585,.47,.38,.35])
a.axhline(25,ls=':',color=ink);a.axvspan(15,20,color='#e6f4ed')
a.set(xlim=(0,20.2),ylim=(0,29),xlabel='Gauge pressure (psi)',ylabel='Axial extension (%)')
b.set(xlim=(0,1.48),ylim=(-2,29),xlabel='Time (s)',ylabel='Axial extension (%)')
b.axvspan(1.16,1.48,color='#e6f4ed');b.text(1.32,22,'Vented',ha='center')
for ax in (a,b):ax.set_axisbelow(True);ax.grid(color='#dfe6ef')
g=plt.figure(figsize=(12,9));g.text(.07,.944,'End of the 20 psi hold   /   Axisymmetric FEM',weight='bold',size=18)
g.text(.07,.9,'True deformation scale   •   Element peaks at integration points   •   Assumed TPU modulus 20 MPa, Poisson ratio 0.47')
pgrid=np.arange(401)/20
cols=[pgrid];labs=['gauge_psi']
for j,(name,label,col) in enumerate([('r4','R4 flat',blue),('dyn','R5 shallow',red)]):
 root=Path('r5')/name
 d=np.genfromtxt(root/'states.csv',delimiter=',',skip_header=1)
 t,p,x,e=d[:,[1,4,5,6]].T
 i=np.argmin(abs(t-.66))
 print(name,x[i],x[-1],min(x),d[i,12:14],d[:,17].min())
 for cond,style,ph,ts in [(t<=.500001,'-','load',pgrid/40),(((t>=.659999)&(t<=1.160001)),'--','unload',1.16-pgrid/40)]:
    a.plot(p[cond],e[cond],color=col,ls=style,lw=2.4 if style=='-' else 1.6,label=label if style=='-' else None)
    for val,unit in [(x,'mm'),(e,'pct')]:
        cols.append(np.interp(ts,t,val));labs.append(label[:2]+'_'+ph+'_'+unit)
 b.plot(t,e,color=col,lw=2)
 b.text(.58,e[i]+1,f'{e[i]:.1f}%',ha='center',color=col,weight='bold')
 m=pickle.load(open(root/'fem.pkl','rb'))
 u=np.memmap(root/'u.f32',dtype='f',mode='r').reshape(len(t),-1,2)[i].astype(float)
 strain,stress=fields(u,slice(None))
 T=(m.ids[:,::2]//2)[:,[0,3,1,4,2,5]]
 ax=f.add_axes([.065+j*.46,.098,.42,.245])
 ax.add_collection(PolyCollection(m.X[T,::-1],fc=col,ec='face',lw=.2))
 ax.set(xlim=(0,21),ylim=(0,19),aspect='equal')
 ax.set_title(label+'   /   First link at rest',fontsize=11,weight='bold')
 ax.set_xlabel('Axial position (mm)');ax.set_ylabel('Radius (mm)')
 for k,(val,unit,title,lim) in enumerate([(stress,'MPa','von Mises stress',8),(strain,'%','Maximum principal strain',40)]):
    y=.695-.206*(2*j+k)
    ax=g.add_axes([.07,y,.81,.14])
    pc=PolyCollection((m.X+u)[T,::-1],array=val,clim=(0,lim),cmap='viridis',ec='face',lw=.22)
    ax.add_collection(pc);ax.set(xlim=(-1,121),ylim=(-.4,19),aspect='equal',ylabel='Radius (mm)')
    ax.set_title(f'{label}   /   {title}   /   Peak {val.max():.1f} {unit}',loc='left',fontsize=11)
    g.colorbar(pc,cax=g.add_axes([.89,y,.012,.14]),label=unit)
ax.set_xlabel('Axial position (mm)')
p25=np.interp(25,cols[6],pgrid);print(p25)
a.scatter([p25],[25],s=45,fc=red,ec='white',zorder=5)
a.text(14.6,26.5,f'25% at {p25:.1f} psi',color=red,weight='bold')
a.legend(loc='lower right',frameon=False)
a.text(1,26.4,'Solid loading   /   Dashed unloading',fontsize=10)
f.text(.5,.018,'The R5 hub sits closer to the inlet. Pressure first flattens the diaphragm, then stretches it outward.',ha='center')
np.savetxt('r5/R4-R5.csv',np.array(cols).T,delimiter=',',header=','.join(labs),comments='',fmt='%.6f')
with PdfPages('r5/R5-report.pdf') as pdf:
 for q,n in [(f,'comparison'),(g,'fields')]:
    q.savefig('r5/'+n+'.png',dpi=165);q.savefig('/private/tmp/r5'+n+'.png',dpi=65);pdf.savefig(q)
