import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.backends.backend_pdf import PdfPages
base=Path('five')
P=np.linspace(0,40,4001)
allc=[];cols=[P];labels=['pressure_psi']
for folder,name,L in [('pair','R3',40.55723),('five','R4',94.77982)]:
 d=np.genfromtxt(folder+'/fine/states.csv',delimiter=',',skip_header=1)
 t,p,x,e=d[:,[1,4,5,6]].T
 assert np.allclose(p,np.clip(np.minimum(40*t,40*(2.16-t)),0,40)) and np.allclose(e,100*x/L) and d[:,17].min()==1
 def ramp(z):return np.array([np.interp(P/40,t,z),np.interp(2.16-P/40,t,z)])
 a=ramp(e);b=ramp(d[:,18:20].sum(axis=1)*100/((20.50598-1.40337)+(40.55723-22.43297)))
 allc.append((a,b,t,e))
 for arr,l in [(ramp(x),'mm'),(a,'pct'),(b,'bodies12_pct')]:
    cols.extend(arr);labels.extend([name+'_'+ph+'_'+l for ph in ['load','unload']])
 for z in (a,b):
    g=abs(z[0]-z[1]);print(name, 'gap mean',np.trapezoid(g,P)/40,'max',g.max(),P[g.argmax()],'25%',P[np.argmax(z[0]>=25)],'5,10,15,20,40',z[:,[500,1000,1500,2000,4000]].round(3))
 print('vent',np.interp(2.16,t,e),e[-1])
np.savetxt(base/'R3-R4-ramps.csv',np.array(cols).T[::5],delimiter=',',header=','.join(labels),comments='',fmt='%.6f')
ink='#18334b';blue='#1266aa';orange='#c54b10';colors=['#74419a','#007b72']
plt.rcParams.update({'font.size':11,'text.color':ink,'axes.labelcolor':ink,'axes.edgecolor':'#9caebf','xtick.color':ink,'ytick.color':ink,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(2,2,figsize=(12,8.4));fig.subplots_adjust(top=.845,bottom=.128,left=.075,right=.975,wspace=.19,hspace=.47)
fig.text(.075,.94,'SpiRob   /   Pressure and axial stretch',fontsize=20,weight='bold')
fig.text(.075,.895,'Dynamic FEM    •    0 to 40 psi and back at 40 psi/s    •    0.16 s peak hold    •    Stretch shown as 100 × ΔL / L₀')
for k,((a,b,t,e),title) in enumerate(zip(allc,['R3   /   2 inverted diaphragms, 40.56 mm','R4   /   5 flat diaphragms, 94.78 mm'])):
 q=ax[0,k]
 q.set_title(title,loc='left',fontsize=13,weight='bold',pad=9)
 q.fill_between(P,*a,color='#a1b5c8',alpha=.32)
 q.plot(P,a[0],c=blue,lw=2.7,label='Loading')
 q.plot(P,a[1],c=orange,lw=2,ls='--',label='Unloading')
 q.legend(loc='lower right',frameon=False)
 q.set(ylim=(0,45),ylabel='Extension (%)')
 q.axhline(25,color='#667987',ls=':',lw=1.2)
 q.text(1,26.3,'25% target',fontsize=10)
 q.scatter([10,10],a[:,1000],c=[blue,orange],s=30,zorder=4)
 q=ax[1,0];q.plot(P,b[0],color=colors[k],lw=2.4,label=['R3','R4'][k])
 q.plot(P,b[1],color=colors[k],lw=1.7,ls='--')
 q=ax[1,1];q.plot(P,abs(a[1]-a[0]),color=colors[k],lw=2.3,label=['R3','R4'][k])
ax[1,0].set_title('Same two body sections in both models',loc='left',fontsize=13,weight='bold',pad=9)
ax[1,0].set(ylim=(0,48),ylabel='Body extension (%)')
ax[1,1].set_title('Whole prototype   /   Loading–unloading gap',loc='left',fontsize=13,weight='bold',pad=9)
ax[1,1].set(ylim=(-.6,30),ylabel='Absolute gap (percentage points)')
for q in ax[1]:q.legend(loc='center right',frameon=False)
for q in ax.flat:
 q.set(xlabel='Gauge pressure (psi)',xlim=(0,40));q.grid(color='#e2ebf2');q.set_axisbelow(True)
fig.text(.075,.044,'Solid lines show loading and dashed lines show unloading in the stretch plots. Body sections exclude joints. The ramps end before recoil settles.',size=10)
fig.savefig(base/'R3-R4-comparison.png',dpi=170)
fig.savefig('/private/tmp/compareR.png',dpi=78)
with PdfPages(base/'R3-R4-comparison.pdf') as pdf:
 pdf.savefig(fig)
 for path in ['out/pair-fields.png','five/R4-cycle.png']:
    f=plt.figure(figsize=(12,9));q=f.add_axes([0,0,1,.91]);q.imshow(plt.imread(path));q.axis('off')
    f.text(.05,.945,'R3   /   Previous prototype' if path.startswith('out') else 'R4   /   Revised prototype',fontsize=16,weight='bold')
    pdf.savefig(f,dpi=170)
