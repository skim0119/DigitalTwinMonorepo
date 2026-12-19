import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
out=Path(__file__).resolve().parent
t,p,x,e=np.loadtxt(out.parent/'stressrun/states.csv',delimiter=',',skiprows=1,usecols=(1,4,5,6)).T
up=t<=1.000001
down=(t>=1.159999)&(t<=2.160001)
i=np.where(up&(e>=25))[0][0]
pt=np.interp(25,e[i-1:i+1],p[i-1:i+1])
print(pt)
plt.rcParams.update({'font.size':12,'text.color':'#18334b','axes.labelcolor':'#18334b','axes.edgecolor':'#9caebf','xtick.color':'#314c64','ytick.color':'#314c64','pdf.fonttype':42})
f,a=plt.subplots(figsize=(10,5.7))
f.subplots_adjust(top=.8,right=.88,left=.1,bottom=.15)
f.text(.1,.91,'SpiRob R3   /   Pressure vs. extension',fontsize=19,weight='bold')
f.text(.1,.845,'Dynamic FEM   •   20 bodies, 16 active   •   Rest length 268.3 mm   •   40 psi/s ramp, 0.16 s hold')
a.set(xlim=(0,41),ylim=(0,85),xlabel='Pressure (psi)',ylabel='Axial extension (mm)')
a.grid(color='#e4ebf1');a.set_axisbelow(True)
b=a.secondary_yaxis('right',functions=(lambda v:v/2.6829943,lambda v:v*2.6829943))
b.set_ylabel('Extension (% of rest length)')
a.axhline(67.07486,ls='--',lw=1.4,color='#526573')
a.text(1,68.7,'25% target',fontsize=11)
for sel,c,label in [(up,'#1266aa','Inflation'),(down,'#c35019','Deflation')]:
 a.plot(p[sel],x[sel],color=c,lw=2.6,label=label)
a.scatter([pt,40],[67.075,80.66],s=48,c='#1266aa',edgecolors='white',zorder=5)
a.annotate(f'{pt:.1f} psi',(pt,67.075),(26,54),arrowprops=dict(arrowstyle='->',color='#526573'))
a.text(39.6,72,'80.7 mm',ha='right')
a.legend(frameon=False,loc='upper left',ncol=2)
for ext in ['png','pdf']:f.savefig(out/('R3-pressure-extension.'+ext),dpi=180)
f.savefig('/private/tmp/pxr3.png',dpi=80)
