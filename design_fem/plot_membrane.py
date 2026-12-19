"""Plot monotone equilibrium paths and write five-link estimates."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from membrane import HUB, RIM, OUT, profile

colors = ['#717e91','#2454a2','#00856c','#c06426']
styles = ['--','-','-','-.']
names = ['Flat','R5','Trough','T16']
labels = ['Flat','R5 slope','1.5 mm groove','1.6 mm groove']
plt.rcParams.update({'font.size':11,'text.color':'#152942','axes.labelcolor':'#152942',
                     'axes.spines.top':False,'axes.spines.right':False})
fig = plt.figure(figsize=(12,6.6))
a = fig.add_axes([.075,.15,.51,.66])
b = fig.add_axes([.67,.55,.30,.26])
c = fig.add_axes([.67,.15,.30,.24])
fig.text(.075,.92,'One inward groove reduces pressure at longer strokes',size=20,weight='bold')
fig.text(.075,.864,'Axisymmetric FEM   /   0.72 mm wall   /   Rigid hub and rim   /   Five identical middle links in series',size=12)
grid = np.linspace(0,20,201)
cols = [grid]
for name,color,style,label in zip(names,colors,styles,labels):
    x,p,_ = np.loadtxt(OUT/f'{name}-80-5.csv',delimiter=',',skiprows=1).T
    assert np.all(np.diff(p)>0) and p[-1]>=20
    cols.append(5*np.interp(grid,p,x))
    for ax in (a,b):
        ax.plot(p,5*x,color=color,ls=style,lw=2.5,label=label)
    s = np.linspace(0,1,201)
    c.plot(HUB+(RIM-HUB)*s,profile(name,s)[0],color=color,ls=style,lw=2.4)
for ax in (a,b,c):
    ax.grid(color='#e1e6ed')
    ax.spines[['left','bottom']].set_color('#aab8c8')
a.set(xlim=(0,20),ylim=(0,30),xticks=range(0,21,2),xlabel='Gauge pressure (psi)',ylabel='Estimated five-link extension (mm)')
a.legend(loc='lower right',framealpha=1)
target = [np.interp(20,cols[i],grid) for i in (3,2)]
a.scatter(target,[20,20],color=colors[1:3][::-1],s=45,zorder=4)
a.plot(target,[20,20],ls=':',color='#46576b')
a.text(9,20.7,'20 mm target',size=10)
b.set(xlim=(0,5),ylim=(0,23),xlabel='Gauge pressure (psi)',ylabel='Extension (mm)')
b.set_title('Low-pressure response',loc='left',weight='bold')
c.set(xlim=(HUB,RIM),ylim=(-2.5,.4),xlabel='Radius from axis (mm)',ylabel='Height (mm)')
c.set_title('Unloaded membrane centerline',loc='left',weight='bold')
fig.savefig(OUT/'pressure.png',dpi=175)
np.savetxt(OUT/'five_links.csv',np.array(cols).T,delimiter=',',fmt='%.5f',
           header=','.join(['psi']+[name+'_mm' for name in names]),comments='')
