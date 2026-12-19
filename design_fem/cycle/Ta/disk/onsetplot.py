import numpy as np, matplotlib.pyplot as plt
from matplotlib.patches import Arc
ink='#15354b'; gray='#4e6576';blue='#1664ab';orange='#c35b20';teal='#008171'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':ink,'axes.labelcolor':gray,'axes.edgecolor':'#9baebf','axes.spines.top':False,'axes.spines.right':False,'xtick.color':gray,'ytick.color':gray,'pdf.fonttype':42})
f=plt.figure(figsize=(12.6,6.35))
f.text(.043,.91,'Flat annulus   /   Three crests appear first',weight='bold',size=21)
f.text(.045,.846,'Rigid hub radius 2.65 mm   •   Fixed outer radius 10.70 mm   •   Clamped slopes   •   No pressure or initial folds',color=gray)
d=np.load('onset32-0.72.npz');a=f.add_axes([.03,.147,.39,.61]);a.axis('off');a.set_aspect('equal')
t=np.linspace(0,2*np.pi,400);r=d['r'][:,None]
z=np.real(d['sh'][:,None]*np.exp(3j*t))
a.pcolormesh(r*np.cos(t),r*np.sin(t),z,cmap='RdBu_r',vmin=-1,vmax=1,shading='gouraud',rasterized=True)
for R in [2.65,10.7]:a.add_patch(plt.Circle((0,0),R,fc=ink if R<3 else 'none',ec=ink,lw=1.4))
a.add_patch(Arc((0,0),3.1,3.1,theta1=-50,theta2=190,color='white',lw=1.7))
a.annotate('',(1,-1.23),(1.46,-.56),arrowprops=dict(arrowstyle='-|>',color='white',lw=1.6))
for i in range(3):
 u=i*2*np.pi/3;rr=r[np.argmax(abs(d['sh'])),0];a.text(rr*np.cos(u),rr*np.sin(u),str(i+1),ha='center',va='center',color='white',weight='bold',size=13)
a.set(xlim=(-11,11),ylim=(-11,11))
a.set_title('First buckling mode  ·  0.72 mm',weight='bold',size=13,pad=10)
f.text(.226,.105,'Red = crest     •     Blue = trough',ha='center',size=11)
b=f.add_axes([.514,.228,.438,.514]);data=[]
for h,c in [(.84,orange),(.72,blue),(.24,teal)]:
 v=np.load(f'onset32-{h}.npz')['roots'];data.append(v)
 b.plot(np.arange(2,8),v[2:8],'-o',lw=2,color=c,label=f'{h:.2f} mm')
 b.scatter(3,v[3],s=129,edgecolor=c,facecolor='white',zorder=4,linewidths=2)
 b.text(3,v[3],f'{v[3]:.1f}°',color=c,ha='center',va='center',bbox=dict(facecolor='white',edgecolor=c,boxstyle='round,pad=.23'),weight='bold',zorder=5)
b.set(xlim=(1.8,7.2),ylim=(0,53),xticks=range(2,8),xlabel='Number of crests around the disk',ylabel='Critical hub rotation (°)')
b.set_title('Which pattern needs the least twist?',weight='bold',size=13,pad=14);b.set_axisbelow(True);b.grid(color='#dfe8ef')
b.legend(ncol=3,loc='lower center',bbox_to_anchor=(.5,-.325),frameon=False)
f.text(.045,.034,'Normalized mode shape. Thresholds are for the flat equilibrium. Later modes can change once the disk has buckled.',color=gray,size=10.5)
f.savefig('onset.png',dpi=160);f.savefig('onset.pdf',dpi=160)
np.savetxt('onset.csv',np.column_stack([np.arange(17),*data[::-1]]),delimiter=',',header='mode,critical_deg_0.24mm,critical_deg_0.72mm,critical_deg_0.84mm',comments='',fmt='%.5g')
