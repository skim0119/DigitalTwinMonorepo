import numpy as np,matplotlib.pyplot as plt
from matplotlib.lines import Line2D
a=np.load('full0.23.npz');globals().update(a)
L=links[-1,-1,0];P=np.arange(0,21,1);D=P*tip/10
np.savetxt('pressure-stretch.csv',np.c_[P,D,L+D,1+D/L,100*D/L],delimiter=',',header='gauge_kPa,extension_mm,length_mm,stretch_ratio,axial_strain_pct',comments='',fmt='%.8f')
np.savetxt('bodies.csv',np.c_[np.arange(1,21),links[:,3,0]-links[:,0,0],ext,100*ext/(links[:,3,0]-links[:,0,0])],delimiter=',',header='body,length_mm,extension_10kPa_mm,strain_pct',comments='',fmt='%.8f')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True})
fig=plt.figure(figsize=(12,6.6));gs=fig.add_gridspec(2,2,height_ratios=[.66,1],left=.08,right=.97,top=.88,bottom=.15,wspace=.26,hspace=.34)
fig.text(.055,.93,'SpiRob R2   /   20-body pressure response',size=19,weight='bold')
ax=fig.add_subplot(gs[0,:]);ax.axis('off');ax.set_aspect('equal')
v=np.searchsorted(links[:-1,3,0],p[t,1].mean(1))%2
for sign in [-1,1]:ax.tripcolor(p[:,1],sign*p[:,0],t,facecolors=v,cmap=plt.matplotlib.colors.ListedColormap(['#1f77b4','#8996a2']),edgecolors='face',lw=.2)
ax.set_xlim(-2,271)
for j,(a,b,c,d) in enumerate(links):ax.text((b[0]+c[0])/2,20,str(j+1),ha='center',size=9)
ax.set_ylim(-19,24)
ax=fig.add_subplot(gs[1,0]);ax.plot(P,D,lw=2.5);ax.scatter(P[::5],D[::5]);ax.grid(alpha=.3);ax.set(title='Free extension of the full robot',xlabel='Gauge pressure (kPa)',ylabel='Extension (mm)',xticks=[0,5,10,15,20])
ax.annotate('0.319 mm',(10,tip),xytext=(-12,18),textcoords='offset points',ha='right')
ax=fig.add_subplot(gs[1,1]);ax.bar(np.arange(1,21),ext*1000,color=['#1f77b4','#8996a2']*10);ax.grid(axis='y',alpha=.3);ax.set(title='Body extension at 10 kPa',ylabel='Extension (µm)',xlabel='Body number from base',xticks=np.arange(1,21,2))
fig.text(.08,.035,'Blue = active   •   Gray = passive   •   Undeformed section   •   Linear axisymmetric FEM   •   E = 20 MPa, ν = 0.47   •   No tendon tension',fontsize=10)
for fmt in ['png','pdf']:fig.savefig('full-pressure.'+fmt,dpi=160)
fig.savefig('fp.png',dpi=65)
