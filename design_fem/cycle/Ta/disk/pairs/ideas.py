import numpy as np,matplotlib.pyplot as p
from matplotlib.patches import Circle
from matplotlib.lines import Line2D
fig,axs=p.subplots(1,3,figsize=(12,4.9));fig.subplots_adjust(left=.025,right=.975,top=.78,bottom=.17,wspace=.09)
ink='#163049';c='#087e80';o='#c95b25';gray='#516a80'
fig.text(.044,.915,'Three ways to steer twist on a sealed Ta3 diaphragm',size=20,color=ink,weight='bold')
fig.text(.045,.85,'Concepts viewed along the hub axis    /    Blue shading shows the three folds    /    Colored lines are raised TPU ribs',color=gray,size=11)
r,t=np.mgrid[2.65:10.7:100j,0:2*np.pi:361j];x=(r-2.65)/8.05
z=np.cos(3*t-4.2*x)*np.sin(np.pi*x)**2
for j,a in enumerate(axs):
 a.set_aspect('equal');a.axis('off');a.set(xlim=(-12,12),ylim=(-12,12));a.set_title(['A    Spiral ribs','B    Staggered engagement','C    Rotating islands'][j],color=ink,weight='bold',size=14)
 a.pcolormesh(r*np.cos(t),r*np.sin(t),z,cmap='Blues',vmin=-1.8,vmax=2.7,shading='gouraud',rasterized=True)
 a.add_patch(Circle((0,0),10.85,ec=ink,fill=False,lw=3));a.add_patch(Circle((0,0),2.65,color=ink))
 for i in range(6):
  u=i*np.pi/3;s=np.linspace(0,1,120)
  if j!=2:
   late=j==1 and i%2
   radius=2.65+8.05*s;ang=u+.72*np.log(radius/2.65)+(.147*np.sin(4*np.pi*s)*np.sin(np.pi*s) if late else 0)
   a.plot(radius*np.cos(ang),radius*np.sin(ang),lw=4.3,color=o if late else c,solid_capstyle='round')
  else:
   org=6.76*np.exp(1j*u)
   for k in range(4):
    ang=u+k*np.pi/2
    pt=org+np.exp(1j*ang)*(1.06j+3*s-.64j*s*s)
    a.plot(pt.real,pt.imag,lw=3.5,color=c,solid_capstyle='round')
   a.add_patch(Circle((org.real,org.imag),1.12,fc=o,ec='white',lw=1.2,zorder=5))
 a.text(0,-12.8,['Six ribs of the same handedness','Orange ribs have extra path length','Curved arms meet at each disk'][j],ha='center',color=gray,fontsize=10.5)
fig.text(.5,.04,'All features sit on a continuous skin. The sketches show proposed geometry, with no simulated performance implied.',ha='center',fontsize=10,color=gray)
fig.savefig('pairs/twist-ideas.png',dpi=165)
