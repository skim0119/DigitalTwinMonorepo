import matplotlib.pyplot as plt,numpy as np
from matplotlib.ticker import PercentFormatter
fig,(a,b,c)=plt.subplots(1,3,figsize=(15,5))
fig.subplots_adjust(left=.055,bottom=.205,top=.75,right=.979,wspace=.27)
fig.text(.055,.91,'SpiRob   /   Inverted cones and nested bellows',size=20,weight='bold')
fig.text(.055,.829,'20 bodies    •    268.3 mm unloaded    •    25% extension = 67.1 mm    •    Quasi-static axisymmetric FEM',size=12)
for i,(file,label,color) in enumerate(zip(['bellfine','guarded','extra','plus'],['10 bellows','10 cones','14 cones','16 cones'],['#4c6581','#007f76','#c35712','#764699'])):
 arr=np.vstack([np.zeros(6),np.loadtxt(file+'.csv',delimiter=',',skiprows=1)])
 for ax,k in [(a,3),(b,5)]:
  ax.plot(arr[:,0],arr[:,k],'.-',color=color,label=label,lw=2,ms=8)
  ax.yaxis.set_major_formatter(PercentFormatter(100,0));ax.set_xlim(0,40);ax.set_xlabel('Gauge pressure (psi)')
  if i>1:
   t=np.loadtxt(('target' if i==2 else 'target16')+'.csv',delimiter=',',skiprows=1)
   ax.scatter(t[0],t[k],s=85,edgecolors=color,facecolors='white',zorder=5,lw=2)
a.axhline(25,color='0.4',ls=':',lw=1.6);a.set_title('Whole-robot extension');a.legend(loc='upper left',fontsize=9)
b.set_title('Peak principal strain')
for name,style in [('best','-'),('coarse','--')]:
 A=np.load(name+'.npz');p=A['P'];u=A['U'][:,A['X'][:,1].argmax(),1]
 sel=p<=40
 c.plot(np.r_[0,u[sel]],np.r_[0,p[sel]],style,color='#007f76' if name=='best' else '#32475d',lw=2 if name=='best' else 1,label=name)
 if name=='best':
  j=np.where(np.diff(p)<0)[0]
  for n,dx,dy in [(j[0],-24,13),(j[-1]+1,7,-3)]:
   c.scatter(u[n],p[n],color='#c35712');c.annotate(f'{p[n]:.1f} psi',(u[n],p[n]),xytext=(dx,dy),textcoords='offset points',fontsize=10)
c.set(title='L1 cone under displacement control',xlabel='Cell extension (mm)',ylabel='Gauge pressure (psi)',ylim=(0,40))
c.legend(['Fine mesh','Coarse mesh'] if False else [c.lines[0],c.lines[1]],['Fine mesh','Coarse mesh'],loc='upper left',fontsize=9)
for ax in [a,b,c]:ax.grid(alpha=.25);ax.spines[['right','top']].set_visible(False);ax.set_axisbelow(True)
fig.text(.055,.053,'Open circles mark the 25% solutions. The descending segment on the right suggests snap-through. Material failure and impact are not modeled.',size=11)
for fmt in ['png','pdf']:fig.savefig('Results.'+fmt,dpi=155)
fig.savefig('thumb.png',dpi=70)
