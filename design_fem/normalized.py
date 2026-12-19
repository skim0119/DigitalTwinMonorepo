import numpy as np,matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
a=np.load('full0.23.npz');L=np.diff(a['links'][:,[0,3],0]).flatten();e=a['ext']/L*100
p=np.arange(21)
active=np.sum(a['ext'][::2])/L[::2].sum()*100
print(active,e[::2].mean(),e[::2].std()/e[::2].mean())
np.savetxt('normalized.csv',np.c_[p,np.outer(p/10,e),p/10*active,p/10*a['tip']/268.29943*100],delimiter=',',header='kPa,'+','.join('body_%02d_pct'%i for i in range(1,21))+',active_weighted_pct,whole_robot_pct',comments='',fmt='%.7f')
fig,(ax,b)=plt.subplots(1,2,figsize=(11.6,4.7))
fig.subplots_adjust(left=.09,right=.98,wspace=.29,bottom=.20,top=.77)
fig.text(.055,.90,'SpiRob R2   /   Extension normalized by body length',size=18,weight='bold')
x=np.arange(1,20,2)
ax.plot(x,e[::2],'o-',lw=2)
ax.axhline(active,ls='--',c='0.4',label=f'Length-weighted mean  {active:.3f}%')
ax.set(xticks=x,ylim=(.245,.272),xlabel='Active body number from base',ylabel='Axial strain',title='Active bodies at 10 kPa')
ax.legend(fontsize=9)
b.fill_between(p,p*e[::2].min()/10,p*e[::2].max()/10,alpha=.28,label='Active body range')
b.plot(p,p*active/10,label='Active bodies combined',lw=2)
b.plot(p,p*a['tip']/268.29943*10,label='Whole robot, including joints',lw=2)
b.set(xlim=(0,20),ylim=(0,.56),xticks=[0,5,10,15,20],xlabel='Gauge pressure (kPa)',title='Pressure response')
b.legend(fontsize=9)
for i,j in enumerate([ax,b]):
 j.grid(alpha=.25);j.yaxis.set_major_formatter(PercentFormatter(100,3 if i==0 else 1));j.spines[['top','right']].set_visible(False)
for ext in ['png','pdf']:fig.savefig('normalized.'+ext,dpi=160)
