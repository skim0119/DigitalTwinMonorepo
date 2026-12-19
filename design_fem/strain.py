from response import *
import matplotlib.pyplot as plt
a=np.load('modesfine.npz')
x,y=a['xy']
i,j=[np.argmin(abs(y-v)) for v in (42.39,59.586)]
L=y[j]-y[i]
lo,hi=np.searchsorted(a['I'],[2*i+1,2*j+1])
assert np.all(a['I'][[lo,hi]]==[2*i+1,2*j+1])
u=a['us'][hi]-a['us'][lo]
s=100*u/L
print(L,u,s)
t=np.linspace(0,.12,12001)
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans'],'font.size':11,'axes.grid':True,'grid.alpha':.3,'axes.axisbelow':True,'axes.spines.top':False,'axes.spines.right':False})
fig,(ax,b)=plt.subplots(1,2,figsize=(11.8,4.9),sharey=True)
fig.subplots_adjust(left=.085,right=.98,bottom=.23,top=.78,wspace=.14)
fig.text(.085,.905,'SpiRob R2   |   L1 axial strain under pressure',size=18,weight='bold')
fig.text(.085,.06,f'Axisymmetric linear FEM    •    Gauge length {L:.3f} mm    •    E = 20 MPa    •    ν = 0.47    •    5% modal damping    •    Free end',size=10)
P=np.array([0,2,4,6,8,10])
ax.plot(P,s*P/10,'o-',lw=2)
ax.annotate(f'{s:.3f}% at 10 kPa',(10,s),(-8,15),textcoords='offset points',ha='right',color='C0')
ax.set(xlabel='Gauge pressure (kPa)',ylabel='L1 axial strain (%)',title='Static response',ylim=(-.09,.37))
b.axhline(s,ls='--',color='0.4',lw=1.2,label='Static at 10 kPa')
cols=[t*1000]
for rise,c in [(.005,'C1'),(.025,'C0')]:
 _,p,Q=response('modesfine.npz',t,rise=rise)
 e=(u*p/10+(a['V'][hi]-a['V'][lo])@Q)*100/L
 print(rise,e.max(),t[e.argmax()],p[e.argmax()],e.min())
 b.plot(t*1000,e,color=c,label=f'{rise*1000:g} ms ramp')
 cols.extend([p,e])
b.axvline(50,color='.35',lw=1,ls=':')
b.text(52,.32,'Release',fontsize=10)
b.set(xlabel='Time (ms)',title='Inflate to 10 kPa, hold and release',xlim=(0,120))
b.legend(fontsize=9,loc='upper right',framealpha=.95)
for ext in ['png','pdf']:fig.savefig('L1-strain.'+ext,dpi=160)
np.savetxt('L1-strain.csv',np.array(cols).T,delimiter=',',header='time_ms,fast_kPa,fast_strain_pct,slow_kPa,slow_strain_pct',comments='',fmt='%.7f')
