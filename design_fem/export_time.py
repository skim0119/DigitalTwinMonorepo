from response import *
t=np.linspace(0,.12,12001)
cols=[1000*t]
for r in [.005,.025]:
 y,p,_=response('modesfine.npz',t,rise=r)
 cols.extend([p,y])
np.savetxt('both-ramps.csv',np.array(cols).T,delimiter=',',header='time_ms,pressure_fast_kPa,travel_fast_um,pressure_slow_kPa,travel_slow_um',comments='',fmt='%.7f')
