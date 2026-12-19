from pathlib import Path
code=Path('../build.py').read_text().replace('7.72','9.36').replace('Ta/SpiRob-Ta-L3.step','Ta/disk/twist/SpiRob-Ta2-L3.step').replace('N=84','N=96')
s=code[:code.index(' u=min')]+''' u=min(1,max(0,(r-2.65)/8.05));v=3*(t-math.radians(120)*u)
 amp=1.85*math.sin(math.pi*u)**2
 y=8.97+.85*(1-u)+amp*math.cos(v)
 dy=-.85/8.05+1.85*math.pi/8.05*math.sin(2*math.pi*u)*math.cos(v)+amp*math.sin(v)*math.tau/8.05
 dt=-amp*3*math.sin(v)/r
 d=sign*.36/math.sqrt(1+dy*dy+dt*dt)
 return ((r-d*dy)*math.cos(t)+d*dt*math.sin(t),y+d,(r-d*dy)*math.sin(t)-d*dt*math.cos(t))
rs=np.linspace(2.16,11.31,97)
# uniform spline interpolation of two periodic grids
import scipy.fft as fft
grid=[]
p=np.array([[xyz(r,i*math.tau/N,side) for i in range(N)] for side in [1,-1] for r in rs[::side]])
for axis in [0,1]:
 length=p.shape[axis];factor=2/3+np.cos(math.tau*np.arange(length)/length)/3
 shape=[1,1,1];shape[axis]=length
 p=fft.ifft(fft.fft(p,axis=axis)/factor.reshape(shape),axis=axis).real
for points in p:
 row=[occ.addPoint(*pt) for pt in points]
 grid.append(row+row[:1])
''' + code[code.index('grid.append(grid[0])'):]
# embedded membrane edges should not overshoot into hub bore
s=s.replace('2.16,11.31','2.24,11.26')
Path('twist/build2.py').write_text(s)
