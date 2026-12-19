import sys, math, numpy as np
from pathlib import Path
sys.path.insert(0,'r5')
from profile_r3 import *
exec(Path('../fusion16/solid.py').read_text().split('def mass')[0].replace('from profile import *',''))
a,b,c,d=BODIES[2];L=d[0]-a[0]; y0=a[0];rim=b[1]
# Mid-joint to mid-joint, Y along arm
lo=(BODIES[1][-1][0]-y0)/2; hi=(BODIES[3][0][0]-y0+L)/2
rl=(BODIES[1][-1][1]+a[1])/2;rh=(BODIES[3][0][1]+d[1])/2
lower=[(lo,1.35),(lo,rl),(0,a[1]),(b[0]-y0,rim),(5.8,rim),(10.25,12.625,.68),(9.4,11.625,.45),(9.37,10.85),(7.12,10.85),(6.85,10.85,.46),(.75,2.25),(.75,1.35)]
upper=[(7.72,1.35),(7.72,2.6),(14,2.6,.60),(14.25,rim),(c[0]-y0,rim),(L,d[1]),(hi,rh),(hi,1.35)]
def rev(p):return turn(rounded(p+[p[0]]))[0]
parts=[rev(p) for p in (lower,upper)]
print('bases',[(s,occ.getMass(*s)) for s in parts],flush=True)
N=84
def xyz(r,t,sign):
 u=min(1,max(0,(r-2.65)/8.05));v=6*(t-math.radians(66)*u)
 amp=.70*math.sin(math.pi*u)**2
 y=8.23+.106*(r-2.65)+amp*math.cos(v)
 dy=.106+.70*math.pi/8.05*math.sin(2*math.pi*u)*math.cos(v)+amp*math.sin(v)*6*math.radians(66)/8.05
 dt=-amp*6*math.sin(v)/r
 h=.36*math.sqrt(1+dy*dy+dt*dt)
 return (r*math.cos(t),y+sign*h,r*math.sin(t))
rs=np.linspace(2.16,11.31,45)
grid=[]
for side in [1,-1]:
 for r in rs[::side]:
  row=[occ.addPoint(*xyz(r,i*math.tau/N,side)) for i in range(N)]
  grid.append(row+row[:1])
grid.append(grid[0])
surf=occ.addBSplineSurface(sum(grid,[]),N+1)
vol=occ.addVolume([occ.addSurfaceLoop([surf])])
print('membrane',occ.getMass(3,vol),occ.getBoundingBox(3,vol),flush=True)
body=occ.fuse(parts,[(3,vol)])[0]
print('merged',[(s,occ.getMass(*s)) for s in body],flush=True)
assert len(body)==1
paths=[]
for j in range(6):
 wires=[]
 for y in [lo-1,hi+1]:
  g=y0+y
  k=occ.addCircle(15-g/27,y,0,1-g/1080,zAxis=[0,1,0],xAxis=[1,0,0])
  wires.append(occ.addWire([k]))
 hole=occ.addThruSections(wires,makeSolid=True,makeRuled=True)
 occ.rotate(hole,0,0,0,0,1,0,j*math.pi/3)
 paths.extend(hole)
body=occ.cut(body,paths)[0]
assert len(body)==1
for dim in [2,1,0]:
 occ.synchronize()
 loose=[s for s in gm.model.getEntities(dim) if len(gm.model.getAdjacencies(*s)[0])==0]
 if loose:occ.remove(loose,recursive=False)
occ.synchronize()
print('final',body,occ.getMass(*body[0]),gm.model.getBoundingBox(*body[0]),len(gm.model.getEntities(2)))
gm.write('Ta/SpiRob-Ta-L3.step')
gm.finalize()
