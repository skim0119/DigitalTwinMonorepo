import gmsh as gm, numpy as np,math
gm.initialize()
gm.option.setNumber('General.Terminal',0)
o=gm.model.occ
v,=o.importShapes('Ta/SpiRob-Ta-L3.step')
o.synchronize()
print(v,o.getMass(*v),o.getSurfaceLoops(v[1])[0])
def inside(r,y,t=0):return gm.model.isInside(*v,[r*math.cos(t),y,r*math.sin(t)])
for y in np.linspace(-.90,18.04,44):
 assert not inside(0,y)
 for i in range(6):assert not inside(15-(y+42.3898)/27,y,i*math.pi/3)
for r in [3,4,5,6,7,8,9,10]:
 def height(t):
  a,b=6,11
  for j in range(13):
   y=(a+b)*.5
   if inside(r,y,t):a=y
   else:b=y
  return a
 print(r,[inside(r,8.23+.106*(r-2.65)+.7*math.sin(math.pi*(r-2.65)/8.05)**2*math.cos(6*(t-math.radians(66)*(r-2.65)/8.05)),t) for t in np.arange(12)*math.pi/6])
gm.finalize()
