import gmsh as g,numpy as np
g.initialize();g.option.setNumber('General.Terminal',0)
m=g.model;o=m.occ;o.importShapes('SpiRob-R2.step');o.synchronize()
p=[]
for d,i in m.getEntities(1):
 if m.getType(d,i)=='Circle':
  x,y,z,X,Y,Z=m.getBoundingBox(d,i)
  if abs(X+x)<.001 and abs(z+Z)<.001:p.append((round(y,5),round(X,5)))
np.savetxt('rings.dat',sorted(set(p)),fmt='%.5f')
