import gmsh as g,numpy as np
g.initialize()
g.option.setNumber('General.Terminal',0)
m=g.model;o=m.occ
v=o.importShapes('SpiRob-R2.step')
a,b=21.28,78.32
def cyl(angle):return [(3,o.addCylinder(0,a,0,0,b-a,0,22,angle=angle))]
v=o.intersect(v,cyl(2*np.pi))[0]
o.synchronize()
print(v,m.getBoundingBox(-1,-1),o.getMass(*v[0]))
g.write('Links-02-04.step')
v=o.intersect(v,cyl(np.pi/6))[0]
o.synchronize()
print(v,m.getBoundingBox(-1,-1),o.getMass(*v[0]))
for dim,i in m.getEntities(2):
 print(i,m.getType(dim,i),*np.round(m.getBoundingBox(dim,i),3))
