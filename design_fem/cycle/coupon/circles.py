import gmsh as g
g.initialize()
g.option.setNumber('General.Terminal',0)
m=g.model;o=m.occ
print(o.importShapes('nozzle-source.step'))
o.synchronize()
for d,k in o.getEntities(1):
 if m.getType(d,k)=='Circle':
  a,b,c,x,y,z=o.getBoundingBox(d,k)
  if y-b<.001 and b>4:print(k,*(round(i,4) for i in [(a+x)/2,b,(c+z)/2,(x-a)/2]))
