import gmsh as gm,sys
gm.initialize();gm.option.setNumber('General.Terminal',0);occ=gm.model.occ
obj=occ.importShapes(sys.argv[1]);occ.synchronize()
for _,s in gm.model.getBoundary(obj):
 print(s,gm.model.getType(2,abs(s)),round(occ.getMass(2,abs(s)),2),[round(i,3) for i in occ.getBoundingBox(2,abs(s))],gm.model.getBoundary([(2,abs(s))]))
print('open',gm.model.getBoundary(gm.model.getBoundary(obj)))
