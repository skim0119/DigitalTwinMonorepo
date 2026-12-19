import gmsh as gm, numpy as np,sys,json,math
gm.initialize()
gm.option.setNumber('General.Terminal',0)
occ=gm.model.occ
for f in sys.argv[1:]:
 gm.clear();gm.model.add('SpiRob')
 solids=occ.importShapes(f)
 occ.synchronize()
 print(f,len(solids),'volumes',len(occ.getEntities(2)),'faces')
 assert len(solids)==1 and solids[0][0]==3
 verts=np.array([gm.model.getValue(dim,id,[]) for dim,id in occ.getEntities(0)])
 print('vertex bound',verts.min(0),verts.max(0))
 print('CAD volume',occ.getMass(*solids[0]))
 assert abs(verts[:,1].max()-268.29943)<1.e-4
 assert abs(verts[:,1].min())<1.e-4
 assert np.hypot(verts[:,0],verts[:,2]).max()<18.1808
 print('shells',len(occ.getSurfaceLoops(solids[0][1])[0]))
gm.finalize()
