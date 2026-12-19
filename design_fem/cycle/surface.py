import gmsh as gm,numpy as np,trimesh as tm
gm.initialize()
gm.option.setNumber('General.Terminal',0)
occ=gm.model.occ
shape=occ.importShapes('../fusion16/SpiRob-R3-Fusion.step')
occ.synchronize()
vol=occ.getMass(*shape[0])
print('STEP',shape,vol,flush=True)
assert len(shape)==1
for name,v in dict(MeshSizeMax=.58,MeshSizeFromCurvature=70,MeshSizeMin=.11,MeshSizeExtendFromBoundary=0,Algorithm=6,MaxNumThreads2D=3).items():gm.option.setNumber('Mesh.'+name,v)
gm.model.mesh.generate(2)
gm.write('slices/arm.stl')
gm.finalize()
m=tm.load('slices/arm.stl')
print(m,m.is_volume,m.is_watertight,m.is_winding_consistent,m.body_count,m.bounds,m.volume,vol,m.euler_number)
assert m.is_volume and m.body_count==1
assert abs(m.volume/vol-1)<.003
m.export('slices/arm.stl')
