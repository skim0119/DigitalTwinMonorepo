import gmsh as gm,numpy as np,trimesh as tm,math
from pathlib import Path
p=Path('seven/fixture');p.mkdir(exist_ok=True)
gm.initialize();gm.option.setNumber('General.Terminal',0);occ=gm.model.occ
def cyl(r,z,d,x=0,y=0):return (3,occ.addCylinder(x,y,z,0,0,d,r))
for name in ['Port','Retainer']:
 gm.clear();gm.model.add(name)
 if name=='Port':
  source=occ.importShapes('../../barb/nozzle-source.step')
  occ.translate(source,.05,0,.001477371938)
  barb=occ.intersect(source,[(3,occ.addCylinder(0,-10,0,0,10,0,3.9))])[0]
  occ.rotate(barb,0,0,0,1,0,0,-np.pi/2);occ.translate(barb,0,0,5)
  shape=occ.fuse([cyl(20,0,5)],barb)[0]
  cuts=[cyl(1.35,-1,6.001),cyl(4,-1,2)]
 else:
  shape=[cyl(20,0,4)];cuts=[cyl(10.93,-1,6)]
 for a in np.arange(4)*np.pi/2:cuts.append(cyl(1.7,-1,7,16*np.cos(a),16*np.sin(a)))
 shape=occ.cut(shape,cuts)[0];occ.synchronize()
 assert len(shape)==1
 for dim in [2,1,0]:
  occ.remove([dt for dt in gm.model.getEntities(dim) if not len(gm.model.getAdjacencies(*dt)[0])],False);occ.synchronize()
 fn=str(p/name);gm.write(fn+'.step');gm.clear();gm.model.add(name+'check');obj=occ.importShapes(fn+'.step');occ.synchronize()
 assert len(obj)==1 and obj[0][0]==3
 if name=='Port':
  for z in np.linspace(0,14,150):assert not gm.model.isInside(3,obj[0][1],[0,0,z])
 for k,v in dict(MeshSizeMax=.46,MeshSizeFromCurvature=95,MeshSizeMin=.065,MeshSizeExtendFromBoundary=0,Algorithm=6).items():gm.option.setNumber('Mesh.'+k,v)
 gm.model.mesh.generate(2);gm.write(fn+'.stl');m=tm.load(fn+'.stl')
 print(name,m.is_volume,m.body_count,m.euler_number,m.bounds,m.volume,occ.getMass(*obj[0]),flush=True)
 assert m.is_volume and m.body_count==1 and abs(m.volume/occ.getMass(*obj[0])-1)<.002
 m.export(fn+'.stl')
gm.finalize()
