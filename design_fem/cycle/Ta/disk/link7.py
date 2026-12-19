from pathlib import Path
import sys,numpy as np,gmsh as gm,trimesh as tm
j=int(sys.argv[1]);root=Path('seven/links');name='SpiRob-Ta'+str(j);bed={3:3.7,5:3.7,7:2.2}[j];z0=9.;rim=16.37309;neck=20.8
gm.initialize();gm.option.setNumber('General.Terminal',0);gm.model.add(name);o=gm.model.occ
def cyl(r,z,h,x=0,y=0):return (3,o.addCylinder(x,y,z,0,0,h,r))
def turn(v):
 pts=[o.addPoint(r,0,z) for r,z in v];l=[o.addLine(a,b) for a,b in zip(pts,pts[1:]+pts[:1])]
 f=o.addPlaneSurface([o.addCurveLoop(l)])
 return [k for k in o.revolve([(2,f)],0,0,0,0,0,1,2*np.pi) if k[0]==3]
def info(tag,x):
 print(tag,[(e,round(o.getMass(*e),4)) for e in x[:5]],flush=True);assert len(x)==1 and x[0][0]==3
core=o.importShapes(f'seven/kit/Ta{j}.step');o.rotate(core,0,0,0,1,0,0,np.pi);o.translate(core,0,0,z0+bed)
core=o.cut(core,[cyl(2.78,10.35,4)])[0];info('core',core)
# sealed moving face with raised central stem and slight root fillet taper
cap=turn([(0,0),(15.87,0),(rim,.5),(rim,2.25),(3.55,2.25),(2.65,3.15),(2.65,4.2),(2.48,4.45),(2.48,6.95),(0,6.9)])
# upper cone seals to the stationary annular rim, >45 degree internal slope
shell=turn([(12.,7.96),(12.65,7.96),(14.12,9.72),(15.68,9.72),(rim,11.9),(rim,13.0),(3.8,neck),(1.35,neck),(1.35,20.4),(10.92,11.05),(10.92,10.65),(12.,10.65)])
# union ring overlaps from r=12 to 12.5. Chamber wall occupies r>=10.7
core=o.cut(core,[turn([(10.59,11.),(13.,11.),(13.,14.),(10.59,14.)])[0]])[0]
info("trim",core);body=o.fuse(core,cap)[0];info("stem",body);info("shell",shell);body=o.fuse(body,shell)[0];info('sealed',body)
src=o.importShapes('../../barb/nozzle-source.step');o.translate(src,.05,0,.001477371938)
barb=o.intersect(src,[(3,o.addCylinder(0,-10,0,0,10,0,3.9))])[0]
o.rotate(barb,0,0,0,1,0,0,-np.pi/2);o.translate(barb,0,0,neck)
body=o.fuse(body,barb)[0];info('barb',body)
holes=[cyl(.96,-1,17,13.65*np.cos(a),13.65*np.sin(a)) for a in np.arange(6)*np.pi/3]
# small index notch on moving rim only, offset from tendon holes
holes.append(cyl(.82,-1,4,16.25*np.cos(np.pi/6),16.25*np.sin(np.pi/6)))
body=o.cut(body,holes)[0];info('complete',body);o.synchronize()
for dim in [2,1,0]:
 o.remove([dt for dt in gm.model.getEntities(dim) if not len(gm.model.getAdjacencies(*dt)[0])],False);o.synchronize()
fn=str(root/name);gm.write(fn+'.step');gm.clear();gm.model.add(name+'check');body=o.importShapes(fn+'.step');o.synchronize();info('reimport',body)
assert not gm.model.getBoundary(gm.model.getBoundary(body))
def inside(x,z):return gm.model.isInside(3,body[0][1],[x,0,z])
assert all(not inside(0,z) for z in np.linspace(10.4,29.9,90))
assert all(inside(0,z) for z in np.linspace(.05,10.3,45))
for z in [1,12.4]:assert not inside(13.65,z)
print('axis ok',flush=True)
for key,val in dict(MeshSizeMax=.48,MeshSizeFromCurvature=50,MeshSizeMin=.065,MeshSizeExtendFromBoundary=0,Algorithm=6,MaxNumThreads2D=2).items():gm.option.setNumber('Mesh.'+key,val)
gm.model.mesh.generate(2);gm.write(fn+'.stl');m=tm.load(fn+'.stl');v=o.getMass(*body[0])
print(m,m.is_volume,m.body_count,m.euler_number,m.bounds,m.volume,v,flush=True)
assert m.is_volume and m.body_count==1 and abs(m.volume/v-1)<.003
m.export(fn+'.stl');gm.finalize()
