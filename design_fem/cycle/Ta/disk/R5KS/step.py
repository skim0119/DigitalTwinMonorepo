from model import *
import gmsh as gm
from scipy.interpolate import make_interp_spline
from scipy.ndimage import spline_filter1d
k=sys.argv[1]
gm.initialize();gm.option.setNumber('General.Terminal',0);gm.model.add('L1-L3-'+k)
o=gm.model.occ
def clear():
 o.synchronize()
 for d in [2,1,0]:
  e=[t for t in gm.model.getEntities(d) if not len(gm.model.getAdjacencies(*t)[0])]
  if e:o.remove(e,False);o.synchronize()
def check(v):
 print('solids',len(v),[round(o.getMass(*b),4) for b in v],flush=True)
def wire(pts):
 e=[o.addPoint(*p) for p in pts];return o.addWire([o.addLine(u,v) for u,v in zip(e,e[1:]+e[:1])],checkClosed=True)
def turn(pts):
 s=o.addPlaneSurface([wire([[r,0,z] for r,z in pts])])
 return [b for b in o.revolve([(2,s)],0,0,0,0,0,1,2*np.pi) if b[0]==3]
def skin(a):
 xyz=a[::2,::2].copy();n,m=xyz.shape[:2]
 coeff=spline_filter1d(xyz,3,axis=1,mode='grid-wrap');sp=make_interp_spline(np.linspace(0,1,n),coeff,k=3,axis=0);kt,mu=np.unique(sp.t,return_counts=True)
 grid=[]
 for row in sp.c:
  rr=[o.addPoint(*pt) for pt in row];grid.extend(rr+[rr[0]])
 sid=o.addBSplineSurface(grid,m+1,knotsV=kt.tolist(),multiplicitiesV=mu.tolist())
 o.synchronize()
 edges=sorted([e for d,e in gm.model.getBoundary([(2,sid)],combined=True,oriented=False) if o.getBoundingBox(d,e)[5]-o.getBoundingBox(d,e)[2]<1e-4],key=lambda t:o.getMass(1,t));assert len(edges)==2
 return sid,edges
def sheet(i):
 data=np.load(D/f'{k}{i}.npz');h,R,t,s,sy=spec(i)
 lo,hi=[np.array([ring(q,z) for q,z in zip(data['r'],data[v])]) for v in ('lo','hi')]
 f,(inner,outer)=skin(lo);g,(upper,upperout)=skin(hi)
 def collar(r,z):
  a=o.addCircle(0,0,z,r);res=o.extrude([(1,a)],0,0,.90)
  return a,res[0][1],res[1][1]
 a,b,c=collar(h-.07,lo[0,0,2]);d,e,l=collar(R+.08,lo[-1,0,2])
 def cap(x,y):return o.addPlaneSurface([o.addWire([q],checkClosed=True) for q in (x,y)])
 faces=[f,g,c,l,cap(inner,a),cap(upper,b),cap(d,outer),cap(e,upperout)]
 solid=o.addVolume([o.addSurfaceLoop(faces,sewing=True)])
 o.synchronize();return [(3,solid)]
arm=o.importShapes('../../r5/R5-Five.step')
o.rotate(arm,0,0,0,1,1,1,2*np.pi/3)
arm=o.intersect(arm,[(3,o.addBox(-25,-25,-12,50,50,L+12))])[0];check(arm)
arm=o.fuse(arm,[(3,o.addCylinder(0,0,50.22,0,0,L-50.22,1.62))])[0]
for ang in np.arange(6)*np.pi/3:
 u,v=holes(ang)
 a=o.addPlaneSurface([wire(u)]);tool=o.extrude([(2,a)],*(v[0]-u[0]))
 arm=o.cut(arm,[d for d in tool if d[0]==3])[0];check(arm)
from scipy.spatial import ConvexHull
for m in emboss(k):
 x=m.vertices;z=x[:,2].min();q=x[x[:,2]==z]
 surf=o.addPlaneSurface([wire(q[ConvexHull(q[:,:2]).vertices])])
 arm=o.cut(arm,[v for v in o.extrude([(2,surf)],0,0,.55) if v[0]==3])[0]
for i in range(3):
 arm=o.cut(arm,turn(cutter(i)))[0];check(arm)
 film=sheet(i);check(film);arm=o.fuse(arm,film)[0];check(arm);assert len(arm)==1
clear()
o.rotate(arm,0,0,0,1,1,1,-2*np.pi/3);o.synchronize()
p=str(D/f'SpiRob-L1-L3-{k}.step');gm.write(p);gm.clear();gm.model.add('Reimport');obj=o.importShapes(p);o.synchronize()
check(obj);assert len(obj)==1 and not gm.model.getBoundary(gm.model.getBoundary(obj))
vol=tm.load(D/f'{k}-3link.stl').volume
assert abs(o.getMass(*obj[0])/vol-1)<.005
def inside(x,y,z):return bool(gm.model.isInside(3,obj[0][1],[x,y,z]))
assert not any(inside(0,y,0) for y in np.linspace(-8.9,50,100))
assert all(inside(0,y,0) for y in np.linspace(50.4,59.15,21))
for a in np.arange(6)*np.pi/3:
 assert not any(inside((15-y/27)*np.sin(a),y,(15-y/27)*np.cos(a)) for y in np.linspace(0,L,120))
print('verified',p,o.getBoundingBox(*obj[0]),vol,flush=True);gm.finalize()
