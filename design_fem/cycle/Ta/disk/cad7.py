import gmsh as gm
from scipy.interpolate import make_interp_spline
from scipy.ndimage import spline_filter1d
import numpy as np,sys
from pathlib import Path
import curve,curve3,curve7
from solid3 import tm
root=Path('seven/kit')
def make(j,par):
 geom={3:curve3,5:curve,7:curve7}[j].geom
 x,w,k=geom(*par,161,360);w[[0,-1]]=[0,0,1]
 hi=x+w*.16;lo=x-w*.16
 bottom=np.floor((lo[:,:,2].min()-.55)*10)/10
 print('building',j,par,'rmin',1/k.max(),bottom,flush=True)
 for skin in [hi,lo]:
  cross=np.cross(np.diff(skin,axis=0),np.roll(skin,-1,1)[:-1]-skin[:-1]);assert cross[...,2].min()>0
 l=par[4];ri=2.65;ro=10.7
 M=x.shape[1];t=np.arange(M)*2*np.pi/M
 def ring(r,z):return np.array([r*np.cos(t),r*np.sin(t),z+0*t]).T
 bed=bottom
 rings=np.concatenate(([ring(ri,l+1.6)],hi,[ring(ro,1.2),ring(12.5,1.2),ring(12.5,bed),ring(ro,bed)],lo[::-1],[ring(ri,bed)]))
 V=np.vstack([rings.reshape(-1,3),[0,0,l+1.6],[0,0,bed]])
 I=np.arange(len(V)-2).reshape(-1,M);J=np.roll(I,-1,axis=1)
 F=np.vstack((np.stack([I[:-1],I[1:],J[1:]],2).reshape(-1,3),np.stack([I[:-1],J[1:],J[:-1]],2).reshape(-1,3),np.stack([I[0],J[0],0*I[0]+len(V)-2],1),np.stack([J[-1],I[-1],0*I[0]+len(V)-1],1)))
 V[:,2]-=bed
 m=tm.Trimesh(V,F,process=False);assert m.is_volume and m.euler_number==2
 print('radius',1/k.max(),'bounds',m.bounds,'volume',m.volume,flush=True)
 for skin in [hi,lo]:
  cross=np.cross(np.diff(skin,axis=0),np.roll(skin,-1,1)[:-1]-skin[:-1]);print('projected orientation',cross[...,2].min());assert cross[...,2].min()>0
 m.export(root/f'Ta{j}.stl')
 gm.initialize();gm.option.setNumber('General.Terminal',0);gm.model.add('Ta'+str(j));occ=gm.model.occ
 def skin(x):
  # interpolate periodic angular and clamped radial splines
  xyz=x[::2,::2].copy();xyz[:,:,2]-=bed;N,M=xyz.shape[:2];a=np.linspace(0,1,N)
  coeff=spline_filter1d(xyz,order=3,axis=1,mode='grid-wrap')
  sp=make_interp_spline(a,coeff,k=3,axis=0);kt,mu=np.unique(sp.t,return_counts=True)
  grid=[]
  for row in sp.c:
   rr=[occ.addPoint(*pt) for pt in row];grid.extend(rr+[rr[0]])
  sid=occ.addBSplineSurface(grid,M+1,knotsV=kt.tolist(),multiplicitiesV=mu.tolist())
  occ.synchronize();curves=gm.model.getBoundary([(2,sid)],combined=True,oriented=False)
  edges=sorted([tag for dim,tag in curves if occ.getBoundingBox(dim,tag)[5]-occ.getBoundingBox(dim,tag)[2]<1e-4],key=lambda tag:occ.getMass(1,tag))
  print('edges',edges,flush=True);assert len(edges)==2
  return sid,edges
 f,(i,o)=skin(hi);g,(u,v)=skin(lo)
 def circ(r,z):return occ.addCircle(0,0,z-bed,r)
 def lift(tag,h):
  res=occ.extrude([(1,tag)],0,0,h)
  return res[0][1],res[1][1]
 a1,s1=lift(i,1.6-.16);a2,s2=lift(u,bed-l+.16)
 a3,s3=lift(o,1.2-.16);a4,s4=lift(v,bed+.16)
 a5=circ(12.5,1.2);a6,s6=lift(a5,bed-1.2)
 def cap(*e):return occ.addPlaneSurface([occ.addWire([t],checkClosed=True) for t in e])
 surf=[f,g,cap(a1),cap(a2),cap(a5,a3),cap(a6,a4),s1,s2,s3,s4,s6]
 vol=occ.addVolume([occ.addSurfaceLoop(surf,sewing=True)])
 occ.synchronize()
 print('CAD volume',occ.getMass(3,vol),'stl',m.volume,flush=True)
 for dim in [2,1,0]:
  ents=[dt for dt in gm.model.getEntities(dim) if not len(gm.model.getAdjacencies(*dt)[0])]
  if ents:occ.remove(ents,False);occ.synchronize()
 path=str(root/f'Ta{j}.step');gm.write(path);gm.clear();gm.model.add('check')
 obj=occ.importShapes(path);occ.synchronize()
 print('import',obj[:4],len(obj),occ.getMass(*obj[0]),flush=True)
 assert len(obj)==1 and obj[0][0]==3 and abs(occ.getMass(*obj[0])/m.volume-1)<.002
 assert not gm.model.getBoundary(gm.model.getBoundary(obj,oriented=True),combined=True,oriented=True)
 gm.finalize()
if __name__=='__main__':
 j=int(sys.argv[1]);make(j,{3:(40,3.3,2.95,.32,.65),5:(20,3.3,2.5,.32,.65)}.get(j,tuple(map(float,sys.argv[2:]))))
