import adsk.core as C, adsk.fusion as F
from math import *
# measured axial endpoints, outer radii in mm
links=[(.7031,20.7994,18.1807),(21.774,40.8333,17.2532),(41.77,59.8451,16.3731)]
def profile():
 # outer meridian. Fillet radii are measured on the outside.
 pts=[(2.5,-8,0),(2.5,-2,1.15),(3.3,-1.2,1.25)]
 rings=[]
 for i,(a,b,R) in enumerate(links):
  m=(a+b)/2
  v=3.3+((b-a)/2-1.45-4.4)*.96
  crest=v+2.2*.96
  pts.extend([(3.3,a,1.1),(crest,m-3.65,1.3),(v,m-1.45,1.50),(v,m+1.45,1.50),(crest,m+3.65,1.3),(3.3,b,1.1)])
  rings.append((R,v+.2,m,15-m/27,1-m/1080+.12))
 pts.append((3.3,62,0))
 return pts,rings
def path(offset):
 pts,rings=profile()
 def add(p,a,t):return (p[0]+a[0]*t,p[1]+a[1]*t)
 def unit(p,q):
  x,y=q[0]-p[0],q[1]-p[1]
  return x/hypot(x,y),y/hypot(x,y)
 def normal(a):return -a[1],a[0]
 edges=[]
 start=(pts[0][0]-offset,pts[0][1])
 for p,q,r in zip(pts,pts[1:],pts[2:]):
  a,b=unit(p,q),unit(q,r)
  angle=atan2(a[0]*b[1]-a[1]*b[0],a[0]*b[0]+a[1]*b[1])
  sign=copysign(1,angle)
  l=q[2]*tan(abs(angle)/2)
  u=add(add(q,a,-l),normal(a),offset)
  w=add(add(q,b,l),normal(b),offset)
  assert (u[1]-start[1])>0,(start,u)
  rad=q[2]-sign*offset
  center=add(u,normal(a),sign*rad)
  mid=add(center,unit(center,((u[0]+w[0])/2,(u[1]+w[1])/2)),rad)
  edges.extend([(start,u),(u,mid,w)])
  start=w
 edges.append((start,(3.3-offset,62)))
 return edges
def boundary():
 outer=path(0)
 inner=path(1.0)[:-1]
 def lines(*pts):return list(zip(pts,pts[1:]))
 return outer+lines(outer[-1][-1],(0,62),(0,60.55),(2.3,60.55),inner[-1][-1])+[e[::-1] for e in inner[::-1]]+lines(inner[0][0],outer[0][0])
def run(_context):
 app=C.Application.get();doc=app.activeDocument
 assert doc.name.startswith('SpiRob - straight')
 folder=doc.dataFile.parentFolder
 doc=app.documents.add(C.DocumentTypes.FusionDesignDocumentType)
 d=F.Design.cast(app.activeProduct)
 r=d.rootComponent
 P=C.Point3D.create
 V=C.ValueInput.createByString
 op=F.FeatureOperations.NewBodyFeatureOperation
 sk=r.sketches.add(r.xZConstructionPlane)
 sk.name='Air path | 1 mm normal wall | sealed end down'
 def pt(p):return sk.modelToSketchSpace(P(p[0]/10,0,(62-p[1])/10))
 sk.isComputeDeferred=True
 for e in boundary():
  if len(e)==2:sk.sketchCurves.sketchLines.addByTwoPoints(pt(e[0]),pt(e[1]))
  else:sk.sketchCurves.sketchArcs.addByThreePoints(*[pt(p) for p in e])
 sk.isComputeDeferred=False
 print('profiles',sk.profiles.count)
 assert sk.profiles.count==1
 rv=r.features.revolveFeatures
 inp=rv.createInput(sk.profiles.item(0),r.zConstructionAxis,op)
 inp.setAngleExtent(False,V('360 deg'))
 f=rv.add(inp)
 f.name='Three linked pneumatic cells'
 f.bodies.item(0).name='Air core - inlet OD5 ID3'
 sk.isLightBulbOn=False
 d.userParameters.add('GuideThickness',V('1.6 mm'),'mm','Flat flexible tendon guides')
 for i,(R,v,m,t,h) in enumerate(profile()[1]):
  sk=r.sketches.add(r.xYConstructionPlane)
  sk.name='Guide %d | six dry tendon holes'%(i+1)
  x,y=[(-40,0),(0,39),(39,0)][i]
  def circle(a,b,rad):sk.sketchCurves.sketchCircles.addByCenterRadius(P(a/10,b/10,0),rad/10)
  circle(x,y,R)
  circle(x,y,v)
  for k in range(6):
   u=k*pi/3+pi/2
   circle(x+t*cos(u),y+t*sin(u),h)
  pr=next(p for p in sk.profiles if p.profileLoops.count==8)
  ef=r.features.extrudeFeatures.addSimple(pr,V('GuideThickness'),op)
  ef.name='Flat guide %d'%(i+1)
  ef.bodies.item(0).name='Guide %d - OD %.2f'%(i+1,2*R)
  sk.isLightBulbOn=False
 app.activeViewport.fit()
 print([(b.name,b.isSolid,b.volume) for b in r.bRepBodies])
 print(doc.saveAs('SpiRob - air core 3 cells R1',folder,'Base links 1-3. Print sealed end down. Separate guides.',''))
