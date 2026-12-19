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
