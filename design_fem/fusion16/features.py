
import adsk.core as C,adsk.fusion as F
P=C.Point3D.create
V=C.ValueInput.createByString
def refPt(p):
    return P(p[1]*.1,p[0]*.1,0.)
def revolve(r,loops,name,new=False):
    sk=r.sketches.add(r.xYConstructionPlane)
    sk.name=name+' | meridian'
    sk.isComputeDeferred=True
    for path in loops:
        for edge in path:
            if len(edge)==2:
                sk.sketchCurves.sketchLines.addByTwoPoints(*[refPt(pt) for pt in edge])
            else:
                sk.sketchCurves.sketchArcs.addByThreePoints(*[refPt(pt) for pt in edge])
    sk.isComputeDeferred=False
    print(name,'profiles',sk.profiles.count)
    assert sk.profiles.count==len(loops)
    if len(loops)==1:profiles=sk.profiles.item(0)
    else:
        profiles=C.ObjectCollection.create()
        for p in sk.profiles:profiles.add(p)
    rev=r.features.revolveFeatures
    op=F.FeatureOperations.NewBodyFeatureOperation if new else F.FeatureOperations.CutFeatureOperation
    inp=rev.createInput(profiles,r.yConstructionAxis,op)
    inp.setAngleExtent(False,V('360 deg'))
    feature=rev.add(inp)
    feature.name=name
    sk.isLightBulbOn=False
    print('solid',r.bRepBodies.count,r.bRepBodies.item(0).volume,feature.healthState,feature.errorOrWarningMessage)
    assert r.bRepBodies.count==1 and r.bRepBodies.item(0).isSolid
    return feature
def cable(d,r):
    stations=[]
    for j,k in enumerate(['Base','Distal']):
        plane=r.xZConstructionPlane
        if j:
            inp=r.constructionPlanes.createInput()
            inp.setByOffset(plane,V('270 mm' if plane.geometry.normal.y>0 else '-270 mm'))
            plane=r.constructionPlanes.add(inp)
            plane.name='Tendon loft end | Y = 270 mm'
            plane.isLightBulbOn=False
            assert abs(plane.geometry.origin.y-27)<1.e-5
        sk=r.sketches.add(plane)
        sk.name=k+' tendon opening'
        center=sk.modelToSketchSpace(P(0,GUIDE_Y*j*.1,GUIDE_OFFSETS[j]*.1))
        circ=sk.sketchCurves.sketchCircles.addByCenterRadius(center,GUIDE_RADII[j]*.1)
        name='Tendon'+k+'Diameter'
        d.userParameters.add(name,V(str(2*GUIDE_RADII[j])+' mm'),'mm','Diameter at Y = %g mm'%(GUIDE_Y*j))
        dim=sk.sketchDimensions.addDiameterDimension(circ,P(center.x+.45,center.y+.42,0))
        dim.parameter.expression=name
        circ.centerSketchPoint.isFixed=True
        print('guide profile',circ.centerSketchPoint.worldGeometry.asArray(),circ.radius)
        stations.append(sk.profiles.item(0))
        sk.isLightBulbOn=False
    loft=r.features.loftFeatures
    inp=loft.createInput(F.FeatureOperations.CutFeatureOperation)
    for pr in stations:inp.loftSections.add(pr)
    inp.isSolid=True
    cut=loft.add(inp)
    cut.name='Straight tapered tendon path | 01'
    print('loft',cut.healthState,cut.errorOrWarningMessage,r.bRepBodies.item(0).volume)
    objects=C.ObjectCollection.create()
    objects.add(cut)
    patterns=r.features.circularPatternFeatures
    inp=patterns.createInput(objects,r.yConstructionAxis)
    inp.quantity=V('6')
    inp.totalAngle=V('360 deg')
    inp.isSymmetric=False
    pat=patterns.add(inp)
    pat.name='Six tendon paths | 60 deg spacing'
    print('pattern',pat.healthState,pat.errorOrWarningMessage,r.bRepBodies.item(0).volume)
def view(app):
    cam=app.activeViewport.camera
    cam.eye=P(6,13.415,60)
    cam.target=P(0,13.415,0)
    cam.upVector=C.Vector3D.create(-1,0,.1)
    cam.cameraType=C.CameraTypes.OrthographicCameraType
    cam.isSmoothTransition=False
    app.activeViewport.camera=cam
    app.activeViewport.fit()
def run(_context):
    app=C.Application.get()
    doc=app.documents.add(C.DocumentTypes.FusionDesignDocumentType)
    d=F.Design.cast(app.activeProduct)
    d.designType=F.DesignTypes.ParametricDesignType
    r=d.rootComponent
    r.attributes.add('SpiRob','Variant','R3C16')
    r.attributes.add('SpiRob','ActiveBodies','1-13,15,17,19')
    sections=section()
    for i,title in enumerate(['20-body taper and original flexure necks','16 external diaphragm recesses','16 chambers and shared inlet','Distal vent | 1.25 mm blind seal']):
        revolve(r,sections[i],title,i==0)
    cable(d,r)
    r.bRepBodies.item(0).name='SpiRob R3 | single-piece 16-cone arm'
    d.computeAll()
    view(app)
    print('finished',doc.name,d.timeline.count,r.bRepBodies.count, r.bRepBodies.item(0).volume)
