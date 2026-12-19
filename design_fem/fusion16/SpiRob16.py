# SpiRob R3, 20-body/16-chamber reference, unloaded, mm.
# Each row stores base shoulder, lower rim, upper rim and distal shoulder as (y, radius).
import math
BODIES = [((1.40337, 3.73775), (6.82609, 18.18067), (18.0819, 18.18067), (20.50598, 3.57105)),
 ((22.43297, 3.55423), (27.57638, 17.25322), (38.258, 17.25322), (40.55723, 3.39606)),
 ((42.3898, 3.38007), (47.26814, 16.37309), (57.40486, 16.37309), (59.58561, 3.23)),
 ((61.32857, 3.21479), (65.95537, 15.53785), (75.57499, 15.53785), (77.6433, 3.07242)),
 ((79.30122, 3.05795), (83.68931, 14.74523), (92.81821, 14.74523), (94.77982, 2.92287)),
 ((96.35704, 2.9091), (100.5186, 13.99303), (109.18181, 13.99303), (111.04216, 2.78095)),
 ((112.5428, 2.76785), (116.48938, 13.27921), (124.71066, 13.27921), (126.47491, 2.64627)),
 ((127.90288, 2.63381), (131.64545, 12.6018), (139.44734, 12.6018), (141.1204, 2.51846)),
 ((142.4794, 2.5066), (146.02837, 11.95895), (153.43226, 11.95895), (155.01879, 2.39717)),
 ((156.31233, 2.38588), (159.67758, 11.34889), (166.70377, 11.34889), (168.20817, 2.28207)),
 ((169.43961, 2.27132), (172.6305, 10.76996), (179.29827, 10.76996), (180.72474, 2.17284)),
 ((181.89723, 2.16261), (184.92266, 10.22055), (191.25029, 10.22055), (192.6028, 2.06918)),
 ((193.71936, 2.05944), (196.58776, 9.69917), (202.5926, 9.69917), (203.87492, 1.97081)),
 ((204.9384, 1.96153), (207.6578, 9.20439), (213.35632, 9.20439), (214.57203, 1.87746)),
 ((215.58513, 1.86862), (218.16312, 8.73485), (223.57094, 8.73485), (224.72345, 1.78887)),
 ((225.68875, 1.78044), (228.13254, 8.28926), (233.2645, 8.28926), (234.35702, 1.7048)),
 ((235.27695, 1.69677), (237.59339, 7.86641), (242.46355, 7.86641), (243.49915, 1.62502)),
 ((244.37603, 1.61736), (246.57162, 7.46512), (251.19334, 7.46512), (252.17492, 1.5493)),
 ((253.01094, 1.54201), (255.09185, 7.0843), (259.4778, 7.0843), (260.40811, 1.47745)),
 ((261.20537, 1.4705), (263.17743, 6.72291), (267.33965, 6.72291), (268.29943, 0.93845))]
ACTIVE = (1,2,3,4,5,6,7,8,9,10,11,12,13,15,17,19)
LENGTH=BODIES[-1][-1][0]
DEPTH=5.25
WALL=0.8
SEAL=1.25
GUIDE_RADII=(1.0,.75)
GUIDE_OFFSETS=(15.,5.)
GUIDE_Y=270.
def bore(y):
    return 1.875-y*math.tan(math.radians(.2))
def rounded(points):
    # Corner radii are modelled with analytic tangent circular arcs, in the scaled meridian.
    out=[]
    def line(x,y):
        if math.dist(x,y)>1e-7:out.append((x,y))
    pos=points[0][:2]
    for i in range(1,len(points)-1):
        b=points[i]
        q=b[:2]
        if len(b)==2:
            line(pos,q);pos=q;continue
        def unit(v):
            a=math.dist(q,v[:2])
            return [(v[j]-q[j])/a for j in (0,1)]
        l,r=unit(points[i-1]),unit(points[i+1])
        s=math.dist(l,r)*.5
        h=b[2]*math.sqrt(1-s*s)/s
        a=tuple(q[j]+l[j]*h for j in (0,1))
        c=tuple(q[j]+r[j]*h for j in (0,1))
        bis=[l[j]+r[j] for j in (0,1)]
        m=tuple(q[j]+bis[j]/math.hypot(*bis)*b[2]*(1/s-1) for j in (0,1))
        line(pos,a);out.append((a,m,c));pos=c
    line(pos,points[-1][:2])
    return out
def section():
    shell=[(0.,0.),(0.,3.75)]
    ext=[]
    # The inlet cut starts slightly outside the model.
    air=[(-.5,0.),(-.5,bore(-.5))]
    for n,(a,b,c,d) in enumerate(BODIES,1):
        shell.extend((a,b,c,d))
        if n not in ACTIVE:continue
        sy=(d[0]-a[0])/17.19581
        sr=b[1]/16.37309
        def tr(poly):
            return [(a[0]+p[0]*sy,p[1]*sr)+((p[2]*math.sqrt(sy*sr),) if len(p)==3 else ()) for p in poly]
        R={13:10.35,15:10.05,17:9.7,19:9.3}.get(n,10.5)
        hub=4.15
        t0=min(1.65,max(WALL,.8/sr))
        depth=min(DEPTH,5.25-.85*(t0-.8))
        high=13.05
        low=high-depth
        def ramp(r):return high+(r-R)*depth/(R-hub)
        offset=t0*math.hypot(1,depth/(R-hub))
        z=low-offset
        op=tr([(5.8,16.37309),(10.1,R+1.4,.75),(ramp(R+.7),R+.7,.9),(low,hub,.85),(13.9,hub,.6),(14.2,16.37309)])
        ext.append(op+[(op[-1][0],b[1]+.7),(op[0][0],b[1]+.7)])
        ip=tr([(1.05,2.55),(R-1.45,R-.35,1.),(ramp(R-.35)-offset,R-.35,.57),(z,hub,.8)])
        y=ip[0][0];z=ip[-1][0]
        air.append((y,bore(y)))
        air.extend(ip)
        if n!=19:air.append((z,bore(z)))
        else:
            air.append((z,0.))
            seal=z+min(SEAL,(d[0]-z)*.86)
    shell.append((LENGTH,0.))
    end=LENGTH+1.
    vent=[(seal,0.),(seal,bore(seal)),(end,bore(end)),(end,0.)]
    return [[rounded(p+[p[0]]) for p in loops] for loops in [[shell],ext,[air],[vent]]]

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
    for plane,name in [(r.xYConstructionPlane,'01 | Air chambers and blind seal'),(r.yZConstructionPlane,'02 | Opposing tendon paths')]:
        sec=d.analyses.sectionAnalyses
        ip=sec.createInput(plane,0.)
        ip.isHatchShown=False
        item=sec.add(ip)
        item.name=name
        item.isLightBulbOn=False
