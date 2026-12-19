import adsk.core as C,adsk.fusion as F,math
def run(_context):
 app=C.Application.get()
 doc=app.activeDocument
 d=F.Design.cast(app.activeProduct)
 r=d.rootComponent
 assert doc.name.startswith('SpiRob R2')
 print(doc.save('Integral L1 pneumatic chamber, original joints and six tendon paths'))
 cam=app.activeViewport.camera
 p=C.Point3D.create
 cam.eye=p(5,1.9,11)
 cam.target=p(0,5.1,0)
 cam.upVector=C.Vector3D.create(0,1,0)
 cam.viewExtents=4.6
 cam.isSmoothTransition=False
 app.activeViewport.camera=cam
 print(doc.name,doc.isModified,r.bRepBodies.count,[(t.entity.name,t.entity.healthState) for t in d.timeline if hasattr(t.entity,'healthState') and t.entity.healthState])
