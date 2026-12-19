import adsk.core as C,adsk.fusion as F
def run(context):
 app=C.Application.get()
 d=F.Design.cast(app.activeProduct)
 r=d.rootComponent
 body=r.bRepBodies.item(0)
 assert body.isSolid and body.lumps.count==1 and abs(body.volume-4.7287)<.01 and app.activeDocument.name.startswith('Untitled')
 body.name='Ta L3 | Six spiral folds - 66 deg sweep'
 sec=d.analyses.sectionAnalyses
 for pl,z,title in [(r.xYConstructionPlane,0.,'Longitudinal | pressure chamber'),(r.xZConstructionPlane,1.15*r.xZConstructionPlane.geometry.normal.y,'Transverse | spiral membrane')]:
  ip=sec.createInput(pl,z)
  ip.isHatchShown=False
  item=sec.add(ip)
  item.name=title
  item.isLightBulbOn=z!=0
 print('analysis', [k for k in dir(item) if not k.startswith('_')])
 v=app.activeViewport
 cam=v.camera
 cam.isSmoothTransition=False
 cam.target=C.Point3D.create(0,.85,0)
 cam.eye=C.Point3D.create(2.4,10,3.6)
 cam.upVector=C.Vector3D.create(0,0,-1)
 cam.isFitView=True
 v.camera=cam
 v.refresh()
 print(v.saveAsImageFile('@DIR@/view.png',950,740))
