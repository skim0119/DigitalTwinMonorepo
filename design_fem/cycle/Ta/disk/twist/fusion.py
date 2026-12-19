import adsk.core as C,adsk.fusion as F
def run(context):
 app=C.Application.get()
 path='@DIR@/disk/twist/SpiRob-Ta2-L3'
 im=app.importManager
 doc=im.importToNewDocument(im.createSTEPImportOptions(path+'.step'))
 d=F.Design.cast(doc.products.itemByProductType('DesignProductType'))
 r=d.rootComponent
 body=r.bRepBodies.item(0)
 print(r.bRepBodies.count,body.isSolid,body.lumps.count,body.volume,body.faces.count)
 assert body.isSolid and body.lumps.count==1 and r.bRepBodies.count==1
 body.name='Ta2 L3 | Three spiral folds - 120 deg sweep'
 sec=d.analyses.sectionAnalyses
 for pl,z,title in [(r.xYConstructionPlane,0.,'Longitudinal | pressure chamber'),(r.xZConstructionPlane,1.26*r.xZConstructionPlane.geometry.normal.y,'Transverse | spiral membrane')]:
  ip=sec.createInput(pl,z)
  ip.isHatchShown=False
  item=sec.add(ip)
  item.name=title
  item.isLightBulbOn=z!=0
 v=app.activeViewport
 cam=v.camera
 cam.isSmoothTransition=False
 cam.target=C.Point3D.create(0,.85,0)
 cam.eye=C.Point3D.create(2.4,10,3.6)
 cam.upVector=C.Vector3D.create(0,0,-1)
 cam.isFitView=True
 v.camera=cam
 v.refresh()
 print(v.saveAsImageFile(path+'.png',1100,910))
 exp=d.exportManager
 print('export',exp.execute(exp.createFusionArchiveExportOptions(path+'.f3d')))
 doc.name='SpiRob Ta2 - L3 spiral diaphragm'
