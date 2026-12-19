import adsk.core as C,adsk.fusion as F
def run(context):
 app=C.Application.get()
 doc=app.activeDocument
 d=F.Design.cast(app.activeProduct)
 b=d.rootComponent.bRepBodies.item(0)
 assert b.name.startswith('Ta L3') and b.isSolid
 v=app.activeViewport
 if hasattr(C,"VisualStyles"):v.visualStyle=C.VisualStyles.ShadedVisualStyle
 v.refresh()
 path='@DIR@/SpiRob-Ta-L3'
 print(v.saveAsImageFile(path+'.png',1050,860))
 exp=d.exportManager
 print('archive',exp.execute(exp.createFusionArchiveExportOptions(path+'.f3d')))
 folder=next(x.dataFile.parentFolder for x in app.documents if x.name.startswith('SpiRob R5'))
 print(folder.name,doc.saveAs('SpiRob Ta - L3 spiral diaphragm',folder,'Single through-bore module, six spiral folds, 66 deg sweep, nominal 0.72 mm membrane',''),doc.name)
