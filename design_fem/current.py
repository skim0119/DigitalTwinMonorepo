import adsk.core as C,adsk.fusion as F, math
def run(_context):
 app=C.Application.get()
 doc=app.activeDocument
 d=F.Design.cast(app.activeProduct)
 r=d.rootComponent
 assert doc.name.startswith('SpiRob - air assembly')
 print(doc.dataFile.versionNumber,doc.isModified)
 folder='/Users/skim0119/.codex-Cresset/visualizations/2026/12/12/01a2690b-6340-7ed3-a18f-0c58e931f675/'
 for x in app.documents:
  print(x.name,x.dataFile.versionNumber)
  if 'straight tendons' in x.name or 'assembly' in x.name:
   x.activate()
   em=F.Design.cast(app.activeProduct).exportManager
   print(em.execute(em.createFusionArchiveExportOptions(folder+('Straight.f3d' if 'straight' in x.name else 'Assembled.f3d'))))
 doc.activate()
