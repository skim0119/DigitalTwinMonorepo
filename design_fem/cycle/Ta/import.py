import adsk.core as C, adsk.fusion as F
app=C.Application.get()
print('previous',app.activeDocument.name)
path='@DIR@/SpiRob-Ta-L3'
im=app.importManager
doc=im.importToNewDocument(im.createSTEPImportOptions(path+'.step'))
d=F.Design.cast(doc.products.itemByProductType('DesignProductType'))
r=d.rootComponent
print(doc.name,r.bRepBodies.count,r.allOccurrences.count)
for b in r.bRepBodies:
 print(b.isSolid,b.volume,b.faces.count,b.isValid,b.lumps.count,b.preciseBoundingBox.minPoint.asArray(),b.preciseBoundingBox.maxPoint.asArray())
app.activeViewport.fit()
