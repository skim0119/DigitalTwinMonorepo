import json,pathlib
base=pathlib.Path('/Applications/BambuStudio.app/Contents/Resources/profiles/BBL')
def read(k,n):
 d=json.load(open(base/k/(n+'.json')))
 if 'inherits' in d:d=read(k,d.pop('inherits'))|d
 return d
for k,n in [('machine','Bambu Lab P1S 0.4 nozzle'),('process','0.20mm Standard @BBL X1C'),('filament','Bambu TPU 95A @BBL X1C')]:
 d=read(k,n)
 print(k,d.get('printable_area'),d.get('printable_height'),d.get('filament_type'),d.get('enable_support'))
 json.dump(d,open(k+'.json','w'))
