import zipfile,re
from pathlib import Path
p=Path('seven/sideways');p.mkdir(exist_ok=True)
with zipfile.ZipFile('seven/horizontal/Ta357-side.3mf') as z,zipfile.ZipFile(p/'Ta357-side.3mf','w',zipfile.ZIP_DEFLATED,compresslevel=2) as w:
 for f in z.namelist():
  v=z.read(f)
  if f=='3D/3dmodel.model':
   v=v.decode()
   for i,t in [(4,'1 0 0 0 0 1 0 -1 0 0 134.9 -103.627'),(6,'0 -0 1 -1 0 0 0 -1 0 286.5 134.9 -150.127')]:
    v=re.sub(f'(<item objectid="{i}" .*?transform=")[^"]+',lambda m:m[1]+t,v)
  w.writestr(f,v)
