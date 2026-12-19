from pathlib import Path
import zipfile,re,trimesh as tm,numpy as np
D=Path('patterns/review')
with zipfile.ZipFile('seven/lateral/Ta357-side.3mf') as src,zipfile.ZipFile(D/'Ta3-ABC-review.3mf','w',zipfile.ZIP_DEFLATED,compresslevel=2) as out:
 for f in src.namelist():
  b=src.read(f)
  if f.startswith('3D/Objects/object_'):
   i=int(f[-7])-1;j='ABC'[i]
   m=tm.load(f'patterns/review/{j}.stl')
   print(j,m.volume,m.is_volume,m.bounds,flush=True);assert m.is_volume and m.body_count==1
   m.apply_translation(-m.bounds.mean(0))
   mesh='<mesh><vertices>'+''.join('<vertex x="%.9g" y="%.9g" z="%.9g"/>\n'%tuple(v) for v in m.vertices)+'</vertices><triangles>'+''.join('<triangle v1="%d" v2="%d" v3="%d"/>\n'%tuple(v) for v in m.faces)+'</triangles></mesh>'
   b=re.sub(b'<mesh>.*?</mesh>',mesh.encode(),b,count=1,flags=re.S)
  if f=='3D/3dmodel.model':
   b=re.sub(b'(<item objectid=".*?transform=")[^"]+',lambda m:m[1]+b'1 0 0 0 0 1 0 -1 0 0 134.9 -103.627',b)
  if f=='Metadata/model_settings.config':
   for i,j in enumerate('ABC'):b=b.replace(f'SpiRob-Ta{3+2*i}'.encode(),f'Ta3-{j}'.encode())
  out.writestr(f,b)
