from pathlib import Path
import numpy as np,trimesh as tm,sys,zipfile
s=Path('seven/plate');o=Path('seven/kit')
if len(sys.argv)==1:
 for j in [3,5,7]:
  m=tm.load(o/f'Ta{j}.stl');print(j,m.volume,m.is_volume,m.body_count,m.euler_number);assert m.is_volume and m.body_count==1
  m.apply_translation([122.5+(j-5)*18,120,0]);m.export(s/f'Ta{j}.stl')
else:
 with zipfile.ZipFile('opt/G/Ta5.3mf') as ref,zipfile.ZipFile(s/'raw.3mf') as z,zipfile.ZipFile(s/'Ta357.3mf','w',zipfile.ZIP_DEFLATED) as out:
  for name in z.namelist():out.writestr(name,(ref if name=='Metadata/project_settings.config' else z).read(name))
