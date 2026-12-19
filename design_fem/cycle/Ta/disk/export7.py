from compare3 import *
import shutil,zipfile,trimesh as tm,json
s=Path('seven');out=s/'SpiRob-Ta357';out.mkdir(exist_ok=True)
for sub in ['STEP','STL','Data']:(out/sub).mkdir(exist_ok=True)
for suffix in ('step','stl'):
 for f in (s/'links').glob('*.'+suffix):shutil.copy(f,out/suffix.upper()/f.name)
shutil.copy(s/'m4/Ta357.3mf',out/'SpiRob-Ta357-Q1-Pro.3mf')
shutil.copy(s/'SpiRob-Ta357.pdf',out/'SpiRob-Ta357.pdf')
shutil.copy(s/'Ta7-search.csv',out/'Data/Ta7-search.csv')
for a in ['check.log','fine.log','result.json']:shutil.copy(s/'m4'/a,out/'Data'/a)
for t,files in [('selected',full+[next(s.glob('v40_*'))]),('matched',[s/f'same{n}' for n in [3,5,7]])]:
 for j,f in zip([3,5,7],files):
  shutil.copy(f/'data.csv',out/'Data'/f'Ta{j}-{t}.csv')
with zipfile.ZipFile(out/'SpiRob-Ta357-Q1-Pro.3mf') as z:
 assert z.testzip()==None
 c=z.read('Metadata/model_settings.config');assert c.count(b'subtype="support_enforcer"')==3 and c.count(b'subtype="normal_part"')==3
 for j in [3,5,7]:
  m=tm.load(out/'STL'/f'SpiRob-Ta{j}.stl');assert m.is_volume and m.body_count==1 and m.euler_number==-22;assert f'face_count="{len(m.faces)}"'.encode() in c
 print('3MF and separate exports consistent')
with zipfile.ZipFile(s/'SpiRob-Ta357-kit.zip','w',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
 for p in out.rglob('*'):
  if p.is_file():z.write(p,p.relative_to(s))
with zipfile.ZipFile(s/'SpiRob-Ta357-kit.zip') as z:print(len(z.namelist()),z.testzip())
