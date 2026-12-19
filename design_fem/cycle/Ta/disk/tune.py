import zipfile,json,sys
a,b=sys.argv[1:3]
from pathlib import Path
folder=Path('opt')/b;folder.mkdir(exist_ok=True)
with zipfile.ZipFile('opt/'+a+'/Ta5.3mf') as z,zipfile.ZipFile(folder/'Ta5.3mf','w',zipfile.ZIP_DEFLATED) as out:
 for name in z.namelist():
  f=z.read(name)
  if name=='Metadata/project_settings.config':
   d=json.loads(zipfile.ZipFile('opt/C/Ta5.3mf').read(name))
   d.update(min_feature_size='10%',wall_transition_angle='25',wall_transition_length='45%',wall_transition_filter_deviation='10%',outer_wall_line_width='0.36',inner_wall_line_width='0.38',wall_loops='2',support_top_z_distance='0.16',resolution='0.004',seam_position='random')
   d.update(dict(v.split('=') for v in sys.argv[3:]))
   f=json.dumps(d)
  out.writestr(name,f)
