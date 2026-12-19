from pathlib import Path
import json,zipfile,trimesh as tm,numpy as np,re,uuid,sys
from model import ca,sa
D=Path('R5KS')
with zipfile.ZipFile('patterns/review/Ta3-ABC-review.3mf') as old,zipfile.ZipFile(D/'SpiRob-L1-L3-KS.3mf','w',zipfile.ZIP_DEFLATED,compresslevel=2) as new:
 read=lambda f:old.read(f).decode()
 a=read('3D/3dmodel.model').split('<resources>')[0]+'<resources>\n';items=''
 c='<?xml version="1.0" encoding="UTF-8"?>\n<config>\n'
 for i,(j,x,name) in enumerate([('K',96.5,'K - Kresling L1-L3'),('S',148.5,'S - Smooth spiral L1-L3')]):
  file=f'3D/Objects/object_{i+1}.model';raw=read(file).split('<resources>')[0]+'<resources>\n';idx=2+i*2
  a+=f'<object id="{idx}" p:UUID="{uuid.uuid4()}" type="model"><components>\n'
  items+=f'<item objectid="{idx}" p:UUID="{uuid.uuid4()}" transform="1 0 0 0 1 0 0 0 1 {x} 120 18.966575" printable="1"/>\n'
  c+=f'<object id="{idx}"><metadata key="name" value="{name}"/><metadata key="extruder" value="1"/>\n'
  for part,kind,label,uid in [('3link','normal_part',name,idx-1),('block','support_blocker','Keep six tendon paths and air chambers clear',10+i)]:
   m=tm.load(D/f'{j}-{part}.stl');assert m.is_volume
   m.apply_transform([[1,0,0,0],[0,-sa,-ca,25.3],[0,ca,-sa,0],[0,0,0,1]])
   verts=''.join('<vertex x="%.7f" y="%.7f" z="%.7f"/>\n'%tuple(v) for v in m.vertices)
   faces=''.join('<triangle v1="%d" v2="%d" v3="%d"/>\n'%tuple(v) for v in m.faces)
   raw+=f'<object id="{uid}" p:UUID="{uuid.uuid4()}" type="model"><mesh><vertices>{verts}</vertices><triangles>{faces}</triangles></mesh></object>\n'
   a+=f'<component p:path="/{file}" objectid="{uid}" p:UUID="{uuid.uuid4()}" transform="1 0 0 0 1 0 0 0 1 0 0 0"/>\n'
   c+=f'<part id="{uid}" subtype="{kind}"><metadata key="name" value="{label}"/><metadata key="matrix" value="1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1"/><mesh_stat face_count="{len(m.faces)}" edges_fixed="0" degenerate_facets="0" facets_removed="0" facets_reversed="0" backwards_edges="0"/></part>\n'
  new.writestr(file,raw+'</resources></model>');c+='</object>\n';a+='</components></object>\n'
 a+=f'</resources><build p:UUID="{uuid.uuid4()}">\n{items}</build></model>'
 c+='<plate><metadata key="plater_id" value="1"/><metadata key="plater_name" value="Single-wall comparison - 0.90 mm"/><metadata key="locked" value="false"/><metadata key="filament_map_mode" value="Auto For Flush"/></plate><assemble/></config>'
 c=c.replace('Single-wall comparison','SpiRob links 1-3')
 d=json.loads(read('Metadata/project_settings.config'))
 changes=dict(independent_support_layer_height='0',wall_loops='4',support_object_xy_distance='0.34',support_threshold_angle='32',support_on_build_plate_only='1',brim_width='4',reduce_crossing_wall='1',outer_wall_speed='16',inner_wall_speed='19',support_top_z_distance='0.16',sparse_infill_density='100%',wall_generator='classic',enable_arc_fitting='0',detect_thin_wall='0')
 changes.update(dict(v.split('=') for v in sys.argv[1:]));d.update(changes)
 d['different_settings_to_system'][0]=';'.join(sorted(set(d['different_settings_to_system'][0].split(';'))|set(changes)))
 new.writestr('Metadata/project_settings.config',json.dumps(d,indent=2))
 new.writestr('Metadata/model_settings.config',c);new.writestr('3D/3dmodel.model',a)
 for f in ['[Content_Types].xml','Metadata/filament_sequence.json','Metadata/slice_info.config']:new.writestr(f,old.read(f))
 for f,skip in [('_rels/.rels','png'),('3D/_rels/3dmodel.model.rels','object_3')]:
  new.writestr(f,'\n'.join(l for l in read(f).splitlines() if skip not in l))
