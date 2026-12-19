import json,zipfile,pathlib
for suffix,h in [('demo','0.16'),('fine','0.12')]:
 d=pathlib.Path('slices/side-'+suffix);d.mkdir(exist_ok=True)
 with zipfile.ZipFile('slices/side-b94/block.3mf') as s, zipfile.ZipFile(d/'demo.3mf','w',zipfile.ZIP_DEFLATED,compresslevel=2) as t:
  for n in s.namelist():
   v=s.read(n)
   if n=='Metadata/project_settings.config':
    c=json.loads(v)
    edits=dict(layer_height=h,support_top_z_distance=h,seam_gap='0%',initial_layer_speed='18',initial_layer_infill_speed='22',outer_wall_speed='25',inner_wall_speed='30',internal_solid_infill_speed='35',sparse_infill_speed='35',top_surface_speed='25',gap_infill_speed='25',bridge_speed='22',support_speed='40',support_interface_speed='25',overhang_1_4_speed='25',overhang_2_4_speed='20')
    for k,a in edits.items():c[k]=[a] if isinstance(c[k],list) else a
    c['different_settings_to_system'][0]+=';'+';'.join(edits)
    v=json.dumps(c,indent=4).encode()
   t.writestr(n,v)
