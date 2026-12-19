import json,trimesh as tm,numpy as np
d=json.load(open('process.json'))
d.update(enable_support='1',support_on_build_plate_only='1',support_type='normal(auto)',sparse_infill_density='99%',sparse_infill_pattern='grid',wall_loops='4',wall_generator='arachne',brim_type='outer_only',brim_width='7')
json.dump(d,open('supported.json','w'))
m=tm.load('target16-diagonal.stl')
m.export('side-diagonal.stl')
for n,sign in [('lean',1),('tip',-1)]:
 m=tm.load('target16-study.stl')
 m.apply_transform(tm.transformations.rotation_matrix(np.deg2rad(32 if sign==1 else 148),[0,1,0]))
 m.apply_translation([128,128,0]-np.r_[m.bounds.mean(0)[:2],m.bounds[0,2]])
 print(n,m.extents)
 m.export(n+'-diagonal.stl')
