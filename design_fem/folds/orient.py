import trimesh as tm,numpy as np,sys
for n in ['target16','extra','guarded','bellfine']:
 m=tm.load(n+'-study.stl')
 print(n,m.is_volume,m.body_count,m.extents)
 # place the tapered outermost surface along the bed
 a=np.arctan((18.18-6.72)/(267.34-6.826))
 m.apply_transform(tm.transformations.rotation_matrix(np.pi/2+a,[0,1,0]))
 m.apply_transform(tm.transformations.rotation_matrix(-np.pi/4,[0,0,1]))
 m.apply_translation([128,128,0]-np.r_[m.bounds.mean(0)[:2],m.bounds[0,2]])
 print(m.bounds)
 m.export(n+'-diagonal.stl')
