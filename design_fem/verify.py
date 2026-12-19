import trimesh as t,numpy as np
from section import *
mesh=t.load('SpiRob-Air-R1.stl')
print(mesh.bounds,mesh.is_volume)
parts=sorted(mesh.split(only_watertight=False),key=lambda m:-m.volume)
assert len(parts)==4
if mesh.extents[2]<10:
 for m in parts:m.apply_scale(10)
 t.util.concatenate(parts).export('SpiRob-Air-R1.stl')
for i,m in enumerate(parts):
 print(i,m.volume,m.is_volume,m.euler_number,m.bounds)
 assert m.is_volume and m.euler_number==(2 if not i else -12)
 if i:
  R,v,y,t0,h=profile()[1][i-1]
  m.apply_translation([-m.bounds[:,0].mean(),-m.bounds[:,1].mean(),62-y-.8])
  z=parts[0].vertices
  # slice across guide thickness
  maxr=max(np.linalg.norm(s.vertices[:,:2],axis=1).max() for s in [parts[0].section(plane_normal=[0,0,1],plane_origin=[0,0,w]) for w in np.linspace(62-y-.8,62-y+.8,11)])
  print('clearance',v-maxr)
 else:m.export('Core.stl')
 with open('part%d.inc'%i,'w') as f:
  print('mesh2{vertex_vectors{',len(m.vertices),file=f)
  np.savetxt(f,m.vertices[:,[0,2,1]],fmt=',<%.5f,%.5f,%.5f>')
  print('} face_indices{',len(m.faces),file=f)
  np.savetxt(f,m.faces,fmt=',<%d,%d,%d>')
  print('} inside_vector <.13,.39,1> texture{'+('C' if i else 'T')+'}}',file=f)
t.util.concatenate(parts).export('Assembly.stl')
