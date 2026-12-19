import manifold3d as md,trimesh
import numpy as np,sys
source={'guarded':'guarded','extra':'extra','target16':'target16','bellfine':'run'}[sys.argv[1]]
exec(open(source+'.py').read().split('from solver import Model')[0].split('g.initialize()')[0])
# Revolve exact piecewise meridian and subtract six tapered tendon paths.
poly=np.array(inner+outer[::-1])[:,::-1]
cs=md.CrossSection(poly[::-1].copy())
M=md.Manifold
part=cs.revolve(160)
print('init',part.status(),part.volume(),part.genus())
for angle in range(0,360,60):
 hole=M.cylinder(272,1+1/1080,1-271/1080,48).translate((0,0,-1)).transform([[1,0,-1/27,15],[0,1,0,0],[0,0,1,0]]).rotate((0,0,angle))
 part=part-hole
print('final',part.status(),part.volume(),part.genus())
mesh=part.to_mesh()
a=trimesh.Trimesh(mesh.vert_properties[:,:3],mesh.tri_verts)
print(a.is_volume,a.is_watertight,a.body_count,a.bounds)
assert a.is_volume and a.body_count==1
path=sys.argv[1]+'-study.stl'
a.export(path)
b=trimesh.load(path)
print('roundtrip',b.is_volume,b.body_count)
