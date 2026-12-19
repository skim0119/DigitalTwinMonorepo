from pathlib import Path
import numpy as np,sys,uuid,zipfile,json,trimesh as tm
import curve3,curve,curve7
src=Path('seven/body');dest=Path('seven')/sys.argv[1];dest.mkdir(exist_ok=True)
def block(j):
 d,p={3:(curve3,(40,3.3,2.95,.32,.65)),5:(curve,(20,3.3,2.5,.32,.65)),7:(curve7,(20,1.95,2.3,.32,1.))}[j]
 # underside contour volumes contact only the outside of each movable diaphragm
 x,w,k=d.geom(*p,81,180)
 x=x[:,(-np.arange(180))%180].copy();x[:,:,1]*=-1;x[:,:,2]=9-x[:,:,2]-.045
 x[:,:,2]={3:5.68,5:5.84,7:6.92}[j]
 t=np.arange(180)*2*np.pi/180
 def ring(r,z):return np.stack([r*np.cos(t),r*np.sin(t),0*t+z],-1)
 x=np.concatenate([x,[ring(11.15,8.5),ring(16.7,12.1),ring(16.75,3.4),ring(2.65,3.4)]])
 V=x.reshape(-1,3)
 I=np.arange(len(V)).reshape(-1,180);J=np.roll(I,-1,axis=1)
 B=np.roll(I,-1,axis=0);C=np.roll(J,-1,axis=0)
 F=np.vstack((np.stack([I,B,C],2).reshape(-1,3),np.stack([I,C,J],2).reshape(-1,3)))
 m=tm.Trimesh(V,F,process=False);assert m.is_volume
 return m
with zipfile.ZipFile(src/'raw.3mf') as z,zipfile.ZipFile('opt/G/Ta5.3mf') as ref,zipfile.ZipFile(dest/'Ta357.3mf','w',zipfile.ZIP_DEFLATED,compresslevel=2) as out:
 c=z.read('Metadata/model_settings.config').decode();a=z.read('3D/3dmodel.model').decode();D=json.loads(ref.read('Metadata/project_settings.config'))
 D.update(support_type='normal(manual)',support_on_build_plate_only='0',support_threshold_angle='47',support_bottom_z_distance='0.16',support_interface_bottom_layers='2',support_bottom_interface_spacing='0.2',support_base_pattern_spacing='1.6',support_top_z_distance='0.16',sparse_infill_density='100%',support_object_xy_distance='0.29')
 D.update(dict(i.split('=') for i in sys.argv[2:]))
 for i,j in enumerate([3,5,7]):
  m=block(j);x=122.5+(j-5)*22;idx=10+i;name=f'3D/Objects/object_{i+1}.model'
  off=m.bounds.mean(0);m.apply_translation(-off);X,Y,Z=off+[x,120,0]
  verts=''.join('     <vertex x="%.7f" y="%.7f" z="%.7f"/>\n'%tuple(v) for v in m.vertices);faces=''.join('     <triangle v1="%d" v2="%d" v3="%d"/>\n'%tuple(v) for v in m.faces)
  obj=f'<object id="{idx}" p:UUID="{uuid.uuid4()}" type="model"><mesh><vertices>{verts}</vertices><triangles>{faces}</triangles></mesh></object>'
  out.writestr(name,z.read(name).replace(b'</resources>',obj.encode()+b'</resources>'))
  comp=f'<component p:path="/{name}" objectid="{idx}" p:UUID="{uuid.uuid4()}" transform="1 0 0 0 1 0 0 0 1 {X} {Y} {Z}"/>'
  pos=a.index('</components>',a.index(f'p:path="/{name}"'));a=a[:pos]+comp+a[pos:]
  part=f'<part id="{idx}" subtype="support_enforcer"><metadata key="name" value="Ta{j} external folds"/><metadata key="matrix" value="1 0 0 {X} 0 1 0 {Y} 0 0 1 {Z} 0 0 0 1"/><mesh_stat face_count="{len(m.faces)}" edges_fixed="0" degenerate_facets="0" facets_removed="0" facets_reversed="0" backwards_edges="0"/></part>'
  pos=c.index('</object>',c.index(f'<object id="{2*i+2}">'));c=c[:pos]+part+c[pos:]
 for name in z.namelist():
  if name.startswith('3D/Objects/'):continue
  f={'Metadata/model_settings.config':c,'3D/3dmodel.model':a,'Metadata/project_settings.config':json.dumps(D)}.get(name,z.read(name));out.writestr(name,f)
