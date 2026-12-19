from curve3 import *
import trimesh as tm,json,zipfile,shutil
def build(p,folder):
 a,d,b,h,l=p
 x,w,k=geom(*p,161,360);w[[0,-1]]=[0,0,1]
 hi=x+w*h/2;lo=x-w*h/2
 M=x.shape[1];t=np.arange(M)*2*np.pi/M
 def ring(r,z):return np.array([r*np.cos(t),r*np.sin(t),z+0*t]).T
 bed=np.floor((lo[:,:,2].min()-.55)*10)/10
 rings=np.concatenate(([ring(ri,l+1.6)],hi,[ring(ro,1.2),ring(12.5,1.2),ring(12.5,bed),ring(ro,bed)],lo[::-1],[ring(ri,bed)]))
 V=np.vstack([rings.reshape(-1,3),[0,0,l+1.6],[0,0,bed]])
 I=np.arange(len(V)-2).reshape(-1,M);J=np.roll(I,-1,axis=1)
 F=np.vstack((np.stack([I[:-1],I[1:],J[1:]],2).reshape(-1,3),np.stack([I[:-1],J[1:],J[:-1]],2).reshape(-1,3),np.stack([I[0],J[0],0*I[0]+len(V)-2],1),np.stack([J[-1],I[-1],0*I[0]+len(V)-1],1)))
 V[:,2]-=bed
 m=tm.Trimesh(V,F,process=False);assert m.is_volume and m.euler_number==2
 print('radius',1/k.max(),'bounds',m.bounds,'volume',m.volume,flush=True)
 for skin in [hi,lo]:
  cross=np.cross(np.diff(skin,axis=0),np.roll(skin,-1,1)[:-1]-skin[:-1]);print('projected orientation',cross[...,2].min());assert cross[...,2].min()>0
 m.export(folder/'Ta3.stl')
 m.apply_translation([122.5,120,0]);m.export(folder/'bed.stl')
def project(folder):
 with zipfile.ZipFile('../../r5/R5-Five.3mf') as ref,zipfile.ZipFile(folder/'raw.3mf') as z,zipfile.ZipFile(folder/'Ta3.3mf','w',zipfile.ZIP_DEFLATED) as out:
  for name in z.namelist():
   f=z.read(name)
   if name=='Metadata/project_settings.config':
    d=json.loads(ref.read(name))
    d.update(layer_height='0.08',resolution='0.006',independent_support_layer_height='0',support_top_z_distance='0.16',support_threshold_angle='55',support_type='normal(auto)',support_style='snug',support_interface_spacing='0.16',support_object_xy_distance='0.28',support_remove_small_overhang='0',support_base_pattern_spacing='1.4',support_on_build_plate_only='1',support_interface_top_layers='3',min_bead_width='75%',enable_arc_fitting='0',brim_type='no_brim',outer_wall_speed='18',inner_wall_speed='22',bridge_speed='12',sparse_infill_density='100%',sparse_infill_pattern='alignedrectilinear',wall_generator='arachne')
    f=json.dumps(d)
   out.writestr(name,f)
if __name__=='__main__':
 folder=Path('trio')/sys.argv[1];folder.mkdir(exist_ok=True)
 if len(sys.argv)>2:
  build(tuple(map(float,sys.argv[2:])),folder)
  for key in ['filament','process','machine']:shutil.copy('../../r5/slices/side-tree/'+key+'.json',folder)
 else:project(folder)
