from viz import *
import zipfile
p=Path('out/records')
allx={}
for n,k in [('0.65','loaded'),('intermediate','from11'),('2.77','from22')]:
 u=np.load('holds/equilibrium-'+n+'.npy').reshape(-1,2)
 s,t=fields(u,slice(None));allx[k+'_u_rz_mm']=u;allx[k+'_strain_pct']=s;allx[k+'_mises_MPa']=t
np.savez_compressed(p/'holds/static-8psi.npz',**allx)
z=Path('out/SpiRob-R3-records.zip')
with zipfile.ZipFile(z,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as f:
 for target in sorted(p.rglob('*')):
    if not target.is_file() or target.suffix in ('','.pyc','.dylib'):continue
    f.write(target,target.relative_to(p))
with zipfile.ZipFile(z) as f:
 print(len(f.namelist()),f.testzip(),z.stat().st_size)
 for n in ['fine','holds','lower','baseline','slow']:
    print(n, f.read(n+'/states.csv').count(b'\n')-1)
