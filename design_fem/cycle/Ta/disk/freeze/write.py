from pathlib import Path
s=Path('twist/press.cpp').read_text().replace('double P,double* out','double P,double F,double* out').replace('double Z=0;','V X={};double Z=0;').replace('Z+=t.z*d[80+k];','Z+=t.z*d[80+k];X=X+t*d[80+k];').replace('  h=d;', '''  double R=sqrt(X.x*X.x+X.y*X.y);
  E-=F*w*R;
  V grad={F*w*X.x/R,F*w*X.y/R,w*P*N.z/r};
  h=d;''').replace('ez*(w*P*N.z/r*d[80+k])','grad*d[80+k]')
Path('freeze/load.cpp').write_text(s)
s=Path('revised.py').read_text().replace('./twist/press.dylib','./freeze/load.dylib')
s=s[:s.index('def run(')]+'''from pathlib import Path
from scipy.linalg import solve
def run(tag,num,mode,n,m,g=3,h=.24,free=True,verify=True):
 loads={'R':[0,1,2,4,6,8,10,12,15,18,20,25,30,35,40,35,30,25,20,15,10,6,2,0],
        'P':[0,.25,.5,1,1.5,2,3,4,5,6,8,10,12,15,18,20,18,15,12,10,8,6,4,2,1,.5,0]}[mode]
 if tag.startswith('test'):loads=[0,2,10,20,0]
 if tag.startswith('refine') or not free:loads=([0,2,5,10,15,20,30,40] if mode=='R' else [0,.5,1,2,4,6,10,15,20])
 output=Path('freeze')/tag;output.mkdir(exist_ok=True)
 rt=ri0=2.65
''' + s[s.index(' ri=rt'):]
s=s[:s.index(' xy0=rr')]+''' # reinterpolate full 3D surface onto a different periodic spline grid
 orig=np.memmap('transient/d.bin',dtype='f',mode='r').reshape(-1,33,150,3)[num].astype(float)
 def sample(Q,rr,U):
  br,bt=basis(Q.shape[0]-3,Q.shape[1],rr,U)
  return np.stack([br[0]@v@bt[0].T for v in Q.transpose(2,0,1)],axis=2)
 U=U+.007 # rotate angular knot locations
 pos=sample(orig,rr,U)
 Ar=R(rr);AT=basis(n,m,rr,U)[1][0]
 Q=np.stack([solve(Ar,solve(AT,v.T).T) for v in pos.transpose(2,0,1)],axis=2)
 Q[[0,1,-2,-1],:,2]=0.
 rrtest=np.linspace(ri,ro,108);ttest=np.linspace(0,2*np.pi,301)
 err=np.linalg.norm(sample(orig,rrtest,ttest)-sample(Q,rrtest,ttest),axis=2)
 print(tag,'mesh rms,max',np.sqrt(np.mean(err**2)),err.max(),flush=True)
 q=np.ascontiguousarray(Q.reshape(-1,3));xy0=Q[:,:,0]+1j*Q[:,:,1]
''' +s[s.index(' ref=q.copy()'):]
s=s.replace('if lift is None else psi','if True else psi').replace('force/6 if lift is None else 0','force/6').replace('ct.c_double(P),*ptr','ct.c_double(P),ct.c_double(F),*ptr').replace('P=psi*.006894757 if lift is None else 0.',"P=psi*.006894757 if mode=='P' else 0.;F=psi/wt.sum() if mode=='R' else 0.").replace('if verify and psi==5:',"if verify and psi==2:").replace('  row=[psi','  row=[psi').replace('ftol=2.e-12','ftol=1.e-14')
s=s[:s.index('  if stiff:')]+'''  res.append(row)
  print(tag,np.round(row,6),flush=True)
  np.savez(output/('%03d.npz'%(len(res)-1)),q=q.reshape(-1,m,3),ref=ref.reshape(-1,m,3),out=out.reshape(len(r),len(t),6),row=row,r=r,t=t)
  np.savetxt(output/'data.csv',res,delimiter=',',header='load,stroke_mm,rotation_deg,force_N,torque_Nmm,peak_strain_pct,peak_vm_MPa,min_normal_z,max_bending_change,bending_mJ,membrane_mJ,grad,iterations',comments='')
if __name__=='__main__':
 tag=sys.argv[1];n=int(sys.argv[2]);run(tag,270 if 'pre' in tag else 800,tag[-1],n,int(sys.argv[3]),free='block' not in tag)
'''
Path('reset.py').write_text(s)
