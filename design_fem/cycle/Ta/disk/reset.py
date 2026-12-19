from disk import *
L=ct.CDLL('./freeze/load.dylib');L.shell.restype=ct.c_double
from pathlib import Path
from scipy.linalg import solve
def run(tag,num,mode,n,m,g=3,h=.24,free=True,verify=True):
 loads={'R':[0,1,2,3,4,5,6,7,8,9,10,12,15,18,20,25,30,35,40,35,30,25,20,15,10,8,6,4,2,0],
        'P':[0,.25,.5,1,1.5,2,3,4,5,6,8,10,12,15,18,20,18,15,12,10,8,6,4,2,1,.5,0]}[mode]
 if tag.startswith('test'):loads=[0,2,10,20,0]
 if tag.startswith(('refine','fixed')) or not free:loads=([0,2,5,10,15,20,30,40] if mode=='R' else [0,.5,1,2,4,6,10,15,20])
 output=Path('freeze')/tag;output.mkdir(exist_ok=True)
 rt=ri0=2.65
 ri=rt
 r,wr=quad(ri,ro,n,g);t,wt=quad(0,2*np.pi,m,g)
 knots0=np.r_[[ri]*3,np.linspace(ri,ro,n+1),[ro]*3];U=np.arange(m)*2*np.pi/m
 rr=np.convolve(knots0[1:-1],np.ones(3)/3,mode='valid')
 R=BSpline(knots0,np.eye(n+3),3)
 _,T=basis(n,m,ri+(r-ri)*(ro-ri)/(ro-ri),t)
 def kron(i,j):return sp.kron(sp.csr_matrix(R(r,i)/r[:,None]**j),sp.csr_matrix(T[j]),format='csr')
 a,b,c,d,e,G=[kron(i,j) for i,j in [(1,0),(0,1),(2,0),(1,1),(0,2),(0,0)]]
 wt=np.outer(wr*r,wt).ravel()
 idx=np.ascontiguousarray(G.indices,'i');assert len(idx)==16*len(wt)
 assert all(np.array_equal(x.indices,idx) for x in [a,b,c,d,e])
 A=20*h/3;D=20*h**3/9
 H=sp.diags(1/np.repeat(r,len(t)))
 def gram(x):return x.T@sp.diags(wt)@x
 K=gram(a)+gram(b);B=gram(c)+2*gram(d-H@b)+gram(e+H@a)
 ix=np.arange(m,(n+2)*m);iz=ix[m:-m]
 xy=solver((A*K)[ix][:,ix]);zz=solver((D*B+.10*A*K)[iz][:,iz])
 # reinterpolate full 3D surface onto a different periodic spline grid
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
 ref=q.copy()
 # rotate covariant derivatives to an orthonormal reference basis
 av=a@q; bv=b@q
 norm=lambda x:np.linalg.norm(x,axis=1)
 cr=np.cross(av,bv);j=norm(cr);N=cr/j[:,None]
 l=1/norm(av);s=norm(av)/j;z=-s*l*l*(av*bv).sum(1)
 wt*=j
 def rw(x,w):return x.data.reshape(-1,16)*w[:,None]
 coeff=[rw(a,l),rw(a,z)+rw(b,s),rw(c,l*l),rw(c,l*z)+rw(d,l*s),rw(c,z*z)+rw(d,2*s*z)+rw(e,s*s)]
 rest=[(N*np.einsum('ij,ijk->ik',M,q[idx.reshape(-1,16)])).sum(1) for M in coeff[2:]]
 mat=np.ascontiguousarray(np.column_stack([np.stack(coeff,2).reshape(-1,80),G.data.reshape(-1,16),*rest]))
 out=np.empty((len(wt),6));f=q.copy()
 args=[len(wt),*ptr(idx,mat,wt,q,f),ct.c_double(A),ct.c_double(D)]
 def fun(x):
  nonlocal torque,force
  i=len(ix);q[ix,0]=q0[ix,0]+xy(x[:i],True);q[ix,1]=q0[ix,1]+xy(x[i:i*2],True);q[iz,2]=q0[iz,2]+zz(x[i*2:-2],True)
  ang=x[-1]/25 if free else prescribed;dh=x[-2]/6 if 'fixed' not in tag else 0
  w=xy0[0]*np.exp(1j*ang)
  q[:m,0]=w.real;q[:m,1]=w.imag;q[:2*m,2]=ref[:2*m,2]+dh
  f.fill(0);en=L.shell(*args,ct.c_double(P),ct.c_double(F),*ptr(out))-P*np.pi*ri**2*dh
  force=f[:2*m,2].sum()-P*np.pi*ri**2
  torque=f[:m,1]@w.real-f[:m,0]@w.imag
  return en,np.r_[xy(f[ix,0],False),xy(f[ix,1],False),zz(f[iz,2],False),force/6 if 'fixed' not in tag else 0,torque/25 if free else 0]
 prescribed=0;torque=force=0;last=np.zeros(2);res=[]
 for psi in loads:
  q0=q.copy();x=np.r_[np.zeros(2*len(ix)+len(iz)),last];P=psi*.006894757 if mode=='P' else 0.;F=psi/wt.sum() if mode=='R' else 0.
  if verify and psi==2:
   dx=np.random.default_rng(42).normal(size=x.size);E,gr=fun(x);print('gradient',gr@dx,(fun(x+dx*1e-7)[0]-fun(x-dx*1e-7)[0])/2e-7)
  sol=minimize(fun,x,method='L-BFGS-B',jac=True,options=dict(ftol=1.e-14,gtol=1e-7,maxiter=950,maxcor=12))
  en,gr=fun(sol.x);last=sol.x[-2:]
  row=[psi,q[0,2]-ref[0,2],np.degrees(last[1]/25),force,torque,out[:,0].max()*100,out[:,1].max(),out[:,2].min(),out[:,3].max(),*out[:,4:].sum(0),np.linalg.norm(gr),sol.nit]
  res.append(row)
  print(tag,np.round(row,6),flush=True)
  np.savez(output/('%03d.npz'%(len(res)-1)),q=q.reshape(-1,m,3),ref=ref.reshape(-1,m,3),out=out.reshape(len(r),len(t),6),row=row,r=r,t=t)
  np.savetxt(output/'data.csv',res,delimiter=',',header='load,stroke_mm,rotation_deg,force_N,torque_Nmm,peak_strain_pct,peak_vm_MPa,min_normal_z,max_bending_change,bending_mJ,membrane_mJ,grad,iterations',comments='')
if __name__=='__main__':
 tag=sys.argv[1];n=int(sys.argv[2]);run(tag,270 if 'pre' in tag else 800,tag[-1],n,int(sys.argv[3]),free='block' not in tag)
