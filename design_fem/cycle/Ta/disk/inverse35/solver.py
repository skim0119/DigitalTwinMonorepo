import numpy as np, scipy.sparse as sp,ctypes as ct
from scipy.interpolate import BSpline
from scipy.optimize import minimize
from scipy.sparse.linalg import splu
import sys,time
lib=ct.CDLL('./energy.dylib')
lib.shell.restype=ct.c_double
def ptr(*ls):return [ct.c_void_p(v.ctypes.data) for v in ls]
ri,ro=2.65,10.70
def knots(n):return np.r_[[ri]*3,np.linspace(ri,ro,n+1),[ro]*3]
def quad(a,b,n,k):
 x,w=np.polynomial.legendre.leggauss(k);h=(b-a)/n
 return (a+h*(np.arange(n)[:,None]+.5+.5*x)).ravel(),np.tile(w*h*.5,n)
def basis(n,m,r,t):
 R=BSpline(knots(n),np.eye(n+3),3)
 h=2*np.pi/m; T=BSpline(np.arange(-3,m+4)*h,np.eye(m)[np.arange(-1,m+2)%m],3)
 return [R(r,k) for k in range(3)],[T(t%(2*np.pi),k) for k in range(3)]
def solver(K):
 lu=splu(K.tocsc(),permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0,options={'SymmetricMode':True})
 assert np.array_equal(lu.perm_r,lu.perm_c)
 l=(lu.L@sp.diags(np.sqrt(lu.U.diagonal()))).tocsc();l.sort_indices()
 assert (l.indices[l.indptr[:-1]]==np.arange(K.shape[0])).all()
 def tr(x,rev):
  v=np.ascontiguousarray(x[lu.perm_r.argsort()] if not rev else x.copy())
  lib.sub(len(v),*ptr(l.indptr,l.indices,l.data,v),int(rev))
  return v[lu.perm_r] if rev else v
 return tr
def form(th,n,m,k,seed,tag,angles,lam,dz):
 r,wr=quad(ri,ro,n,k);t,wt=quad(0,2*np.pi,m,k)
 R,T=basis(n,m,r,t)
 a,b,c,d,e=[sp.kron(sp.csr_matrix(R[i]/r[:,None]**j),sp.csr_matrix(T[j]),format='csr') for i,j in [(1,0),(0,1),(2,0),(1,1),(0,2)]]
 wt=np.outer(wr*r,wt).ravel()
 idx=np.ascontiguousarray(a.indices,'i');assert len(idx)==16*len(wt)
 assert all(np.array_equal(x.indices,idx) for x in [b,c,d,e])
 mat=np.ascontiguousarray(np.column_stack([x.data for x in (a,b,c,d,e)]))
 # Uniform biaxial stretch, undeformed reference radius r/lam.
 mat*=np.array([lam,lam,lam**2,lam**2,lam**2])
 wt/=lam**2
 mu=20/3;A=mu*th;D=20*th**3/9
 H=sp.diags(1/np.repeat(r,len(t)))
 def gram(x):return x.T@sp.diags(wt)@x
 K=gram(a)+gram(b);B=gram(c)+2*gram(d-H@b)+gram(e+H@a)
 ix=np.arange(m,(n+2)*m);iz=ix[m:-m]
 xy=solver((A*K)[ix][:,ix]);zz=solver((D*B+.025*A*K)[iz][:,iz])
 U=np.arange(m)*2*np.pi/m; rr=np.convolve(knots(n)[1:-1],np.ones(3)/3,mode='valid')
 xy0=rr[:,None]*np.exp(1j*U)/(2/3+np.cos(2*np.pi/m)/3)
 q=np.zeros((xy0.size,3));q[:,:2]=np.column_stack([xy0.real.ravel(),xy0.imag.ravel()])
 f=q.copy();args=[len(wt),*ptr(idx,mat,wt,q,f),ct.c_double(A),ct.c_double(D)]
 def pack(g):return np.r_[xy(g[ix,0],False),xy(g[ix,1],False),zz(g[iz,2],False)]
 def fun(x):
  i=len(ix);q[ix,0]=q0[ix,0]+xy(x[:i],True);q[ix,1]=q0[ix,1]+xy(x[i:i*2],True);q[iz,2]=q0[iz,2]+zz(x[i*2:],True)
  f.fill(0);en=lib.shell(*args)
  return en,pack(f)
 np.random.seed(seed);prev=0;start=time.time()
 hist=[]
 smooth=(1-np.cos(np.pi*(ro-rr)/(ro-ri)))/2
 smooth[:2]=1.;smooth[-2:]=0.
 for ang in angles:
  q[:,2]+=np.repeat(smooth,m)*dz*(ang-prev)/angles[-1]
  twist=-np.deg2rad(ang-prev)*(rr**-2-ro**-2)/(ri**-2-ro**-2)
  z=(q[:,0]+1j*q[:,1]).reshape(-1,m)*np.exp(1j*twist[:,None])
  q[:,0]=z.real.ravel();q[:,1]=z.imag.ravel()
  q[iz,2]+=np.random.randn(len(iz))*.001
  q0=q.copy();x=np.zeros(2*len(ix)+len(iz))
  if False:
   dx=np.random.randn(len(x));en,gr=fun(x);print('grad',gr@dx,(fun(x+dx*1e-7)[0]-fun(x-dx*1e-7)[0])/2e-7)
  res=minimize(fun,x,method='L-BFGS-B',jac=True,options=dict(ftol=1e-14,gtol=1.e-7,maxiter=1800,maxcor=18))
  en,g=fun(res.x);Q=q.reshape(-1,m,3)
  modes=np.linalg.norm(np.fft.rfft(Q[:,:,2],axis=1),axis=0)
  hist.append([ang,dz*ang/angles[-1],np.linalg.norm(g),en,modes[1:].argmax()+1,modes[1:].max(),res.nit])
  prev=ang
 return Q.copy(),np.array(hist)
L=ct.CDLL('./freeze/load.dylib');L.shell.restype=ct.c_double
from pathlib import Path
from scipy.linalg import solve
def test(tag,orig,loads,n,m,g=3,h=.32,free=True,verify=False,detail=False):
 mode="P"
 output=Path("inverse35/runs")/tag;output.mkdir(exist_ok=True)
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
 def sample(Q,rr,U):
  br,bt=basis(Q.shape[0]-3,Q.shape[1],rr,U)
  return np.stack([br[0]@v@bt[0].T for v in Q.transpose(2,0,1)],axis=2)
 if orig.shape[:2]==(n+3,m):
  Q=orig.copy()
 else:
  pos=sample(orig,rr,U)
  Ar=R(rr);AT=basis(n,m,rr,U)[1][0]
  Q=np.stack([solve(Ar,solve(AT,v.T).T) for v in pos.transpose(2,0,1)],axis=2)
  Q[0:2,:,2]=orig[0,0,2];Q[-2:,:,2]=0.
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
  sol=minimize(fun,x,method='L-BFGS-B',jac=True,options=dict(ftol=1.e-14,gtol=1e-7,maxiter=2300,maxcor=20))
  en,gr=fun(sol.x);last=sol.x[-2:]
  row=[psi,q[0,2]-ref[0,2],np.degrees(last[1]/25),force,torque,out[:,0].max()*100,out[:,1].max(),out[:,2].min(),out[:,3].max(),*out[:,4:].sum(0),np.linalg.norm(gr),sol.nit]
  res.append(row)
  if detail:print(tag,np.round(row,6),flush=True)
  if detail:np.savez(output/('%03d.npz'%(len(res)-1)),q=q.reshape(-1,m,3),ref=ref.reshape(-1,m,3),out=out.reshape(len(r),len(t),6),row=row,r=r,t=t)
  np.savetxt(output/'data.csv',res,delimiter=',',header='load,stroke_mm,rotation_deg,force_N,torque_Nmm,peak_strain_pct,peak_vm_MPa,min_normal_z,max_bending_change,bending_mJ,membrane_mJ,grad,iterations',comments='')
 return np.array(res)
