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
def run(th,n,m,k,seed,tag,angles):
 r,wr=quad(ri,ro,n,k);t,wt=quad(0,2*np.pi,m,k)
 R,T=basis(n,m,r,t)
 a,b,c,d,e=[sp.kron(sp.csr_matrix(R[i]/r[:,None]**j),sp.csr_matrix(T[j]),format='csr') for i,j in [(1,0),(0,1),(2,0),(1,1),(0,2)]]
 wt=np.outer(wr*r,wt).ravel()
 idx=np.ascontiguousarray(a.indices,'i');assert len(idx)==16*len(wt)
 assert all(np.array_equal(x.indices,idx) for x in [b,c,d,e])
 mat=np.ascontiguousarray(np.column_stack([x.data for x in (a,b,c,d,e)]))
 mu=20/3;A=mu*th;D=20*th**3/9
 H=sp.diags(1/np.repeat(r,len(t)))
 def gram(x):return x.T@sp.diags(wt)@x
 K=gram(a)+gram(b);B=gram(c)+2*gram(d-H@b)+gram(e+H@a)
 ix=np.arange(m,(n+2)*m);iz=ix[m:-m]
 start=time.time()
 dt=seed*1.e-6;target=angles[0];ramp=angles[1];end=angles[2];damping=1200.
 G=sp.kron(sp.csr_matrix(R[0]),sp.csr_matrix(T[0]),format='csr')
 mass=gram(G).tocsr()*1.2e-9*th
 C=mass*((1+dt*damping)/dt**2)
 xy=solver((C+A*K)[ix][:,ix]);zz=solver((C+D*B+.14*A*K)[iz][:,iz])
 q=np.load('twist/t%d_39.npz'%n)['Q'].reshape(-1,3).copy()
 f=q.copy();args=[len(wt),*ptr(idx,mat,wt,q,f),ct.c_double(A),ct.c_double(D)]
 def pack(g):return np.r_[xy(g[ix,0],False),xy(g[ix,1],False),zz(g[iz,2],False)]
 def fun(x):
  i=len(ix);q[ix,0]=guess[ix,0]+xy(x[:i],True);q[ix,1]=guess[ix,1]+xy(x[i:i*2],True);q[iz,2]=guess[iz,2]+zz(x[i*2:],True)
  f.fill(0);en=lib.shell(*args);dq=q-pred;df=C@dq
  return en+.5*np.sum(df*dq),pack(f+df)
 rng=np.random.default_rng(7)
 v=np.zeros_like(q)
 initial=q[:m,0]+1j*q[:m,1]
 inp=np.zeros(len(ix)*2+len(iz))
 log=open(tag+'.csv','w');states=open(tag+'.bin','wb')
 print('time_ms,deg,torque_Nmm,energy_mJ,ke_mJ,grad,nit,'+','.join('m%d'%i for i in range(1,11)),file=log)
 def save(step,angle,err,it):
  f.fill(0);en=lib.shell(*args)
  torque=(q[:m,1]*f[:m,0]-q[:m,0]*f[:m,1]).sum()
  h=np.fft.rfft(q[:,2].reshape(-1,m),axis=1)*2/m
  modes=np.sqrt(np.sum(abs(h[1:-1,1:11])**2,axis=0)/n)
  row=[step*dt*1000,angle,torque,en,.5*np.sum(v*(mass@v)),err,it,*modes]
  print(*row,sep=',',file=log,flush=True);q.astype('f').tofile(states)
  if step%10==0: print(step,np.round(row[:7],6),np.round(modes[1:7],4),round(time.time()-start,1),flush=True)
 save(0,39,0,0)
 # a small random perturbation of the transverse velocity, not a target wrinkle pattern
 v[iz,2]=rng.normal(0.,10.,len(iz))
 for step in range(1,int(end/seed)+1):
  s=min(1,step*seed/ramp);angle=39+(target/100-39)*(.5-.5*np.cos(np.pi*s))
  old=q.copy();pred=old+v*dt/(1+dt*damping);guess=pred.copy()
  w=initial*np.exp(-1j*np.deg2rad(angle-39))
  q[:m,0]=w.real;q[:m,1]=w.imag
  res=minimize(fun,inp,method='L-BFGS-B',jac=True,options=dict(ftol=2e-14,gtol=1e-8,maxiter=250,maxcor=8))
  E,g=fun(res.x)
  v=(q-old)/dt
  save(step,angle,np.linalg.norm(g),res.nit)
if __name__=='__main__':run(.24,30,150,3,int(sys.argv[1]),'transient/'+sys.argv[2],list(map(int,sys.argv[3:])))
