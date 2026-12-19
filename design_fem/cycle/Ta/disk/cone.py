import numpy as np, scipy.sparse as sp,ctypes as ct
from scipy.interpolate import BSpline
from scipy.optimize import minimize
from scipy.sparse.linalg import splu
import sys,time
lib=ct.CDLL('./cone.dylib')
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
 slope=.106;sl=np.hypot(1,slope);wt*=sl
 mat=np.ascontiguousarray(np.c_[np.column_stack([x.data for x in (a/sl,b,c/sl**2,d/sl,e)]).reshape(-1,80),slope/(sl*np.repeat(r,len(t)))])
 mu=20/3;A=mu*th;D=20*th**3/9
 H=sp.diags(1/np.repeat(r,len(t)))
 def gram(x):return x.T@sp.diags(wt)@x
 K=gram(a)+gram(b);B=gram(c)+2*gram(d-H@b)+gram(e+H@a)
 ix=np.arange(m,(n+2)*m);iz=ix[m:-m]
 xy=solver((A*K)[ix][:,ix]);zz=solver((D*B+.025*A*K)[iz][:,iz])
 U=np.arange(m)*2*np.pi/m; rr=np.convolve(knots(n)[1:-1],np.ones(3)/3,mode='valid')
 xy0=rr[:,None]*np.exp(1j*U)/(2/3+np.cos(2*np.pi/m)/3)
 q=np.zeros((xy0.size,3));q[:,:2]=np.column_stack([xy0.real.ravel(),xy0.imag.ravel()])
 q[:,2]=np.repeat((rr-ri)*slope,m)
 f=q.copy();args=[len(wt),*ptr(idx,mat,wt,q,f),ct.c_double(A),ct.c_double(D)]
 def pack(g):return np.r_[xy(g[ix,0],False),xy(g[ix,1],False),zz(g[iz,2],False)]
 def fun(x):
  i=len(ix);q[ix,0]=q0[ix,0]+xy(x[:i],True);q[ix,1]=q0[ix,1]+xy(x[i:i*2],True);q[iz,2]=q0[iz,2]+zz(x[i*2:],True)
  f.fill(0);en=lib.shell(*args)
  return en,pack(f)
 np.random.seed(seed);prev=0;start=time.time()
 for ang in angles:
  twist=-np.deg2rad(ang-prev)*(rr**-2-ro**-2)/(ri**-2-ro**-2)
  z=(q[:,0]+1j*q[:,1]).reshape(-1,m)*np.exp(1j*twist[:,None])
  q[:,0]=z.real.ravel();q[:,1]=z.imag.ravel()
  q[iz,2]+=np.random.randn(len(iz))*.001
  q0=q.copy();x=np.zeros(2*len(ix)+len(iz))
  if not prev:
   dx=np.random.randn(len(x));en,gr=fun(x);print('grad',gr@dx,(fun(x+dx*1e-7)[0]-fun(x-dx*1e-7)[0])/2e-7)
  res=minimize(fun,x,method='L-BFGS-B',jac=True,options=dict(ftol=1e-13,gtol=1.e-7,maxiter=1800,maxcor=10))
  en,g=fun(res.x);Q=q.reshape(-1,m,3).copy();Q[:,:,2]-=(rr[:,None]-ri)*slope
  modes=np.linalg.norm(np.fft.rfft(Q[:,:,2],axis=1),axis=0)
  print(tag,ang,res.nit,round(en,6),np.linalg.norm(g),round(abs(q[:,2]).max(),4),modes.argmax(),time.time()-start,flush=True)
  np.savez(tag+'_%s.npz'%ang,Q=Q,h=th,energy=en,grad=np.linalg.norm(g),angle=ang)
  prev=ang
if __name__=='__main__':run(float(sys.argv[1]),*map(int,sys.argv[2:6]),sys.argv[6],list(map(int,sys.argv[7:])))
