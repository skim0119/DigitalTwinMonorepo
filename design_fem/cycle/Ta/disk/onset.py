from disk import *
import scipy.linalg as la
from scipy.optimize import brentq
from functools import lru_cache
def scan(n,limit=16):
 r,w=quad(ri,ro,n,5); w*=r
 R=BSpline(knots(n),np.eye(n+3),3)
 X,Y,Z=[R(r,i) for i in range(3)]
 u=np.convolve(knots(n)[1:-1],np.ones(3)/3,'valid')
 def mat(x,w,y):return x.conj().T@(w[:,None]*y)
 @lru_cache(None)
 def state(deg):
  P=u*np.exp(-1j*np.deg2rad(deg)*(u**-2-ro**-2)/(ri**-2-ro**-2))
  B=X[:,1:-1];C=Y[:,1:-1]
  for it in range(32):
   x=X@P;y=Y@P;j=(x.conj()*y).real/r
   assert j.min()>.1
   dj=(x[:,None]*C+y[:,None]*B)/r[:,None]
   dj=np.c_[dj.real,dj.imag]
   g=C.T@(w*y)+B.T@(w*x/r**2)
   f=np.r_[g.real,g.imag]-dj.T@(w*j**-3)
   if abs(f).max()<2e-10:break
   h=mat(C,w,C)+mat(B,w/r**2,B)
   a=mat(B,w*j**-3/r,C);h-=a+a.T
   K=la.block_diag(h,h)+mat(dj,3*w*j**-4,dj)
   d=la.solve(K,f,assume_a='pos');P[1:-1]-=d[:n+1]+1j*d[n+1:]
  else:raise RuntimeError
  return x,y,j,Z@P
 def energy(deg,m,h,vec=False):
  x,y,j,z=state(deg)
  a=y;b=1j*x/r
  U=X[:,2:-2];V=Y[:,2:-2];T=1j*m*U/r[:,None]
  # linearized normal in the current plane
  nx=(-b.imag[:,None]*V+a.imag[:,None]*T)/j[:,None]
  ny=(b.real[:,None]*V-a.real[:,None]*T)/j[:,None]
  def dn(p):return p.real[:,None]*nx+p.imag[:,None]*ny
  L=Z[:,2:-2]+dn(z);M=(1j*m/r)[:,None]*V+dn(1j*y/r);O=-U*(m/r)[:,None]**2+dn(-x/r**2)
  S=mat(V,w*(1-abs(b)**2/j**4),V)+mat(T,w*(1-abs(a)**2/j**4),T)
  cross=mat(V,w*(a*b.conj()).real/j**4,T)
  S=S+cross+cross.conj().T
  K=S+h*h/3*(mat(L,w,L+.5*O)+mat(O,w,O+.5*L)+mat(M,w,M))
  if vec:return la.eigh(K)[1][:,0]
  return la.eigvalsh(K,subset_by_index=[0,0])[0]
 for h in [.24,.72,.84]:
  roots=[]
  for m in range(limit+1):
   prev=0;crit=np.nan
   for ang in range(2,53,2):
    if energy(ang,m,h)<0:
     crit=brentq(energy,prev,ang,args=(m,h),xtol=1.e-6);break
    prev=ang
   roots.append(crit)
  print(n,h,np.round(roots,3),flush=True)
  best=np.nanargmin(roots);crit=roots[best]
  q=energy(crit,best,h,True);x,_,_,_=state(crit)
  sh=X[:,2:-2]@q*np.exp(-1j*best*np.angle(x))
  sh/=sh[abs(sh).argmax()]
  np.savez(f'onset{n}-{h}.npz',roots=roots,r=abs(x),sh=sh,m=best)
if __name__=='__main__':scan(18);scan(32)
