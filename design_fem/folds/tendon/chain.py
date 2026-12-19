from guides import samples
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import cholesky,solve_triangular
kg=9.80665
class Chain:
 def __init__(self,psi):
  a=np.load('C%g.npz'%psi)
  self.a=a;self.psi=psi
  self.B=cholesky(a['C'],lower=True)
  self.N=N=len(a['rows'])
  rows=a['rows'];link=rows[:,0].astype(int);self.link=link
  self.cone=link==np.r_[-1,link[:-1]]
  self.prev=a['prev'];self.L=a['L'];self.H=a['H']
  ref,q=samples(a);assert len(q)==2*N
  # pressure-deformed points of intersection with the tendon centerline
  self.r=q[:,0].reshape(N,2);self.z=q[:,1].reshape(N,2)-rows[:,3,None]
  self.dry=np.sum(np.linalg.norm(np.diff(ref.reshape(N,2,2),axis=1),axis=2))
  self.straight=np.linalg.norm(np.diff(np.vstack(([15.,0],ref)),axis=0),axis=1).sum()
  self.internal=np.sum(np.hypot(np.diff(self.r),np.diff(self.z)))
  self.tail=a['Y'][:,1].max()-rows[-1,3]
  self.c=np.cos(np.arange(6)*np.pi/3)[None,:]
  self.s=np.sin(np.arange(6)*np.pi/3)[None,:]
  self.r0=np.r_[15.,self.r[:-1,1]][:,None];self.r1=self.r[:,0,None]
  self.m=(self.prev-np.r_[0.,self.z[:-1,1]])[:,None]
  self.n=(self.L+self.z[:,0])[:,None]
  self.R=rows[:,5];self.diam=self.R+np.r_[0,self.R[:-1]]
  self.pgap=a['gap']
 def route(self,q):
  th,sh,e=q.reshape(3,-1,1)
  c=np.cos(th/2);s=np.sin(th/2)
  dr=(self.r1-self.r0)*self.c;sr=(self.r1+self.r0)*self.c
  x=dr*c+(self.n-self.m)*s+sh
  z=(self.n+self.m)*c-sr*s+e
  y=(self.r1-self.r0)*self.s
  leng=np.sqrt(x*x+y*y+z*z)
  dth=(x*(-dr*s+(self.n-self.m)*c)-z*((self.n+self.m)*s+sr*c))*.5/leng
  return leng.sum(0)+self.internal,np.vstack((dth,x/leng,z/leng)),z
 def gap(self,q):
  th,sh,e=q.reshape(3,-1)
  return self.pgap*np.cos(th/2)-self.diam*np.abs(np.sin(th/2))+e
 def shape(self,q):
  th,sh,e=q.reshape(3,-1)
  al=th.cumsum();prev=al-th;mid=al-th/2
  dx=self.prev*np.sin(prev)+self.L*np.sin(al)+e*np.sin(mid)+sh*np.cos(mid)
  dz=self.prev*np.cos(prev)+self.L*np.cos(al)+e*np.cos(mid)-sh*np.sin(mid)
  x=dx.cumsum();z=dz.cumsum()
  tip=np.array([x[-1]+self.tail*np.sin(al[-1]),z[-1]+self.tail*np.cos(al[-1])])
  return x,z,al,tip
 def paths(self,q):
  x,z,al,tip=self.shape(q);c=np.cos(al)[:,None];s=np.sin(al)[:,None]
  xx=x[:,None]+self.z*s;zz=z[:,None]+self.z*c
  cable=[]
  for angle in np.arange(6)*np.pi/3:
   R=self.r*np.cos(angle)
   pts=np.stack([xx+R*c,zz-R*s,self.r*np.sin(angle)],2).reshape(-1,3)
   cable.append(np.vstack(([15*np.cos(angle),0,15*np.sin(angle)],pts)))
  return np.array(cable)
 def solve(self,T,old=None):
  N=self.N
  B=self.B
  L0=self.route(np.zeros(3*N))[0]
  def obj(v):
   length,G,z=self.route(B@v)
   return .5*v@v+(length-L0)@T,v+B.T@(G@T)
  def margins(v,grad=False):
   th,sh,e=(B@v).reshape(3,-1)
   c=np.cos(th/2);s=np.sin(th/2)
   if grad:return np.vstack([B[2*N:]+(-.5*self.pgap*s-.5*sgn*self.diam*c)[:,None]*B[:N] for sgn in [-1,1]])
   return np.concatenate([self.pgap*c+e-sgn*self.diam*s for sgn in [-1,1]])
  v0=np.zeros(3*N) if old is None else solve_triangular(B,old,lower=True)
  res=minimize(obj,v0,jac=True,method='SLSQP',constraints=[dict(type='ineq',fun=margins,jac=lambda v:margins(v,True))],options={'ftol':1e-10,'maxiter':150})
  q=B@res.x
  if not res.success and min(self.gap(q))<-1e-5:raise RuntimeError(res.message)
  return q,solve_triangular(B.T,res.x,lower=False)
if __name__=='__main__':
 for p in [0,10,23.445707,40]:
  m=Chain(p);q=None
  for tt in [0,.1,.2,.3,.5,1,2,3,4]:
   T=np.array([max(.1,tt)]+[.1]*5)*kg if tt else np.zeros(6)
   q,Q=m.solve(T,q);a,b,c=np.split(q,3)
   x,z,ang,tip=m.shape(q)
   print(p,tt,'tip',tip.round(1),'deg',round(np.rad2deg(ang[-1])),'short',round(c.sum(),1),'gaps',sum(m.gap(q)<.001),'min',round(m.route(q)[2].min(),2),'q',np.round([a.max(),max(abs(b)),min(c)],2))
