from chain import *
class Arm(Chain):
 def __init__(self,psi):
  super().__init__(psi)
  # Taper contact at next full OD. Inner folds also cannot pass their adjacent guide mouths.
  self.n0=(self.n+self.m).ravel()
  self.rs=(self.r1+self.r0).ravel()
  self.LL=self.a['links']
  self.rim=np.zeros((self.N,4,2))
  for i,j in enumerate(self.link):
   c,d=self.LL[j,1:3];rr=self.R[i]
   v=self.a['rows'][i,1]
   ds=c[0]-v if not self.cone[i] else -0.45*(d[0]-c[0])/10.14
   us=d[0]-v if i+1==self.N or not self.cone[i+1] else 0.32*(d[0]-c[0])/10.14
   self.rim[i]=[[-rr,ds],[rr,ds],[rr,us],[-rr,us]]
  self.nn=np.tri(self.N)
 def pose(self,q):
  x,z,ang,_=self.shape(q)
  c=np.cos(ang);s=np.sin(ang)
  V=np.array([[c,-s],[s,c]]).transpose(2,0,1)
  return self.rim@V+np.c_[x,z][:,None,:]
 def sat(self,q,pairs,deriv=False):
  # Exact separating-axis gaps of finite rim rectangles
  x,z,ang,_=self.shape(q)
  r=self.pose(q);ii,jj=pairs.T
  mid=(r[:,0]+r[:,2])/2
  ex=np.stack((np.cos(ang),-np.sin(ang)),axis=1)
  ez=ex[:,::-1]*[-1,1]
  normals=np.stack([ex[ii],ez[ii],ex[jj],ez[jj]],1)
  normals*=np.where(((mid[jj]-mid[ii])[:,None,:]*normals).sum(2)>=0,1.,-1.)[:,:,None]
  di=normals@r[ii].transpose(0,2,1)
  dj=normals@r[jj].transpose(0,2,1)
  # regularize nonsmooth changes of the separating axis, conservatively
  def weights(a,h):
   peak=a.max(-1,keepdims=True)
   w=np.exp((a-peak)/h);norm=w.sum(-1,keepdims=True)
   return (peak+h*np.log(norm))[...,0],w/norm
  hi,wi=weights(di,.018);hj,wj=weights(-dj,.018)
  sep,wt=weights(-hi-hj,.035)
  if not deriv:return sep-.035*np.log(4)
  a=(wi@r[ii]).reshape(-1,2);b=(wj@r[jj]).reshape(-1,2)
  ii=ii.repeat(4);jj=jj.repeat(4);n=normals.reshape(-1,2);k=np.arange(len(ii))%4
  th,sh,e=q.reshape(3,-1)
  h=ang-.5*th;en=np.stack((np.sin(h),np.cos(h)),1);et=en[:,::-1]*[1,-1]
  piv=np.c_[x,z]-self.L[:,None]*ez-.5*(sh[:,None]*et+e[:,None]*en)
  def cross(d):return (d[...,1]*n[:,0,None]-d[...,0]*n[:,1,None])
  rot=cross(b[:,None,:]-piv)*self.nn[jj]-cross(a[:,None,:]-piv)*self.nn[ii]
  rot-=cross((b-a)[:,None,:])*self.nn[np.where(k<2,ii,jj)]
  moving=self.nn[jj]-self.nn[ii]
  return np.einsum("ij,ijk->ik",wt,np.hstack((rot,(n@et.T)*moving,(n@en.T)*moving)).reshape(-1,4,3*self.N))
 def solve(self,T,old=None):
  N=self.N;B=self.B
  L0=self.route(np.zeros(3*N))[0]
  def obj(v):
   length,G,z=self.route(B@v)
   return .5*v@v+(length-L0)@T,v+B.T@(G@T)
  def margins(v,grad=False):
   q=B@v
   th,sh,e=q.reshape(3,-1)
   c=np.cos(th/2);s=np.sin(th/2)
   out=[]
   for g,r in [(self.pgap,self.diam),(self.n0,self.rs)]:
    for sg in [-1,1]:
     if grad:out.append(B[2*N:]+(-.5*g*s-.5*sg*r*c)[:,None]*B[:N])
     else:out.append(g*c+e-sg*r*s)
   # flat base clamp, check all four rim corners
   x,z,ang,_=self.shape(q);rim=self.pose(q)
   if not grad:out.append(rim[:,:,1].ravel())
   else:
    mid=ang-.5*th
    px=x-self.L*np.sin(ang)-.5*(sh*np.cos(mid)+e*np.sin(mid))
    tri=self.nn.repeat(4,axis=0)
    out.append(np.hstack([tri*(px-rim[:,:,0].reshape(-1,1)),-tri*np.sin(mid),tri*np.cos(mid)])@B)
   if len(pairs):
    out.append(self.sat(q,pairs,True)@B if grad else self.sat(q,pairs)-.001)
   return np.concatenate(out)
  v0=np.zeros(3*N) if old is None else solve_triangular(B,old,lower=True)
  allpairs=np.array(np.triu_indices(N,2)).T
  mask=self.sat(B@v0,allpairs)<2
  for _ in range(16):
   pairs=allpairs[mask]
   res=minimize(obj,v0,jac=True,method='SLSQP',constraints=[dict(type='ineq',fun=margins,jac=lambda v:margins(v,True))],options={'ftol':1e-7,'maxiter':600})
   q=B@res.x
   sep=self.sat(q,allpairs)
   new=(sep<0)&~mask
   if not new.any():break
   mask|=new
  if not res.success or min(sep)<-1e-4 or min(margins(res.x))<-1e-5:raise RuntimeError([res.message,min(sep),min(margins(res.x))])
  return q,solve_triangular(B.T,res.x,lower=False),sum(sep<.005)
