from pathlib import Path
exec(Path('r5/run.py').read_text().split("exec('import os,sys")[0])
import shapely as sh,ctypes as ct
from shapely.validation import explain_validity
root='r5/pull/'
name=sys.argv[1];psi=int(sys.argv[2]);nt=int(sys.argv[3])
lib=ct.CDLL('./'+root+'k.dylib')
def ptr(a):return ct.c_void_p(a.ctypes.data)
r,y=X.T;nd=len(r)*5
fixed=np.flatnonzero(((y[:,None]<1e-6)|((r[:,None]<1e-6)&(np.arange(5)>=2))).ravel())
free=np.ones(nd,bool);free[fixed]=0
tri=m.ids[:,::2]//2
ids=np.ascontiguousarray((tri[:,:,None]*5+np.arange(5)).reshape(-1,30),'i')
G=np.ascontiguousarray(m.G[:,:,[0,1,4],::2]);W=np.ascontiguousarray(m.W)
def key(i,j):
 i=i.astype('l')
 return np.where(free[i]&free[j],np.minimum(i,j)*nd+np.maximum(i,j),-1)
z=key(ids[:,:,None],ids[:,None,:])
s,w=np.polynomial.legendre.leggauss(3)
N=np.c_[s*(s-1)/2,1-s*s,s*(s+1)/2];D=np.c_[s-.5,-2*s,s+.5]
coef=np.einsum('a,ai,aj,ak->ijk',w,N,N,D).ravel()*np.pi*psi*.006894757293
x1,x2,x3=np.indices((3,3,3)).reshape(3,-1)
ed=m.edges*5
i,j,k=np.hstack([np.array([ed[:,x1].ravel()+4,ed[:,x2].ravel()+a,ed[:,x3].ravel()+b]) for a,b in [(2,1),(3,0)]])
coef=np.tile(coef,len(ed));coef=np.r_[-coef,coef]
I=np.r_[i,j,k];J=np.r_[j,k,i];U=np.r_[k,i,j];cf=np.tile(coef,3)
pk=key(I,J)
arm=sh.Polygon(X[loop])
segs=sh.LineString([(15,0),(15-96/27,96)]).intersection(arm)
pts=np.array([v.centroid.coords[0] for v in segs.geoms])
print('stations',pts,BODIES,flush=True)
H=np.zeros((len(pts),2,nd))
for a,p0 in enumerate(pts):
 dist=np.linalg.norm(X-p0,axis=1);weight=np.maximum(0,1-dist/1.05)**2;weight/=weight.sum()
 for b in range(2):H[a,b,b::5]=H[a,b,b+2::5]=weight
sel=np.flatnonzero(H.sum((0,1)));H=H[:,:,sel]
H=np.diff(H,axis=0,prepend=np.zeros_like(H[:1]))
tk=key(sel[:,None],sel[None,:])
keys=np.unique(np.r_[z.ravel(),pk,tk.ravel(),fixed*(nd+1)])
assert keys[0]==-1
def loc(v):return np.searchsorted(keys,v).astype('i')
at=loc(z);pt=loc(pk);tt=loc(tk);diag=loc(fixed*(nd+1))
col=keys[1:]//nd;row=(keys[1:]%nd).astype('i');cp=np.searchsorted(col,np.arange(nd+1)).astype('l')
f=np.zeros(nd);K=np.zeros(len(keys));out=np.zeros((len(ids),nt+1,2))
def evaluate(q,T):
 K.fill(0);f.fill(0)
 if lib.assemble(len(ids),*map(ptr,(ids,at,G,W,q,f,K,out)),nt):raise ValueError('J')
 f[:]+=np.bincount(I,cf*q[J]*q[U],minlength=nd)
 np.add.at(K,pt,cf*q[U]*np.where(I==J,2,1))
 d=H@q[sel];d[0,0]-=15
 length=np.linalg.norm(d,axis=1);u=d/length[:,None]
 f[sel]+=T*((H.transpose(0,2,1)@u[:,:,None]).sum(axis=0)).ravel()
 np.add.at(K,tt,np.tril(T*(H.transpose(0,2,1)@((np.eye(2)-u[:,:,None]*u[:,None,:])/length[:,None,None])@H).sum(axis=0)))
 K[diag]=1;f[fixed]=0
 return np.linalg.norm(f),d.cumsum(0)+[15,0]
def run():
 R,Y=(X+np.load(root+name+str(psi)+'.npy').reshape(-1,2)).T
 q=np.c_[R*0,Y,R,R*0,R].ravel();old=q.copy();t=0;dt=.002;last=.002;res=[]
 while True:
  v=q+(q-old)*dt/last if res else q.copy()
  if len(res)>=4:
   hist=res[-4:];v=sum(u[1]*np.prod([(t-w[0])/(u[0]-w[0]) for w in hist if w[0]!=u[0]]) for u in hist)
  try:
   for it in range(18):
    err,path=evaluate(v,t*9.80665)
    if err<2e-6:break
    if lib.factor(nd,*map(ptr,(cp,row,K[1:]))):raise ValueError('K')
    lib.solve(ptr(f));v-=f
   else:raise ValueError('iter')
   x,y,A,B,C=v.reshape(-1,5).T
   for sign in [1,-1]:
    poly=sh.Polygon(np.c_[y+sign*B,x+sign*A][loop])
    if not poly.is_valid:raise ValueError(explain_validity(poly))
  except ValueError as ex:
   print(t,ex,flush=True)
   if dt<.0003 or not res:break
   t-=dt/2;dt/=2;continue
  ang=np.degrees(np.arctan2(-B,A))[ii.ravel()]
  print(round(t,6),it,err,ang.round(2),out.max((0,1)),flush=True)
  res.append((t,v.copy(),out[:,[0,-1]].astype('f'),path.copy(),ang,out.max((0,1))))
  if t>=float(sys.argv[4])-1e-10:break
  last=dt;old,q=q,v
  if it<6 and len(res)>2:dt=min(dt*1.2,.005)
  dt=min(dt,float(sys.argv[4])-t);t+=dt
  if len(res)>125:break
 np.savez(root+name+'_'+str(psi),X=X,tri=tri,ii=ii,loop=loop,**dict(zip(['load','q','field','path','angle','peak'],map(np.array,zip(*res)))))
run()
