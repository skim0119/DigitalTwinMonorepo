import numpy as np,gmsh as g,sys
h=float(sys.argv[2])
A=np.loadtxt('rings.dat')
links=A[[*range(2,11),13,26,*range(31,len(A))]].reshape(20,4,2)
L=links[-1,-1,0]
def bore(y):return 1.875-y*np.tan(np.deg2rad(.2))
def arc(a,b,c):
 a,b,c=map(np.array,(a,b,c))
 m=np.array([b-a,c-a])
 o=a+np.linalg.solve(m,(m*m).sum(axis=1)/2)
 u,v=np.arctan2(*((np.array([a,c])-o).T[::-1]))
 d=(v-u+np.pi)%(2*np.pi)-np.pi
 t=np.linspace(u,u+d,max(5,int(3/h)))[1:]
 return list(o+np.linalg.norm(a-o)*np.c_[np.cos(t),np.sin(t)])
def smooth(poly):
 out=[poly[0][:2]]
 for a,b,c in zip(poly,poly[1:],poly[2:]):
  if len(b)==2:out.append(b);continue
  u,v=np.array([a[:2],c[:2]])-b[:2]
  u,v=u/np.linalg.norm(u),v/np.linalg.norm(v)
  mid=(u+v)/np.linalg.norm(u+v)
  s=np.linalg.norm(u-v)/2
  l=b[2]*np.sqrt(1-s*s)/s
  j=b[:2]+u*l; k=b[:2]+v*l
  out.extend([j,*arc(j,b[:2]+mid*b[2]*(1/s-1),k)])
 out.append(poly[-1][:2])
 return np.array(out)
kind=sys.argv[4];D,R,T=map(float,sys.argv[5:8])
single=sys.argv[3]=='cell'
outer=[(41.4,3.75-41.4*np.tan(np.deg2rad(.5)))] if single else [(0,3.75)]
inner=[(outer[0][0],bore(outer[0][0]))]
active=sorted(list(range(0,20,2))+[1,3,5,7,9,11])
for i,(a,b,c,d) in enumerate(links):
 if single and i!=2:continue
 outer.extend([a,b])
 if i in active:
  scale=np.array([(d[0]-a[0])/17.19581,b[1]/16.37309])
  def tr(poly):return smooth(poly)*scale+[a[0],0]
  t0=max(T,.8/scale[1])
  if kind=='cone':
   R={12:10.35,14:10.05,16:9.7,18:9.3}.get(i,R)
   hub=4.15
   t0=min(1.65,t0)
   depth=min(D,5.25-.85*(t0-.8))
   high=13.05;low=high-depth
   def ramp(r):return high+(r-R)*depth/(R-hub)
   offset=t0*np.hypot(1,depth/(R-hub))
   z=low-offset
   op=[(5.8,16.37309),(10.1,R+1.4,.75),(ramp(R+.7),R+.7,.9),(low,hub,.85),(13.9,hub,.6),(14.2,16.37309)]
   ip=[(1.05,2.55),(R-1.45,R-.35,1.0),(ramp(R-.35)-offset,R-.35,.57),(z,hub,.8)]
  else:
   depth=D
   dy=1.68
   start=7.2
   gap=t0*np.hypot(1,depth/dy)
   z=15.38
   ip=[(1.05,2.55)]+[(start+j*dy,R-depth*(j%2),.62) for j in range(5)]+[(z,2.65)]
   op=[(5.8,16.37309)]+[(start+j*dy,R+gap-depth*(j%2),.62) for j in range(5)]+[(14.85,16.37309)]
  outer.extend(tr(op))
  arr=tr(ip)
  y,z=arr[0,0],arr[-1,0]
  inner.append((y,bore(y)));inner.extend(arr)
  if i==18 or single:
   inner.append((z,0));cut=len(inner)
   k=z+min(1.25,(d[0]-z)*.86);inner.extend([(k,0),(k,bore(k))])
  else:inner.append((z,bore(z)))
 outer.extend([c,d])
if single:
 outer.append((60.5,3.75-60.5*np.tan(np.deg2rad(.5))))
 inner.append((60.5,bore(60.5)))
from solver import Model
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
allp=[];allt=[];allw=set();mods=[];pts={}
y0=0
for j in range(len(active)):
 y1=(links[active[j+1]-1,3,0]+links[active[j+1],0,0])/2 if j<len(active)-1 else L
 sec=lambda y:(y,3.75-y*np.tan(np.deg2rad(.5)))
 inn=[(y0,bore(y0))]+[q for q in inner if y0<q[0]<y1]
 out=[sec(y0)]+[q for q in outer if y0<q[0]<y1]
 if j<len(active)-1:inn.append((y1,bore(y1)));out.append(sec(y1));end=len(inn)
 else:out.append(outer[-1]);end=next(i for i,q in enumerate(inn) if q[1]==0)+1
 g.initialize();g.option.setNumber('General.Terminal',0)
 mm=g.model.mesh;o=g.model.geo
 nodes=[o.addPoint(r,y,0,h*min(3,max(.6,r/5))) for y,r in inn+out[::-1]]
 lines=[o.addLine(i,k) for i,k in zip(nodes,nodes[1:]+nodes[:1])]
 o.addPlaneSurface([o.addCurveLoop(lines)]);o.synchronize();mm.generate(2)
 tags,p,_=mm.getNodes()
 p=p.reshape(-1,3)[tags.argsort(),:2]
 t=mm.getElements(2)[2][0].reshape(-1,3)-1
 wet=set(tuple(sorted(k)) for l in lines[:end-1] for k in mm.getElements(1,l)[2][0].reshape(-1,2)-1)
 g.finalize()
 ix=[]
 for q in p:
  key=tuple(q.round(6))
  if key not in pts:pts[key]=len(allp);allp.append(q)
  ix.append(pts[key])
 ix=np.array(ix);allt.extend(ix[t]);allw.update(tuple(sorted(ix[list(k)])) for k in wet)
 mod=Model(p,t,wet)
 if j<len(active)-1:
  ol=mod.load
  endids=np.where(abs(mod.X[:,1]-y1)<1e-6)[0]
  def load(x,ol=ol,tip=endids,area=bore(y1)**2/2):
   f=ol(x);f[2*tip+1]+=area/len(tip)
   return f
  mod.load=load
 mods.append(mod)
 y0=y1
model=Model(np.array(allp),np.array(allt),allw)
print('full',model.X.shape)
tree=cKDTree(model.X)
paths=[]
for i,mod in enumerate(mods):
 dist,idx=tree.query(mod.X)
 assert max(dist)<1e-5
 xx=[np.zeros_like(mod.X)];pp=[0]
 for psi,u,s,it in mod.trace(.32*links[active[i],1,1]/16.37309):
  pp.append(psi);xx.append(u)
  if psi>40:break
 print(i,pp[-1],np.round(pp,1),flush=True)
 assert pp[-1]>40
 paths.append((np.array(pp),np.array(xx),idx,mod.tip))
import pickle
pickle.dump((model,paths,links),open(sys.argv[1]+".cache","wb"))
def guess(psi):
 U=np.zeros_like(model.X);ax=0
 for pp,xx,idx,tip in paths:
  n=np.where(pp>=psi)[0][0]
  w=(psi-pp[n-1])/(pp[n]-pp[n-1])
  U[idx]=xx[n-1]*(1-w)+w*xx[n]+[0,ax]
  ax=U[idx[tip],1]
 return U.ravel()
psi=float(sys.argv[8])
u=guess(psi)
I=model.free
ctrl=model.tip*2+1
for it in range(24):
 f,K=model.tangent(u,psi*.006894757293)
 err=np.linalg.norm(f[I])
 print('target',it,psi,u[ctrl],err,flush=True)
 if err<1e-6 and abs(u[ctrl]-L*.25)<1e-6:break
 F=model.load(model.X+u.reshape(-1,2))
 a,b=spsolve(K[I][:,I],np.c_[-f[I],F[I]]).T
 j=np.searchsorted(I,ctrl)
 inc=(L*.25-u[ctrl]-a[j])/b[j]
 du=a+b*inc
 for alpha in [1,.5,.25,.125,.0625,.03125,.015625,.0078125]:
  trial=u.copy();trial[I]+=alpha*du
  try:err2=np.linalg.norm(model.state(trial,psi*.006894757293+alpha*inc,False)[0][I])
  except ValueError:continue
  if err2<err:break
 u=trial;psi+=alpha*inc/.006894757293
else:raise RuntimeError(err)
s=model.state(u,psi*.006894757293,False)[1]
print('TARGET',psi,u[ctrl],s.max(),it,err,flush=True)
np.savez(sys.argv[1],P=[psi],U=[u.reshape(-1,2)],S=[s.max(axis=1)],X=model.X,t=model.t,bd=model.outline,links=links)
