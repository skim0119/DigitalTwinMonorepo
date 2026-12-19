import numpy as np,gmsh as g,sys
from skfem import *
from skfem.helpers import dot
nu=.47
mu=20/(2*(1+nu));lam=2*mu*nu/(1-2*nu)
@BilinearForm
def stiff(u,v,w):
 r=w.x[0]
 def e(q):return q.grad[0,0],q.grad[1,1],q[0]/r,q.grad[1,0]+q.grad[0,1]
 a,b,c,d=e(u);i,j,k,l=e(v)
 return r*(lam*(a+b+c)*(i+j+k)+mu*(2*(a*i+b*j+c*k)+d*l))
@LinearForm
def force(v,w):return -.01*w.x[0]*dot(v,w.n)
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

single=sys.argv[3]=='cell'
shift,depth,thick,span=map(float,sys.argv[4:8])
outer=[(41.4,3.75-41.4*np.tan(np.deg2rad(.5)))] if single else [(0,3.75)]
inner=[(outer[0][0],bore(outer[0][0]))]
for i,(a,b,c,d) in enumerate(links):
 if single and i!=2:continue
 outer.extend([a,b])
 if i%2==0:
  S=np.array([(d[0]-a[0])/17.19581,b[1]/16.37309])
  def T(p):return (np.array(p)-[42.3898,0])*S+[a[0],0]
  def R(*ps):
   out=[]
   for yy,rr in ps:
    v=T((yy,rr))
    if 5<rr<14:
     delta=max(thick,.8/S[1])-1.
     v[1]+=S[1]*(shift+depth*(rr-8.6)+(-delta*1.48 if wall else 0))
     v[0]+=S[0]*(span-1)*(yy-49.2)
    out.append(v)
   return out
  wall=False
  outer+=R((47.95,16.37309),(47.95,9.7),(48.848528,8.801472),*arc((48.848528,8.801472),(49.2,8.655887),(49.551472,8.801472)),(51.75,11),(56.27875,16.37309))
  y=T((42.97,0))[0];z=T((58.05,0))[0]
  inner.append((y,bore(y)))
  wall=True
  inner+=R((42.97,2.55),(47.28,8.05),*arc((47.28,8.05),(47.72,8.269),(48.136,8.10)),(48.386,7.85),*arc((48.386,7.85),(49.2,7.513),(50.014,7.85)),(51.084,8.92),*arc((51.084,8.92),(51.579,9.125),(52.074,8.92)),(58.05,2.6))
  if i==18 or single:
   inner.append((z,0));cut=len(inner)
   k=T((59.4,0))[0];inner.extend([(k,0),(k,bore(k))])
  else:inner.append((z,bore(z)))
 outer.extend([c,d])
if single:
 outer.append((60.5,3.75-60.5*np.tan(np.deg2rad(.5))))
 inner.append((60.5,bore(60.5)))
g.initialize();g.option.setNumber('General.Terminal',0)
mm=g.model.mesh;o=g.model.geo
pts=[o.addPoint(r,y,0,h*min(3,max(.6,r/5))) for y,r in inner+outer[::-1]]
lines=[o.addLine(i,j) for i,j in zip(pts,pts[1:]+pts[:1])]
o.addPlaneSurface([o.addCurveLoop(lines)]);o.synchronize()
mm.generate(2)
tags,p,_=mm.getNodes()
p=p.reshape(-1,3)[tags.argsort(),:2]
t=mm.getElements(2)[2][0].reshape(-1,3)-1
wet=set(tuple(sorted(k)) for l in lines[:cut-1] for k in mm.getElements(1,l)[2][0].reshape(-1,2)-1)
g.finalize()
from solver import Model
model=Model(p,t,wet)
print(len(t),model.X.shape)
U=[];S=[];P=[]
for psi,u,s,it in model.solve([10,20,30,40] if single else [.01,5,10,15,20,25,30,35,40]):
 print(psi,u[model.tip,1],s.max(),it,flush=True)
 P.append(psi);U.append(u);S.append(s.max(axis=1))
 if not single:np.savez(sys.argv[1],P=P,U=U,S=S,X=model.X,t=t,bd=model.outline,links=links)
