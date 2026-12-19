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
h=float(sys.argv[1])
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
outer=[(0,3.75)]
inner=[(0,1.875)]
for i,(a,b,c,d) in enumerate(links):
 outer.extend([a,b])
 if i%2==0:
  S=np.array([(d[0]-a[0])/17.19581,b[1]/16.37309])
  def T(p):return (np.array(p)-[42.3898,0])*S+[a[0],0]
  def R(*ps):return [T(p) for p in ps]
  outer+=R((47.95,16.37309),(47.95,9.7),(48.848528,8.801472),*arc((48.848528,8.801472),(49.2,8.655887),(49.551472,8.801472)),(51.75,11),(56.27875,16.37309))
  y=T((42.97,0))[0];z=T((58.05,0))[0]
  inner.append((y,bore(y)))
  inner+=R((42.97,2.55),(47.28,8.05),*arc((47.28,8.05),(47.72,8.269),(48.136,8.10)),(48.386,7.85),*arc((48.386,7.85),(49.2,7.513),(50.014,7.85)),(51.084,8.92),*arc((51.084,8.92),(51.579,9.125),(52.074,8.92)),(58.05,2.6))
  if i==18:
   inner.append((z,0));cut=len(inner)
   k=T((59.4,0))[0];inner.extend([(k,0),(k,bore(k))])
  else:inner.append((z,bore(z)))
 outer.extend([c,d])
g.initialize();g.option.setNumber('General.Terminal',0)
mm=g.model.mesh;o=g.model.geo
pts=[o.addPoint(r,y,0,h*min(4,max(.42,r/4))) for y,r in inner+outer[::-1]]
lines=[o.addLine(i,j) for i,j in zip(pts,pts[1:]+pts[:1])]
o.addPlaneSurface([o.addCurveLoop(lines)]);o.synchronize()
mm.generate(2)
tags,p,_=mm.getNodes()
p=p.reshape(-1,3)[tags.argsort(),:2]
t=mm.getElements(2)[2][0].reshape(-1,3)-1
wet=set(tuple(sorted(k)) for l in lines[:cut-1] for k in mm.getElements(1,l)[2][0].reshape(-1,2)-1)
g.finalize()
m=MeshTri(p.T,t.T.astype(int))
ids=np.array([j for j in m.boundary_facets() if tuple(m.facets[:,j]) in wet])
assert len(ids)==len(wet)
el=ElementVector(ElementTriP2())
B=Basis(m,el,intorder=5)
F=asm(force,FacetBasis(m,el,facets=ids))
D=np.union1d(B.get_dofs(lambda x:x[1]<1e-7).all(),B.get_dofs(lambda x:x[0]<1e-7).all(['u^1']))
print(h,m.nelements,B.N,F[1::2].sum()*2*np.pi,flush=True)
assert abs(F[1::2].sum()*2-0.01*1.875**2)<1e-6
u=solve(*condense(asm(stiff,B),F,D=D))
U=u[B.nodal_dofs].T
def disp(y):
 j=np.argmin(np.linalg.norm(p-y[::-1],axis=1));assert np.linalg.norm(p[j]-y[::-1])<1e-5
 return U[j,1]
ext=np.array([disp(d)-disp(a) for a,b,c,d in links])
tip=disp(links[-1,-1])
print(tip,ext[::2].sum(),ext[1::2].sum(),tip-ext.sum(),ext)
np.savez('full'+str(h),links=links,p=p,t=t,U=U,ext=ext,tip=tip)
