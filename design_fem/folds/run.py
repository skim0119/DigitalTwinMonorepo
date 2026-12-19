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
for i,(a,b,c,d) in enumerate(links):
 if single and i!=2:continue
 outer.extend([a,b])
 if i%2==0:
  scale=np.array([(d[0]-a[0])/17.19581,b[1]/16.37309])
  def tr(poly):return smooth(poly)*scale+[a[0],0]
  t0=max(T,.8/scale[1])
  if kind=='cone':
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
U=[];S=[];P=[]
for psi,u,s,it in (model.trace(float(sys.argv[8])) if len(sys.argv)>8 else model.solve([5,10,15,20,25,30,35,40])):
 print(psi,u[model.tip,1],s.max(),it,flush=True)
 P.append(psi);U.append(u);S.append(s.max(axis=1))
 if sys.argv[1]!='x':np.savez(sys.argv[1],P=P,U=U,S=S,X=model.X,t=t,bd=model.outline,links=links)
