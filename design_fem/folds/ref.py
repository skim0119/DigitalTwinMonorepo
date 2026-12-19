import numpy as np,gmsh as g
from solver import Model
A=np.loadtxt('rings.dat')
links=A[[*range(2,11),13,26,*range(31,len(A))]].reshape(20,4,2)
def gen(outer,inner,h,name):
 g.initialize();g.option.setNumber('General.Terminal',0)
 mm=g.model.mesh;o=g.model.geo
 pts=[o.addPoint(r,y,0,h*min(4,max(.5,r/3))) for y,r in inner+outer[::-1]]
 lines=[o.addLine(i,j) for i,j in zip(pts,pts[1:]+pts[:1])]
 o.addPlaneSurface([o.addCurveLoop(lines)]);o.synchronize()
 mm.generate(2)
 tags,p,_=mm.getNodes()
 p=p.reshape(-1,3)[tags.argsort(),:2]
 t=mm.getElements(2)[2][0].reshape(-1,3)-1
 wet=set(tuple(sorted(k)) for l in lines[:len(inner)-1] for k in mm.getElements(1,l)[2][0].reshape(-1,2)-1)
 g.finalize()
 m=Model(p,t,wet)
 np.savez(name,X=m.X,t=t,links=links,bd=m.outline)
gen([(0,3.75),*links.reshape(-1,2)],[(0,1.875)],.63,'original') if False else None
gen([(0,3.75),*links.reshape(-1,2)],[(0,1.875),(150,1.875-150*np.tan(np.deg2rad(.2)))],.62,'original')
gen([(0,3),(100,3)],[(0,1.5),(100,1.5)],.7,'tube')
