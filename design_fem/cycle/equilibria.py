from eig import *
from shapely.geometry import Polygon
d,q=load('holds')
for when in [.65,1.36,2.77,3.52]:
 k=abs(d[:,1]-when).argmin()
 if abs(d[k,1]-when)>1.e-5:continue
 u=q[k].astype(float);p=d[k,4]
 for i in range(16):
    evaluate(u,p,1)
    err=np.linalg.norm(f)
    if err<1e-8:break
    factor(K+hold)
    delta=f.copy();solve(delta)
    u-=delta
 assert err<1e-8
 v=spec(u,p)
 Y=X+u.reshape(-1,2)
 print('time',when,'p',p,'travel',u[m.tip*2+1],'gap3',np.diff(Y[list(points(2)),1])[0],'U mJ',out[0]*two,'V',out[1]*two/1000,'force balance N',err*two,'lowest mode Hz',v,'valid',Polygon(Y[loop]).is_valid,flush=True)
 np.save('holds/equilibrium-%g'%when,u)
