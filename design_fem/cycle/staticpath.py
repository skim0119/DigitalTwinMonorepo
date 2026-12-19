from eig import *
import csv
def proceed(u,p):
 last=1.e100
 for i in range(25):
    evaluate(u,p,1)
    res=np.linalg.norm(f)
    if res<5.e-8:
        factor(K+hold)
        return u,res*two
    if res>last*2e3:raise ValueError('residual growing')
    last=res
    factor(K+hold)
    inc=f.copy();solve(inc)
    if np.max(abs(inc))>2:raise ValueError('large step')
    u-=inc
 raise ValueError('convergence')
for tm,start,step in [(.65,8.,.25),(1.36,11.,-.25)]:
 x=np.load('holds/equilibrium-%g.npy'%tm);p=start
 side='low' if step>0 else 'deployed'
 j=0
 with open('out/records/branch-'+side+'.csv','w') as fout:
    w=csv.writer(fout);w.writerow(['gauge_psi','travel_mm','body3_gap_mm','residual_N','lowest_mode_Hz'])
    while abs(step)>.00045 and 0<p<13 and j<140:
        j+=1
        try:
            u,r=proceed(x.copy(),p+step)
        except ValueError:
            step/=2;continue
        p+=step;x=u;v=spec(x,p)
        if p==8.:
            np.save('holds/equilibrium-intermediate.npy',x)
            yy=X+x.reshape(-1,2)
            print('INTERMEDIATE',[(i+1,float(np.diff(yy[list(points(i)),1])[0])) for i in np.where(active)[0]],flush=True)
        dz=np.diff((X+x.reshape(-1,2))[list(points(2)),1])[0]
        w.writerow([p,x[2*m.tip+1],dz,r,v])
        print(side,j,p,x[2*m.tip+1],dz,v,step,flush=True)
