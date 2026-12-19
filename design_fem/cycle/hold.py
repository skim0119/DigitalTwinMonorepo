from solve import *
from pathlib import Path
import csv,shapely
from shapely.geometry import Polygon
from shapely.validation import explain_validity
start=time.time()
name=sys.argv[1]; rate,step,am,bk=map(float,sys.argv[2:6]);scale=min(step/.001,0.65)
schedule=np.array([[0,0],[.25,8],[.65,8],[.80,11],[1.36,11],[1.72,22],[1.92,22],[2.32,8],[2.77,8],[2.97,3.6],[3.52,3.6],[3.68,0],[4.10,0]])
end=schedule[-1,0]
def pressure(t):return np.interp(t,*schedule.T)
def phase(t):return 'interval%d'%np.searchsorted(schedule[:,0],t-1e-10)
alpha=-.10;gamma=.5-alpha;beta=.25*(1.-alpha)**2
damp=am*M+bk*K0;cv=am*mv+bk*kv
prefix=Path(name);prefix.mkdir(exist_ok=True)
status=open(prefix/'states.csv','w')
ww=csv.writer(status)
LIs=[points(i) for i in np.where(active)[0]]
jn=2*ii+1
hs=2*np.array(LIs)+1
ref=X.ravel()[hs]
kd=2*m.tip+1
assert L==X[m.tip,1]
def gap(dis):return np.diff(dis[hs]+ref,axis=1).ravel()
def body(dis):return np.diff(dis[jn],axis=1).ravel()
ww.writerow(['step','time_s','phase','dt_ms','psi','travel_mm','extension_pct','tip_v_mm_s','air_ml','elastic_mJ','kinetic_mJ','dissipation_mW','strain_max_pct','vonMises_MPa','Jmin','residual_N','iterations','valid_section']+['stroke_%02d_mm'%(i+1) for i in range(20)]+['hub_minus_rim_%02d_mm'%(i+1) for i in np.where(active)[0]])
# Integrate full displacement and velocity, including time-dependent follower pressure.
a=np.zeros(nd);v=a.copy();u=a.copy();prev=a.copy();t=0.;h=step;it=0;err=0
evaluate(u,0);j=0
states=open(prefix/'u.f32','wb')
cuts=open(prefix/'slice.f32','wb')
last=-1;ds0,dl0=gap(u),body(u);fails=0
def save():
    global last
    line=(X+u.reshape(-1,2))[loop]
    poly=Polygon(line)
    valid=poly.is_valid
    if not valid and j%10==0:print('overlap',j,explain_validity(poly),flush=True)
    row=[j,t,phase(t),h*1000 if j else 0.,pressure(t),u[kd],100*u[kd]/L,v[kd],out[1]*two/1000,out[0]*two,np.pi*(v@(M@v)),two*(v@(damp@v)),100*out[2],out[3],out[4],err*two,it,int(valid),*body(u),*gap(u)]
    ww.writerow(row)
    u.astype('f').tofile(states)
    line.astype('f').tofile(cuts)
    if (j%100==0 or t>=end-1e-8 or j==1):
        print(f'{name} step {j} t {t:.5f} psi {row[4]:.4f} travel {u[kd]:.3f} speed {v[kd]:.2f} h {h*1e3:.3f} ms it {it} retry {fails} gap3 {row[40]:.3f} valid {valid} elapsed {time.time()-start:.2f}',flush=True)
        status.flush();states.flush();cuts.flush()
save()
# f and K are returned per radian. Fixed degrees are removed algebraically.
while t<end-1.e-9:
    stop=next(k for k in schedule[:,0] if k>t+1.e-9)
    h=min(h,stop-t)
    while True:
        t1=t+h
        xr=u+h*v+h*h*(.5-beta)*a
        vr=v+h*(1.-gamma)*a
        ac=1./(beta*h*h);vc=gamma/(beta*h)
        y=u+h*v+.5*h*h*a
        try:
            p=pressure(t1)
            upd=True;prev_err=np.inf
            for it in range(14):
                evaluate(y,p,0)
                acc=(y-xr)*ac;vel=vr+acc*(gamma*h)
                curr=f+(damp@vel);curr[fixed]=0.
                r=M@acc+(1+alpha)*curr-alpha*prev;r[fixed]=0.
                err=np.linalg.norm(r)
                if err<1.0e-7:break
                if upd or err>.11*prev_err or it%4==0:
                    evaluate(y,p,1)
                    A=(1+alpha)*(K+vc*cv)+ac*mv+hold
                    factor(A)
                prev_err=err;upd=False
                solve(r)
                if np.max(abs(r))>.65:raise ValueError('too far')
                y-=r
            else:raise ValueError('not converged')
            ds=gap(y);dl=body(y)
            movement=max(np.max(abs(ds-ds0)),np.max(abs(dl-dl0)),abs(y[kd]-u[kd])*.18)
            if movement>.12*scale and h>step/64:raise ValueError('refine')
            break
        except ValueError as why:
            h*=.5;fails+=1
            if h<step/256:raise
    ds0,dl0=ds,dl
    t=t1;v=vel;u=y;a=acc;prev=curr;j+=1
    save()
    if movement<.035*scale and it<=5:h=min(2*h,step)
    elif movement>.095*scale and h>step/64:h*=.5
    if abs(t-stop)<1e-9:h=min(step,max(h,step/4))
print('cycle completed',j,'seconds',time.time()-start)
