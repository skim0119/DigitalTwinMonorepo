import numpy as np,sys,glob,csv
from pathlib import Path
def get(s):
 return np.genfromtxt(s+'/states.csv',delimiter=',',skip_header=1,invalid_raise=False)
def crossings(d,y,threshold=0):
 x=y-threshold
 ix=np.flatnonzero((x[1:]>=0)!=(x[:-1]>=0))
 w=x[ix]/(x[ix]-x[ix+1])
 return d[ix]+w[:,None]*(d[ix+1]-d[ix])
def branches(d):
 p=np.linspace(0,40,4001)
 pk=np.flatnonzero(d[:,4]>39.999999)
 hi=d[:pk[0]+1];lo=d[pk[-1]:][::-1]
 return p,np.array([np.interp(p,hi[:,4],hi[:,i]) for i in (5,8,40)]),np.array([np.interp(p,lo[:,4],lo[:,i]) for i in (5,8,40)])
def info(name,verbose=False):
 d=get(name)
 t=d[:,1];p=d[:,4];x=d[:,5];v=d[:,7];vol=d[:,8]
 work=np.trapezoid(p,vol)*6.894757293
 loss=np.trapezoid(d[:,11],t)
 print(name,len(d),'t',t[-1],'valid',d[:,17].min(),'work loss mJ',work,loss,'balance%',(work-loss-d[-1,9:11].sum())/work*100,'end',x[-1],'strain',d[:,12].max(),'max MPa',d[:,13].max(),'Jmin',d[:,14].min())
 if name=='holds':
    for y in [.65,.8,.9,1.36,1.92,2.32,2.77,2.97,3.52,4.1]:
        if y>t[-1]+1.e-8:break
        i=np.argmin(abs(t-y));print(round(t[i],4),'p, x, speed, PE, KE, sign',d[i,[4,5,7,9,10,40]].round(4),np.sum(d[i,38:]>0))
    for lo,hi in [(.8,1.36),(2.97,3.52)]:
        j=(t>=lo-1e-6)&(t<hi)
        if not j.any():continue
        k=np.where(j)[0][abs(v[j]).argmax()];print('peak',t[k],v[k])
    print('gap3 crossing',crossings(d,d[:,40])[:,[1,4,5,7]])
    return
 g,h,c=branches(d)
 sep=c[0]-h[0];k=sep.argmax()
 area=np.trapezoid(sep,g)
 print('loop psi mm, normalized %, max gap mm, psi, up, down, pct pts',np.round([area,area/40/x.max()*100,sep[k],g[k],h[0,k],c[0,k],sep[k]*100/268.29943],4))
 print('tip speed peak, trough, x_peak,x_min',[(t[k].round(6),p[k].round(4),x[k].round(4),v[k].round(3)) for k in (v.argmax(),v.argmin(),x.argmax(),x.argmin())])
 print('at zero',d[np.where(p>1e-6)[0][-1]+1,[1,5,7]],'xp25',crossings(d,d[:,6],25)[:,4])
 print('body3 t/psi/x/v at sign',crossings(d,d[:,40])[:,[1,4,5,7]].round(4))
 if verbose:
    print('8psi',h[:,800],c[:,800])
    print('stresses at max,zero,rest',d[[np.where(p>=39.9999)[0][-1],np.where(p>1e-6)[0][-1]+1,-1],12:14])
    for i in range(13):
        y=d[:,38+i];sp=np.gradient(y,t)
        print(i+1,crossings(d,y)[:,4].round(4),'mm/s peak',sp.max().round(1),sp.min().round(1))
 return [name,len(t)-1,area,100*area/(40*x.max()),sep[k],g[k],*crossings(d,d[:,40])[:2,4],work,loss,x[-1],x.min(),x.max(),d[:,12].max(),d[:,13].max()]
if __name__=='__main__':
 for n in sys.argv[1:]:info(n,True)
