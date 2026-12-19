from solve import *
def check(q):
    try:factor(K+hold-q*mv);return True
    except ValueError:return False
def spec(u,p):
    evaluate(u,p,1)
    sign=1 if check(0) else -1
    lo=0.;hi=80.
    while check(sign*(two*hi)**2)==(sign==1):
        hi*=2
        if hi>=100000:raise ValueError('not bracketed')
    for _ in range(9):
        md=(lo+hi)*.5
        if check(sign*(two*md)**2)==(sign==1):lo=md
        else:hi=md
    return sign*(lo+hi)/2.
def load(name):
    dat=np.genfromtxt(name+'/states.csv',delimiter=',',skip_header=1,invalid_raise=False)
    q=np.memmap(name+'/u.f32',dtype='f',mode='r',shape=(len(dat),nd))
    return dat,q
if __name__=='__main__':
 name=sys.argv[1];d,qq=load(name)
 tt=np.array(list(map(float,sys.argv[2:])))
 if len(tt):
    for t in tt:
        k=abs(d[:,1]-t).argmin()
        print('index',k,'p',d[k,4],'x',d[k,5],'min',spec(qq[k].astype(float),d[k,4]),flush=True)
 else:
    step=.005 if name!='slow' else .05
    ts=np.arange(0,d[-1,1],step)
    if name=='fine':ts=np.r_[ts,np.arange(.26,.5,.002),np.arange(1.77,2.22,.002)]
    if name=='holds':ts=np.r_[ts,np.arange(.8,1.35,.003),np.arange(2.97,3.52,.003)]
    if name=='slow':ts=np.r_[ts,np.arange(2.4,4,.01),np.arange(17.5,19.6,.01)]
    inds=np.unique([np.argmin(abs(t-d[:,1])) for t in ts])
    with open(name+'/eig.csv','w') as fff:
        print('step,time_s,psi,travel_mm,signed_frequency_Hz',file=fff)
        for k in inds:
            w=spec(qq[k].astype(float),d[k,4])
            print(k,*d[k,[1,4,5]],w,sep=',',file=fff,flush=True)
