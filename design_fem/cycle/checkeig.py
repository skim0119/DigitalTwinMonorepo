from eig import *
name=sys.argv[1];d,qq=load(name)
ts=np.r_[np.arange(0,2.48,.08),np.arange(.273,.49,.005),np.arange(1.68,2.255,.005)]
if name=='holds':
 ts=np.r_[np.arange(0,4.1,.04),np.arange(.8,1.35,.008),np.arange(2.91,3.5,.008),.65,1.36,2.77,3.52,4.1]
if name=='slow':ts=np.r_[np.arange(0,20.4,.8),np.arange(2.5,4.6,.03),np.arange(16,19.7,.04)]
inds=np.unique([np.argmin(abs(t-d[:,1])) for t in ts])
with open(name+'/eig.csv','w') as fff:
 print('step,time_s,psi,travel_mm,signed_frequency_Hz',file=fff)
 for k in inds:
    w=spec(qq[k].astype(float),d[k,4])
    print(k,*d[k,[1,4,5]],w,sep=',',file=fff,flush=True)
