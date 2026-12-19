from disk import *
def fem(name,ang=45,N=126,M=360):
 q=np.load(f'{name}_{ang}.npz')['Q'];n,m=q.shape[0]-3,q.shape[1]
 r=ri+(ro-ri)*(np.arange(N)+.5)/N;t=np.arange(M)*2*np.pi/M
 sl=.106 if 'cone' in name else 0
 q[:,:,2]+=sl*(np.convolve(knots(n)[1:-1],np.ones(3)/3,mode='valid')[:,None]-ri)
 R,T=basis(n,m,r,t)
 def ev(i,j):return np.stack([R[i]@z@T[j].T for z in q.transpose(2,0,1)],-1)
 x,y,z=ev(0,0).transpose(2,0,1)
 u,v=ev(1,0),ev(0,1);p=np.cross(u,v);jac=np.linalg.norm(p,axis=2);p/=jac[:,:,None]
 def dot(u,v):return (u*v).sum(2)
 E,F,G=dot(u,u),dot(u,v),dot(v,v)
 l,m1,o=[dot(p,ev(i,j)) for i,j in [(2,0),(1,1),(0,2)]]
 H=(G*l-2*F*m1+E*o)/2/jac**2
 w=p[:,:,2]*jac
 rs=np.hypot(x,y);ts=np.arctan2(y,x)
 s=E/(1+sl**2)+G/r[:,None]**2
 det=(jac/r[:,None])**2/(1+sl**2)
 l1=.5*(s+np.sqrt(np.maximum(0,s*s-4*det)));l2=det/l1;l3=1/det
 vm=20/3*np.sqrt(.5*((l1-l2)**2+(l2-l3)**2+(l1-l3)**2))
 strain=(np.sqrt(np.maximum(l1,l3))-1)*100
 return rs,ts,z-sl*(rs-ri),H,w,vm,strain
def ta(r,t,phase=0,k=6,sweep=66,amp=.70):
 # corrugation only in polar frame
 u=(r-ri)/(ro-ri);a=np.pi/(ro-ri);b=k*np.deg2rad(sweep)/(ro-ri)
 s=k*(t-phase)-k*np.deg2rad(sweep)*u
 A=amp*np.sin(u*np.pi)**2;B=amp*a*np.sin(2*np.pi*u);C=2*amp*a*a*np.cos(2*np.pi*u)
 c=np.cos(s);v=np.sin(s)
 xr=B*c+A*b*v;xt=-k*A*v/r
 rr=(C-A*b*b)*c+2*b*B*v;rt=k*(A*b*c-B*v)/r-xt/r;tt=xr/r-k*k*A*c/r**2
 H=((1+xt**2)*rr-2*xr*xt*rt+(1+xr**2)*tt)/(2*(1+xr**2+xt**2)**1.5)
 return A*c,H
def rms(z,w):return np.sqrt((w*z*z).sum()/w.sum())
def corr(a,b,w):return (a*b*w).sum()/np.sqrt((a*a*w).sum()*(b*b*w).sum())
def report(name,ang):
 r,t,z,H,w,vm,st=fem(name,ang,88,240)
 print(name,ang,'jac',w.min(),'height',z.max(),'rad',r[z.argmax()//240,z.argmax()%240],'H',rms(H,w.clip(0)),'peak',abs(H).max(),'vm',vm.max(),'strain',st.max())
 if w.min()<0:return
 for k in (3,6):
  Z=np.histogram(r,bins=40,range=(ri,ro),weights=w*z*np.exp(-1j*k*t))[0]
  P=np.unwrap(-np.angle(Z))/k;sel=abs(Z)>abs(Z).max()*.15
  print('mode',k,'max',abs(Z).max(),'phase',np.rad2deg(P[sel][::4]).round(1))
 if ang==45:
  A,B=ta(r,t);print('Ta',rms(B,w),abs(B).max(),max(corr(ta(r,t,i)[1],H,w) for i in np.arange(36)*np.pi/108))
if __name__=='__main__':
 for name in ['fine72','check72','cone72','check84','check24']:report(name,45)
