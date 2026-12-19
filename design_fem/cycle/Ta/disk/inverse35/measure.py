from rank import *
def char(Q):
 n=Q.shape[0]-3;m=Q.shape[1]
 r=np.linspace(ri,ro,4*n+1);t=np.arange(4*m)*2*np.pi/(4*m);R,T=basis(n,m,r,t)
 def ev(i,j):return np.stack([R[i]@v@T[j].T for v in Q.transpose(2,0,1)],axis=-1)
 def dot(x,y):return (x*y).sum(-1)
 a,b=ev(1,0),ev(0,1)
 x=ev(0,0);N=np.cross(a,b);J=np.linalg.norm(N,axis=-1);N/=J[:,:,None]
 E,F,G=dot(a,a),dot(a,b),dot(b,b)
 L,M,O=[dot(N,v) for v in (ev(2,0),ev(1,1),ev(0,2))]
 H=(L*G-2*M*F+O*E)/(2*J*J);K=(L*O-M*M)/(J*J)
 k=abs(H)+np.sqrt(np.maximum(0,H*H-K))
 peak=x[k==k.max()][0]
 print(np.round([k.max()*.16,np.hypot(*peak[:2]),np.ptp(x[:,:,2],axis=1).max()/2, np.trapezoid(J.mean(1)*2*np.pi,r),np.mean(k*.16>1),k[4:-4].max()*.16],4))
if __name__=='__main__':
 for tag in sys.argv[1:]:
  print(tag,end=' ')
  if tag in 'TCK':char(np.load('twist/runs/'+tag+'cycle21/000.npz')['ref'])
  else:char(np.load(D/(tag+'.npz'))['Q'])
