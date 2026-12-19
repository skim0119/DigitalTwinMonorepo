from sevenf import *
def geom(a,d,b,h,l,N=161,M=240):
 r=np.linspace(ri,ro,N);t=np.arange(M)*2*np.pi/M;z=profile(a,d,b,l,r,t)
 x=np.stack([r[:,None]*np.cos(t),r[:,None]*np.sin(t),z],2)
 def dr(x):return np.gradient(x,r,axis=0,edge_order=2)
 def dt(x):return (np.roll(x,-1,1)-np.roll(x,1,1))*M/(4*np.pi)
 def dot(x,y):return (x*y).sum(2)
 u,v=dr(x),dt(x);w=np.cross(u,v);w/=np.linalg.norm(w,axis=2,keepdims=True)
 E,F,G=dot(u,u),dot(u,v),dot(v,v)
 L,Q,O=[dot(w,y) for y in (dr(u),dt(u),dt(v))]
 H=(L*G-2*Q*F+O*E)/2/(E*G-F**2);K=(L*O-Q*Q)/(E*G-F**2)
 k=abs(H)+np.sqrt(np.maximum(0,H*H-K))
 return x,w,k
if __name__=='__main__':
 for a in [20,40,60]:
  for b in [.5,.8,1.]:
   for d in [1.5,2.5]:
    x,w,k=geom(a,d,b,.36,1.5);print(a,b,d,round(1/k.max(),3),np.argmax(k.max(1)))
