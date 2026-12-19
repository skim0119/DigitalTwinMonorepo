from showcase import *
for s in ['pre','post']:
 for name in [s+'P/000',s+'P/015',s+'R/018','refine'+s+'P/008']:
  q=np.load('freeze/'+name+'.npz')['q'];n,m=q.shape[0]-3,q.shape[1]
  R,T=basis(n,m,np.linspace(ri,ro,n*6+1),np.linspace(0,2*np.pi,m*6,endpoint=False))
  def ev(i,j):return np.stack([R[i]@v@T[j].T for v in q.transpose(2,0,1)],-1)
  def dot(a,b):return (a*b).sum(2)
  u,v=ev(1,0),ev(0,1);N=np.cross(u,v);N/=np.linalg.norm(N,axis=2,keepdims=True)
  E,F,G=dot(u,u),dot(u,v),dot(v,v)
  L,M,O=[dot(N,ev(*k)) for k in [(2,0),(1,1),(0,2)]]
  H=(L*G-2*M*F+O*E)/2/(E*G-F**2);K=(L*O-M**2)/(E*G-F**2)
  k=abs(H)+np.sqrt(np.maximum(0,H*H-K));print(name,'min radius',1/k.max(),'offset',.12*k.max())
  np.savez("freeze/"+name.replace("/","_")+"_map.npz",p=ev(0,0),k=k)
  if name.endswith('000'):
   pts=ev(0,0);print('height',pts[...,2].min(),pts[...,2].max())
   with open('freeze/'+s+'.obj','w') as f:
    np.savetxt(f,pts.reshape(-1,3),fmt='v %.7f %.7f %.7f')
    a=np.arange(1,pts.shape[0]*pts.shape[1]+1).reshape(pts.shape[:2])[:-1];b=np.roll(a,-1,1);w=a.shape[1]
    np.savetxt(f,np.stack((a,a+w,b+w,b),-1).reshape(-1,4),fmt='f %d %d %d %d')
 v=read(s+'R');print(v[19:,:3].T.round(2));print('peak mismatch',[(mode,max(abs(r[2]-l[2]) for r in read(s+mode) for l in read(s+mode) if r[0]==l[0])) for mode in 'RP'])
