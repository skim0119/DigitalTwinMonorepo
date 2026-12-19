from contact import *
for p,pre,end in [(23.445707,.1,4),(15,.1,3.5),(40,0,3),(30,.1,4)]:
 name='run%g-%g.npz'%(p,pre)
 a=np.load(name)
 if end in a['data'][:,1]:continue
 m=Arm(p);k=np.where(a['data'][:,1]<end)[0][-1]
 q=a['q'][k]
 for tt in np.linspace(end-.4,end,5):
  try:q,Q,c=m.solve(kg*np.r_[tt,np.full(5,pre)],q)
  except RuntimeError:
   if tt==end:raise
 T=np.r_[end,np.full(5,pre)]*kg
 x,z,alpha,tip=m.shape(q)
 lens,G,free=m.route(q)
 g=m.paths(q)
 ds=np.diff(g,axis=1);norm=np.linalg.norm(ds,axis=2);direction=ds/np.maximum(norm[:,:,None],1e-8)
 mx=np.linalg.norm(np.diff(direction,axis=1)*T[:,None,None],axis=-1)
 baseline=m.route(a['q'][0])[0]
 row=[p,end,pre,T.sum(),*tip,np.rad2deg(alpha[-1]),m.H.sum()+m.tail+sum(q[2*m.N:]),lens[0]-m.straight,baseline[0]-lens[0],lens[3]-baseline[3],c,sum(free.min(1)<.001),np.min(free),np.max(mx),np.unravel_index(mx.argmax(),mx.shape)[1]//2+1,np.max(abs(q[:m.N])),max(abs(q[2*m.N:]/m.H))]
 save={l:np.insert(a[l],k+1,v,axis=0) for l,v in [('q',q),('Q',Q),('data',row)]}
 print(row)
 np.savez(name,**save)
