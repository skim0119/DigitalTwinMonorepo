from compare3 import *
def field(f,i):
 z=np.load(f/('%03d.npz'%i));q=z['ref'];n,m=q.shape[0]-3,q.shape[1]
 r,wr=quad(ri,ro,n,3);t,wt=quad(0,2*np.pi,m,3)
 R,T=basis(n,m,r,t)
 def ev(i,j):return np.stack([R[i]@v@T[j].T for v in q.transpose(2,0,1)],-1)
 area=np.linalg.norm(np.cross(ev(1,0),ev(0,1)),axis=2)*np.outer(wr,wt)
 en=z['out'][:,:,[5,4]]
 assert np.allclose(en.sum((0,1)),z['row'][[10,9]])
 density=en/area[:,:,None]
 rr,tt=np.meshgrid(r,t,indexing='ij')
 return rr*np.cos(tt),rr*np.sin(tt),area,density,z['out'][:,:,[0,1]],z['row']
def stats(f,i):
 x,y,area,rho,_,row=field(f,i);stats=[area.sum()]
 for u in rho.transpose(2,0,1):
  ix=np.argsort(-u.ravel());w=area.ravel()[ix];e=w*u.ravel()[ix]
  stats.extend([np.sum(e),np.interp(.5,np.cumsum(e)/e.sum(),np.cumsum(w)/w.sum())*100,u.max(),np.percentile(u,99.5)])
 return stats
if __name__=='__main__':
 for pair,indices in [(full,[3,4,7]),(pure,[10])]:
  for i in indices:
   for f in pair:print(f,i,np.array(stats(f,i)).round(4))
 for p in base.glob('equal*/*csv'):print(p,metrics(read(p.parent)).round(4))
