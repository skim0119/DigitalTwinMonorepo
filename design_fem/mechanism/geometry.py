from observe import *
from pathlib import Path
import sys
sys.path.insert(0,'../folds')
import pickle
def getpaths():
 _,paths,_=pickle.load(open('../folds/target16.cache','rb'))
 return paths
def points(i):
 n=i+1
 a0=links[i,0,0];sy=np.ptp(links[i,:,0])/17.19581;sr=links[i,1,1]/16.37309
 R={13:10.35,15:10.05,17:9.7,19:9.3}.get(n,10.5)
 hub=4.15;t0=min(1.65,max(.8,.8/sr));d=5.25-.85*(t0-.8)
 z=13.05-d-t0*np.hypot(1,d/(R-hub))
 j=np.argmin(np.linalg.norm(X-[sr*hub,z*sy+a0],axis=1));assert j in seq
 k=np.where(seq==j)[0][0]
 pts=seq[:k]
 tang=np.where(np.abs(X[pts,1]-(z*sy+a0)-(X[pts,0]-sr*hub)*(sy/sr)*d/(R-hub))<1e-6)[0]
 tang=tang[(X[pts[tang],1]>=z*sy+a0)&(X[pts[tang],1]<a0+13*sy)]
 return seq[tang[0]],j
if __name__=='__main__':
 from shapely.geometry import Polygon
 paths=getpaths()
 for n,(p,xx,idx,tip) in zip(np.where(active)[0]+1,paths):
  y=xx[:,tip,1]
  turns=np.nonzero(np.diff(np.sign(np.diff(p))))[0]+1
  print(n, np.c_[p[turns],y[turns]].round(3))
 print('pt',X[list(points(2))])
 for p,u in [(0,0*X),*zip(b['P'],b['U']),(23.445707,a['U'][0]),(38.35494,np.load('../fields/data/comp-5.88399.npz')['U'])]:
  Y=X+u
  gap=np.array([np.diff(Y[list(points(i)),1])[0] for i in np.where(active)[0]])
  ext,ne=strokes(u)
  print('p',p,'inverted', (gap>0).sum(), 'self-intersect?',not Polygon(Y[loop]).is_valid,'gap',gap.round(2),'mm')
  if p in [0,10,15,23.445707]:
   m,n=points(2)
   print('  two points r,z relative to base',Y[[m,n]]-[0,Y[ii[2,0],1]],'OD',2*Y[(X[:,1]>42.38)&(X[:,1]<59.59),0].max(),'sum8',ext[:8].sum())
