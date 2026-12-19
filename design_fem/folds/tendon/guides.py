import numpy as np
def samples(a):
 X=a['X'];Y=a['Y']
 ed=a['bd']; pairs=np.vstack([ed[:,:2],ed[:,1:]])
 v=X[pairs];delta=v[:,:,0]-15+v[:,:,1]/27
 i=np.where((delta[:,0]>=0)!=(delta[:,1]>=0))[0]
 f=delta[i,0]/(delta[i,0]-delta[i,1])
 dots=lambda V:(V[pairs[i,0]]*(1-f[:,None])+V[pairs[i,1]]*f[:,None])
 q=dots(X);idx=q[:,1].argsort()
 return q[idx],dots(Y)[idx]
if __name__=='__main__':
 for p in [0,10,23.4457,40]:
  q,d=samples(np.load('C%g.npz'%p))
  print(p,len(d),d[-14:,1].round(3))
