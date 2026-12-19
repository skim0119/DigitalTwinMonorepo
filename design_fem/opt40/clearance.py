from metrics import *
for f in ['basefine','balancedfine','widefine']:
 tab,X,U,bd,links=data(f)
 ix=np.unique(bd)
 r,y=X[ix].T
 # chamber crest near y=51.58, radius 9.125 at L1
 centers=links[::2,0,0]+(51.58-42.3898)*(links[::2,3,0]-links[::2,0,0])/17.19581
 print(f)
 for j in [0,1,7,8,9]:
  z=centers[j]; R=links[j*2,1,1]/16.37309
  q=ix[(abs(y-z)<.5*R)&(r<11.7*R)]
  if q.size:print(j*2+1,round(z,2),round(15-z/27-(1-z/1080),3),round(max(X[q,0]),3))
