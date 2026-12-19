from curve3 import *
from itertools import product
def work():
 for p in product([20,25,30,35,40],[2.4,2.7,3.,3.3],[2.25,2.5,2.75,2.95],[.32],[.65,1.2]):
  x,w,k=geom(*p,141,180)
  if k.max()*.16<.74:yield p,18,'fine'
 for p in product([20,30,40],[1.8,2.3,2.8,3.3],[1.8,2.,2.25,2.5,2.75],[.36],[.8,1.6,2.4]):
  x,w,k=geom(*p,101,120)
  if k.max()*.18<.75:yield p,16,'round'
 for p in product([20,30,40],[1.,1.5,2.,2.5],[.5,1.],[.36],[.6,1.5,3.,5.]):yield p,14,'dome'
 for p in product([20,25,35,40],[.6,1.,1.4,1.8,2.2],[0.,.5,1.],[.4]):yield p,12,'grid'
if __name__=='__main__':
 if sys.argv[1]=='prep':
  for a in [20,25,30,35,40]:
   q=np.load('twist/t30_%d.npz'%a)['Q'] if a<40 else np.memmap('transient/d.bin',dtype='f',mode='r').reshape(-1,33,150,3)[270].astype(float)
   assert np.linalg.norm(np.fft.rfft(q[:,:,2]),axis=0).argmax()==3
   np.savez('trio/a_%d.npz'%a,Q=q)
 else:
  for p,n,tag in list(work())[int(sys.argv[1])::6]:solveone(p,n,tag)
