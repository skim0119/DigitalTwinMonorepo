import numpy as np
a=np.load('../folds/target16.npz');b=np.load('../folds/plus.npz')
X=a['X'];links=a['links'];bd=a['bd'];L=links[-1,-1,0]
assert np.array_equal(X,b['X'])
cur=np.load('../folds/tendon/C0.npz');seq=cur['seq']
adj={}
for i,k,j in bd:
 adj.setdefault(i,[]).append((k,j));adj.setdefault(j,[]).append((k,i))
loop=[seq[0],seq[1],seq[2]]
while loop[-1]!=loop[0]:
 k,j=next((k,j) for k,j in adj[loop[-1]] if j!=loop[-3])
 loop.extend([k,j])
assert np.array_equal(loop[:len(seq)],seq)
ii=np.argmin(np.linalg.norm(X[:,None,None,:]-links[None,:,[0,3],::-1],axis=-1),axis=0)
assert np.max(np.linalg.norm(X[ii]-links[:,[0,3],::-1],axis=2))<1e-5
active=np.isin(np.arange(1,21),[*range(1,14),15,17,19])
def strokes(u):
 ext=np.diff(u[ii,1],axis=1).flatten()
 neck=u[ii[:,0],1]-np.r_[0,u[ii[:-1,1],1]]
 return ext,neck
def volume(Y):
 s=Y[seq];r,z=s.T
 return np.pi/3*np.sum(np.diff(z)*(r[1:]**2+r[:-1]**2+r[1:]*r[:-1]))/1.e3
V=volume(X)
if __name__=='__main__':
 print('L',L,'V',V,'lengths', np.diff(links[:,[0,-1],0],axis=1).flatten()[active].sum())
 for p,v in [(p,v) for p,v in zip(b['P'],b['U'])]+[(23.4457,a['U'][0]),(38.35494,np.load('../fields/data/comp-5.88399.npz')['U'])]:
  ext,neck=strokes(v)
  print(p,'total,active,passive,neck,body3,volume',np.round([v[ii[-1,1],1],ext[active].sum(),ext[~active].sum(),neck.sum(),ext[2],volume(X+v)],5))
  if p in (23.4457,15,38.35494):print(' ext',ext.round(3),'\n neck',neck.round(3))
 for edge in [seq,loop[len(seq):][::-1]]:
  path=np.array(edge)[::2];path=path[(X[path,1]>=42.3)&(X[path,1]<59.59)]
  print('r,z ref, z relative to body 3 start(r0), 10, 15,23.45')
  def shift(v):return (X+v)[path,1]-v[ii[2,0],1]
  print(np.c_[X[path],shift(b['U'][1]),shift(b['U'][2]),shift(a['U'][0]),(X+a['U'][0])[path,0]].round(2))
