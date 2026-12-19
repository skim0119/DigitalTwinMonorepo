from metrics import *
import subprocess,functools
from PIL import Image,ImageDraw,ImageFont
def outline(bd):
 adj={}
 for i,k,j in bd:
  adj.setdefault(i,[]).append((k,j));adj.setdefault(j,[]).append((k,i))
 seq=[bd[0,0]]
 for _ in bd:
  k,j=next((k,j) for k,j in adj[seq[-1]] if len(seq)==1 or j!=seq[-3])
  seq.extend([k,j])
 assert seq[-1]==seq[0]
 return seq
for name in sys.argv[1:]:
 a=np.load(name+'.npz')
 ix=outline(a['bd'])
 for psi,U in zip(a['P'],a['U']):
  v=(a['X']+U)[ix]
  d=np.diff(v,axis=0)
  def cross(a,b):return a[...,0]*b[...,1]-a[...,1]*b[...,0]
  if len(d)>1000 and psi!=40:continue
  f=cross(d[:,None],v[None]-v[:-1,None]);M=f[:,:-1]*f[:,1:]<-1e-13
  if (M&M.T).any():print(name,psi,'cross',v[np.where(M&M.T)[0][0]])
 print('done',name)
