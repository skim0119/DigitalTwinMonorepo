from summary35 import *
from scipy.spatial import cKDTree
from disk import basis
import csv,sys
def screen(obj):
 a,b=basis(21,108,obj['r'],obj['t'])
 def points(Q):return np.stack([(a[0]@w@b[0].T).ravel() for w in Q.transpose(2,0,1)],1)
 x=points(obj['q']);ref=points(obj['ref'])
 i,j=cKDTree(x).query_pairs(.32,output_type='ndarray').T
 distant=np.linalg.norm(ref[i]-ref[j],axis=1)>.8
 i,j=i[distant],j[distant]
 sep=np.linalg.norm(x[i]-x[j],axis=1)
 above=(np.hypot(x[:,0],x[:,1])<2.65)&(np.hypot(ref[:,0],ref[:,1])>3.15)
 return len(i),round(min(sep,default=.32),5),int(above.sum())
k=sys.argv[1]
with open(D/(k+'clear.csv'),'w') as f:
 w=csv.writer(f);w.writerow(['step','psi','close_pairs','min_mm_capped_0.32','hub_projection_points'])
 for step in range(51):
  obj=np.load(D/'runs'/(k+'cycle21')/('%03d.npz'%step))
  row=[step,obj['row'][0],*screen(obj)];w.writerow(row)
  if row[2] or row[-1]:print(k,row,flush=True)
