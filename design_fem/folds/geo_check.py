import numpy as np,sys
for f in sys.argv[1:]:
 a=np.load(f+'.npz')
 bd=a['bd']
 X=a['X'];links=a['links']
 adj={}
 for i,k,j in bd:adj.setdefault(i,[]).append((k,j));adj.setdefault(j,[]).append((k,i))
 seq=[np.argmin(np.linalg.norm(X-[1.875,0],axis=1))]
 while True:
  k,j=next((k,j) for k,j in adj[seq[-1]] if (len(seq)==1 and X[j,1]>0) or (len(seq)>1 and j!=seq[-3]))
  seq.extend([k,j])
  if X[j,0]<1e-7:break
 from scipy.spatial import cKDTree
 outside=np.setdiff1d(bd.flatten(),seq)
 outside=outside[(X[outside,1]>1)&(X[outside,0]>0.05)]
 tree=cKDTree(X[outside])
 for i in range(0,20,2):
  l=links[i];xy=X[seq];q=xy[(xy[:,1]>l[0,0])&(xy[:,1]<l[-1,0])]
  ds,js=tree.query(q);w=ds.argmin();print(q[w],X[outside[js[w]]]);print(f,i+1, np.round([np.min(14-q[:,1]*(1/27-1/1080)-q[:,0]),np.min(tree.query(q)[0])],3))
