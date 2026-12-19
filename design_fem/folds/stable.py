import numpy as np,pickle,sys
from scipy.sparse.linalg import splu
for name in sys.argv[1:]:
 a=np.load(name+'.npz');model,_,_=pickle.load(open(name+'.cache','rb'))
 I=model.free
 K=model.tangent(a['U'][0].ravel(),a['P'][0]*.006894757293)[1][I][:,I]
 print(name,'asymmetry',abs(K-K.T).max())
 fac=splu(((K+K.T)*.5).tocsc(),permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0,options=dict(SymmetricMode=True))
 print(name,'same permutation',np.all(fac.perm_r==fac.perm_c),'negative pivots',np.sum(fac.U.diagonal()<=0))
