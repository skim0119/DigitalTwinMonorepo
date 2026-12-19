import numpy as np
from solver import Model
d=np.load('r3.npz')
X,t,seq,loop,links,active,ii,L,markers=(d[x] for x in 'X t seq loop links active ii L markers'.split())
def points(i):return tuple(markers[i])
wet=set(tuple(sorted((int(i),int(j)))) for i,j in zip(seq[::2],seq[2::2]))
m=Model(X[:t.max()+1],t,wet)
assert np.allclose(X,m.X)
