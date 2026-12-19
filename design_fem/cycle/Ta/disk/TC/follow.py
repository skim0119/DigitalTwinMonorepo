from search import *
from rank import *
grid.ps=[1,2.5,4,5]
rng=np.random.default_rng(618)
for j in range(112):
 p=np.array([40,2.75,2.52,.38,1.78,1.58,8,5.95,.43,.45])+rng.normal(size=10)*[0,.34,.28,.63,.37,.18,0,.67,.35,.47]
 p=np.minimum(np.maximum(p,[40,1.8,1.35,-1.2,.4,1.24,8,4,-.6,-.99]),[40,3.3,2.99,2,2.5,1.95,8,7.7,.99,1])
 if j%7==i:evaluate(p.round(3).tolist(),f'next{j}',13)
