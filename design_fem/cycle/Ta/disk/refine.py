from curve import *
from itertools import product
cand=[]
for p in product([20,40,60],[1.8,2.3,2.8,3.3],[1.8,2.,2.25,2.5,2.75],[.36],[.8,1.6,2.4]):
 x,w,k=geom(*p,101,120)
 if k.max()*.18<.75:cand.append(p)
print(len(cand),flush=True)
for p in cand[int(sys.argv[1])::4]:solveone(p,16,'round')
