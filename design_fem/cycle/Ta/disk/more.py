from curve import *
from itertools import product
cand=[]
for p in product([20,30,40,50,60],[2.4,2.7,3.,3.3],[2.25,2.5,2.75,2.95],[.32],[.65,1.2]):
 x,w,k=geom(*p,141,180)
 if k.max()*.16<.74:cand.append(p)
print(len(cand),flush=True)
for p in cand[int(sys.argv[1])::3]:solveone(p,18,'fine')
