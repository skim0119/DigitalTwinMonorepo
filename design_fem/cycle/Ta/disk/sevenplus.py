from curve7 import *
from itertools import product
jobs=[]
for i,p in enumerate(product([20,30,40],[1.5,1.65,1.75,1.85,1.95,2.05,2.15,2.25],[2.1,2.2,2.3,2.4,2.5,2.6],[.32],[.85,1.,1.4,1.65])):
 if i%3!=int(sys.argv[1]):continue
 if geom(*p,161,210)[2].max()*.16<.74:jobs.append(p)
print(len(jobs),flush=True)
for p in sorted(jobs,key=lambda p:-p[1]):solveone(p,18,'plus')
