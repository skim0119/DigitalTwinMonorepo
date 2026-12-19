from curve7 import *
from itertools import product
jobs=[]
for i,p in enumerate(product([20,25,30,35,40,50,60],[1.1,1.4,1.6,1.8,2.,2.2,2.4,2.7,3.,3.3],[1.5,1.8,2.,2.25,2.5,2.75,2.95],[.32],[.65,1.2])):
 if i%6!=int(sys.argv[1]):continue
 if geom(*p,141,210)[2].max()*.16<.74:jobs.append(p)
print(len(jobs),flush=True)
for p in sorted(jobs,key=lambda p:-p[1]):solveone(p,18,'fine')
