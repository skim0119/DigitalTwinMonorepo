from sweep import *
from itertools import product
for p in list(product([20,40,60],[1.,1.5,2.,2.5],[.5,1.],[.36],[.6,1.5,3.,5.]))[int(sys.argv[1])::4]:solveone(p,14,'dome')
