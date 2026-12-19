from press import *
import itertools
for i,(k,a,s,b,z) in enumerate(itertools.product([2,3,4,5],[1.25,1.85],[50,85,120],[-.42,0,.4],[-.85,-2.1])):
 if i%3!=int(sys.argv[1]):continue
 row=run('s',k,a,s,b,z,n=12,m=48,loads=[5,15,20])[-1]
 print('R',k,a,s,b,z,*row,flush=True)
