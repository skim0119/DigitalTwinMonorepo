from curve import *
from itertools import product
from pathlib import Path
for p in product([25,35],[2.4,2.7,3.,3.3],[2.25,2.5,2.75,2.95],[.32],[.65,1.2]):
 x,w,k=geom(*p,141,180)
 if k.max()*.16<.74:solveone(p,18,str(Path('trio/add').resolve()))
