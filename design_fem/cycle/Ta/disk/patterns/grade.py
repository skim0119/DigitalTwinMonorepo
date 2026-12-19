from ref import *
from scipy.stats import qmc
jobs=[]
for k in 'ABC':
 a=top(get('step?'),k)
 for j,(g,v,s) in enumerate(qmc.LatinHypercube(3,seed=ord(k)).random(22)):
  p=a[j%3][1]+[(g-.42)*5,.65+v*1.2,s*6.2832]
  jobs.append((k+'g'+str(j),p))
for tag,p in jobs[int(sys.argv[1])::7]:
 print(json.dumps(trial(tag,p,13)),flush=True)
