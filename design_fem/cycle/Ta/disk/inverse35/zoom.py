from rank import *
from scipy.stats import qmc
if sys.argv[1]=='second':
 jobs=[]
 for a,b,c in qmc.LatinHypercube(3,seed=404).random(54):
  jobs.append([round(32+21*a,2),round(4.5*(b-.5),3),round(1+.043*c**2,5)])
 for a in [38,41,44,47,50,53]:
  for dz in [-.85,0,.85]:jobs.append([a,dz,1.])
elif sys.argv[1]=='third':
 cases=top(read('first')+read('second'),1.15)
 jobs=[x[1] for x in cases[:12]]
 g=np.random.default_rng(8)
 for i in range(30):
  p=cases[int(g.choice(7))][1];a,b,c=np.array(p)+g.standard_normal(3)*[2.3,.5,.005]
  jobs.append([round(a,3),round(b,3),round(max(c,1.),6)])
elif sys.argv[1]=='fourth':
 cases=top(read('third'),1.05)
 jobs=[x[1] for x in cases[:6]]
 g=np.random.default_rng(399)
 for i in range(12):
  p=cases[int(g.choice(4))][1];a,b,c=np.array(p)+g.standard_normal(3)*[1.5,.25,.003]
  jobs.append([round(a,3),round(b,3),round(max(c,1.),6)])
json.dump(jobs,open(D/(sys.argv[1]+'.json'),'w'))
