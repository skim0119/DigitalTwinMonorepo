from ref import *
rng=np.random.default_rng(89);jobs=[]
for kind in 'ABC':
 a=top(get('scan?'),kind)
 for i in range(18):
  p=a[i%4][1].copy()
  if i>=4:
   p[1]+=rng.uniform(-.17,.17)
   p[2]+=rng.uniform(-.18,.18)
   p[5]=rng.uniform(.73,1.04)
   if kind=='B':p[3]=rng.uniform(.09,.20);p[4]+=rng.uniform(-.55,.55)
   if kind=='C':p[3]+=rng.uniform(-.4,.4);p[4]=rng.uniform(.22,1.12)
  jobs.append((kind+'s'+str(i),p))
for tag,p in jobs[int(sys.argv[1])::6]:print(json.dumps(trial(tag,p,16)),flush=True)
