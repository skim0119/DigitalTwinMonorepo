from rank import *
def refine(stage,num):
 db=data('scan?')+([] if stage=='zoom' else data('zoom?'))
 jobs=[]
 for k in 'LKSH':
  rng=np.random.default_rng(ord(k)+ord(stage[0]))
  top=best(db,k)[:6]
  count=0
  while count<num:
   p=top[int(rng.choice(6,p=[.38,.25,.14,.11,.07,.05]))][1]
   a=np.array(p[1:])
   if k=='K':
    lo=[2.1,1.,.65,.35,.4,3];hi=[3.3,2.75,.65,.65,1.,6];scale=[.26,.44,0,.055,.12,.65]
   else:
    lo=[2.3,1.12,.65,-.95,-.79,.31];hi=[3.30,2.90,.65,.95,.96,.96];scale=[.3,.38,0,.33,.31,.16]
    if k=='S':lo[1]=3.8;hi[1]=9;scale[1]=1.13;lo[-1]=-.15;hi[-1]=.15;scale[-1]=.07
   a+=rng.normal(size=6)*scale*(1 if stage=='zoom' else .6)
   a[0]+=rng.uniform(.05,.39);a[1]+=rng.uniform(-.07,.37)
   a=np.clip(a,lo,hi)
   if k=='K':a[-1]=round(a[-1])
   p=[k,*a.tolist()];eta,*_=metrics(p)
   if eta>.88:continue
   jobs.append([stage+k+str(count),p,eta]);count+=1
 return jobs
def pick():
 db=data('scan?')+data('zoom?')+data('fine?')
 jobs=[]
 for k in 'LKSH':
  rows=best(db,k)[:5]
  for row in rows:jobs.append(['check'+row[0],row[1],row[2]])
 return jobs
if __name__=='__main__':
 stage=sys.argv[1]
 if sys.argv[2]=='make':
  jobs=pick() if stage=='check' else refine(stage,int(sys.argv[3]))
  json.dump(jobs,open(D/(stage+'.json'),'w'))
 else:
  for job in json.load(open(D/(stage+'.json')))[int(sys.argv[2])::6]:
   trial(job,{'zoom':11,'fine':12,'check':16}[stage])
