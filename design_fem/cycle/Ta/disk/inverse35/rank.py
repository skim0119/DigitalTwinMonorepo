from trial import *
def read(stage):
 return [json.loads(line) for f in D.glob(stage+'-?.log') for line in open(f) if line.startswith('[')]
def peak(r):
 return max(map(abs,r[4]),default=0) if r[-1]<.0005 else 0.
def top(a,limit=1.):
 return sorted([q for q in a if q[2][0]<limit],key=peak,reverse=True)
if __name__=='__main__':
 for stage in sys.argv[1:]:
  rows=read(stage)
  print(stage,len(rows),len(top(rows)))
  for q in top(rows,999)[:4]+top(rows)[:6]:
   print(q[0],np.round(q[1],3),np.round(q[2],3),int(q[3][4]),np.round(q[4],1),np.round(q[5],1),round(q[-1],5))
