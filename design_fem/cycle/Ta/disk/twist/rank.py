from search import *
def data(pattern):
 return [json.loads(l) for p in D.glob(pattern) for l in open(p) if l.startswith('[')]
def score(x):return max(map(abs,x[3])) if x[-1]<.0002 else -1
def best(db,k):
 return sorted([r for r in db if r[1][0]==k],key=score,reverse=True)
if __name__=='__main__':
 for pat in sys.argv[1:]:
  a=data(pat+'?')
  print(pat,len(a))
  for k in 'LKSH':
   for row in best(a,k)[:3]:
    tag,p,eta,ang,z,eps,res=row
    print(tag,np.round(p[1:],2),round(eta,2),np.round(ang,1),round(z[-1],2),round(max(eps)),round(res,6))
