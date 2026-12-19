from model import *
def get(globname):
 return [json.loads(l) for f in root.glob(globname) for l in open(f) if l.startswith('[')]
def top(a,k):
 return sorted([r for r in a if r[1][0]==k and r[-1]<.0001],key=lambda r:np.mean(r[2]),reverse=True)
def trial(tag,p,n):
 d=run(p,tag,n,[.5,1,2])
 return [tag,p,d[:,2].tolist(),d[:,1].tolist(),d[:,11].max()]
def cycle(name,p,n):
 u=[0,.25,.5,.75,1,1.5,2,2.5,3,3.5,4,4.5,5]
 d=run(p,name,n,u+u[-2::-1],True);print('end',d[-1])
if __name__=='__main__':
 j=sys.argv[1]
 if j in ['O','R','U']:cycle(j,[j],21)
 elif j=='summary':
  for f in ['scan?','step?','grade?','final?']:
   a=get(f);print(f,len(a))
   for k in 'ABC':
    for z in top(a,k)[:2]:print(z[0],np.round(z[1][1:],3),np.round(z[2],4))
