from base import *
from scipy.stats import qmc
from scipy.ndimage import gaussian_filter, map_coordinates
from functools import lru_cache
@lru_cache(maxsize=32)
def facets(N,slope,mid,width):
 # two concentric bands of triangles on unwrapped polar coordinates,
 # staggered diagonal folds between rim, alternating ridge and hub
 u=np.linspace(0,1,301)[:,None];t=np.arange(432)/432*2*np.pi
 x=(t-slope*(u+0.35*u*(1-u)))*N/np.pi
 y=np.where(u<mid,u/mid,(u-mid)/(1-mid))
 i=np.floor(x);v=x-i
 sign=np.cos(np.pi*i)
 z=sign*np.where(u<mid,np.minimum(1-v,y)-np.maximum(y+v-1,0),np.maximum(1-v-y,0)-np.minimum(v,1-y))
 z=gaussian_filter(z,[width*300/8.05,width*432/(2*np.pi*6.5)],mode=['constant','wrap'])
 z*=np.sin(np.minimum(1,np.minimum(u,1-u)/.18)*np.pi/2)**2
 return z/abs(z).max()
def profile(k,d,s,h,b,c,e):
 def f(*args):
  r,t=args[-2:];u=(r[:,None]-2.65)/8.05
  z=h*.5*(1+np.cos(np.pi*u))
  if k=='T':return original(40,3.3,2.95,.65,r,t)
  if k=='K':
   a=facets(int(e),s,b,c);return z+d*map_coordinates(a,np.broadcast_arrays(u*300,t[None,:]*432/(2*np.pi)),order=3,mode='grid-wrap')
  a=np.sin(np.pi*u)**2*(1+b*(1-2*u))
  us=np.linspace(0,1,1601);a/=np.max(np.sin(np.pi*us)**2*(1+b*(1-2*us)))
  f=u+c*u*(1-u)
  if k=='L':
   # three oblique, almost flat paths along t=s*f; slack folds between them
   v=3*(t-s*f)
   w=np.sin(v)*(1-e*np.cos(v))
   return z+d*a*w/np.max(abs(np.sin(2*np.pi*us)*(1-e*np.cos(2*np.pi*us))))
  if k=='S':
   v=t-s*f
   return z+d*a*(np.cos(v)+e*np.cos(2*v))/(1+abs(e))
  if k=='H':
   # three-start rolling groove, with shallow ribbon along each spiral on one flank
   v=3*(t-s*f)
   return z+d*a*np.cos(v)*(1-e*np.exp(2.5*(np.cos(v-1.0)-1)))/(1-e*np.exp(-5))
 return f
def evalrun(p,tag,n,steps,detail=False,g=3):
 m.profile=profile(*p)
 return run(p,tag,n,steps,detail,g)
def metrics(p):
 import curve3 as cg
 cg.profile=profile(*p)
 x,w,k=cg.geom(0,0,0,0,0,121,216)
 return float(np.max(k)*.16),float(x[:,:,2].min()),float(x[:,:,2].max())
def candidate(k,v):
 d,s,b,c,e=v
 if k=='K':return [k,1.65+d*1.65,.35+s*1.42,.65,.37+b*.27,.42+c*.57,3+int(3*e)]
 if k=='S':return [k,1.8+d*1.5,3+s*5.2,.65,b*1.6-.8,c*1.3-.65,e*.22-.11]
 return [k,1.9+1.4*d,.65+s*1.48,.65,1.8*b-.9,1.45*c-.55,.36+.56*e]
def pool():
 for k in 'LKSH':
  j=0
  for v in qmc.LatinHypercube(5,seed=ord(k)).random(140):
   p=candidate(k,v);eta,*_=metrics(p)
   if eta>.91:continue
   yield k+str(j),p,eta
   j+=1
   if j>=28:break
def trial(job,n=10):
 tag,p,eta=job
 arr=evalrun(p,tag,n,[2.,8.,20.,35.],g=3)
 print(json.dumps([tag,p,eta,arr[:,2].tolist(),arr[:,1].tolist(),arr[:,5].tolist(),arr[:,11].max()]),flush=True)
T=['T',3.30,0,.65,0,0,0]
up=[0,.25,.5,.75,1,1.25,1.5,1.75,2,2.5,3,4,5,6,8,10,12.5,15,17.5,20,22.5,25,27.5,30,32.5,35]
if __name__=='__main__':
 if sys.argv[1]=='init':
  jobs=list(pool());print(len(jobs),metrics(T),{k:sum(j[1][0]==k for j in jobs) for k in 'LKSH'});json.dump(jobs,open(D/'jobs.json','w'))
 if sys.argv[1]=='scan':
  for job in json.load(open(D/'jobs.json'))[int(sys.argv[2])::6]:trial(job)
 if sys.argv[1]=='cycle':
  k=sys.argv[2];n=int(sys.argv[3]);p=T if k=='T' else json.load(open(D/'best.json'))[k]
  evalrun(p,k+'cycle'+str(n),n,up+up[-2::-1],True)
