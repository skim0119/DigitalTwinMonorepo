from fem import *
from itertools import product
import json
i=int(sys.argv[1])
ps=[1,2,3,4,5]
def test(p,tag,n=10):
 x,w,k=geom(p,91,120)
 if k.max()*.16>.76 or x[:,:,2].max()>4.85 or x[:,:,2].min()<-3.65:return
 a=run(tag,p,n,ps)
 e=a[:,2];d=a[:,1];tw=e[-1];err=np.max(abs(e-tw*np.array(ps)/5))
 print(json.dumps([tag,p,round(tw,3),round(err,3),round(max(abs(d)),3),round(max(a[:,5]),2),round(max(a[:,11]),6)]),flush=True)
if __name__=='__main__':
 for j,(h,v,r) in enumerate(product([-2.4,-1.5,-.6,.0,.65,1.6,2.6],[-1.2,-.6,0,.6,1.2],[1.25,0])):
  if j%6==i:test([40,3.3,2.95,h,v,r,8],'A%d'%j)
