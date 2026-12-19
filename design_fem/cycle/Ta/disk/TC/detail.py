from search import *
def full(p,tag,n=21,save=True,pts=10):
 if len(p)>7:fem.profile=m.profile=lambda a,d,b,h,v,r,t:shaped(a,d,b,h,v,*p[7:],r,t)
 else:fem.profile=m.profile=orig
 x,w,k=geom(p,241,360);print('shape',p,k.max()*.16,x[:,:,2].min(),x[:,:,2].max(),flush=True)
 t=list(np.linspace(0,5,pts+1));t+=t[-2::-1]
 d=run(tag,p,n,t,save);print('stats',tag, d[pts], d[-1],flush=True)
orig=fem.profile
if __name__=='__main__':
 p=base.copy();p[5]=[0,-1,1.25][i]
 full(p,'ref%d'%i)
