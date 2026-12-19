import sweep as s,curve as c,numpy as np,sys
from disk import ri,ro
def profile(angle,depth,b,dome,r,t):
 x=(r-ri)/(ro-ri);a=np.radians(angle)
 # straight generator from rotated hub to fixed rim
 y=ri*np.sin(a);v=ro-ri*np.cos(a);beta=np.arctan2(y,v)
 phase=np.arcsin(ro*np.sin(beta)/r)-beta
 return dome*(.5+.5*np.cos(np.pi*x[:,None]))+depth*np.sin(np.pi*x[:,None])**2*np.cos(5*(t-phase[:,None]))
s.profile=c.profile=profile
par=(55,1.65,0,.32,1.5)
if __name__=='__main__':
 print('offset',c.geom(*par,241,480)[2].max()*.16)
 s.param=(*par[:3],par[4]);s.detail=True
 n=int(sys.argv[1]);s.steps=list(np.r_[0,.25,.5,1,2,3,np.arange(3.5,9.51,.25),10]);s.steps+=s.steps[-2::-1]
 exec(s.s.split("if __name__")[0].replace('Q[[0,1,-2,-1],:,2]=0.', 'Q[:2,:,2]=1.5;Q[-2:,:,2]=0.').replace("Path('opt')/tag","Path('TB')/tag"),s.__dict__)
 s.run(str(n),0,'P',n,5*n,h=.32)
