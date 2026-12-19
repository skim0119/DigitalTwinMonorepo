from pair import *
params[1]=(20,0,2.5,-1.)
def recess(a,d,b,h,r,t):
 x=(r-2.65)/8.05;v=np.minimum(x,1-x);w=.09
 z=np.where(v<w,.5*v*v/w,v-.5*w)/(1-w)
 return np.where(x<.5,z-1,-z)[:,None]+0*t
sweep.profile=recess
solve(1,.72,18,'free')
