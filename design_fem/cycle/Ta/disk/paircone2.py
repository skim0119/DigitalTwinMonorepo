from pair import *
params[1]=(20,0,2.5,-1.)
def recess(a,d,b,h,r,t):
 x=(r-2.65)/8.05;v=np.minimum(x,1-x);w=.09
 z=np.where(v<w,.5*v*v/w,v-.5*w)/(1-w)
 return np.where(x<.5,z-1,-z)[:,None]+0*t
sweep.profile=recess
src=open('pair.py').read().split('def solve')[1].split("\nif __name__")[0];exec('def solve'+src.replace('u=[0,.25,.5,1,1.5,2,2.5,3,3.5,4,4.5,5]','u=list(np.r_[np.arange(0,1.51,.05),2,2.5,3,3.5,4,4.5,5])'));solve(1,.72,20,'free')
