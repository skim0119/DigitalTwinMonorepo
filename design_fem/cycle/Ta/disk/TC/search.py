from grid import *
import fem,grid
def shaped(a,d,b,h,v,phase,taper,skew,r,t):
 x=(r-2.65)/8.05;z=np.sin(np.pi*x)**2
 amp=z*(1+(b-2)*(1-2*x))
 ang=phase*(x+taper*x*(1-x))
 return (h*.5*(1+np.cos(np.pi*x))+v*z*(1+skew*(2*x-1)))[:,None]+(d*amp/amp.max())[:,None]*np.cos(3*t-ang[:,None])
def evaluate(p,tag,n=10):
 fem.profile=m.profile=lambda a,d,b,h,v,r,t:shaped(a,d,b,h,v,*p[7:],r,t)
 test(p,tag,n)
if __name__=='__main__':
 from scipy.stats import qmc
 grid.ps=[1,2.5,4,5]
 samples=qmc.LatinHypercube(8,seed=13).random(220)
 for j,(d,b,h,v,phase,taper,skew,r) in enumerate(samples):
  if j%7!=i:continue
  p=[40,2.2+1.1*d,1.2+1.78*b,-.9+h*2.6,.4+v*1.9,1.15+r*.53,8,2.7+phase*3.3,-.5+1.5*taper,2*skew-1]
  p=[round(float(t),3) for t in p]
  evaluate(p,f'Btest{j}',11)
