from disk import *
from pathlib import Path
from scipy.interpolate import CubicSpline
def profile(angle,depth,blend,dome,r,t):
 q=np.load('seven/a_%d.npz'%angle)['Q'];v=q[:,:,0]+1j*q[:,:,1];z=q[:,:,2];h=2*np.mean(z*np.exp(-7j*np.angle(v)),axis=1)
 u=(np.convolve(knots(30)[1:-1],np.ones(3)/3,"valid")-ri)/(ro-ri)
 x=(r-ri)/(ro-ri)
 y=np.unwrap(np.angle(h[2:-2]));ph=CubicSpline(u[2:-2],y)(x)
 amp=CubicSpline(u,abs(h))(x);amp=np.maximum(0,amp/abs(h).max())
 # stretch the phase progression across the annulus to round the hub folds
 if blend>1:
  s=blend-2; p=y[0]-(y[0]-y[-1])*(x+s*x*(1-x))
  b=np.sin(np.pi*x)**2*(1+s*(1-2*x))
  return dome*(.5+.5*np.cos(np.pi*x[:,None]))+depth/b.max()*b[:,None]*np.cos(p[:,None]+7*t)
 a=blend; p=(1-a)*ph+a*(y[0]-(y[0]-y[-1])*x)
 b=(1-a)*amp+a*np.sin(np.pi*x)**2
 b*=np.sin(np.minimum(1,np.minimum(x,1-x)/.145)*np.pi/2)**2
 return dome*(.5+.5*np.cos(np.pi*x[:,None]))+depth/b.max()*b[:,None]*np.cos(p[:,None]+7*t)
s=Path('reset.py').read_text()
s=s[:s.index(' loads=')]+""" loads=steps
 output=Path('seven')/tag;output.mkdir(exist_ok=True)
"""+s[s.index(' rt='):]
s=s[:s.index(' orig=')]+""" pos=np.stack([rr[:,None]*np.cos(U),rr[:,None]*np.sin(U),profile(*param,rr,U)],-1)
"""+s[s.index(' Ar='):]
s=s[:s.index(' rrtest')]+s[s.index(' q=np.ascontiguousarray'):]
s=s.replace('  np.savez','  if detail:np.savez').replace('maxiter=950','maxiter=1600')
exec(s.split('if __name__')[0])
def solveone(par,n=12,prefix='grid',full=False):
 global steps,detail,param
 param=(*par[:3],par[4] if len(par)>4 else 0.);detail=full
 steps=[0,.25,.5,1,2,3,4,5,4,3,2,1,.5,.25,0] if full else [1,2,5]
 tag=prefix+'_'+'_'.join(map(str,par))
 run(tag,0,'P',n,n*5,h=par[3],verify=full,free='block' not in prefix)
if __name__=='__main__':
 from itertools import product
 for p in list(product([20,35,50,65],[.6,1.,1.4,1.8,2.2],[0.,.5,1.],[.4]))[int(sys.argv[1])::4]:solveone(p)
