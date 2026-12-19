import numpy as np
def response(file,t,d=.05,rise=.005,n=32):
 a=np.load(file)
 w=a['w'][:n,None]; q=a['q'][:n,None];V=a['V'][:,:n];tip=a['tip'];us=a['us']
 p=np.zeros_like(t);R=np.zeros((n,len(t)))
 for t0,sg in [(0,1),(rise,-1),(.05,-1),(.05+rise,1)]:
  h=np.maximum(0,t-t0)
  p+=sg*h/rise
  z=w*h;c=np.sqrt(1-d*d)
  R+=sg*(-2*d+np.exp(-d*z)*(2*d*np.cos(c*z)+(2*d*d-1)/c*np.sin(c*z)))/(w*rise)
 # exact modal response to piecewise linear forcing plus static residual
 y=us[tip].mean()*p+V[tip].mean(0)@(q*R)
 return y*1000,p*10,q*R
if __name__=='__main__':
 t=np.linspace(0,.12,12001)
 for file in ['modes.npz','modesfine.npz']:
  for n,d,r in [(16,.05,.005),(32,.05,.005),(32,.02,.005),(32,.10,.005),(32,.05,.025)]:
   y,p,_=response(file,t,d,r,n)
   print(file,n,d,r,y.max(),t[y.argmax()],y.min(),t[y.argmin()],y[5000],y[-1])
   if n==32 and d==.05 and r==.005:np.savetxt('transient.csv',np.c_[1000*t,p,y],delimiter=',',header='time_ms,pressure_kPa,distal_axial_um',comments='',fmt='%.7f')
