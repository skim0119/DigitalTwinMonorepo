import numpy as np
def geom(k,a,s,b,z,rt=2.65):
 R=np.linspace(rt,10.70,201)[:,None];t=np.linspace(0,2*np.pi,240,endpoint=False)[None,:];dr=R[1,0]-rt;dt=t[0,1]
 u=(R-rt)/(10.7-rt);v=u/(1+b*(1-u));f=z*(1-u)+a*np.sin(v*np.pi)**2*np.cos(k*(t-np.deg2rad(s)*v))
 dy=lambda x:np.gradient(x,dr,axis=0,edge_order=2)
 dx=lambda x:(np.roll(x,-1,1)-np.roll(x,1,1))/(2*dt)
 p=dy(f);q=dx(f)/R
 J=np.sqrt(1+p*p+q*q)
 l=dy(p)/J;o=(dx(q)+p)/R/J;m=dy(q)/J
 H=((1+q*q)*l+(1+p*p)*o-2*p*q*m)*.5/J**2;K=(l*o-m*m)/J**2
 curv=abs(H)+np.sqrt(np.maximum(0,H**2-K))
 return curv.max(),np.sum(J*R)/np.sum(R)/240
if __name__=='__main__':
 import glob
 data=np.array([list(map(float,l.split()[1:])) for f in glob.glob('twist/g*.log') for l in open(f) if l.startswith('R ')])
 a=np.array([list(r[:5])+[r[7],r[10]]+list(geom(*r[:5])) for r in data])
 for v in [1.6,2.1,2.6]:
  b=a[a[:,-2]<v];print(b[b[:,5].argsort()[-4:]].round(2))
 print(geom(6,.7,66,0,-.85))
 np.savetxt('twist/screen.csv',a,delimiter=',',header='waves,amplitude_mm,sweep_deg,bias,offset_mm,rotation_deg,peak_membrane_pct,reference_max_k_per_mm,area_ratio',comments='')
