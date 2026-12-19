"""One-way Ogden-Roxburgh sensitivity at common reference integration points."""
import numpy as np, csv
from scipy.special import erf,erfinv
mu=20/(2*1.47)
def load(p,t):return np.load('energy%g-%g.npz'%(p,t))['W']
pressures=[0,10,23.445707,40]
ref=np.load('energy0-0.1.npz');a=np.load('C0.npz')
with open('softening.csv','w') as f:
 w=csv.writer(f)
 w.writerow('max_psi,selected_peak_kgf,terminal_state,region,half_saturation_uniaxial_pct,assumed_cap_pct,m_MPa,peak_local_reduction_pct,peak_site_axial_mm,peak_site_r_mm,peak_site_side,peak_site_max_Wdev_MPa,peak_site_final_Wdev_MPa'.split(','))
 for k,p in enumerate(pressures):
  b=np.load('C%g.npz'%p)
  assert np.array_equal(a['t'],b['t']) and np.allclose(a['X'],b['X'])
  path=[load(pr,.1) for pr in pressures[:k+1]]
  for t in [.11,.12,.13,.14,.15]:path.append(load(p,t))
  hi=np.max(path,axis=0)
  masks={'pressure boundary':ref['wet'][None,:,None],'joint 18-19':(ref['neck']&(ref['idx']==18))[None,:,:]}
  for name,end in [('release pull only',load(p,.1)),('release pull and pressure',load(0,.1))]:
   for loc,mask in masks.items():
    for pct in [20,40,60]:
     lam=1+pct/100
     m=.5*mu*(lam**2+2/lam-3)/erfinv(.5)
     for cap in [10,20,40]:
      # beta=0, r=100/cap. Report the local deviatoric multiplier reduction at fixed end deformation.
      delta=cap*erf((hi-end)/m)
      j=np.unravel_index(np.argmax(np.where(mask,delta,-np.inf)),hi.shape)
      ij=j[1:]
      w.writerow([p,.15,name,loc,pct,cap,m,delta[j],ref['z'][ij],ref['r'][ij],['pulled','opposite'][j[0]],hi[j],end[j]])
      if pct==40 and cap==20:print(p,name,loc, np.round([delta[j],ref['z'][ij],ref['r'][ij],hi[j],end[j]],3))
