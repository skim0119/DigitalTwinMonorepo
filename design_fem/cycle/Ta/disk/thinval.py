from post import *
import glob
rows=[]
for n in [16,23,30]:
 torque={int(x.split()[1]):float(x.split()[2]) for x in open('twist/t%d.log'%n) if x.startswith('torque')}
 for angle,T in torque.items():
  data=np.load(f'twist/t{n}_{angle}.npz')
  r,t,z,H,w,vm,eps=fem('twist/t'+str(n),angle,180,350)
  modes=np.linalg.norm(np.fft.rfft(z,axis=1),axis=0)
  rows.append([n,angle,T,data['energy'],abs(z).max(),w.min(),abs(H).max(),eps.max(),vm.max(),data['grad'],modes.argmax()])
  if angle>=38 and angle<46:print(n,angle,*np.round(np.array(rows[-1][2:8],float),2),modes.argmax())
np.savetxt('twist/thin.csv',rows,delimiter=',',header='radial_spans,angle_deg,torque_Nmm,energy_mJ,amplitude_mm,min_projected_J,max_abs_mean_curvature_per_mm,peak_membrane_strain_pct,peak_vm_MPa,gradient_norm,mode',comments='')
