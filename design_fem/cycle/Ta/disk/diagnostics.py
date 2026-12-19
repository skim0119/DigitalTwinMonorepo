from post import *
import glob
rows=[]
for n in [16,23,30]:
 torque={int(x.split()[1]):float(x.split()[2]) for x in open('twist/n%d.log'%n) if x.startswith('torque')}
 for angle,T in torque.items():
  data=np.load(f'twist/n{n}_{angle}.npz')
  r,t,z,H,w,vm,eps=fem('twist/n'+str(n),angle,180,350)
  rows.append([n,angle,T,data['energy'],abs(z).max(),w.min(),abs(H).max(),eps.max(),vm.max(),data['grad']])
  if angle>=55 and angle<70:print(n,angle,*np.round(np.array(rows[-1][2:-1],float),2))
np.savetxt('twist/torque.csv',rows,delimiter=',',header='radial_spans,angle_deg,torque_Nmm,energy_mJ,amplitude_mm,min_projected_J,max_abs_mean_curvature_per_mm,peak_membrane_strain_pct,peak_vm_MPa,gradient_norm',comments='')
