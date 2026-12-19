from revised import *
import csv
cases=[('Ta',6,.70,66),('Tw',3,1.85,120),('soft',3,1.85,85),('mirror',3,1.85,-120),('radial',3,1.85,0),('flat',3,0,0)]
if __name__=='__main__':
 n=int(sys.argv[1]);m=6*n
 header='psi,stroke_mm,rotation_deg,force_residual_N,torque_residual_Nmm,peak_membrane_strain_pct,peak_membrane_VM_MPa,min_normal_z,max_change_curvature,bend_mJ,stretch_mJ,residual,it,stiffness_Nmm_rad'
 for case in cases[:int(sys.argv[2])]:
  key=case[0]+str(n)
  loads=[0,1,2,4,6,8,10,12,15,18,20,18,15,10,6,4,2,1,0] if n==16 else [0,2,5,10,15,20]
  row=run(key,*case[1:],n=n,m=m,g=3,loads=loads,stiff=n<=16,save=True)
  np.savetxt('twist/'+key+'.csv',row,delimiter=',',header=header if n<=16 else header.rsplit(',',1)[0],comments='')
