import numpy as np,csv,glob
with open('sweep.csv','w') as f:
 w=csv.writer(f)
 w.writerow(['mesh_target_mm','tet_count_sector','pressure_kPa','E_MPa','nu','end_travel_mm','L1_extension_mm','peak_centroid_principal_strain_pct','max_radial_mm'])
 for file in sorted(glob.glob('sol*.npz')):
  a=np.load(file);globals().update(a)
  x,y,z=xyz
  def disp(y0):return u[1,abs(y-y0)<.002].mean()
  tip=disp(78.32)
  L1=disp(59.586)-disp(42.39)
  print(file,len(t),tip,L1,eps.max()*100,p[t[eps.argmax()]].mean(0))
  for E in [10,20,40]:
   for P in [0,5,10,15,20]:
    k=P/10*20/E
    w.writerow([file[3:-4],len(t),P,E,.47,tip*k,L1*k,eps.max()*100*k,np.max((u[0]*x+u[2]*z)/np.maximum(1e-8,np.hypot(x,z)))*k])
