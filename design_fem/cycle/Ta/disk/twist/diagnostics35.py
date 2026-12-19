from comparison35 import *
with open(D/'diagnostics35.csv','w') as f:
 w=csv.writer(f);w.writerow('design max_rotation_deg stroke35_mm peak35_strain_pct peak35_VM_MPa theta35_finer_deg stroke35_finer_mm peak35_finer_strain_pct max_rotation_gap_deg at_psi max_extension_gap_mm residual_angle_deg residual_stroke_mm max_gradient'.split())
 for k,name in zip(keys,names):
  a=load(k);b=load(k,'mesh');assert len(a)==51 and b[-1,0]==35
  x=abs(a[:26,2]-a[25:,2][::-1]);z=abs(a[:26,1]-a[25:,1][::-1])
  row=[a[:,2].max(),*a[25,[1,5,6]],*b[-1,[2,1,5]],max(x),a[x.argmax(),0],max(z),*a[-1,[2,1]],max(a[:,11])]
  print(k,np.round(row,3));w.writerow([name,*row])
