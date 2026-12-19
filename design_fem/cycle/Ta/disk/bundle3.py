from map3 import *
import glob,zipfile
sets=full+spring+match+pure+raw+[base/'ctrl3',base/'s3_24_40_2.95_dense',base/'s3_30_40_2.95',base/'recheck',base/'backcheck']+[base/f'equal{j}_{a}' for j in [3,5] for a in [10,15]]
rows=[]
for f in sets:
 for i,v in enumerate(metrics(read(f))):
  if v[3]+v[4]<1e-8:v[5]=np.nan
  rows.append([f,i,*v])
write('curves','case,index,psi,lift_mm,rotation_deg,stretch_mJ,bend_mJ,bend_pct,torque_Nmm,strain_pct,stress_MPa',rows)
write('stiffness','crests,psi,k025_Nmm_rad,k050_Nmm_rad',[[n,*r] for n,f in zip([3,5],spring) for r in stiffness(f)])
R=[]
for pair,ids in [(full,[3,4,7]),(pure,[10]),(raw,[3]),(match,[2]),([base/'equal3_10',base/'equal5_10'],[0])]:
 for f in pair:
  for i in ids:
   x,y,w,e,v,r=field(f,i)
   np.savez_compressed(base/(f.name+f'_{i}_map.npz'),x=x,y=y,weight_mm2=w,stretch_mJ_mm2=e[:,:,0],bend_mJ_mm2=e[:,:,1],strain=v[:,:,0],stress_MPa=v[:,:,1])
   R.append([f,i,r[0],r[2],*stats(f,i)])
write('concentration','case,index,psi,rotation_deg,area_mm2,stretch_mJ,stretch_area50_pct,stretch_max_mJ_mm2,stretch_q995_mJ_mm2,bend_mJ,bend_area50_pct,bend_max_mJ_mm2,bend_q995_mJ_mm2',R)
with zipfile.ZipFile(base/'energy-study.zip','w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
 for pat in ['trio/*.csv','trio/*_map.npz','trio/notes.md','trio/a_*.npz','opt/a_*.npz','trio/spring*/perturb.csv','trio/print/slice.log','trio/audit.log','three.py','curve3.py','run3.py','more5.py','sweep.py','curve.py','reset.py','disk.py','energy.cpp','freeze/load.cpp','pure.py','ctrl3.py','springs.py','validate.py','equal3.py','backcheck.py','compare3.py','map3.py','graph3.py','solid3.py','seal3.py','inspect3.py','opt/paint.cpp']:
  for f in glob.glob(pat):z.write(f)
 for f in sets:z.write(f/'data.csv')
with zipfile.ZipFile(base/'energy-study.zip') as z:print(len(z.namelist()),z.testzip())
