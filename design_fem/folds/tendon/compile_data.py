import numpy as np,glob,csv
from scipy.spatial import cKDTree
from contact import Arm
from pathlib import Path
# Aggregate model states and mark contact onset. Quantitative use beyond that point is excluded.
out=[]
for file in sorted(glob.glob('run[0-9]*-*.npz')):
 a=np.load(file);m=Arm(a['data'][0,0]);ds=a['data']
 assert np.all(np.diff(ds[:,1])>0) and ds[-1,1]==4
 guard=False
 for q,d in zip(a['q'],ds):
  gaps=m.gap(q);base=m.pose(q)[:,:,1].min()
  free=m.route(q)[2].min(1);k=free.argmin()
  travel=m.paths(q)
  assert np.max(abs(m.route(q)[0]-np.linalg.norm(np.diff(travel,axis=1),axis=-1).sum(axis=1)))<1e-5
  guard|=bool(d[11]+d[12] or min(base,gaps.min())<.001)
  out.append([*d,base,gaps.min(),m.link[k]+1,'internal' if m.cone[k] else 'between',int(guard)])
with open('tendon-sweep.csv','w') as f:
 w=csv.writer(f);w.writerow('psi,selected_kgf,other_each_kgf,total_tension_N,tip_x_mm,tip_z_mm,total_turn_deg,axial_station_length_mm,selected_length_minus_unpressurized_mm,selected_pull_from_balanced_mm,opposite_payout_from_baseline_mm,nonadjacent_contacts,closed_guide_spans,min_guide_projection_mm,max_guide_reaction_N,station_1based,max_local_rotation_rad,max_relative_station_shortening_abs,min_base_gap_mm,min_rim_gap_mm,tightest_guide_body,guide_span_type,contact_limited'.split(','))
 w.writerows(sorted(out,key=lambda x:(x[0],x[2],x[1])))
print(len(out),'load cases')
# Archive positive extrusion moves near the pressure surface of the existing tip-down trial.
if Path('../tip-paths.npz').exists():
 a=np.load('../tip-paths.npz')
 keep=a['dist']<.45
 np.savez('wetmoves.npz',**{k:a[k][keep] for k in a.files})
a=np.load('wetmoves.npz');q=a['q'];p=a['p'];length=a['length'];dist=a['dist']
b=np.load('C0.npz');links=b['links'];X=b['X'];wet=X[b['seq']]
z=q[:,2];r=np.linalg.norm(q[:,:2],axis=1)
idx=np.searchsorted(links[:,3,0],z)
assert idx.max()<20
d=np.load('field40-0.15.npz');w=d['wet']
dst,j=cKDTree(np.c_[d['r'][w],d['z'][w]]).query(np.c_[r,z])
local=d['field'].max(0)[w][j];layer=d['layer'][w][j]
with open('leak-screen.csv','w') as f:
 wr=csv.writer(f);wr.writerow('body,toolpath,build_z_mm,axial_mm,r_mm,chord_mm,wet_dist_mm,element_center_dist_mm,meridian_max_stretch_minus_one,meridian_max_layer_opening'.split(','))
 for i in range(len(z)):
  wr.writerow([idx[i]+1,['bridge','overhang','support'][int(p[i,5])-1],p[i,4],z[i],r[i],length[i],dist[i],dst[i],local[i],layer[i]])
for kind in [1,2]:
 ids=p[:,5]==kind
 print(kind,'largest assigned strain',max(local[ids]),'longest',max(length[ids]),'layers',len(np.unique(p[ids,4])))
 for i in range(20):
  s=ids&(idx==i)
  if s.any() and i in [0,1,2,12,16,17,18]:
   print(i+1,s.sum(),np.round([length[s].max(),local[s].max(),layer[s].max()],4))
# Nominal wall gauges (meridian), dry tapered guide clearance before subtracting any print variation
with open('geometry.csv','w') as f:
 wr=csv.writer(f);wr.writerow(['body','neck_before_body_wall_mm','min_radial_guide_to_wet_mm','axial_mm_at_minimum'])
 for i,L in enumerate(links):
  x=L[0,0];g=L[0,1]-(1.875-x*np.tan(np.deg2rad(.2)))
  s=(wet[:,1]>=x)&(wet[:,1]<=L[-1,0])
  if not np.any(s):continue
  c=14-wet[s,1]*(1/27-1/1080)-wet[s,0]
  wr.writerow([i+1,g,c.min(),wet[s,1][c.argmin()]])
