import numpy as np,json,glob,csv
from pathlib import Path
session=Path(__file__).resolve().parents[3]/'data/adaptive-compliance/experiments/series15'
blocks=[]
for d in [x.strip()[6:] for x in open(session/'series15.txt')]:
 rows=[];poses=[];sp=[];cpg=[];n=[];events=0;teach=[];weights=[]
 for r in map(json.loads,open(glob.glob(str(session/('trial-'+d)/'adaptive*'))[0])):
  if r['kind']=='arm_poses':
   b={i['name']:np.array(i['position_m'],float) for i in r['bodies']}
   if all(z in b for z in ('arm_base','arm_L1','arm_L3')):
    pts=np.array([b[k]-b['arm_base'] for k in ['arm_L1','arm_L3']])*1000
    if np.isfinite(pts).all():poses.append([r['stamp'],*pts.flatten()])
  if r['kind']=='sample' and r['acquired'] and not r['unloading']:
   rows.append(r)
   if r['neural']:
    a=r['neural'];weights.extend((r['t'],j,w) for _,j,w in a['commits']);n.append(r['t'])
    for q in a['teacher']:
     events+=q['event'];teach.extend([r['t']]*int(q['event']))
     for j in np.flatnonzero(q['bits']):sp.append((n[q['source']],j))
   for _,j in r['cpg_events']:cpg.append((r['t'],j))
 def col(k):return np.array([r[k] for r in rows])
 t=col('t');t0=t[0];t-=t0
 p=np.array(poses);body=np.array([np.interp(col('stamp'),p[:,0],y) for y in p[:,1:].T]).T.reshape(-1,2,3)
 xy=col('world_xyz_mm');a=np.unwrap(np.arctan2(xy[:,1],xy[:,0]))+np.pi/2
 gates=[];g=np.deg2rad(12)
 for i in np.flatnonzero(np.diff(a)>0):
  if a[i]<g<=a[i+1]:gates.append(np.interp(g,a[i:i+2],t[i:i+2]));g+=2*np.pi
 blocks.append(dict(t=t,xyz=xy,body=body,load=col('load'),cmd=col('command'),ref=col('reference_xy'),sp=np.array(sp)-[t0,0],cpg=np.array(cpg)-[t0,0],gates=gates,teach=np.array(teach)-t0,weights=[(u-t0,j,w) for u,j,w in weights]))
 print(len(rows),t[-1],gates,len(sp),events,len(weights),max(max(w) for _,j,w in weights))
laps=list(csv.DictReader(open(session/'series15.metrics.csv')))
