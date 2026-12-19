from pathlib import Path
import sys,csv,json
import numpy as np
from lap_metrics import audit
TAU=2*np.pi
bins=np.arange(720)*TAU/720
def frames(path):
 with path.open() as f:
  r=[x for x in map(json.loads,f) if x['kind']=='sample' and x['acquired'] and not x.get('unloading')]
 stamp=np.array([x['stamp'] for x in r],np.int64)
 take=np.r_[True,np.diff(stamp)>0]
 t=(stamp[take]-stamp[0])*1e-9
 phase=np.array([x['phase'] for x in r])[take]
 y=np.array([x['load'] for x in r])[take]*9.80665
 xy=np.array([x['world_xyz_mm'][:2] for x in r])[take]
 angle=np.unwrap(np.arctan2(xy[:,1],xy[:,0]))+np.pi/2
 gate=np.deg2rad(12)
 gates=[]
 for i in np.flatnonzero(np.diff(angle)>0):
  if angle[i]<gate<=angle[i+1]:
   gates.append(np.interp(gate,angle[i:i+2],t[i:i+2]))
   gate+=TAU
 return t,phase,y,gates

def interp(x,xp,y):
 return np.array([np.interp(x,xp,z) for z in y.T]).T

def analyze(inputs):
 output=[]
 for start,folder in inputs:
  path=next((Path(__file__).resolve().parents[3]/'data/adaptive-compliance/experiments/early'/folder).glob('adaptive*.jsonl'))
  d=audit(path)
  if not d['complete_and_valid']:raise ValueError(d)
  t,phase,y,gates=frames(path)
  if start==1:
   assert len(gates)==4
   profiles=np.array([interp(bins+j*TAU,phase,y) for j in range(3)])
   baseline=np.vstack((profiles.mean(0),profiles.mean(0)[0]))
  for j,(a,b) in enumerate(zip(gates,gates[1:])):
   grid=np.r_[a,t[(t>a)&(t<b)],b]
   measured=interp(grid,t,y)
   ref=interp(np.interp(grid,t,phase)%TAU,np.r_[bins,TAU],baseline)
   excess=np.maximum(measured-ref,0)
   impulse=np.sum((excess[:-1]+excess[1:])*.5*np.diff(grid)[:,None])
   output.append(dict(lap=start+j,block_start=start,excess_N_s=float(impulse),**d['laps'][j]))
 return output
if __name__=='__main__':
 data=analyze([(int(s.split(':')[0]),s.split(':')[1]) for s in sys.argv[1:]])
 with open('physical-laps.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=list(data[0]))
  w.writeheader()
  w.writerows(data)
 for row in data:print(row['lap'],*[round(row[k],3) for k in ('excess_N_s','lap_s','load_slew_rms_N_s','command_slew_rms_N_s','median_radius_mm')])
