"""Offline only. Supply a series manifest, one recording directory per line."""
from pathlib import Path
import csv, sys, json, statistics
root=Path.cwd()
from lap_metrics import audit
from phase_memory import PhaseMemory
import numpy as np
manifest=Path(sys.argv[1])
names=manifest.read_text().splitlines()
if not 1<=len(names)<=5 or len(set(names))!=len(names): raise ValueError('Bad manifest')
state='zero'
rows=[]
for name in names:
    path,=(root/name).glob('adaptive*.jsonl')
    report=audit(path)
    if not report['complete_and_valid'] or len(report['laps'])!=3: raise ValueError(name)
    with path.open() as f:
        records=[r for r in map(json.loads,f) if r.get('neural') or r['kind']=='phase_checkpoint']
    weights=[w for r in records if r.get('neural') for t,j,w in r['neural']['commits'] if t<2400]
    if not np.array_equal(weights,np.rint(PhaseMemory(3,state).w)): raise ValueError('Carryover mismatch')
    state,=[r['state'] for r in records if r['kind']=='phase_checkpoint']
    PhaseMemory(3,state)
    for lap in report['laps']:rows.append(dict(lap,lap=len(rows)+1,recording=name))
with manifest.with_suffix('.metrics.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
print(len(rows),'validated laps')
if len(rows)==15:
    for key in ('load_slew_rms_N_s','command_slew_rms_N_s','peak_N','xy_rms_mm','median_radius_mm','lap_s','summed_tension_integral_N_s','reflex_events','peak_learned_relief_request_N'):
        a,b=[statistics.mean(r[key] for r in section) for section in (rows[:5],rows[-5:])]
        print(key,a,b,b-a)
