"""Collect independent six-cycle force blocks and measure their coverage."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('folder', type=Path)
root = parser.parse_args().folder.resolve()
root.mkdir(parents=True, exist_ok=True)
mapping = [0, 2, 3, 5, 4, 1]
def command(t, peak):
    if t < 3 or t >= 63:
        return .1
    phase = (t-3) % 10
    return .1 + (peak-.1)*np.interp(phase, [0,4,5,9,10], [0,1,1,0,0])

for peak in (.75,1.5):
    for upload, motor in enumerate(mapping,1):
        folder = root / f'motor{motor}_upload{upload}_{peak:g}kgf'
        folder.mkdir(exist_ok=True)
        table, result = folder/'actuation.csv', folder/'result.csv'
        with table.open('w') as f:
            w=csv.writer(f)
            w.writerow(['time_s',*[f'tendon_{j}' for j in range(1,7)]])
            for t in np.round(np.arange(0,66.01,.1),1):
                forces=[.1]*6
                forces[upload-1]=round(command(t,peak),5)
                w.writerow([t,*forces])
        if not result.exists():
            print('Collecting', folder.name, flush=True)
            part=folder/'result.partial'
            with table.open('rb') as inp, part.open('wb') as out:
                subprocess.run(['ssh','-o','BatchMode=yes','spirob',
                    'curl -fsS --data-binary @- "http://localhost:8000/run?unit=kgf"'],
                    stdin=inp,stdout=out,check=True)
            part.rename(result)
        poses={}; rows={}
        with result.open() as f:
            for r in csv.DictReader(f):
                t=float(r['elapsed_s'])
                bodies = [r['body']] if 'body' in r else [key[:-3] for key in r if key.endswith('_qw') and r[key]]
                for body in bodies:
                    poses.setdefault(body, []).append(t)
                if 'arm_tip' in bodies and r[f'tendon_{upload}_load_kgf']:
                    rows[t]=float(r[f'tendon_{upload}_load_kgf'])
        t=np.array(list(rows)); y=np.array(list(rows.values()))
        cycles=[]
        for k in range(6):
            a=3+10*k
            def median(lo,hi):
                v=y[(t>=a+lo)&(t<a+hi)]
                return float(np.median(v)) if len(v) else None
            cycles.append(dict(cycle=k+1,start_s=a,peak_hold_kgf=median(4.4,5.0),
                               return_kgf=median(9.4,10.0)))
        info=dict(upload_channel=upload,native_motor_zero_based=motor,peak_kgf=peak,
                  preload_kgf=.1,cycles=cycles,pose_ranges_s={b:[min(ts),max(ts)] for b,ts in poses.items()})
        (folder/'summary.json').write_text(json.dumps(info,indent=2)+'\n')
        assert all(b in poses and max(poses[b])>65 for b in ('arm_base','arm_tip'))
        assert all(c['peak_hold_kgf'] is not None and c['return_kgf'] is not None and c['peak_hold_kgf']-c['return_kgf']>.35*(peak-.1) for c in cycles), info
        print('Verified',folder.name, [round(c['peak_hold_kgf'],2) for c in cycles],flush=True)
