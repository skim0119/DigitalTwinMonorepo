"""Compare gated trials using measured summed tendon tension, not contact force."""
import sys, json, csv, math
from pathlib import Path
import numpy as np
from fit_temporal import root, TemporalGate


def block(path):
    times, loads, events, old, positions, applied = [], [], [], [], [], []
    last = np.full(6,-1000)
    sums = []
    prev = -1000
    until = -math.inf
    with path.open() as f:
        for line in f:
            z=json.loads(line)
            if z['kind']=='study':
                gate=TemporalGate(**z['temporal'])
                mode=z['condition'].split('-')[-1]
            if z['kind']!='sample' or not z['acquired'] or z['unloading']:
                continue
            times.append(z['t'])
            loads.append(sum(z['load'])*9.80665)
            applied.append(max(np.subtract(z['nominal'],z['command'])))
            positions.append(z['world_xyz_mm'][:2])
            n=z['neural']
            if not n:
                continue
            i=gate.tick
            spikes=n['sensory']
            hit=gate.step(spikes)
            assert i==n["gate_tick"] and hit==n["event"]
            assert gate.pre_reset==n['gate_voltage']
            phase=z['phase']*40/math.tau
            if n['event']:
                events.append((phase,z['t'],*positions[-1]))
            sums.append(loads[-1])
            if sums[-1]-sums[max(0,i-10)]>=1.0:
                until=z['t']+2.5
            last[np.asarray(spikes,bool)]=i
            if any(spikes) and sum(i-last<2)>=2 and z['t']<=until and i-prev>=120:
                old.append(phase)
                prev=i
    for phase,t,x,y in events:
        assert times[0]<=t-4 and times[-1]>=t+4
        def mean_load(start):
            return np.interp(start+(np.arange(400)+.5)/100,times,loads).mean()
        idx=(np.array(times)>=t)&(np.array(times)<t+4)
        yield dict(file=path.name,mode=mode,lap=int(phase//40)+1,phase_s=phase%40,
                   tip_x_mm=x,tip_y_mm=y,pre_N=mean_load(t-4),post_N=mean_load(t),
                   peak_command_delta_kgf=max(np.asarray(applied)[idx]),
                   old_rule_times_s=' '.join(f'{v%40:.3f}' for v in old if int(v//40)==int(phase//40)))


if __name__=='__main__':
    folder=Path(sys.argv[1])
    files=sorted({root/r['file'] for r in csv.DictReader((folder/'summary.csv').open())})
    rows=[r for f in files for r in block(f)]
    with (folder/'events.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for m in ['off','on']:
        group=[r for r in rows if r['mode']==m]
        for key in ['phase_s','pre_N','post_N','peak_command_delta_kgf']:
            v=np.array([r[key] for r in group])
            print(m,key,v.round(4),v.mean(),v.std(ddof=1))
