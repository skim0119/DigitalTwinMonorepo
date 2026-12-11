"""Prepare one synchronized base-frame trajectory per independently started block."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('folder', type=Path)
parser.add_argument('output', type=Path, help='Directory for prepared blocks and cycle summaries')
args = parser.parse_args()
root = args.folder.resolve()
output = args.output.resolve()
output.mkdir(parents=True, exist_ok=True)
manifest=[]
for folder in sorted(root.glob('motor*')):
    info=json.loads((folder/'summary.json').read_text())
    frames={}
    with (folder/'result.csv').open() as stream:
        for row in csv.DictReader(stream):
            bodies = frames.setdefault((float(row['elapsed_s']), row['ros_stamp_ns']), {})
            if 'body' in row:
                bodies[row['body']] = row
            else:
                for body in ('arm_base', 'arm_L2', 'arm_tip'):
                    if row.get(f'{body}_qw'):
                        bodies[body] = {**{k: v for k, v in row.items() if k.startswith('tendon_')},
                                        **{k: row[f'{body}_{k}'] for k in ('x_m', 'y_m', 'z_m', 'qx', 'qy', 'qz', 'qw')}}
    samples=[]
    for (t,stamp),bodies in sorted(frames.items()):
        if not {'arm_base','arm_tip'}<=bodies.keys(): continue
        base=bodies['arm_base']
        if any(not base[f'tendon_{j}_load_kgf'] for j in range(1,7)): continue
        def xyz(row):
            return np.array([float(row[k]) for k in ('x_m','y_m','z_m')])
        inv=Rotation.from_quat([float(base[k]) for k in ('qx','qy','qz','qw')]).inv()
        relative=[inv.apply(xyz(bodies[b])-xyz(base))*1000 if b in bodies else np.full(3,np.nan)
                  for b in ('arm_L2','arm_tip')]
        loads=[float(base[f'tendon_{j}_load_kgf']) for j in (1,6,2,3,5,4)]
        samples.append([t,*loads,*relative[0],*relative[1]])
    a=np.array(samples)
    assert a[-1,0]>65 and np.isfinite(a[:,:7]).all() and np.isfinite(a[:,10:]).all()
    block_output = output / folder.name
    block_output.mkdir(exist_ok=True)
    np.savez_compressed(block_output/'fit_inputs.npz',elapsed_s=a[:,0],native_load_kgf=a[:,1:7],
                        L2_in_base_mm=a[:,7:10],tip_in_base_mm=a[:,10:13])
    for c in info['cycles']:
        manifest.append(dict(block=folder.name,**{k:info[k] for k in ('native_motor_zero_based','upload_channel','peak_kgf')},**c))
with (output/'cycles.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=manifest[0]);w.writeheader();w.writerows(manifest)
print('Prepared blocks',len(manifest)//6,'cycles',len(manifest))

# Use one measured bending direction per motor for both amplitudes.
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(2,3,figsize=(12,7),sharex=True,layout='constrained')
for motor,ax in enumerate(axes.flat):
    def trace(peak):
        a=np.load(next(output.glob(f'motor{motor}_*_{peak:g}kgf/fit_inputs.npz')))
        t=a['elapsed_s']; xy=a['tip_in_base_mm'][:,:2]
        return t,a['native_load_kgf'][:,motor],xy-np.median(xy[t<3],axis=0)
    t,y,xy=trace(1.5)
    direction=np.median(xy[(t>7.4)&(t<8)],axis=0)
    direction/=np.linalg.norm(direction)
    for peak in (.75,1.5):
        t,y,xy=trace(peak)
        mask=(t>=3)&(t<63)
        ax.plot(y[mask],(xy@direction)[mask],lw=.6,alpha=.8,label=f'{peak:g} kgf')
    ax.set_title(f'Native motor {motor}')
    ax.grid(alpha=.2)
axes[0,0].legend()
fig.supxlabel('Measured active motor load (kgf)')
fig.supylabel('Tip displacement along first high-load pull (mm)')
fig.savefig(output/'cycles.png',dpi=160)
