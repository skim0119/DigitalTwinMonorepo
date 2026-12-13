"""Convert retune JSONL into the 56-column arm-v2 format without pose interpolation."""
import csv
import hashlib
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np

BODIES = ('base', 'l2', 'tip', 'l1', 'l3')
HEADER = ['elapsed_s', 'mocap_stamp_ns', 'acquired', 'completed_laps', 'reference_phase_rad']
HEADER += [f'motor_{i}_{field}_kgf' for field in ('target', 'load') for i in range(6)]
HEADER += [f'{name}_{field}' for name in BODIES
           for field in ('x_m', 'y_m', 'z_m', 'qx', 'qy', 'qz', 'qw')]
HEADER += ['sequence_phase'] + [f'reference_world_{axis}_mm' for axis in 'xyz']


def rotation_masks(stamps, quaternions):
    """Flag rapid orientation jumps on fresh frames, preserving raw poses."""
    q = quaternions / np.linalg.norm(quaternions, axis=1, keepdims=True)
    dots = np.abs((q[1:] * q[:-1]).sum(axis=1))
    jumps = (dots < np.cos(np.radians(4))) & (np.diff(stamps) <= 30_000_000)
    windows = []
    for i in np.flatnonzero(jumps):
        start = int(stamps[i]) - 150_000_000
        end = int(stamps[i+1]) + 150_000_000
        if windows and start <= windows[-1]['end_exclusive_ns']:
            windows[-1]['end_exclusive_ns'] = end
        else:
            windows.append(dict(start_ns=start, end_exclusive_ns=end, action='downweight'))
    return windows


def export(source, dest):
    frames, samples, events = {}, [], []
    for line in source.open():
        r = json.loads(line)
        if r['kind'] == 'arm_poses':
            frames[r['stamp']] = {b['name'][4:].lower(): b['position_m'] + b['quaternion_xyzw']
                                  for b in r['bodies']}
        elif r['kind'] == 'sample':
            samples.append(r)
        else:
            events.append(r)
    if events[-1]['kind'] != 'complete':
        raise ValueError(f'Incomplete: {source}')
    t = np.array([r['t'] for r in samples])
    stamps = np.array([r['stamp'] for r in samples], dtype=np.int64)
    load = np.array([r['load'] for r in samples])
    cmd = np.array([r['command'] for r in samples])
    if (np.any(np.diff(t) <= 0) or np.any(np.diff(stamps) < 0)
            or not np.isfinite(load).all() or np.max(abs(load)) >= 3
            or (cmd > .100001).sum(axis=1).max() > 2):
        raise ValueError('Invalid trace')
    quality = {}
    masks = dict(tip_position=dict(intervals=[]))
    unique = np.unique(stamps)
    for name in BODIES[:3]:
        a = np.array([frames[s].get(name, [None]*7) for s in unique], float)
        valid = np.isfinite(a).all(axis=1)
        p, q = a[valid, :3], a[valid, 3:]
        if name != 'base':
            updates = np.r_[True, np.any(np.diff(a[valid], axis=0) != 0, axis=1)]
            masks[name+'_quaternion'] = rotation_masks(unique[valid][updates], q[updates])
        step = np.linalg.norm(np.diff(p, axis=0), axis=1)*1000
        angle = 2*np.degrees(np.arccos(np.minimum(1, abs((q[1:]*q[:-1]).sum(axis=1)))))
        quality[name] = dict(coverage=valid.mean(), max_step_mm=step.max(),
                             max_step_deg=angle.max(), span_mm=(np.ptp(p, axis=0)*1000).tolist())
    session = events[0]
    start = datetime.strptime(source.stem.split('-')[-1], '%Y%m%dT%H%M%S.%fZ')
    meta = dict(started_at_utc=start.replace(tzinfo=timezone.utc).isoformat(),
                controller=session['mode'], preload_kgf=session['baseline_kgf'],
                measured_force_limit_kgf=session['force_limit_kgf'],
                stop_reason=None, status='complete', rows=len(t), source=source.name, events=events,
                markers=['l2', 'tip'], tip_station_from_end=2, pose_quality=quality,
                duration_s=t[-1], unique_frames=len(unique), max_gap_s=np.diff(t).max(),
                peak_kgf=load.max(axis=0).tolist(), tracking_rmse_kgf=np.sqrt(((load-cmd)**2).mean(0)).tolist(),
                fitting_masks=masks)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open('x', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(HEADER)
        for r in samples:
            pose = frames[r['stamp']]
            writer.writerow([r['t'], r['stamp'], 0, 0, 0, *r['command'], *r['load'],
                             *(x for name in BODIES for x in pose.get(name, [None]*7)),
                             r['sequence_phase'], '', '', ''])
    meta['provenance'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in (source, dest)}
    dest.with_suffix('.json').write_text(json.dumps(meta, indent=2, allow_nan=False)+'\n')
    print(source.name, len(t), load.max(0).round(3), 'gap', round(meta['max_gap_s'], 3))
    for name, stats in quality.items():
        print(name, *(round(stats[key], 3) for key in ('coverage','max_step_mm','max_step_deg')))


if __name__ == '__main__':
    export(Path(sys.argv[1]), Path(sys.argv[2]))
