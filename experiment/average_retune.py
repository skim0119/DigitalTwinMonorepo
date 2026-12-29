"""Phase-align retune repetitions and build mask-aware base-relative replays."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from experiment.calibration import program

HZ = 30
REDUCED = .25
XYZ = ('x_m', 'y_m', 'z_m')
QUAT = ('qx', 'qy', 'qz', 'qw')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ranges(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return edges.reshape(-1, 2)


def intervals(stamps, weight):
    windows = []
    for value, action in [(0, 'exclude'), (REDUCED, 'downweight')]:
        for i, j in ranges(weight == value):
            windows.append(dict(start_ns=int(stamps[i]), end_inclusive_ns=int(stamps[j-1]),
                                action=action))
    return sorted(windows, key=lambda w: w['start_ns'])


def degrees(a, b):
    return np.degrees(2 * np.arccos(np.clip(abs((a*b).sum(axis=-1)), 0, 1)))


def quality(t, p, q):
    """Operate on distinct frame stamps. Do not count stale body streams."""
    pw = np.isfinite(p).all(1).astype(float)
    qw = (np.isfinite(q).all(1) & (abs(np.linalg.norm(q, axis=1)-1) < .02)).astype(float)
    same = np.all(p[1:] == p[:-1], axis=1) & np.all(q[1:] == q[:-1], axis=1)
    pw[1:][same] = 0
    qw[1:][same] = 0
    for weight in [pw, qw]:
        for i, j in ranges(weight == 0):
            weight[max(0, i-1):min(len(t), j+1)] = 0
    for i in np.flatnonzero(np.diff(t) > .12):
        pw[i:i+2] = qw[i:i+2] = 0
    dt = np.diff(t)
    for weight, jumps in [
        (pw, np.linalg.norm(np.diff(p, axis=0), axis=1) > .004),
        (qw, degrees(q[:-1], q[1:]) > 8),
    ]:
        for i in np.flatnonzero(jumps & (dt <= .030)):
            a, b = np.searchsorted(t, [t[i]-.15, t[i+1]+.15])
            weight[a:b] = np.minimum(weight[a:b], REDUCED)
        for i in np.flatnonzero(np.diff(weight == 0)):
            a, b = np.searchsorted(t, [t[i]-.05, t[i+1]+.05])
            weight[a:b] = np.minimum(weight[a:b], REDUCED)
    # Reject brief excursions only when the flanking poses agree.
    for half_width in (.035, .08, .15):
        a = np.searchsorted(t, t-half_width, side='right')-1
        b = np.searchsorted(t, t+half_width)
        valid = (a >= 0) & (b < len(t))
        a, b = a.clip(0), b.clip(max=len(t)-1)
        valid &= (t[b]-t[a]) < 2*half_width+.06
        for values, weight, distance, threshold in [
            (p, pw, lambda x,y: np.linalg.norm(x-y, axis=1), .006),
            (q, qw, degrees, 15),
        ]:
            spike = (valid & (distance(values[a], values[b]) < threshold/2)
                     & (distance(values[a], values) > threshold)
                     & (distance(values[b], values) > threshold))
            weight[spike] = 0
    return pw, qw


def phase_clock(t, phases, schedule):
    ends = np.r_[np.flatnonzero(phases[1:] != phases[:-1]), len(t)-1]
    if list(phases[ends]) != [name for name, _, _ in schedule]:
        raise ValueError('Missing or reordered protocol phases')
    nominal = np.cumsum([duration for _, duration, _ in schedule])
    if np.any(abs(np.diff(np.r_[0, t[ends]]) - np.diff(np.r_[0, nominal])) > .15):
        raise ValueError('Unexpected phase timing; inspect feedback pauses')
    return np.interp(t, np.r_[0, t[ends]], np.r_[0, nominal]), nominal


def load(path):
    meta = json.loads(path.with_suffix('.json').read_text())
    with path.open() as f:
        rows = list(csv.DictReader(f))
    if (meta['status'] != 'complete' or len(rows) != meta['rows']
            or digest(path) != meta['provenance'][path.name]):
        raise ValueError(f'Incomplete or changed recording {path}')

    def columns(fields):
        return np.array([[float(r[k]) if r[k] else np.nan for k in fields] for r in rows])

    t = np.array([float(r['elapsed_s']) for r in rows])
    stamps = np.array([int(r['mocap_stamp_ns']) for r in rows], dtype=np.int64)
    if np.any(np.diff(t) <= 0) or np.any(np.diff(stamps) < 0):
        raise ValueError('Invalid time order')
    fresh = np.r_[True, np.diff(stamps) > 0]
    stamps = stamps[fresh]
    times = (stamps - stamps[0])/1e9
    schedule = list(program(meta['controller'].removeprefix('retune-')))
    aligned, nominal = phase_clock(t, np.array([r['sequence_phase'] for r in rows]), schedule)
    grid = np.arange(nominal[-1]*HZ+1)/HZ
    names = np.array([r[0] for r in schedule])
    data = dict(elapsed_s=grid, mocap_stamp_ns=np.rint(grid*1e9).astype(np.int64),
                sequence_phase=names[np.searchsorted(nominal, grid)])
    for field in ('target', 'load'):
        keys = [f'motor_{i}_{field}_kgf' for i in range(6)]
        for k, v in zip(keys, columns(keys).T):
            if not np.isfinite(v).all():
                raise ValueError('Incomplete controller history')
            data[k] = np.interp(grid, aligned, v)

    samples = {}
    for name in ('base', 'l2', 'tip'):
        raw = columns([name+'_'+k for k in XYZ+QUAT])[fresh]
        p, q = raw[:, :3], raw[:, 3:]
        pw, qw = quality(times, p, q)
        q[~np.isfinite(q).all(1) | (np.linalg.norm(q, axis=1) < 1e-8)] = [0,0,0,1]
        r = Rotation.from_quat(q)
        if name == 'base':
            origin, inverse, base_pw, base_qw = p, r.inv(), pw, qw
            continue
        samples[name] = dict(p=inverse.apply(p-origin), q=(inverse*r).as_quat(),
                             pw=np.minimum.reduce([pw, base_pw, base_qw]),
                             qw=np.minimum(qw, base_qw))
    return dict(path=path, meta=meta, stamps=stamps, t=aligned[fresh], data=data,
                samples=samples, corrections=[])


def bins(v, weight, index, size):
    good = (weight > 0) & np.isfinite(v).all(1)
    idx, w = index[good], weight[good]
    total = np.bincount(idx, w, minlength=size)
    count = np.bincount(idx, minlength=size)
    sums = np.column_stack([np.bincount(idx, w*x, minlength=size) for x in v[good].T])
    return sums/np.maximum(total[:, None], 1e-20), total/np.maximum(count, 1)


def quaternion_mean(matrix):
    q = np.linalg.eigh(matrix.reshape(-1, 4, 4))[1][:, :, -1]
    signs = np.r_[1, np.where((q[1:]*q[:-1]).sum(axis=1) < 0, -1, 1)]
    return q*np.cumprod(signs)[:, None]


def prepare_masks(run):
    meta, stamps = run['meta'], run['stamps']
    meta['observation_masks'] = {
        name: {field: intervals(stamps, body[key]) for field, key in
               [('position', 'pw'), ('orientation', 'qw')]}
        for name, body in run['samples'].items()
    }
    meta['tip_orientation_correction'] = dict(
        applied_to_csv=False, intervals=run['corrections'])
    run['path'].with_suffix('.json').write_text(json.dumps(meta, indent=2, allow_nan=False)+'\n')


def average(runs, dest):
    """Count each recording at most once in a bin, then pool in the base frame."""
    data = runs[0]['data'].copy()
    size = len(data['elapsed_s'])
    for k in data:
        if k.startswith('motor_'):
            data[k] = np.mean([run['data'][k] for run in runs], axis=0)
    for k in XYZ+QUAT:
        data['base_'+k] = np.full(size, float(k == 'qw'))
    report = {}
    for name in ('l2', 'tip'):
        for field, key, labels in [('orientation','q',QUAT), ('position','p',XYZ)]:
            results = []
            for run in runs:
                idx = np.rint(run['t']*HZ).astype(int)
                sample = run['samples'][name]
                v = sample[key]
                if key == 'q':
                    v = (v[:, :, None]*v[:, None, :]).reshape(-1,16)
                results.append(bins(v, sample[key+'w'], idx, size))
            values, weights = (np.stack(x) for x in zip(*results))
            total = weights.sum(0)
            mean = (values*weights[:,:,None]).sum(0)/np.maximum(total[:,None], 1e-20)
            if key == 'q':
                mean = quaternion_mean(mean)
                err = np.stack([degrees(quaternion_mean(x), mean) for x in values])
            else:
                err = np.linalg.norm(values-mean, axis=2)*1000
            count = (weights > 0).sum(0)
            rms = np.sqrt((weights*err**2).sum(0)/np.maximum(total, 1e-20))
            # Large between-trial dispersion is ambiguous even with perfect tracking.
            limit = {'tip': {'q': 20, 'p': 12}, 'l2': {'q': 8, 'p': 5}}[name][key]
            support = total/len(runs)
            support[rms > limit] *= REDUCED
            support[rms > 3*limit] = 0
            mean[total == 0] = np.nan
            for k, x in zip(labels, mean.T):
                data[name+'_'+k] = x
            prefix = name+'_'+field
            data[prefix+'_support'] = support
            data[prefix+'_contributors'] = count
            rms[count < 2] = np.nan
            data[prefix+('_rms_deg' if key == 'q' else '_rms_mm')] = rms
            report[prefix] = dict(no_observation=int((count == 0).sum()),
                                  excluded=int((support == 0).sum()),
                                  reduced=int(((support > 0) & (support < 1)).sum()),
                                  median_rms=float(np.nanmedian(rms)),
                                  p95_rms=float(np.nanpercentile(rms, 95)))
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(data)
        for row in zip(*data.values()):
            writer.writerow(['' if isinstance(x, float) and not np.isfinite(x) else x for x in row])
    meta = dict(status='complete', rows=size, markers=['l2','tip'], tip_station_from_end=2,
                fitting_masks=dict(tip_position=dict(intervals=[]), tip_quaternion=[]),
                averaging=dict(hz=HZ, reduced_weight=REDUCED, quality=report,
                               sources=[dict(raw=r['meta']['source'], csv_sha256=digest(r['path']),
                                             json_sha256=digest(r['path'].with_suffix('.json')))
                                        for r in runs]), sha256=digest(dest))
    dest.with_suffix('.json').write_text(json.dumps(meta, indent=2, allow_nan=False)+'\n')
    print(dest, [(k, round(v['median_rms'],2),v['excluded']) for k,v in report.items()], flush=True)


def posture(run):
    l2, tip = [run['samples'][k] for k in ('l2','tip')]
    frame = Rotation.from_quat(l2['q']).inv()
    xyz = frame.apply(tip['p']-l2['p'])
    x = np.column_stack([xyz*1000, l2['p']*1000, 25*frame.as_matrix().reshape(-1,9)])
    q = (frame * Rotation.from_quat(tip['q'])).as_quat()
    weight = np.minimum.reduce([b[k] for b in (l2,tip) for k in ('pw','qw')])
    return x, q, weight


def audit(run, references):
    """Compare to independent matching postures. Never train against validation."""
    x, q, w = run['features']
    X, Q, W = [np.concatenate(z) for z in zip(*(o['features'] for o in references))]
    usable = (W == 1) & np.isfinite(X).all(1)
    tree = cKDTree(X[usable])
    valid = (w > 0) & np.isfinite(x).all(1)
    distance, idx = tree.query(x[valid], distance_upper_bound=5)
    close = distance < 5
    indices = np.flatnonzero(valid)[close]
    residual = degrees(q[indices], Q[usable][idx[close]])
    tip = run['samples']['tip']
    steps = degrees(tip['q'][1:], tip['q'][:-1])
    # Neither a large motion nor the sign of w is evidence of a tracking flip.
    # Refuse to silently export a suspected frame change without a fitted transform.
    if np.any(residual > 120) or np.any(steps > 90):
        raise ValueError(f"Inspect potential rigid-body frame change in {run['path']}")
    run['meta']['rotation_audit'] = dict(
        close_matches=len(indices), max_tip_step_deg=float(steps.max()),
        max_l2_step_deg=float(degrees(run['samples']['l2']['q'][1:],
                                      run['samples']['l2']['q'][:-1]).max()),
        matched_error_deg_p50_p95_max=np.percentile(residual, [50,95,100]).tolist()
        if len(indices) else None)
    # Suppress loss around ambiguous matches, retaining all measured loads.
    for at in indices[residual > 20]:
        a, b = np.searchsorted(run['t'], run['t'][at]+np.array([-.1,.1]))
        tip['qw'][a:b] = np.minimum(tip['qw'][a:b], REDUCED)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    groups = {}
    for i in range(1,7):
        relative = Path('validation' if i == 6 else '.') / f'run{i}.csv'
        paths = [args.root/relative] + sorted((args.root/'repeats').glob('round*/'+str(relative)))
        groups[relative] = [load(p) for p in paths]
    training = [r for name, trials in groups.items() if 'validation' not in name.parts for r in trials]
    for trials in groups.values():
        for run in trials:
            run['features'] = posture(run)
    for relative, trials in groups.items():
        for run in trials:
            audit(run, [other for other in training if other is not run])
            prepare_masks(run)
        # Rounds 1 and 2 predate the interrupted pair trial and release.
        # Round 3 began after release. Its first two protocols reconditioned the arm.
        start = 4 if relative.stem in ('run1', 'run2') else 3
        selected = [r for r in trials[1:] if int(r['path'].relative_to(
            args.root/'repeats').parts[0].removeprefix('round')) >= start]
        if len(selected) < 2:
            raise ValueError(f'Too few comparable repeats of {relative}')
        average(selected, args.root/'mean'/relative)


if __name__ == '__main__':
    main()
