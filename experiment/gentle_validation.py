"""Small single and paired pulls with live distal marker limits."""
import argparse
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

from experiment.retune import ROOT, ORDER, trial


def sequence(kind, peak):
    base = np.full(6, .1)
    def target(i):
        x = base.copy()
        x[i] = peak
        return x
    yield 'initial', 18, base
    if kind == 'opposed':
        # Opposite points in the routing order. Hold the same differential
        # pull with and without additional common tension on the two tendons.
        extra = (peak - .1) / 2
        for j, (a, b) in enumerate(zip(ORDER[:3], ORDER[3:])):
            for k in (0, 1) if j != 1 else (1, 0):
                center = base.copy()
                center[[a, b]] += k * extra
                for i, channel in enumerate((None, a, None, b, None)):
                    x = center.copy()
                    if channel is not None:
                        x[channel] += extra
                    yield f'change_{j}_{k}_{i}', 1.8, x
                    yield f'hold_{j}_{k}_{i}', 1.8, x
                yield f'unload_{j}_{k}', 2, base
                yield f'rest_{j}_{k}', 5, base
    if kind == 'cycles':
        # Nested minor loops from different peak tensions with full unloads.
        for i in ORDER[::-1]:
            for j, scale in enumerate((.4, .7, 1., .7, .4)):
                x = base + scale * (target(i) - base)
                yield f'up_{i}_{j}', 1.4, x
                yield f'down_{i}_{j}', 2.8, base
            yield f'rest_{i}', 6, base
    if kind == 'stair':
        # Approach the same intermediate load from below and above, then
        # reload without fully releasing. Test each tendon independently.
        for i in ORDER:
            mid = base + .5 * (target(i) - base)
            for label, duration, endpoint in [
                ('lower', 2, mid), ('lower_hold', 2, mid),
                ('upper', 2, target(i)), ('upper_hold', 3, target(i)),
                ('reverse', 2, mid), ('reverse_hold', 2, mid),
                ('reload', 1.5, target(i)), ('unload', 3, base),
                ('rest', 6, base),
            ]:
                yield f'{label}_{i}', duration, endpoint
    if kind == 'rates':
        # Two identical paths with different ramp times. Reverse the speed
        # order on the second path to reduce confounding with conditioning.
        for j, (a, b) in enumerate([(2, 0), (4, 5)]):
            for k, ramp in enumerate([(1.3, 4.), (4., 1.3)][j]):
                pair = base + .35 * (target(a) + target(b) - 2 * base)
                for label, duration, endpoint in [
                    ('rise', ramp, target(a)), ('cross', ramp, pair),
                    ('transfer', ramp, target(b)), ('hold', 3, target(b)),
                    ('return', 3, base), ('rest', 10, base),
                ]:
                    yield f'{label}_{j}_{k}', duration, endpoint
    if kind == 'probe':
        for i in ORDER:
            yield f'rise_{i}', 2, target(i)
            yield f'top_{i}', 2, target(i)
            yield f'fall_{i}', 2, base
            yield f'rest_{i}', 4, base
    if kind == 'orbit':
        for k, order in enumerate([ORDER, ORDER[::-1]]):
            for j,i in enumerate(order):
                yield f'transfer_{k}_{i}', 4 if k == 0 else 2.5, target(i)
                x = base.copy()
                x[[i,order[(j+1)%6]]] = .1 + (.3 if j%2 else .45)*(peak-.1)
                yield f'pair_{k}_{i}', 3 if k == 0 else 2, x
            yield f'release_{k}', 3, base
            yield f'recover_{k}', 12, base
    if kind == 'memory':
        for k in range(2):
            yield f'ramp_{k}', 4, target(1)
            yield f'hold_{k}', 36, target(1)
            yield f'unload_{k}', 4, base
            yield f'recover_{k}', 45, base
        for k in range(3):
            yield f'cycle_up_{k}', 3, target(3)
            yield f'cycle_down_{k}', 3, base
            yield f'cycle_rest_{k}', 3, base
    yield 'final', 45 if kind == 'memory' else 15, base


class Guard:
    def __init__(self):
        self.initial = None
        self.last = None
        self.updated = None

    def observe(self, record):
        bodies = {b['name']: b for b in record['bodies']}
        if not {'arm_base','arm_L3','arm_tip'} <= bodies.keys():
            return
        base, l3, tip = [bodies[k] for k in ('arm_base','arm_L3','arm_tip')]
        a = np.array([b['position_m'] + b['quaternion_xyzw'] for b in (base,l3,tip)], float)
        if not np.isfinite(a).all() or (abs(np.linalg.norm(a[:,3:],axis=1)-1) > .02).any():
            return
        if self.last is not None and any(np.array_equal(u,v) for u,v in zip(a,self.last)):
            return
        self.last = a
        self.updated = time.monotonic()
        rb, rl, rt = Rotation.from_quat(a[:,3:])
        rel = rl.inv()*rt
        xyz = rb.inv().apply(a[2,:3]-a[0,:3])*1000
        gap = np.linalg.norm(a[2,:3]-a[1,:3])*1000
        if self.initial is None:
            self.initial = xyz, rel, gap
        origin, frame, span = self.initial
        angle = np.degrees((frame.inv()*rel).magnitude())
        travel = np.linalg.norm(xyz-origin)
        if gap < max(81.,span-4.) or angle > 26 or travel > 38 or np.linalg.norm(xyz[:2]) > 48:
            raise RuntimeError(f'Distal guard: spacing {gap:.2f} mm, angle {angle:.2f} deg, travel {travel:.1f} mm')


def collect(rig, steps):
    guard = Guard()
    log, spin = rig.log, rig.spin
    def observe(r):
        log(r)
        if r['kind'] == 'arm_poses':
            guard.observe(r)
    def guarded_spin(dt):
        spin(dt)
        if guard.updated is not None and time.monotonic()-guard.updated > .24:
            raise RuntimeError('Stale distal markers')
    rig.log = observe
    rig.spin = guarded_spin
    start = time.monotonic()
    while guard.initial is None:
        guarded_spin(.02)
        if time.monotonic()-start > 5:
            raise RuntimeError('Missing starting markers')
    log(dict(kind='schedule', steps=[(n,d,x.tolist()) for n,d,x in steps]))
    trial(rig, 'gentle', sequence=steps)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind', choices=['probe','orbit','memory','stair','rates','opposed','cycles'])
    parser.add_argument('peak', type=float)
    args = parser.parse_args()
    if not .15 <= args.peak <= .55:
        parser.error('Peak must be 0.15 to 0.55 kgf')
    if args.kind in ('stair', 'rates', 'opposed', 'cycles') and args.peak > .36:
        parser.error('Reversal and rate tests are limited to 0.36 kgf')
    steps = list(sequence(args.kind, args.peak))
    sys.path.insert(0, str(ROOT/'research/viscoelastic-balancing'))
    from homing import run_on_hardware
    data = Path.home()/'gentle-validation'
    data.mkdir(exist_ok=True)
    run_on_hardware(lambda rig: collect(rig, steps),
                    actions=np.stack([x for _,_,x in steps])-.1,
                    mode='gentle-'+args.kind, data=data, config=ROOT/'pins.json',
                    seed=0, force_cap=.75)
