"""Native kgf calibration with measured loads and synchronized world poses."""
import argparse
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
ORDER = (1, 0, 2, 3, 5, 4)
RUNS = ('probe', 'levels', 'creep', 'cycles', 'pairs', 'validation')


def program(run):
    """Yield phase, duration and endpoint. Interpolate linearly from previous."""
    base = np.full(6, .1)
    yield 'initial', 12, base
    order = ORDER[::-1] if run in ('cycles', 'validation') else ORDER
    for k, i in enumerate(order):
        def point(value, other=.1):
            target = base.copy()
            target[i] = value
            target[order[(k+1) % 6]] = other
            return target

        if run == 'probe':
            steps = [(2, .45), (2, .45), (2, .1), (3, .1)]
        elif run == 'levels':
            steps = [(3, .8), (3, .8), (3, 1.5), (4, 1.5), (3, 2.4),
                     (4, 2.4), (5, 1.2), (4, 1.2), (5, .1), (8, .1)]
        elif run == 'creep':
            steps = [(6, 2.), (35, 2.), (6, .1), (35, .1)]
        elif run == 'cycles':
            steps = [(5, 2.5), (4, .6), (3, 1.9), (4, .1)] * 3
        elif run == 'pairs':
            steps = [(4, 1.6), (4, 1.1, 1.1), (4, .1, 1.6),
                     (6, 1.6), (4, .1), (6, .1)]
        elif run == 'validation':
            steps = [(5, 1.3), (3, .55), (5, 1.75, .7), (7, 1.75, .7),
                     (5, .1, 1.35), (3, .1), (10, .1)]
        else:
            raise ValueError(run)
        for n, (duration, *values) in enumerate(steps):
            yield f'{run}_m{i}_{n}', duration, point(*values)
    yield 'final', 20, base


def check_load(load, limit, previous, dt):
    if (load.shape != (6,) or not np.isfinite(load).all()
            or load.min() < -.15 or max(abs(load)) >= limit):
        raise RuntimeError(f'Invalid or excessive load in kgf: {load.tolist()}')
    if previous is not None and dt <= .04 and max(abs(load-previous)) > .35:
        raise RuntimeError(f'Abrupt load change in kgf: {previous.tolist()} to {load.tolist()}')


def trial(rig, run, *, sequence=None, acquisition=None):
    rig.record_arm_bodies = True
    started = time.monotonic()
    while rig.pose is None or not rig.controller.ready():
        rig.spin(.025)
        if time.monotonic() - started > 5:
            raise RuntimeError('No starting feedback')
    # Observe feedback without issuing commands before enabling a trial.
    previous = None
    last_check = stable = fresh = time.monotonic()
    stamp = rig.stamp
    while time.monotonic() - stable < 2:
        rig.spin(.025)
        now = time.monotonic()
        if stamp != rig.stamp:
            stamp, fresh = rig.stamp, now
        if now - started > 12:
            raise RuntimeError('Unstable starting feedback')
        if not rig.controller.ready() or now-fresh > .2:
            stable = now
            continue
        load = np.array([r[0] for r in rig.controller.pid_status()])
        check_load(load, rig.limit, previous, now-last_check)
        previous, last_check = load, now
    cmd = np.full(6, .1)
    start = last = fresh = ready = time.monotonic()
    stamp = rig.stamp
    paused = False
    for phase, duration, end in (program(run) if sequence is None else sequence):
        initial = cmd.copy()
        phase_start = last
        while True:
            rig.spin(.025)
            now = time.monotonic()
            if rig.stamp != stamp:
                stamp, fresh = rig.stamp, now
            stale = .25 if acquisition is None else acquisition.recording_timeout
            if now - fresh > stale or now - last >= .2:
                raise RuntimeError('Stale pose or control gap')
            if acquisition is not None and (
                acquisition.suspended or (now-acquisition.fresh > .045 and (end>initial).any())
            ):
                phase_start += now - last
            last = now
            if not rig.controller.ready():
                if now - ready > .35:
                    raise RuntimeError('Persistent feedback loss')
                if not paused:
                    rig.log(dict(kind='load_pause', t=now-start))
                paused = True
                rig.targets = np.full(6, None)
                rig.refresh_command()
                continue
            if paused:
                phase_start += now - ready
                rig.log(dict(kind='load_recovered', t=now-start))
                paused = False
            ready = now
            load = np.array([r[0] for r in rig.controller.pid_status()])
            check_load(load, rig.limit, previous, now-last_check)
            previous, last_check = load, now
            if acquisition is not None and acquisition.suspended:
                # Never issue a motor target on missing geometry. Continue recording loads.
                rig.targets = np.full(6, None)
                rig.refresh_command()
                rig.log(dict(kind='sample', t=now-start, stamp=stamp, sequence_phase=phase,
                             command=cmd.tolist(), load=load.tolist()))
                continue
            u = min(1., (now-phase_start)/duration)
            cmd = (1-u)*initial + u*end
            rig.targets = cmd
            rig.refresh_command()
            rig.log(dict(kind='sample', t=now-start, stamp=stamp, sequence_phase=phase,
                         command=cmd.tolist(), load=load.tolist()))
            if u == 1:
                break
    rig.log(dict(kind='complete', t=last-start))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', choices=RUNS)
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT/'research/plasticity-estimation/support'))
    from homing import run_on_hardware
    data = Path.home() / "spirob_py_code/data/staging" / 'retune-recordings'
    data.mkdir(parents=True, exist_ok=True)
    endpoints = np.stack([x for _, _, x in program(args.run)])
    run_on_hardware(lambda rig: trial(rig, args.run), actions=endpoints-.1,
                    mode='retune-'+args.run, data=data, config=ROOT/'pins.json', seed=0)
