"""Run the progress controller with base-relative mocap and the native force loop."""
import argparse
from collections import deque
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

from mpc_path import CAP, PERIOD, PRELOAD, RATE, HERE
from progress_circle import ProgressFeedback


def trial(rig, gain, shape="circle", laps=2, period=PERIOD, *, sequence=None, duration=None, feedback_cutoff=2.0, pose_timeout=.25):
    rig.track_shape = True
    rig.record_arm_bodies = True
    start = time.monotonic()
    while getattr(rig,'base_quat',None) is None or not rig.controller.ready():
        rig.spin(.025)
        if time.monotonic()-start > 4:
            raise RuntimeError('Missing starting pose or load')
    control = ProgressFeedback(gain, acquisition_mm=1., closure_mm=1., period=period)
    if shape != 'circle':
        from progress_shapes import ShapeFeedback
        control = ShapeFeedback(gain,shape)
    rig.log(dict(kind="protocol", period_s=period, laps=laps, shape=shape) if sequence is None
            else dict(kind="protocol", shape="calibration-sequence", duration_s=duration))
    reference = None
    cmd = target = np.full(6,PRELOAD)
    start = last = fresh = updated = time.monotonic()
    stamp = rig.stamp
    returning = None
    last_ready = start
    paused = False
    positions = deque()
    while True:
        rig.spin(.025)
        now = time.monotonic()
        elapsed, dt = now-start, now-last
        last = now
        if rig.stamp != stamp:
            stamp, fresh = rig.stamp, now
        if elapsed > max(600, (duration or 0) + 10):
            raise RuntimeError('Shape trial exceeded its time limit')
        if dt >= .20:
            raise RuntimeError(f'Control loop gap of {dt:.3f} s')
        if now-fresh > pose_timeout:
            raise RuntimeError(f'No new tracked tip pose for {now-fresh:.3f} s')
        if not rig.controller.ready():
            if now-last_ready > .35:
                raise RuntimeError('Persistent load feedback loss')
            if not paused:
                rig.log(dict(kind='load_pause', t=elapsed))
            paused = True
            rig.targets = np.full(6,None)
            rig.refresh_command()
            continue
        last_ready = now
        if paused:
            rig.log(dict(kind='load_recovered', t=elapsed))
            updated = now
            control.last_xyz = None
            target = cmd.copy()
            paused = False
        loads = np.array([r[0] for r in rig.controller.pid_status()])
        if loads.shape != (6,) or not np.isfinite(loads).all() or max(abs(loads)) >= min(feedback_cutoff, rig.limit):
            raise RuntimeError('Invalid or over-limit load')
        base = Rotation.from_quat(rig.base_quat)
        xyz = base.apply(rig.pose[:3])
        if not positions or fresh > positions[-1][0]:
            positions.append((fresh, xyz[:2].copy()))
        while len(positions)>1 and positions[1][0] <= fresh-1:
            positions.popleft()
        if returning is not None:
            target = np.full(6,PRELOAD)
        elif now-updated >= .1 and fresh > updated:
            control.gain = base.apply(gain.T).T
            # One-second forecast fitted on the first tracked hardware circle.
            pending_xy = 1.70*(control.gain[:2] @ (cmd-loads))
            if fresh-positions[0][0] >= .9:
                pending_xy += .17*(xyz[:2]-positions[0][1])
            if sequence is None:
                target = control.update(xyz,cmd,now-updated,pending_xy=pending_xy)
            else:
                target, reference = sequence.update(elapsed, xyz, cmd, now-updated, control.gain, pending_xy)
            updated = now
            if control.laps == laps:
                returning = now
                target = np.full(6,PRELOAD)
        cmd = cmd+np.clip(target-cmd,-RATE*dt,RATE*dt)
        rig.targets = cmd
        rig.refresh_command()
        rig.log(dict(kind='sample',t=elapsed,stamp=stamp,world_xyz_mm=xyz.tolist(),
                     sequence_phase=sequence.phase if sequence else None, reference_xyz_mm=reference,
                     reference_xy=control.reference_xy.tolist() if shape != 'circle' else None,
                     phase=control.phase,acquired=control.acquired,laps=control.laps,command=cmd.tolist(),load=loads.tolist()))
        if (sequence is not None and elapsed >= duration) or (returning is not None and now-returning > 4):
            rig.log(dict(kind='complete',t=elapsed))
            return


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gain',type=Path,required=True)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--shape',choices=('circle','infinity','pentagram','star-outline','pi-outline'),default='circle')
    parser.add_argument('--laps',type=int,choices=(1,2,3),default=2)
    parser.add_argument("--period", type=float, default=PERIOD)
    args=parser.parse_args()
    if not np.isfinite(args.period) or args.period <= 0 or (args.shape != "circle" and args.period != PERIOD):
        parser.error("Use a positive finite period for circle trials")
    gain=np.load(args.gain,allow_pickle=False)
    if gain.shape != (3,6) or not np.isfinite(gain).all():
        parser.error('Expected a finite 3 by 6 base-frame gain matrix')
    repo=HERE.parents[2]
    sys.path.insert(0,str(repo/'research/reactive-compliance/support'))
    from homing import run_on_hardware
    args.data.mkdir(exist_ok=True,parents=True)
    run_on_hardware(lambda rig: trial(rig,gain,args.shape,args.laps,args.period), actions=np.full((1,6),CAP-PRELOAD),
                    mode=f'progress-{args.shape}-predictive',data=args.data,config=repo/'pins.json',seed=0,force_cap=2.05)
