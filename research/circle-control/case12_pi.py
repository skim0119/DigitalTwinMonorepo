"""Pi force loop for the workstation case-12 MPC. Requires an explicit hardware launch."""
import argparse
import json
from pathlib import Path
import select
import socket
import sys
import time

import numpy as np

from mpc_path import ACQUIRE, CAP, HERE, PERIOD, PRELOAD, RATE

PERIOD_S = 0.25
MAX_PLAN_AGE = 0.75
END = ACQUIRE + 2 * PERIOD


def trial(rig, sock):
    deadline = time.monotonic() + 4
    while rig.pose is None or not rig.controller.ready():
        rig.spin(.025)
        if time.monotonic() >= deadline:
            raise RuntimeError('Missing initial pose or load')

    start = last = fresh = time.monotonic()
    stamp = rig.stamp
    desired = command = np.full(6, PRELOAD)
    history = []
    pending = None
    valid_at = next_solve = 0.
    buffer = b''
    sock.settimeout(.02)
    while True:
        rig.spin(.025)
        now = time.monotonic()
        dt, t = now-last, now-start
        last = now
        if rig.stamp != stamp:
            stamp, fresh = rig.stamp, now
        if dt >= .20 or now-fresh > .35 or not rig.controller.ready():
            raise RuntimeError('Lost command timing, pose, or load feedback')
        load = np.array([r[0] for r in rig.controller.pid_status()])
        xyz = rig.pose[:3]
        if not np.isfinite(xyz).all() or not np.isfinite(load).all() or max(abs(load)) >= 2:
            raise RuntimeError('Invalid pose or tendon load')
        if t < END:
            if t-valid_at >= MAX_PLAN_AGE:
                raise RuntimeError('Planner feedback expired')
            history.append([t, *load])
            if select.select([sock], [], [], 0)[0]:
                chunk = sock.recv(4096)
                if not chunk:
                    raise RuntimeError('Planner disconnected')
                buffer += chunk
                if len(buffer) > 4096:
                    raise RuntimeError('Invalid planner reply size')
                if b'\n' in buffer:
                    line, buffer = buffer.split(b'\n', 1)
                    reply = json.loads(line)
                    target = np.asarray(reply['target'], dtype=float)
                    if (pending is None or reply['t'] != pending or t-pending >= MAX_PLAN_AGE
                            or target.shape != (6,) or not np.isfinite(target).all()
                            or min(target) < PRELOAD or max(target) > CAP):
                        raise RuntimeError('Invalid or stale planner target')
                    desired, valid_at, pending = target, pending, None
                    rig.log(dict(kind='plan', received_s=t, **reply))
            if pending is None and t >= next_solve:
                message = dict(t=t, xyz=xyz.tolist(), command=command.tolist(), history=history)
                sock.sendall(json.dumps(message, allow_nan=False).encode() + b'\n')
                history.clear()
                pending, next_solve = t, t+PERIOD_S
        else:
            desired = np.full(6, PRELOAD)
        command = command + np.clip(desired-command, -RATE*dt, RATE*dt)
        rig.targets = command
        rig.refresh_command()
        rig.log(dict(kind='sample', t=t, stamp=stamp, xyz=xyz.tolist(),
                     command=command.tolist(), load=load.tolist()))
        if t >= END+4:
            rig.log(dict(kind='complete', t=t))
            return


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    repo = HERE.parents[1]
    sys.path.insert(0, str(repo / 'research/viscoelastic-balancing'))
    from homing import run_on_hardware
    args.data.mkdir(parents=True, exist_ok=True)
    with socket.create_connection(('127.0.0.1', args.port), timeout=2) as sock:
        run_on_hardware(lambda rig: trial(rig, sock), actions=np.full((1, 6), CAP-PRELOAD),
                        mode='case12-mpc', data=args.data, config=repo/'pins.json',
                        seed=0, world_translation=True, force_cap=2.05)
