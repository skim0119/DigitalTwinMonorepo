"""Run from the SpiRob checkout. Pass output directory and optional first/last trial."""
import argparse
import csv
import fcntl
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import rclpy
from motion_capture_tracking_interfaces.msg import NamedPoseArray
from rclpy.qos import qos_profile_sensor_data
from control_core import _open_trial_controller as open_controller

import homing as h

parser = argparse.ArgumentParser(description="Activate tendons and benchmark homing on SpiRob.")
parser.add_argument("output", type=Path, help="Directory for per-trial poses, loads, and results")
parser.add_argument("first", type=int, nargs="?", default=1)
parser.add_argument("last", type=int, nargs="?", default=8)
args = parser.parse_args()
if not 1 <= args.first <= args.last <= 16:
    parser.error("Choose a trial range between 1 and 16")
out = args.output
out.mkdir(exist_ok=True, parents=True)
rng = random.Random(817)
counts = [1, 2] * 4
rng.shuffle(counts)
plan = [{i: round(rng.uniform(1.1, 1.5), 2) for i in rng.sample(range(6), n)} for n in counts]
# Lower-half starts alternate QIII and QIV. Use the calibrated pull directions
# to select tendons, then qualify the actual start with paired mocap.
plan.extend([{3:1.22},{4:1.23},{3:1.18,5:1.32},{4:1.40,5:1.11},
             {3:1.10,5:1.45},{4:1.30,5:1.35},{3:1.42},{4:1.41}])
bodies = ("arm_base", "arm_L2", "arm_tip")
settings = json.loads(Path("pins.json").read_text())
force_limit, rate = (float(settings["max_force_kgf"]), float(settings["max_step_rate"]))
steps = settings["max_tightening_steps"]


def trial(index, node):
    poses = []
    controls = []
    phase = "activate"
    pose = None
    source = -1
    start = time.monotonic()
    def receive(msg):
        nonlocal pose, source
        stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        body = {v.name: v.pose for v in msg.poses}
        if stamp <= source or not all(name in body for name in bodies):
            return
        values = []
        for name in bodies:
            p, q = body[name].position, body[name].orientation
            values.extend([p.x,p.y,p.z,q.x,q.y,q.z,q.w])
            if not 0.98 < q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w < 1.02:
                return
        if not np.isfinite(values).all():
            return
        source = stamp
        now = time.monotonic()
        pose = now, h.relative_pose(msg, "z")
        poses.append([now-start, phase, stamp, *values])
    def poll(timeout):
        rclpy.spin_once(node, timeout_sec=timeout)
        return pose
    sub = node.create_subscription(NamedPoseArray, "/poses", receive, qos_profile_sensor_data)
    folder = out / f"run-{index:02d}"
    folder.mkdir()
    targets = np.full(6,h.PRELOAD)
    for motor, force in plan[index-1].items():
        targets[motor] = force
    info = dict(run=index, activation=plan[index-1])
    ctrl = open_controller(step_bounds=[(-steps, steps)] * 6, port_stream_gpio=int(os.getenv("SPIROB_MONITOR_PORT","5050")),
                           max_force=min(force_limit,2.75),max_rate=rate,max_tightening_steps=steps)
    try:
        cmd = np.full(6,h.PRELOAD)
        held = None
        last = None
        while True:
            poll(.04)
            now = time.monotonic()
            if now-start>30:
                raise RuntimeError("activation timeout")
            if not ctrl.ready() or pose is None or now-pose[0]>.20:
                held=None
                if last is not None:
                    ctrl.command([None]*6, command_timeout_s=.15)
                    if now-last>.5:
                        raise RuntimeError("activation feedback lost")
                continue
            loads=np.array([v[0] for v in ctrl.pid_status()])
            if not np.isfinite(loads).all() or max(abs(loads))>=2.25:
                raise RuntimeError("activation load limit")
            dt=.02 if last is None else min(now-last,.08)
            last=now
            cmd+=np.clip(targets-cmd,-h.RATE*dt,h.RATE*dt)
            ctrl.command(cmd.tolist(), command_timeout_s=.15)
            controls.append([now-start,phase,*cmd,*loads])
            x,y = pose[1][:2]
            in_quadrant = index <= 8 or (y < -5 and (x < -5 if index % 2 else x > 5)
                                          and np.hypot(x,y) > 20)
            if in_quadrant and all(1.0<=loads[m]<=1.5 and abs(loads[m]-f)<=.10 for m,f in plan[index-1].items()):
                if held is None: held=now
                if now-held>=.5: break
            else: held=None
        phase="home"
        begin=time.monotonic()
        info.update(home_start=begin-start, activation_loads=loads.tolist(), start_xy_mm=[x,y])
        def log(row):
            controls.append([begin-start+row[0],row[1],*row[7:]])
        status,_,_=h.home(ctrl,poll,log,20,begin+h.MAX_RUN_S,15)
        info.update(status=status,seconds=time.monotonic()-begin)
    except Exception as exc:
        info.update(status=str(exc),seconds=time.monotonic()-begin if phase=="home" else None)
    finally:
        ctrl.stop()
        node.destroy_subscription(sub)
        for name, header, data in [
            ("poses",["t","stage","source_ns",*[f"{b}_{k}" for b in bodies for k in ("x","y","z","qx","qy","qz","qw")]],poses),
            ("controls",["t","stage",*[f"{k}{i}" for k in ("cmd","load") for i in range(6)]],controls)]:
            with (folder/f"{name}.csv").open("w") as f:
                w=csv.writer(f); w.writerow(header); w.writerows(data)
        (folder/"result.json").write_text(json.dumps(info,indent=2))
        print(info,flush=True)
    return info

with (Path.home()/".spirob-experiment-hardware.lock").open("a") as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    rclpy.init()
    node=rclpy.create_node("homing_benchmark")
    try:
        for i in range(args.first, args.last+1):
            result=trial(i,node)
            if result["status"] not in ("homed","timeout","lost mocap feedback","lost force feedback","feedback gap"):
                raise SystemExit(1)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
