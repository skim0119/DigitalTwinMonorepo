"""Collect and use baseline-to-baseline SE(3) probe responses."""
import argparse
import fcntl
import json
import os
import time
from contextlib import ExitStack
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from probe_model import ProbeModel, pose_errors, relative, train

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
BASE = np.full(6, 0.1)
INCREMENT_KGF_S = 0.5
DECREMENT_KGF_S = 0.1
MEMORY_SECONDS = (1.0, 8.0)
HOLD_S = 0.6
COMMAND_TTL_S = 0.15
POSE_MAX_AGE_S = 0.25


def tip_in_base(message):
    bodies = {b.name: b.pose for b in message.poses}
    if not {'arm_base', 'arm_tip'} <= bodies.keys():
        return None
    poses = []
    for name in ('arm_base', 'arm_tip'):
        p, q = bodies[name].position, bodies[name].orientation
        pose = np.array([1000*p.x, 1000*p.y, 1000*p.z, q.x, q.y, q.z, q.w])
        if not np.isfinite(pose).all() or np.linalg.norm(pose[3:]) < 1e-6:
            return None
        poses.append(pose)
    delta = relative(*poses)
    return np.r_[delta[:3], Rotation.from_rotvec(delta[3:]).as_quat()]


def sweep_actions(pair=None, all_pairs=False):
    if all_pairs:
        probes = [sweep_actions(indices) for indices in combinations(range(6), 2)]
        return np.unique(np.concatenate(probes), axis=0)
    if pair is not None:
        offsets = [(0, 0), (0.1, 0), (0, 0.1), (0.1, 0.1),
                   (0.1, -0.05), (-0.05, 0.1), (0.25, -0.05), (-0.05, 0.25)]
        actions = np.zeros((len(offsets), 6))
        actions[:, list(pair)] = offsets
        return actions
    actions = [np.zeros(6)]
    for i, partner in enumerate((5, 3, 4, 1, 2, 0)):
        for amplitude in (0.1, 0.25):
            action = np.zeros(6)
            action[i] = amplitude
            actions.append(action.copy())
            action[partner] = -0.05
            actions.append(action)
    return np.array(actions)


class Rig:
    def __init__(self, controller, spin, log, force_limit):
        self.controller, self.spin, self.log = controller, spin, log
        self.limit = force_limit
        self.stamp = self.pose = None
        self.memory = np.zeros((2, 6))
        self.last_pose = self.last_command = self.last = None
        self.targets = BASE.copy()
        self.cycle = 0

    def receive(self, msg):
        stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        pose = tip_in_base(msg)
        if pose is not None and (self.stamp is None or stamp > self.stamp):
            self.stamp, self.pose = stamp, pose

    def hold(self, end, phase, duration=HOLD_S, goal=None):
        if not np.isfinite(end).all() or min(end) < 0 or max(end) >= self.limit:
            raise ValueError("Probe target outside configured force limits")
        print(f"  {phase}: waiting for feedback and {duration:g} s at target", flush=True)
        begin = time.monotonic()
        next_report = begin + 3
        load_gap = None
        stable = None
        poses = []
        within_goal = False
        while time.monotonic() - begin < 30:
            previous = self.stamp
            self.spin(0.05)
            now = time.monotonic()
            fresh_pose = self.stamp != previous
            if fresh_pose:
                self.last_pose = now
            if self.last_command is not None and now - self.last_command >= COMMAND_TTL_S:
                raise RuntimeError(f"{phase}: command refresh gap {now-self.last_command:.3f} s")
            ready = self.controller.ready()
            if self.last is not None and now - self.last_pose >= POSE_MAX_AGE_S:
                raise RuntimeError(f"{phase}: no new valid arm_base/arm_tip pose for "
                                   f"{now-self.last_pose:.3f} s (load cells ready={ready})")
            report = now >= next_report
            if report:
                next_report = now + 3
                if not ready or not fresh_pose:
                    print(f"  {phase} {now-begin:.0f}s: new pose={fresh_pose}, "
                          f"load cells ready={ready}", flush=True)
            if not ready and self.last is not None:
                if load_gap is None:
                    load_gap = now
                    stable = None
                    poses.clear()
                    self.log(dict(kind="load_gap", phase=phase, cycle=self.cycle, t=now))
                if now - load_gap >= 1.0:
                    raise RuntimeError(f"{phase}: load-cell feedback unavailable for 1 s")
            if not ready or not fresh_pose:
                if self.last is not None:
                    # Native PID pauses stale channels and faults on persistent loss.
                    self.controller.command(self.targets.tolist(), True, COMMAND_TTL_S)
                    self.last_command = now
                continue
            if load_gap is not None:
                self.log(dict(kind="load_recovered", phase=phase, cycle=self.cycle,
                              t=now, gap_s=now-load_gap))
                load_gap = None
            if self.last is not None and now - self.last >= COMMAND_TTL_S:
                stable = None
                poses.clear()
            forces = np.array([item[0] for item in self.controller.pid_status()])
            if forces.shape != (6,) or not np.isfinite(forces).all():
                raise RuntimeError("Invalid force feedback")
            dt = min(0.05, now - self.last) if self.last is not None else 0
            elapsed = now - self.last if self.last is not None else 0
            self.last = now
            self.memory += (-np.expm1(-elapsed / np.array(MEMORY_SECONDS)))[:, None] * (
                forces - BASE - self.memory)
            self.targets += np.clip(end - self.targets, -DECREMENT_KGF_S*dt, INCREMENT_KGF_S*dt)
            self.controller.command(self.targets.tolist(), True, COMMAND_TTL_S)
            self.last_command = now
            self.log(dict(kind="sample", cycle=self.cycle, phase=phase, t=now,
                          stamp_ns=self.stamp, pose=self.pose.tolist(), target=self.targets.tolist(),
                          force=forces.tolist()))
            settled = np.allclose(self.targets, end, atol=1e-9, rtol=0) and max(abs(forces-end)) <= 0.02
            if report:
                worst = int(np.argmax(abs(forces - end)))
                print(f"  {phase} {now-begin:.0f}s: largest target error on m{worst}, "
                      f"measured {forces[worst]:.3f} / goal {end[worst]:.3f} kgf", flush=True)
            if not settled:
                stable = None
                poses.clear()
                continue
            if stable is None:
                stable, within_goal = now, True
            poses.append(self.pose)
            if goal is not None:
                mm, deg = pose_errors(self.pose, goal)
                within_goal &= mm <= 5 and deg <= 8
            if now - stable >= duration:
                samples = np.array(poses)
                mean = np.r_[samples[:, :3].mean(axis=0), Rotation.from_quat(samples[:, 3:]).mean().as_quat()]
                return mean, within_goal
        raise RuntimeError(f"Timed out waiting for {phase} feedback")

    def probe(self, start, action, block):
        memory = self.memory.ravel().copy()
        self.hold(BASE + action, "probe")
        end, _ = self.hold(BASE, "return")
        self.log(dict(kind="cycle", cycle=self.cycle, block=block, start=start.tolist(),
                      action=action.tolist(), memory=memory.tolist(), end=end.tolist(),
                      change=relative(start, end).tolist()))
        self.cycle += 1


def operate(rig, args, model, goal):
    if args.mode == "reference":
        pose, _ = rig.hold(BASE, "reference", duration=1.0)
        with args.reference.open('x') as stream:
            json.dump(dict(frame="arm_base/arm_tip", pose=pose.tolist()), stream)
        print("Saved home pose to", args.reference)
    elif args.mode == "sweep":
        rng = np.random.default_rng(args.seed)
        actions = sweep_actions(args.pair, args.all_pairs)
        for block in range(args.blocks):
            started = time.monotonic()
            for n, i in enumerate(rng.permutation(len(actions)), 1):
                offsets = " ".join(f"m{j}{v:+.2f}" for j, v in enumerate(actions[i]) if v)
                print(f"Block {block+1}/{args.blocks}, probe {n}/{len(actions)}: "
                      f"{offsets + ' kgf' if offsets else 'baseline only'}", flush=True)
                start, _ = rig.hold(BASE, "baseline")
                rig.probe(start, actions[i], block)
                elapsed = time.monotonic() - started
                if n < len(actions):
                    remaining = elapsed / n * (len(actions) - n)
                    print(f"  Recorded. Block elapsed {elapsed:.0f}s, "
                          f"about {remaining:.0f}s remaining", flush=True)
            print(f"Completed sweep block {block+1}/{args.blocks} in {elapsed:.1f}s", flush=True)
    else:
        for step in range(args.max_probes + 1):
            pose, reached = rig.hold(BASE, "verify", goal=goal)
            mm, deg = pose_errors(pose, goal)
            print(f"After {step} probes: {mm:.2f} mm, {deg:.2f} deg", flush=True)
            if reached:
                return
            if step == args.max_probes:
                raise RuntimeError("Probe budget exhausted before homing")
            action = model.choose(pose, rig.memory.ravel(), goal)
            if action is None:
                raise RuntimeError("No supported probe predicts improvement at this pose and load history")
            rig.probe(pose, action, 0)


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("reference", "sweep", "train", "predict"))
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--config", type=Path, default=HERE.parents[2] / "pins.json")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--all-pairs", action="store_true",
                           help="Sweep all 15 motor pairs in one 82-probe block.")
    selection.add_argument("--pair", nargs=2, type=int, choices=range(6), metavar=("A", "B"),
                        help="Sweep two motors with eight baseline, single and paired probes per block.")
    parser.add_argument("--blocks", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-probes", type=int, default=12)
    args = parser.parse_args(argv)
    if args.all_pairs and args.mode != "sweep":
        parser.error("--all-pairs requires sweep")
    if args.pair and (args.mode != "sweep" or args.pair[0] == args.pair[1]):
        parser.error("--pair requires sweep and two distinct motor numbers")
    if args.blocks < 1 or args.max_probes < 1:
        parser.error("blocks and max-probes must be positive")
    args.data.mkdir(parents=True, exist_ok=True)
    args.model = args.model or args.data / "probe_model.npz"
    args.reference = args.reference or args.data / "home.json"
    if args.mode == "train":
        train(args.data, args.model)
        return
    goal = model = None
    if args.mode == "predict":
        model = ProbeModel.load(args.model)
        reference = json.loads(args.reference.read_text())
        goal = np.asarray(reference["pose"], dtype=float)
        if (reference["frame"] != "arm_base/arm_tip" or goal.shape != (7,)
                or not np.isfinite(goal).all() or np.linalg.norm(goal[3:]) < 1e-6):
            parser.error("Invalid home reference")
    if args.mode == "reference" and args.reference.exists():
        parser.error("Reference already exists. Select another path with --reference.")
    import rclpy
    from control_core import open_controller, safety_limits
    from motion_capture_tracking_interfaces.msg import NamedPoseArray
    from rclpy.qos import QoSProfile, ReliabilityPolicy

    settings = json.loads(args.config.read_text())
    limit, rate = safety_limits(settings)
    steps = settings.get("max_tightening_steps", 3000)
    actions = model.actions if model is not None else sweep_actions(args.pair, args.all_pairs) if args.mode == "sweep" else np.zeros((1,6))
    peaks = BASE + actions
    if (not np.isfinite(peaks).all() or peaks.min() < 0 or max(BASE.max(), peaks.max()) >= limit
            or type(steps) is not int or steps <= 0):
        parser.error("Probe actions exceed configured hardware bounds")
    with ExitStack() as stack:
        lock = stack.enter_context((Path.home() / ".spirob-experiment-hardware.lock").open("a"))
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(
                "SpiRob hardware is busy. Identify the owner with "
                'lsof "$HOME/.spirob-experiment-hardware.lock". '
                "Retry after that process exits."
            ) from None
        rclpy.init()
        stack.callback(rclpy.try_shutdown)
        node = rclpy.create_node("spirob_probe")
        stack.callback(node.destroy_node)
        date = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        path = args.data / f"{args.mode}-{date}.jsonl"
        stream = stack.enter_context(path.open("x", buffering=1))
        def log(record):
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        log(dict(kind="session", version=1, frame="arm_base/arm_tip", pose_units="mm, quaternion xyzw",
                 baseline_kgf=BASE.tolist(), increment_kgf_s=INCREMENT_KGF_S,
                 decrement_kgf_s=DECREMENT_KGF_S, memory_seconds=MEMORY_SECONDS,
                 hold_s=HOLD_S, seed=args.seed, pair=args.pair, all_pairs=args.all_pairs, mode=args.mode))
        controller = open_controller(settings, [(-steps, steps)]*6,
                                     port=int(os.getenv("SPIROB_MONITOR_PORT", "5050")),
                                     max_force=limit, max_rate=rate, max_tightening_steps=steps)
        stack.callback(controller.stop)
        rig = Rig(controller, lambda dt: rclpy.spin_once(node, timeout_sec=dt), log, limit)
        node.create_subscription(NamedPoseArray, "/poses", rig.receive,
                                 QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
        print("Recording", path, flush=True)
        try:
            operate(rig, args, model, goal)
        except RuntimeError as error:
            log(dict(kind="abort", cycle=rig.cycle, reason=str(error), t=time.monotonic()))
            raise SystemExit(f"Stopped in cycle {rig.cycle}: {error}. Recording: {path}") from None
