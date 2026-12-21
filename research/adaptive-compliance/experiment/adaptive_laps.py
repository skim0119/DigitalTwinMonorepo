"""Phase-linked relief for the damped physical circle. No motor API on import."""

import argparse
from collections import deque
import os
import io
import queue
import json
from pathlib import Path
import sys
import time
import numpy as np
from loihi_reflex import LoihiReflex, read_reply

TAU = 2 * np.pi
CAP_RELEASE = 0.018  # kgf per tendon, shared by reflex and phase memory
PRELOAD = 0.10


class Memory:
    """Learn local relief from a fresh board coincidence, never from mocap."""

    def __init__(self):
        self.w = np.zeros((120, 6), dtype=int)
        self.pending = np.zeros((120, 6))
        self.current = np.zeros(6)
        self.active = np.zeros(6)
        self.hit = -np.inf
        self.last = np.full(6, -100)
        self.rise_until = -np.inf
        self.phase_tick = -1
        self.commits = []

    def advance(self, events):
        for tick, j in events:
            if tick != self.phase_tick + 20 and not (
                self.phase_tick == -1 and tick == 0
            ):
                raise RuntimeError("CPG sequence gap")
            self.phase_tick = tick
            update = self.pending[j]
            if update.any():
                self.w[j] = np.clip(np.rint(0.98 * self.w[j] + update), 0, 120)
            else:
                self.w[j] //= 2
            update.fill(0)
            self.current = self.w[j] * CAP_RELEASE / 120
            self.commits.append([tick, j, self.w[j].tolist()])

    def observe(self, tick, stamp, phase, rise, cmd, bits):
        # Use the source time of the accepted response, not its arrival time.
        if rise >= 1.0:
            self.rise_until = stamp + 2.5
        self.last[np.asarray(bits, bool)] = tick
        trigger = bool(
            any(bits)
            and sum(tick - self.last < 2) >= 2
            and stamp <= self.rise_until
            and stamp - self.hit >= 6
        )
        if trigger:
            self.hit = stamp
            excess = np.maximum(cmd - PRELOAD, 0.0)
            self.active = excess / max(0.15, excess.max())
            # Only causally preceding CPG spikes, up to 2 s back at nominal pace.
            age = phase * 120 / TAU - np.arange(120)
            age = np.where(age < 0, age + 120, age)
            age = age % 120
            valid = (age <= 6) & (phase * 120 / TAU >= age)
            self.pending[valid] += 60 * np.exp(-age[valid, None] / 3) * self.active
        return trigger

    def request(self, now, cmd):
        t = now - self.hit
        pulse = max(0, min(1, t / 0.4, (4 - t) / 1.5))
        reactive = CAP_RELEASE * pulse * self.active
        return np.minimum(
            np.maximum(cmd - PRELOAD, 0), np.maximum(reactive, self.current)
        )


class Adaptive:
    def __init__(self, link, *, learning=True):
        self.learning = learning
        self.sensor = LoihiReflex(link)
        self.memory = Memory()
        self.source = None
        self.release = np.zeros(6)
        self.scale = 1.0
        self.clock = 0.0
        self.last = None
        self.fault = None
        self.accepted = None
        self.phase = 0.0

    def advance(self, now, xyz, loads, ring, cycles):
        # Fixed pacing law on every lap. Never exceed the 40 s reference speed.
        angle = np.arctan2(xyz[1], xyz[0]) + np.pi / 2
        lag = (self.phase - angle + np.pi) % TAU - np.pi
        pressure = np.clip((max(loads) - 0.72) / 0.18, 0.0, 1.0)
        drag = np.clip((np.degrees(lag) - 18) / 22, 0.0, 1.0)
        dt = 0 if self.last is None else now - self.last
        self.last = now
        self.scale += (-np.expm1(-dt / 0.35)) * (
            1 - 0.04 * max(pressure, drag) - self.scale
        )
        self.clock += self.scale * dt
        self.phase, events = ring.reference(self.clock, cycles=cycles + 1)
        if self.learning:
            self.memory.advance(events)
        return self.phase, events

    def step(self, now, loads, cmd, theta, gain):
        # The legacy host's event/release are discarded. Only chip bits are used.
        sensor = self.sensor
        pending = sensor.pending
        row = sensor.step(now, loads, cmd)
        m = self.memory
        event = False
        if self.accepted is None:
            self.accepted = now
        if row["status"] == "accepted":
            self.accepted = now
            _, index, sent, rise = pending
            phase, issued = self.source
            event = m.observe(index, sent, phase, rise, issued, row["sensory"])
            if not self.learning:
                m.pending.fill(0)
        row["event_phase_rad"] = phase if event else None
        if row["request"] is not None:
            self.source = (self.phase, cmd.copy())
        if sensor.disabled or now - self.accepted > 0.35:
            self.fault = "Loihi stream lost"
        desired = m.request(now, cmd) if now - self.accepted <= 0.1 else np.zeros(6)
        self.release += np.clip(desired - self.release, -0.003, 0.003)
        row.update(
            event=event,
            commits=m.commits,
            learned_kgf=m.current.tolist(),
            pace=self.scale,
            clock_s=self.clock,
            link_fault=self.fault,
        )
        m.commits = []
        return row


class TeachingLink:
    """Pipeline Pi-to-laptop messages. Only worker threads touch the pipes."""

    def __init__(self):
        from loihi_reflex import exchange
        import threading

        if exchange(-1, [0] * 6) != [-1, 0, [0] * 6]:
            raise RuntimeError("Teaching handshake failed")
        self.requests = queue.Queue(32)
        self.responses = queue.Queue(32)
        for work in (self.transmit, self.receive):
            threading.Thread(target=work, daemon=True).start()

    def transmit(self):
        while True:
            data = ("LOIHI " + json.dumps(self.requests.get()) + "\n").encode()
            if os.write(1, data) != len(data):
                return

    def receive(self):
        try:
            with io.open(0, "rb", closefd=False) as stream:
                while True:
                    self.responses.put(read_reply(stream))
        except EOFError:
            return
        finally:
            self.responses.put(None)


class Teacher(Adaptive):
    """Local immediate reflex. Only chip spikes teach future phase visits."""

    def __init__(self, link, *, learning=True):
        from timed_reflex import TimedReflex

        super().__init__(link, learning=learning)
        self.link = link
        self.local = TimedReflex(
            dual=True, amplitude=CAP_RELEASE, rise_N=1.0, memory_s=2.5
        )
        self.history = deque()
        self.sent = 0
        self.totals = deque(maxlen=11)

    def step(self, now, loads, cmd, theta, gain):
        copy = getattr(self, "predictor", None)
        prediction = copy.predict(self.phase,cmd) if copy else None
        row = self.local.step(now, loads, cmd, theta, gain,prediction)
        if copy:
            copy.update(cmd,np.array(row["residual_N"]))
            row["prediction_N"]=prediction.tolist()
        m = self.memory
        results = []
        while self.history:
            try:
                packet = self.link.responses.get_nowait()
            except queue.Empty:
                break
            i, stamp, phase, rise, issued = self.history.popleft()
            if (
                not isinstance(packet, list)
                or len(packet) != 3
                or packet[:2] != [i, i + 1]
                or not isinstance(packet[2], list)
                or len(packet[2]) != 6
                or any(type(z) is not int or z not in (0, 1) for z in packet[2])
                or not 0 <= now - stamp <= 1.5
            ):
                self.fault = "Invalid Loihi teaching stream"
                break
            bits = packet[2]
            event = m.observe(i, stamp, phase, rise, issued, bits)
            if not self.learning:
                m.pending.fill(0)
            results.append(
                dict(source=i, age_s=now - stamp, bits=bits, event=event, phase=phase)
            )
        if self.history and now - self.history[0][1] > 1.5:
            self.fault = "Loihi teacher stalled"
        self.totals.append(float(sum(loads) * 9.80665))
        self.history.append(
            (self.sent, now, self.phase, self.totals[-1] - self.totals[0], cmd.copy())
        )
        try:
            self.link.requests.put_nowait((self.sent, row["drive"]))
        except queue.Full:
            self.fault = "Loihi teaching backlog"
        self.sent += 1
        # Never call m.request here. Late chip spikes must not cause a pulse.
        desired = np.minimum(
            np.maximum(cmd - PRELOAD, 0), np.maximum(self.local.release, m.current)
        )
        self.release += np.clip(desired - self.release, -0.003, 0.003)
        row.update(
            teacher=results,
            request=self.sent - 1,
            status="teaching",
            commits=m.commits,
            event_phase_rad=self.phase if row["event"] else None,
            learned_kgf=m.current.tolist(),
            pace=self.scale,
            clock_s=self.clock,
            link_fault=self.fault,
        )
        m.commits = []
        return row


def run(rig, gain, net, kind):
    from paced import cycle
    from marker_circle import track
    from scipy.spatial.transform import Rotation

    # Require fresh body frames along with the filtered isolated tip before motion.
    def checked(rig, gain, laps):
        log = rig.log
        start = time.monotonic()
        stamps = set()
        while time.monotonic() - start < 4:
            rig.spin(0.025)
            if getattr(rig, "base_quat", None) is None or not rig.controller.ready():
                continue
            stamps.add(rig.stamp)
            if (
                len(stamps) >= 5
                and len(set(body_frames)) >= 5
                and abs(rig.stamp - body_frames[-1]) <= 100_000_000
            ):
                break
        else:
            raise RuntimeError("Preflight needs updating base, L1, L3, tip and loads")
        xyz = Rotation.from_quat(rig.base_quat).apply(rig.pose[:3])
        loads = np.array([r[0] for r in rig.controller.pid_status()])
        if not (
            -300 < xyz[2] < -205
            and np.linalg.norm(xyz[:2]) < 95
            and loads.shape == (6,)
            and np.isfinite(loads).all()
            and np.all(abs(loads - PRELOAD) < 0.065)
        ):
            raise RuntimeError("Starting tip or loads outside preflight window")
        log(
            dict(
                kind="adaptive_preflight",
                tip=xyz.tolist(),
                load=loads.tolist(),
                condition=kind,
            )
        )
        cycle(
            rig,
            gain,
            laps,
            enabled=kind != "clear",
            period55=40,
            dual=True,
            spiking_motion=True,
            repeat=getattr(net, "block", 1 if kind == "clear" else 3),
            adaptive=net,
        )
        loads = np.array([r[0] for r in rig.controller.pid_status()])
        if not (
            rig.controller.ready()
            and loads.shape == (6,)
            and np.all(abs(loads - PRELOAD) < 0.065)
            and np.isfinite(loads).all()
        ):
            raise RuntimeError("Verify final loads before release")
        if hasattr(net, "block") and net.learning:
            log(
                dict(
                    kind="phase_checkpoint",
                    state=net.memory.encode(),
                    updates=net.memory.updates,
                )
            )
        log(dict(kind="preload_checked", loads=loads.tolist()))

    body_frames = deque(maxlen=10)
    original = rig.log

    def monitor(row):
        if row["kind"] == "arm_poses":
            b = {q["name"]: q["position_m"] for q in row["bodies"]}
            if all(b.get(name) for name in ("arm_base", "arm_L1", "arm_L3")):
                pts = np.array([b[k] for k in ("arm_base", "arm_L1", "arm_L3")], float)
                dist = np.linalg.norm(pts[1:] - pts[0], axis=1)
                if (
                    np.isfinite(pts).all()
                    and (dist < 0.35).all()
                    and 0.005 < dist[0] < dist[1]
                    and dist[1] > 0.03
                ):
                    body_frames.append(row["stamp"])
        original(row)

    rig.log = monitor
    try:
        track(rig, gain, kalman=True, run_trial=checked, rigid_tip=getattr(net,"rigid_tip",False))
    finally:
        rig.log = original


def synthetic(link, teacher=False, predictor=None):
    """Exercise the real asynchronous path without importing the motor stack."""
    net = Teacher(link) if teacher else Adaptive(link)
    net.predictor=predictor
    start = time.monotonic()
    rows = []
    count = 2600 if teacher else 200
    pulses = (200, 1000, 1800) if teacher else (20, 160)
    for i in range(count):
        delay = start + i * 0.05 - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        cmd = np.full(6, 0.4)
        load = cmd.copy()
        if any(start_tick <= i < start_tick + 8 for start_tick in pulses):
            load[:3] += 0.18
        rows.append(net.step(time.monotonic(), load, cmd, None, None))
        if net.fault:
            raise RuntimeError(net.fault)
    fresh = sum(r["status"] == "accepted" for r in rows)
    events = sum(r["event"] for r in rows)
    if teacher:
        replies = [q for r in rows for q in r["teacher"]]
        # Finish outstanding probes before closing SSH. Do not generate new ticks.
        while net.history:
            index, sent, phase, rise, issued = net.history.popleft()
            packet = link.responses.get(timeout=1.5)
            age = time.monotonic() - sent
            if (
                age > 1.5
                or not packet
                or packet[:2] != [index, index + 1]
                or packet[2] != rows[index]["sensory"]
            ):
                raise RuntimeError("Incomplete Loihi teaching probe")
            event = net.memory.observe(index, sent, phase, rise, issued, packet[2])
            replies.append(dict(source=index, age_s=age, bits=packet[2], event=event))
        matched = sum(q["bits"] == rows[q["source"]]["sensory"] for q in replies)
        print(
            "Loihi teaching replies",
            len(replies),
            "matches",
            matched,
            "max age",
            max((q["age_s"] for q in replies), default=0),
        )
        if (
            matched != len(replies)
            or matched != count
            or events != len(pulses)
            or sum(r["event"] for r in replies) != len(pulses)
        ):
            raise RuntimeError("Teacher check failed")
        return
    print("Fresh updates", fresh, "of", len(rows), "events", events)
    if fresh < 0.9 * len(rows) or events != 2:
        raise RuntimeError("Loihi preflight failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true")
    group.add_argument("--live", choices=["clear", "fixed", "adaptive"])
    parser.add_argument("--teacher", action="store_true")
    parser.add_argument("--block", type=int, choices=[2, 3])
    parser.add_argument("--state", default="zero")
    parser.add_argument("--copy",action="store_true")
    parser.add_argument("--rigid-tip", action="store_true")
    args = parser.parse_args()
    model=None
    if args.copy:
        if not args.teacher:
            parser.error("Requires teacher")
        from motor_copy import predictor
        model=predictor()
    if args.block and (not args.teacher or args.live not in ("clear", "adaptive")):
        parser.error("Physical series requires teaching and clear or adaptive mode")
    from loihi_reflex import open_link

    if args.check:
        synthetic(TeachingLink() if args.teacher else open_link(), args.teacher, model)
        sys.exit(0)
    root = Path(__file__).resolve().parents[3]
    gain = np.load(
        (Path(__file__).resolve().parents[3] / "data/adaptive-compliance/models").joinpath("progress-base-gain.npy"), allow_pickle=False
    )
    if (
        gain.shape != (3, 6)
        or not np.isfinite(gain).all()
        or min(np.linalg.norm(gain[:2], axis=0)) <= 0
    ):
        raise ValueError("Invalid physical calibration")
    sys.path.insert(0, str(root / "research/adaptive-compliance/support"))
    from homing import run_on_hardware
    from spiking_motion import Ring

    # Warm-up can exceed the tracking deadline. Finish before opening the rig.
    ring = Ring(40)

    net = (
        Teacher(TeachingLink(), learning=args.live == "adaptive")
        if args.teacher
        else Adaptive(open_link(), learning=args.live == "adaptive")
    )
    if args.block:
        from phase_memory import PhaseMemory

        net.block = args.block
        if net.learning:
            net.memory = PhaseMemory(args.block, args.state)
    net.predictor=model
    net.rigid_tip = args.rigid_tip
    net.prepared_ring = ring
    run_on_hardware(
        lambda rig: run(rig, gain, net, args.live),
        actions=np.full((1, 6), 0.95 - PRELOAD),
        mode="adaptive-loihi-" + ("teacher-" if args.teacher else "") + args.live,
        data=Path.home() / "spirob_py_code/data/staging" / "marker-pilot",
        config=root / "pins.json",
        seed=0,
        force_cap=2.05,
    )
