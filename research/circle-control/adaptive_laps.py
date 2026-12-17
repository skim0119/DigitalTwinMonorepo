"""Phase-linked relief for the damped physical circle. No motor API on import."""

import argparse
from pathlib import Path
import sys
import time
import numpy as np
from loihi_reflex import LoihiReflex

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
            if len(stamps) >= 5 and len(set(body_frames)) >= 5:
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
            repeat=1 if kind == "clear" else 3,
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
        log(dict(kind="preload_checked", loads=loads.tolist()))

    body_frames = []
    original = rig.log

    def monitor(row):
        if row["kind"] == "arm_poses" and len(body_frames) < 100:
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
        track(rig, gain, kalman=True, run_trial=checked)
    finally:
        rig.log = original


def synthetic(link):
    """Exercise the real asynchronous path without importing the motor stack."""
    net = Adaptive(link)
    start = time.monotonic()
    rows = []
    for i in range(200):
        delay = start + i * 0.05 - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        cmd = np.full(6, 0.4)
        load = cmd.copy()
        if 20 <= i < 28 or 160 <= i < 168:
            load[:3] += 0.18
        rows.append(net.step(time.monotonic(), load, cmd, None, None))
        if net.fault:
            raise RuntimeError(net.fault)
    fresh = sum(r["status"] == "accepted" for r in rows)
    events = sum(r["event"] for r in rows)
    print("Fresh updates", fresh, "of", len(rows), "events", events)
    if fresh < 0.9 * len(rows) or events != 2:
        raise RuntimeError("Loihi preflight failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true")
    group.add_argument("--live", choices=["clear", "fixed", "adaptive"])
    args = parser.parse_args()
    from loihi_reflex import open_link

    if args.check:
        synthetic(open_link())
        sys.exit(0)
    root = Path(__file__).resolve().parents[2]
    gain = np.load(
        Path(__file__).with_name("progress-base-gain.npy"), allow_pickle=False
    )
    if (
        gain.shape != (3, 6)
        or not np.isfinite(gain).all()
        or min(np.linalg.norm(gain[:2], axis=0)) <= 0
    ):
        raise ValueError("Invalid physical calibration")
    sys.path.insert(0, str(root / "research/viscoelastic-balancing"))
    from homing import run_on_hardware

    net = Adaptive(open_link(), learning=args.live == "adaptive")
    run_on_hardware(
        lambda rig: run(rig, gain, net, args.live),
        actions=np.full((1, 6), 0.95 - PRELOAD),
        mode="adaptive-loihi-" + args.live,
        data=Path.home() / "marker-pilot",
        config=root / "pins.json",
        seed=0,
        force_cap=2.05,
    )
