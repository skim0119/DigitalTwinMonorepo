"""One timed reference cycle, with optional live software LIF unloading."""

from collections import deque
from pathlib import Path
import sys
import time
import numpy as np
from scipy.spatial.transform import Rotation
from mpc_path import CAP, PRELOAD, RATE
from progress_circle import ProgressFeedback, HEIGHT

PERIOD = 40 * 50 / 35


class Reflex:
    def __init__(self):
        self.v = np.zeros(6)
        self.last = np.full(6, -100)
        self.tick = 0
        self.when = None
        self.ve = np.zeros((2, 12))
        self.vi = np.zeros((2, 4))
        self.adapt = np.zeros_like(self.ve)
        self.exc = np.zeros(2)
        self.inh = np.zeros(2)
        self.fac = self.supp = 0.0
        self.activity = np.zeros(6)
        self.release = np.zeros(6)
        self.output = 0.0

    def step(self, now, loads, cmd, theta, gain):
        dt = 0.05 if self.when is None else now - self.when
        if self.when is None or dt > 0.2:
            self.__init__()
            self.pred = loads.copy()
        else:
            self.pred += (-np.expm1(-dt / 0.3)) * (self.previous - self.pred)
        self.previous = cmd.copy()
        self.when = now
        e = (loads - self.pred) * 9.80665
        self.v = 0.6 * self.v + np.maximum(abs(e) - 0.45, 0) * (
            self.tick - self.last >= 5
        )
        fired = self.v >= 0.16
        self.v[fired] = 0
        self.last[fired] = self.tick
        trigger = fired.any() and (self.tick - self.last <= 2).sum() >= 2
        self.tick += 1
        axes = gain[:2].T.copy()
        axes /= np.linalg.norm(axes, axis=1)[:, None]
        z = np.linalg.pinv(np.column_stack([axes, np.ones(6)]))[:2] @ e
        r, b = [z @ [np.cos(theta + h), np.sin(theta + h)] for h in [0, 0.6]]
        r = r if r * b < 0 else b
        self.fac = 1.0 if trigger else 0.8 * self.fac
        self.supp *= 0.95
        drive = (
            np.sign(r) * max(abs(r) - 0.35, 0) * (1 + 3 * self.fac * (1 - self.supp))
        )
        self.ve = np.maximum(
            0,
            0.85 * self.ve
            + np.maximum([drive, -drive], 0)[:, None]
            + (0.18 * self.exc - 0.55 * self.inh[::-1])[:, None]
            - self.adapt,
        )
        self.vi = 0.85 * self.vi + 1.5 * self.exc[:, None]
        exc = self.ve >= 0.65 + 0.06 * np.arange(12)
        inh = self.vi >= 0.35 + 0.15 * np.arange(4)
        self.ve[exc] = 0
        self.vi[inh] = 0
        self.adapt = 0.93 * self.adapt + 0.075 * exc
        self.exc = exc.mean(1)
        self.inh = inh.mean(1)
        if exc.any():
            self.supp = 1.0
        self.output = np.clip(
            np.exp(-dt / 0.38) * self.output + 1.8 * (self.exc[0] - self.exc[1]),
            -12,
            12,
        )
        # Dimensionless E-I envelope gates release on recently active tendons.
        self.activity = np.maximum(
            fired.astype(float), self.activity * np.exp(-dt / 0.35)
        )
        self.release = 0.15 * min(1.0, abs(self.output) / 3) * self.activity
        return dict(
            sensory=fired.astype(int).tolist(),
            exc=int(exc.sum()),
            inh=int(inh.sum()),
            residual_N=e.tolist(),
        )


def apply(cmd, target, release, dt, rate=RATE):
    nominal = cmd + np.clip(target - cmd, -rate * dt, rate * dt)
    desired = np.maximum(PRELOAD, target - release)
    out = np.clip(cmd + np.clip(desired - cmd, -rate * dt, rate * dt), PRELOAD, CAP)
    if not np.isfinite(out).all() or np.any(out > nominal + 1e-8):
        raise RuntimeError("Invalid release")
    return out, nominal


PERIODS_55_S = (40, 35, 32, 22, 20, 10)


def circle_settings(fast55=False, period55=None):
    if period55 is None:
        return (55, 50.0) if fast55 else (50, PERIOD)
    if fast55 or period55 not in PERIODS_55_S:
        raise ValueError("Select one 55 mm pace")
    return 55, float(period55)


def cycle(rig, gain, laps, *, enabled, fast55=False, period55=None,
          tuned=False, dual=False, reset_y=False, loihi_link=None, spiking_motion=False,
          oval=False, repeat=1, memory=False, adaptive=None, radial_trial=False, early_reflex=False,
          prepared_ring=None):
    radius, period = circle_settings(fast55, period55)
    if early_reflex and not radial_trial:
        raise ValueError("Early reflex requires radial trial")
    amplitude = .026 if early_reflex else .018
    memory_s = 3.5 if early_reflex else (2.5 if memory or adaptive is not None else 0.)
    if radial_trial and (not spiking_motion or adaptive is not None or oval or
                         period != 40 or not memory or repeat != (1 if early_reflex else 2)):
        raise ValueError("Radial trial requires matching lap count and 40 s spiking circles with rise memory")
    if adaptive is not None and (not spiking_motion or oval or memory or
                                 repeat != getattr(adaptive, "block", 3 if enabled else 1) or repeat not in (1, 2, 3)):
        raise ValueError("Unexpected adaptive protocol")
    if (adaptive is None and repeat not in (1, 2)) or ((repeat != 1 or oval or memory) and not spiking_motion):
        raise ValueError("Repeated or oval trials require spiking motion")
    if period == 32 and (adaptive is not None or not spiking_motion or oval or not memory):
        raise ValueError("32 s requires fixed spiking circles with rise memory")
    vertical = 40 if oval else radius
    ring = None
    if spiking_motion:
        if radius != 55 or period not in (32, 40) or not dual or reset_y or loihi_link is not None:
            raise ValueError("Spiking motion requires the local dual 55 mm / 32 or 40 s pair")
        from spiking_motion import Ring, Motor
        ring = getattr(adaptive, "prepared_ring", prepared_ring)
        if ring is None:
            ring = Ring(period)
        elif ring.i != -1 or ring.hz != 2400 // period:
            raise RuntimeError("Prepared CPG must be fresh and match the reference period")
    omega = 2 * np.pi / period
    rig.track_shape = True
    rig.record_arm_bodies = True
    start = time.monotonic()
    while getattr(rig, "base_quat", None) is None or not rig.controller.ready():
        rig.spin(0.025)
        if time.monotonic() - start > 4:
            raise RuntimeError("Missing starting pose or load")
    control = Motor(gain, damped=True, radial_trial=radial_trial) if ring else ProgressFeedback(
        gain, acquisition_mm=1.0, closure_mm=1.0, period=period)
    if ring:
        rig.log(dict(kind="motion_circuit", cpg_cells=120, cpg_hz=ring.hz, cpg_ticks=2400,
                     damped=True, orbit_kr=control.orbit_kr, target_cap_kgf=.95, nominal_rate_limit=.24, start_window_mm=10.,
                     reflex_rise_N=1., soft_knee_kgf=.72, release_amplitude_kgf=amplitude,
                     sensory_deadband_cN=18 if early_reflex else 28,
                     steps=16, axis_cells=256, motor_cells=64, leak=.99995, axes_scale=512., motor_scale=RATE,
                     raster="base64 little bit order [substep, sign (+,-), channel, cell]"))
    rig.log(
        dict(
            kind="geometry",
            radius_mm=radius,
            start_deg=-90,
            phase_frame="relative_to_start",
        )
    )
    rig.log(
        dict(
            kind="protocol",
            period_s=period,
            laps=repeat,
            shape="ellipse" if oval else "circle",
            semiaxes_mm=[radius, vertical],
            rise_memory_s=memory_s,
            pace="bounded_lag" if adaptive is not None else "fixed",
            lif=enabled,
            tuned=tuned,
            dual=dual,
            loihi=loihi_link is not None or adaptive is not None,
            reset_y=reset_y,
        )
    )
    acquired = None
    last_tick = -1.0
    if adaptive is not None:
        net = adaptive
    elif loihi_link is not None:
        from loihi_reflex import LoihiReflex

        net = LoihiReflex(loihi_link)
    elif tuned or dual:
        from timed_reflex import TimedReflex

        net = TimedReflex(dual=dual, rise_N=1. if ring else None,
                          amplitude=amplitude if ring else .15, memory_s=memory_s,
                          early_reflex=early_reflex)
    else:
        net = Reflex()
    reset_start = settle = unload = None
    cmd = target = np.full(6, PRELOAD)
    start = last = fresh = updated = time.monotonic()
    stamp = rig.stamp
    returning = None
    last_ready = start
    paused = False
    positions = deque()
    approach = None
    abort_reason = None
    while True:
        rig.spin(0.025)
        now = time.monotonic()
        elapsed, dt = now - start, now - last
        last = now
        if rig.stamp != stamp:
            stamp, fresh = rig.stamp, now
        if elapsed > 150:
            raise RuntimeError("Shape trial exceeded its time limit")
        if dt >= 0.20:
            raise RuntimeError(f"Control loop gap of {dt:.3f} s")
        if now - fresh > 0.25:
            raise RuntimeError(f"No new tracked tip pose for {now - fresh:.3f} s")
        if not rig.controller.ready():
            if now - last_ready > 0.35:
                raise RuntimeError("Persistent load feedback loss")
            if not paused:
                rig.log(dict(kind="load_pause", t=elapsed))
            paused = True
            rig.targets = np.full(6, None)
            rig.refresh_command()
            continue
        last_ready = now
        if paused:
            rig.log(dict(kind="load_recovered", t=elapsed))
            updated = now
            control.last_xyz = None
            target = cmd.copy()
            paused = False
        loads = np.array([r[0] for r in rig.controller.pid_status()])
        if (
            loads.shape != (6,)
            or not np.isfinite(loads).all()
            or max(abs(loads)) >= min(2.0, rig.limit)
        ):
            raise RuntimeError("Invalid or over-limit load")
        base = Rotation.from_quat(rig.base_quat)
        xyz = base.apply(rig.pose[:3])
        if not positions or fresh > positions[-1][0]:
            positions.append((fresh, xyz[:2].copy()))
        while len(positions) > 1 and positions[1][0] <= fresh - 1:
            positions.popleft()
        if ring and approach is None:
            approach = xyz[:2].copy()
            ramp = max(3.,np.linalg.norm(approach - [0,-vertical])/8.)
        ready = not ring or elapsed >= ramp
        if acquired is None and not abort_reason and ready and np.linalg.norm(xyz[:2] - [0, -vertical]) < (10 if ring else 1):
            acquired = now
        events = []
        if adaptive is not None and acquired is not None:
            phase, events = adaptive.advance(now, xyz, loads, ring, repeat)
        elif ring and acquired is not None:
            phase, events = ring.reference(now-acquired, cycles=repeat)
        else:
            phase = 0.0 if acquired is None else min(2 * np.pi, (now - acquired) * omega)
        theta = phase - np.pi / 2
        normal = np.array([np.cos(theta), np.sin(theta), 0.0])
        ref = radius * normal + np.array([0.0, 0.0, HEIGHT])
        if oval:
            ref[1] = vertical * normal[1]
            normal[1] *= radius / vertical
            normal /= np.linalg.norm(normal)
        if ring and acquired is None:
            u = min(elapsed/ramp, 1.)
            ref[:2] = approach + u*u*(3-2*u)*(ref[:2]-approach)
            if elapsed > ramp+15 and unload is None:
                abort_reason = "Unable to settle at circle start"
        if ring and unload is None:
            if np.linalg.norm(xyz[:2]) > 95 or np.linalg.norm(xyz[:2]-ref[:2]) > (38 if acquired is None else 65):
                abort_reason = "Outside spiking motion envelope"
            if adaptive is not None:
                if elapsed >= 144 or (acquired is None and elapsed >= 14):
                    abort_reason = "Adaptive recording time budget"
                if adaptive.fault:
                    abort_reason = adaptive.fault
            if abort_reason:
                rig.log(dict(kind="early_unload", t=elapsed, reason=abort_reason))
                unload = now
        # A short tail permits a physical crossing after the commanded lap.
        finish = repeat + (0.10 if adaptive is not None else 0.)
        if phase >= finish * 2 * np.pi and returning is None:
            returning = now
            reset_start = xyz[:2].copy()
        if returning is not None and reset_y:
            # Slew the reset reference to +Y, then settle under native tension PID.
            elapsed_reset = now - returning
            duration = max(4.0, np.linalg.norm(reset_start - [0, radius]) / 9.0)
            u = min(1.0, elapsed_reset / duration)
            ref[:2] = reset_start + (np.array([0, radius]) - reset_start) * (
                u * u * (3 - 2 * u)
            )
            if u == 1 and np.linalg.norm(xyz[:2] - ref[:2]) < 4 and now - fresh < 0.1:
                if settle is None:
                    settle = now
                if now - settle > 0.5 and unload is None:
                    unload = now
                    rig.log(
                        dict(kind="reset_reached", t=elapsed, world_xyz_mm=xyz.tolist())
                    )
            else:
                settle = None
            if elapsed_reset > duration + 12 and unload is None:
                unload = now
                rig.log(dict(kind="reset_timeout", t=elapsed))
        elif returning is not None and unload is None:
            unload = returning
        spikes = None
        if acquired is not None and returning is None and unload is None and now - last_tick >= 0.05:
            spikes = net.step(now, loads, cmd, theta, base.apply(gain.T).T)
            last_tick = now
        motor = None
        if unload is not None:
            target = np.full(6, PRELOAD)
        elif now - updated >= 0.1 and fresh > updated:
            control.gain = base.apply(gain.T).T
            # One-second forecast fitted on the first tracked hardware circle.
            pending_xy = 1.70 * (control.gain[:2] @ (cmd - loads))
            if fresh - positions[0][0] >= 0.9:
                pending_xy += 0.17 * (xyz[:2] - positions[0][1])
            tangent = radius * np.array([-np.sin(theta), np.cos(theta), 0.0])
            tangent[1] = vertical * np.cos(theta)
            speed = omega if acquired is not None and returning is None else 0.0
            if adaptive is not None:
                speed *= adaptive.scale
            if ring and acquired is None:
                # Track the moving smoothstep target during acquisition too.
                tangent = np.r_[np.array([0., -vertical]) - approach, 0.]
                speed = 6*u*(1-u)/ramp
            if ring:
                control.circling = acquired is not None
            target = control.force_command(
                xyz,
                cmd,
                now - updated,
                ref - xyz,
                tangent,
                normal,
                speed,
                pending_xy,
            )
            if ring:
                motor = control.log
            updated = now
        release = (
            net.release
            if enabled and returning is None and unload is None and now - last_tick < 0.2
            else np.zeros(6)
        )
        if adaptive is not None:
            if adaptive.fault and unload is None:
                abort_reason = adaptive.fault
                rig.log(dict(kind="early_unload", t=elapsed, reason=abort_reason))
                unload = now
                target = np.full(6, PRELOAD)
                release = np.zeros(6)
        rate = .24 if adaptive is not None and unload is None else RATE
        cmd, nominal = apply(cmd, target, release, dt, rate)
        rig.targets = cmd
        rig.refresh_command()
        rig.log(
            dict(
                kind="sample",
                t=elapsed,
                stamp=stamp,
                world_xyz_mm=xyz.tolist(),
                reference_xy=ref[:2].tolist(),
                phase=phase,
                acquired=acquired is not None,
                laps=int(phase / (2 * np.pi)),
                command=cmd.tolist(),
                load=loads.tolist(),
                nominal=nominal.tolist(),
                requested_release=release.tolist(),
                unloading=unload is not None,
                neural=spikes,
                **(dict(cpg_events=events, cpg_tick=ring.i, motor_update=motor,
                        target_kgf=target.tolist()) if ring else {}),
            )
        )
        if unload is not None and now - unload > 4:
            if abort_reason:
                raise RuntimeError(abort_reason)
            rig.log(dict(kind="complete", t=elapsed))
            return


if __name__ == "__main__":
    import argparse
    from functools import partial
    from marker_circle import track

    parser = argparse.ArgumentParser()
    parser.add_argument("--lif", required=True, choices=["off", "on"])
    pace = parser.add_mutually_exclusive_group()
    pace.add_argument(
        "--fast55", action="store_true", help="55 mm radius, 50 second period"
    )
    pace.add_argument("--period55", type=int, choices=PERIODS_55_S,
                      help="55 mm radius, reference period in seconds")
    detector = parser.add_mutually_exclusive_group()
    detector.add_argument("--tuned", action="store_true")
    detector.add_argument("--dual", action="store_true", help="Two compartments per tendon")
    detector.add_argument("--loihi", action="store_true", help="Use the live dual ADD relay over SSH stdio")
    parser.add_argument("--reset-y", action="store_true")
    parser.add_argument("--spiking-motion", action="store_true")
    parser.add_argument("--rigid-tip", action="store_true", help="Use arm_tip and arm_base from /poses")
    parser.add_argument("--oval", action="store_true")
    parser.add_argument("--repeat", type=int, choices=[1, 2], default=1)
    parser.add_argument("--rise-memory", action="store_true")
    parser.add_argument("--radial-trial", action="store_true")
    parser.add_argument("--early-reflex", action="store_true")
    args = parser.parse_args()
    if args.early_reflex and (not args.radial_trial or args.loihi):
        parser.error("--early-reflex requires local --radial-trial")
    if args.radial_trial and (not args.spiking_motion or args.oval or args.period55 != 40
                              or not args.rise_memory or args.repeat != (1 if args.early_reflex else 2)):
        parser.error("Radial trial requires matching lap count and 40 s spiking circles with rise memory")
    if (args.oval or args.repeat != 1 or args.rise_memory) and not args.spiking_motion:
        parser.error("These options require --spiking-motion")
    if args.period55 == 32 and (not args.spiking_motion or args.oval or not args.rise_memory):
        parser.error("32 s requires --spiking-motion --rise-memory on a circle")
    if args.spiking_motion and (args.period55 not in (32, 40) or not args.dual or args.reset_y):
        parser.error("--spiking-motion requires --dual --period55 32 or 40 without reset")
    link = None
    if args.loihi:
        if args.period55 not in PERIODS_55_S or args.lif != "on" or args.reset_y:
            parser.error("Use --loihi with an explicit --period55 and --lif on, without reset")
        from loihi_reflex import open_link

        link = open_link()
    root = Path(__file__).resolve().parents[3]
    gain = np.load(
        (Path(__file__).resolve().parents[3] / "data/adaptive-compliance/models").joinpath("progress-base-gain.npy"), allow_pickle=False
    )
    if (
        gain.shape != (3, 6)
        or not np.isfinite(gain).all()
        or not np.all(np.linalg.norm(gain[:2], axis=0) > 0)
    ):
        raise ValueError("Invalid calibration")
    sys.path.insert(0, str(root / "research/adaptive-compliance/support"))
    from homing import run_on_hardware

    # Ring initialization integrates 4800 ticks. Finish before the first
    # mocap frame so it cannot block the live 250 ms pose watchdog.
    prepared_ring = None
    if args.spiking_motion:
        from spiking_motion import Ring
        prepared_ring = Ring(args.period55)

    run_on_hardware(
        lambda rig: track(
            rig,
            gain,
            kalman=True,
            rigid_tip=args.rigid_tip,
            run_trial=partial(
                cycle,
                oval=args.oval, repeat=args.repeat, memory=args.rise_memory,
                enabled=args.lif == "on",
                fast55=args.fast55,
                period55=args.period55,
                tuned=args.tuned,
                dual=args.dual,
                reset_y=args.reset_y,
                loihi_link=link,
                spiking_motion=args.spiking_motion,
                prepared_ring=prepared_ring,
                radial_trial=args.radial_trial, early_reflex=args.early_reflex,
            ),
        ),
        actions=np.full((1, 6), CAP - PRELOAD),
        mode=("marker-paced55-" if args.fast55 or args.period55 else "marker-paced50-")
        + args.lif
        + ("-loihi" if args.loihi else "-dual" if args.dual else "-timed" if args.tuned else "")
        + ("-cpg" if args.spiking_motion else "")
        + ("-early" if args.early_reflex else "")
        + ("-radial" if args.radial_trial else "")
        + ("-oval" if args.oval else "")
        + ("-rigid" if args.rigid_tip else "")
        + (f"-{args.period55}s" if args.period55 else ""),
        data=Path.home() / "spirob_py_code/data/staging" / "marker-pilot",
        config=root / "pins.json",
        seed=0,
        force_cap=2.05,
    )
