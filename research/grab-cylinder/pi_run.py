"""Pi endpoint. Snapshot and camera capture never open the force controller."""

import argparse
from contextlib import redirect_stdout
import fcntl
import json
import math
import os
from pathlib import Path
import select
import signal
import struct
import sys
import threading
import time
import traceback

import numpy as np

import rig
from playback import Playback, fixed_profile, table

sys.path[:0] = [
    str(rig.ROOT / k) for k in ("stream-mocap", "experiment-runner", "camera-rig", "debug")
]
import PID_multi  # noqa: E402
from camera_rig import Recorder, check  # noqa: E402
from stream_mocap import Reader  # noqa: E402


def dump(path, obj):
    path.write_text(json.dumps(obj, allow_nan=False, indent=2))


def records(path, rows):
    with path.open("w") as f:
        for row in rows:
            print(json.dumps(row, separators=(",", ":")), file=f)


class PointTip:
    """Track a single centered ball from a measured world-space seed in metres."""

    def __init__(self, seed):
        self.registration = seed if isinstance(seed, dict) else None
        initial = seed.get("tip_m") if self.registration is not None else seed
        self.point = None if initial is None else rig.vector(initial, 3).tolist()
        self.pending = None
        self.velocity = np.zeros(3)
        self.reacquired = 0
        self.static = None
        self.last = None

    def update(self, data, wall, bodies=None):
        # Match only a unique moving point. Never snap to a fixture marker
        # when the tip disappears behind the cylinder.
        points = {
            p for p in struct.iter_unpack("<fff", data) if all(map(math.isfinite, p))
        }
        if self.registration is not None:
            if not bodies or not {"arm_base", "arm_cyl_r20"} <= bodies.keys():
                return None
            center, rot = rig.pose(bodies["arm_cyl_r20"])
            fixed = [
                (center + rot @ p) / 1000 for p in self.registration["r20_markers_mm"]
            ]
            base = bodies["arm_base"][:3]
            candidates = [
                p
                for p in points
                if (0.09 if self.point is None else .005) < math.dist(p, base) < .30
                and all(math.dist(p, q) > 0.012 for q in fixed)
            ]
            points = candidates
        if self.last is not None and wall <= self.last:
            return None
        dt = (wall - self.last) * 1e-9 if self.last is not None else 0
        if self.last is None:
            # Preflight independently checks stationarity over multiple frames.
            close = [p for p in points if self.point is None or math.dist(p, self.point) <= .050]
        else:
            predicted = np.asarray(self.point) + self.velocity * min(dt, .025)
            gate = min(.60, .004 + 2 * dt)
            close = [p for p in points if math.dist(p, predicted) <= gate]
        if self.static is not None:
            close = [
                p for p in close if all(math.dist(p, q) > 0.009 for q in self.static)
            ]
        if len(close) != 1:
            self.pending = None
            return None
        if dt > .05:
            # Confirm a new track twice. Never backfill missing measurements.
            previous = self.pending
            self.pending = (wall, close[0])
            if previous is None:
                return None
            interval = (wall - previous[0]) * 1e-9
            if not 0 < interval <= .05 or math.dist(previous[1], close[0]) > .004 + 2 * interval:
                return None
            self.reacquired += 1
            self.velocity[:] = 0
        elif dt:
            self.velocity = .5 * self.velocity + .5 * (np.asarray(close[0]) - self.point) / dt
            self.velocity /= max(1., np.linalg.norm(self.velocity) / 2)
        self.pending = None
        if self.static is None:
            self.static = [q for q in points if q != close[0]]
        self.point = list(close[0])
        self.last = wall
        return self.point


class MotionCapture:
    def __init__(self, point_seed=None, source="auto"):
        if source not in ("auto", "single", "rigid"):
            raise ValueError("Unknown tip source")
        self.source = source
        self.point = PointTip(point_seed) if point_seed is not None else None
        self.pending = {}
        self.frames = []
        self.changed = {}
        self.done = threading.Event()
        self.worker = threading.Thread(target=self.capture)
        self.error = None

    def pair(self, frame):
        # Once Motive identifies the tip, pose delivery is independent of clouds.
        if self.source == "rigid" or (
            self.source == "auto" and hasattr(frame, "poses")
            and any(item.name == "arm_tip" for item in frame.poses)
        ):
            self.pending.clear()
            if hasattr(frame, "poses"):
                self.accept(frame)
            return
        stamp = frame.header.stamp
        key = (stamp.sec, stamp.nanosec)
        other = self.pending.pop(key, None)
        if other is None:
            self.pending[key] = frame
            if len(self.pending) > 40:
                self.pending.pop(next(iter(self.pending)))
            return
        poses, cloud = (frame, other) if hasattr(frame, "poses") else (other, frame)
        self.accept(poses, cloud.data)

    def accept(self, frame, cloud=None):
        stamp = frame.header.stamp
        wall = stamp.sec * 10**9 + stamp.nanosec
        arrival = time.monotonic_ns()
        mono = arrival + (wall - time.time_ns())
        if self.frames and wall <= self.frames[-1]["wall_ns"]:
            return
        bodies = {}
        for item in frame.poses:
            p, q = item.pose.position, item.pose.orientation
            row = [p.x, p.y, p.z, q.x, q.y, q.z, q.w]
            if all(map(math.isfinite, row)):
                if self.point and item.name == "arm_tip":
                    if self.source == "single":
                        raise ValueError("arm_tip is visible. Select Auto or Rigid body.")
                    # Never substitute a loose marker during a rigid-body dropout.
                    self.source = "rigid"
                bodies[item.name] = row
                if self.frames and self.frames[-1]["bodies"].get(item.name) != row:
                    self.changed[item.name] = mono
        if self.point and self.source != "rigid":
            tip = self.point.update(cloud, wall, bodies)
            if tip is not None:
                bodies["arm_tip"] = tip
                if self.frames and self.frames[-1]["bodies"].get("arm_tip") != tip:
                    self.changed["arm_tip"] = mono
        sample = dict(wall_ns=wall, monotonic_ns=mono, arrival_ns=arrival, bodies=bodies)
        if self.point:
            sample["tip_valid"] = "arm_tip" in bodies
            sample["tip_source"] = "rigid" if self.source == "rigid" else "single"
            sample["tip_reacquisitions"] = self.point.reacquired
        self.frames.append(sample)

    def capture(self):
        try:
            callbacks = (
                dict(poses=self.pair, cloud=self.pair)
                if self.point and self.source != "rigid"
                else dict(poses=self.accept)
            )
            with Reader(**callbacks, latest=False) as reader:
                while not self.done.is_set():
                    reader.poll(0.025)
        except Exception as exc:
            self.error = str(exc)

    def recent(self, names):
        now = time.monotonic_ns()
        if self.error:
            raise RuntimeError(self.error)
        if len(self.frames) < 2 or now - self.frames[-1]["monotonic_ns"] > 200_000_000:
            raise RuntimeError("No fresh mocap stream. Check Motive and stream-mocap.")
        # A single dropped body is common. Only use a complete, fresh frame.
        last = self.frames[-1]
        for candidate in reversed(self.frames):
            if now - candidate["monotonic_ns"] > 200_000_000:
                break
            if self.point and candidate["tip_source"] == "single" and self.source == "rigid":
                continue
            if all(name in candidate["bodies"] for name in names):
                last = candidate
                break
        missing = [
            k
            for k in names
            if k not in last["bodies"] or now - self.changed.get(k, 0) > 300_000_000
        ]
        if missing:
            raise RuntimeError(
                "Missing or frozen mocap bodies " + ", ".join(sorted(missing))
            )
        for name in names:
            if self.point and name == "arm_tip" and self.source != "rigid":
                rig.vector(last["bodies"][name], 3)
            else:
                rig.pose(last["bodies"][name])
        return last

    def snapshot(self, names=()):
        deadline = time.monotonic() + 4
        while True:
            time.sleep(0.05)
            try:
                frame = self.recent(names)
                if (
                    frame["monotonic_ns"] - self.frames[0]["monotonic_ns"]
                    >= 500_000_000
                ):
                    return dict(
                        **frame,
                        updating=sorted(
                            k
                            for k in frame["bodies"]
                            if time.monotonic_ns() - self.changed.get(k, 0)
                            < 300_000_000
                        ),
                    )
            except RuntimeError:
                if time.monotonic() > deadline:
                    raise
            if time.monotonic() > deadline:
                raise RuntimeError("Need at least half a second of fresh mocap")

    def __enter__(self):
        self.worker.start()
        return self

    def __exit__(self, *args):
        self.done.set()
        self.worker.join()


class Operator:
    """A lost SSH connection or a missing live heartbeat stops command renewal."""

    def __init__(self):
        self.last = time.monotonic()
        self.fd = sys.stdin.fileno()
        self.stopped = False
        for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, self.stop)

    def stop(self, *_):
        self.stopped = True

    def __call__(self):
        if self.stopped:
            return "stop"
        if select.select([self.fd], [], [], 0)[0]:
            msg = os.read(self.fd, 4096)
            if not msg or msg.strip(b".r"):
                self.stopped = True
                return "stop"
            self.last = time.monotonic()
            if b"r" in msg:
                return "release"
        if time.monotonic() - self.last > 1.5:
            self.stopped = True
            return "stop"


class Homing:
    """PID_multi live adapter. Require a fresh operator heartbeat before motion."""

    def __init__(self, operator, output):
        self.operator = operator
        self.output = output
        self.started = False
        self.stopped = False

    def progress(self, phase):
        print("@" + json.dumps(dict(phase=phase, remaining=0)), file=self.output, flush=True)

    def update_targets(self, targets, limit):
        if not self.started:
            self.progress("Ready")
            if not select.select([self.operator.fd], [], [], 1.5)[0]:
                self.operator.stop()
        if self.operator():
            self.stopped = True
            raise KeyboardInterrupt

    def command_targets(self, targets):
        return targets

    def publish(self, targets, status):
        if not self.started:
            self.started = True
            self.progress("Homing")


def home(folder):
    live = Homing(Operator(), sys.stdout)
    PID_multi.OUTPUT_DIR = folder
    try:
        # Keep SSH stdout reserved for progress and the final JSON response.
        with redirect_stdout(sys.stderr):
            PID_multi.main(live=live, initial_target=rig.PRELOAD,
                           use_configured_tightening_limit=True)
    except Exception as exc:
        return dict(status="error", error=str(exc))
    if not live.stopped:
        return dict(status="error", error="PID_multi stopped unexpectedly. Check controller limits.")
    return dict(status="stopped")


def open_controller(cfg):
    from control_core import _open_trial_controller

    limit = rig.pins()["max_tightening_steps"]
    if type(limit) is not int or not 0 < limit < 2**31:
        raise ValueError("A positive native tightening cap is required")
    return _open_trial_controller(
        step_bounds=[(-limit, limit)] * 6,
        port_stream_gpio=int(os.environ.get("SPIROB_MONITOR_PORT", "5050")),
        max_force=cfg["trip_kgf"],
        max_tightening_steps=limit,
    )


def tracking_sample(mocap, cfg):
    """Use capture time, never a cached tip from before an occlusion."""
    if not mocap.frames or mocap.error:
        return None, 0.
    frame = mocap.frames[-1]
    age = (time.monotonic_ns() - frame["monotonic_ns"]) * 1e-9
    try:
        tip = rig.geometry(frame["bodies"], cfg)["markers_mm"]["arm_tip"]
    except (KeyError, ValueError, TypeError):
        return None, age
    return tip, age


def aux_available(samples):
    if not samples:
        return False
    when, row = samples[-1]
    return (
        time.monotonic() - when < 0.25
        and isinstance(row, dict)
        and type(row.get("raw")) is int
        and type(row.get("kg")) in (float, int)
        and math.isfinite(row["kg"])
    )


def report_progress(playback):
    # One small line per phase. The local UI reads these independently of control.
    event = playback.events[-1]
    phase = event["phase"]
    rows = playback.job["trials"]
    i = next((i for i, t in enumerate(rows, 1) if t["uuid"] == event["trial"]), 0)
    sample = 0
    if i:
        sample = rows[i - 1].get(
            {"approach": "start", "settle": "stop"}.get(phase, phase),
            len(playback.table),
        )
    item = dict(
        phase=phase, trial=i, remaining=(len(playback.table) - sample) / rig.RATE
    )
    print("@" + json.dumps(item), flush=True)


def run_capture(job, mocap, action, folder, mode, progress=None):
    import planning_record
    planning_record.require_metadata(job)
    cfg = job["config"]
    report = dict(
        mode=mode,
        status="failed",
        session=job["session"],
        opened_ns=time.monotonic_ns(),
        wall_ns=time.time_ns(),
        simulation=False,
    )
    recorder = aux = playback = None
    try:
        dump(folder / "job.json", job)
        dump(folder / "pins.json", rig.pins())
        if mode == "capture":
            names = {c["name"] for c in cfg["cameras"]}
            names.update(job.get("mac_cameras", []))
            if not names or not 0 < job["seconds"] <= 600:
                raise ValueError("Choose cameras and a duration of up to 600 seconds")
        else:
            rig.validate(job)
            if job["snapshot"].get("synthetic", False):
                raise ValueError("An offline rehearsal cannot be used on the rig")
            names = rig.required(cfg)
            from experiment_runner.auxiliary import Auxiliary

            aux = Auxiliary()
            aux.worker.start()
        if cfg["cameras"]:
            from profiles import resolve, recording_regions

            if mode != "capture":
                resolve(cfg["cameras"])
            recording_regions(cfg["cameras"])
            dump(folder / "job.json", job)
        check(cfg["cameras"], calibrated=mode != "capture")
        observe_only = mode in ("check", "execute") and fixed_profile(job)
        # A manually pinned recording source must be visible at equipment check.
        # Auto preserves open-loop playback when mocap is unavailable.
        pinned = (mode == "check" and job.get("tip_source") in ("single", "rigid")
                  and job.get("record", {}).get("mocap", True))
        if not observe_only:
            opening = mocap.snapshot(set(names).union(job.get("mac_cameras", [])))
        elif pinned:
            mocap.snapshot({"arm_tip"})
        recorder = Recorder(cfg["cameras"], folder, calibrated=mode != "capture")
        recorder.start()
        try:
            report["mocap_minus_video_ms"] = recorder.verify_timing(mocap.frames)
        except RuntimeError as exc:
            if not observe_only:
                raise
            report["mocap_timing_error"] = str(exc)
        if mode == "capture":
            end = time.monotonic() + job["seconds"]
            while time.monotonic() < end:
                if action() or not recorder.ready():
                    raise RuntimeError("Camera capture interrupted")
                time.sleep(0.05)
            report.update(status="captured")
        else:
            if not observe_only:
                opening_geometry = rig.geometry(opening["bodies"], cfg)
                if rig.reviewed_point(job):
                    report["opening_geometry"] = opening_geometry
                else:
                    rig.consistent(opening_geometry, job["geometry"], opening=True)
            since = time.monotonic_ns()
            if not observe_only and cfg["require_aux"]:
                since = opening.get("arrival_ns", since)
            while cfg["require_aux"] and not aux_available(aux.samples):
                if action() or time.monotonic_ns() - since > 4e9:
                    raise RuntimeError("No fresh auxiliary load cell for labeling")
                time.sleep(0.05)
            motion_names = {"arm_base", cfg["cylinder"], *cfg["marker_links"]}

            def read_pose():
                return rig.geometry(mocap.recent(motion_names)["bodies"], cfg)

            def watch():
                stop = action()
                if stop or "video_interruption" in report:
                    return stop
                try:
                    if not recorder.ready():
                        raise RuntimeError("No fresh video frames")
                except RuntimeError as error:
                    report["video_interruption"] = str(error)
                    return "release"
                return None

            if not observe_only:
                mocap.recent(names)
            if watch():
                raise RuntimeError(
                    "Check operator connection and video before controller startup"
                )
            ctrl = open_controller(cfg)
            try:
                playback = Playback(job, ctrl, read_pose, watch)
                playback.read_tip = lambda: tracking_sample(mocap, cfg)
                playback.progress = progress
                if mode == "check":
                    if cfg.get("trim_preload"):
                        playback.inspect_preload()
                        report["needs_trim"] = not playback.stable()
                    else:
                        playback.preflight()
                    report.update(status="checked")
                else:
                    report.update(status=playback.execute())
            finally:
                if playback is None or mode == "check":
                    ctrl.stop()
                    if playback:
                        playback.final_status = ctrl.status()
                        playback.event("controller_stopped")
    except BaseException as exc:
        report.update(
            error=str(exc), status="stopped" if playback and playback.log else "failed"
        )
        (folder / "error.log").write_text(traceback.format_exc())
    finally:
        if aux:
            aux.close()
        if recorder:
            report["video"] = recorder.stop()
        mocap.done.set()
        mocap.worker.join()
        record = job.get("record", {})
        if playback:
            report.update(
                commands=len(playback.log),
                completed=playback.completed,
                final_status=playback.final_status,
                events=playback.events,
            )
            if record.get("controls", True):
                records(folder / "controls.jsonl", playback.log)
            elif record.get("mocap", True):
                # Replay needs command timing even without the tendon readings.
                records(folder / "timing.jsonl", (
                    {key: row[key] for key in ("trial", "sample", "monotonic_ns")}
                    for row in playback.log
                ))
            if mode == "execute":
                records(folder / "trials.jsonl", table(job, playback))
        if aux and record.get("auxiliary", True):
            records(
                folder / "auxiliary.jsonl",
                (dict(monotonic_ns=round(t * 1e9), reading=d) for t, d in aux.samples),
            )
            report["aux_rows"] = len(aux.samples)
            report["aux_missing"] = sum(d is None for _, d in aux.samples)
        if record.get("mocap", True):
            records(folder / "mocap.jsonl", mocap.frames)
        if mocap.error:
            report["mocap_error"] = mocap.error
        if cfg.get("point_tip") and mocap.frames and "tip_source" in mocap.frames[-1]:
            report["tip_source"] = mocap.frames[-1]["tip_source"]
        report.update(closed_ns=time.monotonic_ns(), mocap_frames=len(mocap.frames))
        if mode == "execute":
            try:
                planning_record.write(folder, job, report["status"], playback.log if playback else [])
            except (OSError, ValueError, TypeError) as exc:
                report["planning_error"] = str(exc)
                print(f"Could not save planning.json: {exc}", file=sys.stderr)
        dump(folder / "summary.json", report)
    return report


def serve(mode, job):
    if mode == "point-snapshot":
        with MotionCapture(job.get("tip_m", job), job.get("tip_source", "auto")) as mocap:
            return mocap.snapshot({"arm_base", "arm_tip", "arm_cyl_r20"})
    if mode == "snapshot":
        with MotionCapture() as mocap:
            snap = mocap.snapshot()
            snap["devices"] = sorted(
                str(p)
                for pattern in ("video[0-9]*", "v4l/by-id/*", "v4l/by-path/*")
                for p in Path("/dev").glob(pattern)
            )
            return snap
    session = "grab-" + rig.identity(job["session"])
    with (Path.home() / ".spirob-experiment-hardware.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        folder = rig.ROOT / "data/staging" / session
        folder.mkdir(parents=True, exist_ok=False)
        if mode == "home":
            return home(folder)
        with MotionCapture(
            dict(tip_m=job["snapshot"]["bodies"]["arm_tip"][:3],
                 r20_markers_mm=job["config"]["r20_markers_mm"])
            if job["config"].get("point_tip")
            else None,
            source=job.get("tip_source", "auto"),
        ) as mocap:
            return run_capture(job, mocap, Operator(), folder, mode, report_progress)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=("snapshot", "point-snapshot", "capture", "check", "execute", "home")
    )
    args = parser.parse_args()
    # Raw read avoids consuming heartbeat bytes sent after this one line.
    job = None
    if args.mode != "snapshot":
        line = bytearray()
        while b"\n" not in line:
            # Preserve any stop byte sent during homing startup.
            buf = os.read(sys.stdin.fileno(), 1 if args.mode == "home" else 65536)
            if not buf:
                raise RuntimeError("Missing request")
            line.extend(buf)
        job = json.loads(line.partition(b"\n")[0])
    print(json.dumps(serve(args.mode, job)), flush=True)


if __name__ == "__main__":
    main()
