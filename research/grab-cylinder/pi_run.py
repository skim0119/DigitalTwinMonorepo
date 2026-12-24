"""Pi endpoint. Snapshot and camera capture never open the force controller."""

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import select
import signal
import sys
import threading
import time
import traceback

import rig
from playback import Playback, table

sys.path[:0] = [
    str(rig.ROOT / k) for k in ("stream-mocap", "experiment-runner", "camera-rig")
]
from camera_rig import Recorder, check  # noqa: E402
from stream_mocap import Reader  # noqa: E402


def dump(path, obj):
    path.write_text(json.dumps(obj, allow_nan=False, indent=2))


def records(path, rows):
    with path.open("w") as f:
        for row in rows:
            print(json.dumps(row, separators=(",", ":")), file=f)


class MotionCapture:
    def __init__(self):
        self.frames = []
        self.changed = {}
        self.done = threading.Event()
        self.worker = threading.Thread(target=self.capture)
        self.error = None

    def accept(self, frame):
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
                bodies[item.name] = row
                if self.frames and self.frames[-1]["bodies"].get(item.name) != row:
                    self.changed[item.name] = mono
        self.frames.append(
            dict(wall_ns=wall, monotonic_ns=mono, arrival_ns=arrival, bodies=bodies)
        )

    def capture(self):
        try:
            with Reader(poses=self.accept, latest=False) as reader:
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
        opening = mocap.snapshot(set(names).union(job.get("mac_cameras", [])))
        recorder = Recorder(cfg["cameras"], folder, calibrated=mode != "capture")
        recorder.start()
        report["mocap_minus_video_ms"] = recorder.verify_timing(mocap.frames)
        if mode == "capture":
            end = time.monotonic() + job["seconds"]
            while time.monotonic() < end:
                if action() or not recorder.ready():
                    raise RuntimeError("Camera capture interrupted")
                time.sleep(0.05)
            report.update(status="captured")
        else:
            rig.consistent(
                rig.geometry(opening["bodies"], cfg), job["geometry"], opening=True
            )
            while cfg["require_aux"] and not aux_available(aux.samples):
                if action() or time.monotonic_ns() - opening["arrival_ns"] > 4e9:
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

            mocap.recent(names)
            if watch():
                raise RuntimeError(
                    "Check operator connection and video before controller startup"
                )
            ctrl = open_controller(cfg)
            try:
                playback = Playback(job, ctrl, read_pose, watch)
                playback.progress = progress
                if mode == "check":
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
        if playback:
            report.update(
                commands=len(playback.log),
                completed=playback.completed,
                final_status=playback.final_status,
                events=playback.events,
            )
            records(folder / "controls.jsonl", playback.log)
            if mode == "execute":
                records(folder / "trials.jsonl", table(job, playback))
        if aux:
            records(
                folder / "auxiliary.jsonl",
                (dict(monotonic_ns=round(t * 1e9), reading=d) for t, d in aux.samples),
            )
            report["aux_rows"] = len(aux.samples)
            report["aux_missing"] = sum(d is None for _, d in aux.samples)
        records(folder / "mocap.jsonl", mocap.frames)
        report.update(closed_ns=time.monotonic_ns(), mocap_frames=len(mocap.frames))
        dump(folder / "summary.json", report)
    return report


def serve(mode, job):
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
        with MotionCapture() as mocap:
            return run_capture(job, mocap, Operator(), folder, mode, report_progress)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("snapshot", "capture", "check", "execute"))
    args = parser.parse_args()
    # Raw read avoids consuming heartbeat bytes sent after this one line.
    job = None
    if args.mode != "snapshot":
        line = bytearray()
        while b"\n" not in line:
            buf = os.read(sys.stdin.fileno(), 65536)
            if not buf:
                raise RuntimeError("Missing request")
            line.extend(buf)
        job = json.loads(line.partition(b"\n")[0])
    print(json.dumps(serve(args.mode, job)), flush=True)


if __name__ == "__main__":
    main()
