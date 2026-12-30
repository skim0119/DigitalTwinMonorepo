"""SpiRob endpoint. A snapshot never acquires the controller."""

import fcntl
import gc
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np

from trajectories import rig, validate_job
from pi_run import (MotionCapture, Operator, Reader, dump, open_controller,
                    records, report_progress)
from playback import Playback


class Capture(MotionCapture):
    """Keep rigid poses and raw clouds independently, including occlusions."""

    def __init__(self):
        super().__init__()
        self.clouds = []

    def cloud(self, frame):
        stamp = frame.header.stamp
        wall = stamp.sec * 10**9 + stamp.nanosec
        xyz = np.frombuffer(frame.data, "<f4").reshape(-1, 3)
        self.clouds.append(dict(wall_ns=wall, points_m=xyz[np.isfinite(xyz).all(1)].tolist()))

    def capture(self):
        try:
            with Reader(poses=self.accept, cloud=self.cloud, latest=False) as reader:
                while not self.done.is_set():
                    reader.poll(.025)
        except Exception as exc:
            self.error = str(exc)

    def rest(self):
        # Report the other labels even if arm_base is disabled in Motive.
        snap = self.snapshot()
        # The paired cloud may be the next broker message.
        deadline = time.monotonic() + .05
        while (not self.clouds or self.clouds[-1]["wall_ns"] < snap["wall_ns"]) and time.monotonic() < deadline:
            time.sleep(.002)
        for cloud in reversed(self.clouds):
            if cloud["wall_ns"] == snap["wall_ns"]:
                snap.update(cloud)
                break
        return snap


class FreePlayback(Playback):
    settle_timeout_s = 25

    def loads_settled(self, loads):
        # A released tendon can go slack. Require preload again before motion.
        if self.phase == "settle":
            return bool((loads <= rig.PRELOAD + 0.03).all())
        return super().loads_settled(loads)

    def configure(self, job):
        self.table = validate_job(job)
        self.tracker = self.read_tip = None
        self.reviewed = True
        self.needs_pose = False


def execute(job, folder, mocap, action, controller=open_controller, progress=report_progress):
    report = dict(session=job["session"], status="failed", opened_ns=time.monotonic_ns(),
                  wall_ns=time.time_ns())
    playback = None
    try:
        dump(folder / "job.json", job)
        dump(folder / "pins.json", rig.pins())
        validate_job(job)
        if action():
            raise RuntimeError("Operator disconnected before controller startup.")
        ctrl = controller(job["config"])
        try:
            playback = FreePlayback(job, ctrl, None, action)
            playback.progress = progress
            # Scanning accumulated marker lists can stall the force loop.
            # Playback stops the controller before cyclic collection resumes.
            was_enabled = gc.isenabled()
            gc.disable()
            try:
                report["status"] = playback.execute()
            finally:
                if was_enabled:
                    gc.enable()
        finally:
            if playback is None:
                ctrl.stop()
    except BaseException as exc:
        report.update(status="stopped" if playback and playback.log else "failed",
                      error=str(exc))
        (folder / "error.log").write_text(traceback.format_exc())
    finally:
        mocap.done.set()
        mocap.worker.join()
        if playback:
            report.update(events=playback.events, final_status=playback.final_status,
                          commands=len(playback.log))
            records(folder / "controls.jsonl", playback.log)
        records(folder / "mocap.jsonl", mocap.frames)
        records(folder / "markers.jsonl", mocap.clouds)
        report.update(mocap_frames=len(mocap.frames), clouds=len(mocap.clouds),
                      mocap_error=mocap.error, closed_ns=time.monotonic_ns())
        dump(folder / "summary.json", report)
    return report


def main(mode):
    if mode == "snapshot":
        with Capture() as mocap:
            return mocap.rest()
    if mode != "execute":
        raise ValueError("Expected snapshot or execute.")
    operator = Operator()
    data = bytearray()
    while b"\n" not in data:
        chunk = os.read(sys.stdin.fileno(), 65536)
        if not chunk or len(data) + len(chunk) > 6_000_000:
            raise ValueError("Missing or oversized playback request.")
        data.extend(chunk)
    line, _, pending = data.partition(b"\n")
    job = json.loads(line)
    if pending.strip(b"."):
        operator.stop()
    session = "whole-" + rig.identity(job["session"])
    with (Path.home() / ".spirob-experiment-hardware.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        folder = rig.ROOT / "data/staging" / session
        folder.mkdir(parents=True, exist_ok=False)
        with Capture() as mocap:
            return execute(job, folder, mocap, operator)


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1]), allow_nan=False), flush=True)
