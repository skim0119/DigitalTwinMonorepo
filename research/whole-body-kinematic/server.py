"""Loopback whole-body experiment studio. Only --live permits physical motion."""

import argparse
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import secrets
import sys
import threading
import time

from trajectories import DATA, HERE, limits, make_job, shuffle
import recordings
import twin

DIST = HERE / "frontend/dist"


def key(profile, fit):
    return (fit, json.dumps(profile, sort_keys=True, allow_nan=False))


class Run:
    def __init__(self, job):
        self.session = job["session"]
        self.duration = (len(job["targets"]) - 1) / job["rate"]
        self.last = time.monotonic()
        self.command = b"."
        self.state = dict(phase="Preparing recording", elapsed=0)
        self.lock = threading.Lock()

    def check(self):
        if time.monotonic() - self.last > 2:
            self.command = b"x"

    def heartbeat(self, phase, remaining):
        with self.lock:
            self.check()
            self.state["phase"] = phase
            if phase.split()[-1] in ("approach", "release", "settle"):
                self.state["elapsed"] = max(0, self.duration - remaining)
            return self.command

    def poll(self, path):
        with self.lock:
            self.check()
            self.last = time.monotonic()
            if path == "/stop":
                self.command = b"x"
            elif path == "/release" and self.command == b".":
                self.command = b"r"
            return dict(self.state)


class Studio:
    def __init__(self, work, live=False, registration=None):
        self.live = live
        self.work = recordings.workspace(work)
        self.registration = registration or {}
        self.lock = threading.Lock()
        self.run = None
        self.previews = OrderedDict()
        self.reset()
        # Keep Warp scratch on resident threads. Return the first preview without
        # waiting for the whole local shuffle, even on a CPU-only workstation.
        self.pool = ThreadPoolExecutor(max_workers=3)

    def reset(self, measure=False):
        self.previews.clear()
        self.revision = secrets.token_hex(16)
        self.rest = dict(source="Nominal", markers={})
        bodies = dict.fromkeys(recordings.BODIES, "Unavailable")
        if self.live and measure:
            try:
                snap = recordings.snapshot()
                for name in bodies:
                    if name not in snap["bodies"]:
                        bodies[name] = "Missing"
                    elif name in snap["updating"]:
                        bodies[name] = "Updating"
                    else:
                        bodies[name] = "Frozen"
                self.rest = twin.fit_rest(snap, self.registration)
            except Exception as exc:
                self.rest["warning"] = str(exc)
        return dict(revision=self.revision, bodies=bodies,
                    rest={k: v for k, v in self.rest.items() if k not in ("bends", "snapshot")})

    def collect(self, run, job, frames, video):
        try:
            result = recordings.collect(self.work, job, frames, video, run.heartbeat)
            state = dict(done=True, result=result)
        except Exception as exc:
            state = dict(done=True, error=str(exc))
        with self.lock, run.lock:
            run.state = state

    def check_revision(self, data):
        if data.get("revision") != self.revision:
            raise ValueError("Workspace or rest changed. Refresh the start pose.")

    def dispatch(self, path, data):
        if path in ("/poll", "/stop", "/release"):
            run = self.run
            if not run or data.get("session") != run.session:
                raise ValueError("No matching deployment.")
            return run.poll(path)
        if not self.lock.acquire(False):
            raise ValueError("A workspace operation is already in progress.")
        try:
            if self.run and not self.run.state.get("done"):
                raise ValueError("A physical recording is in progress.")
            if path == "/info":
                return dict(live=self.live, limits=limits(), **twin.geometry(),
                            **recordings.history(self.work)[1])
            if path == "/workspace":
                selected = recordings.workspace(DATA) if data.get("reset") else recordings.choose(self.work)
                if selected != self.work:
                    self.work = selected
                    self.revision = secrets.token_hex(16)
                return dict(revision=self.revision, **recordings.history(self.work)[1])
            if path == "/rest":
                return self.reset(measure=True)
            if path == "/shuffle":
                history, info = recordings.history(self.work)
                seed = secrets.randbits(48)
                return dict(seed=seed, candidates=shuffle(history, seed), **info)
            self.check_revision(data)
            if path == "/deploy":
                if not self.live:
                    raise ValueError("Offline mode cannot deploy.")
                profile, fit = data["profile"], data["fit"]
                if fit not in twin.preview.fits() or type(data.get("video")) is not bool:
                    raise ValueError("Check material and camera settings.")
                job = make_job(profile, fit=fit, initial=self.rest, seed=data.get("seed"),
                               source_session=data.get("from"), candidate=data.get("candidate"))
                self.run = Run(job)
                args = (self.run, job, self.previews.get(key(profile, fit)), data["video"])
                threading.Thread(target=self.collect, args=args).start()
                return dict(session=self.run.session)
            if path != "/simulate":
                raise ValueError("Unknown operation.")
            rest = self.rest
        finally:
            self.lock.release()
        profiles, fit = data["profiles"], data["fit"]

        def simulate():
            # A new shuffle can supersede requests waiting for a CPU slot.
            self.check_revision(data)
            return twin.simulate(profiles, fit, data["hosts"], rest)

        result = self.pool.submit(simulate).result()
        with self.lock:
            self.check_revision(data)
            for profile, frames in zip(profiles, result["frames"], strict=True):
                self.previews[key(profile, fit)] = frames
            while len(self.previews) > 12:
                self.previews.popitem(last=False)
        return result


def serve(studio, port):
    sys.path.insert(0, str(HERE.parents[1] / "experiment/frontend"))
    import loopback

    loopback.serve(port, DIST, "Whole-body kinematics", studio.dispatch, limit=131072)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Enable spirob, mocap and recording")
    parser.add_argument("--workspace", type=Path, default=DATA)
    parser.add_argument("--registration", type=Path, help="Marker offsets and base transform JSON")
    parser.add_argument("--port", type=int, default=17683)
    args = parser.parse_args()
    if not (DIST / "index.html").exists():
        parser.error("Build the whole-body frontend first. See README.md.")
    registration = json.loads(args.registration.read_text()) if args.registration else {}
    serve(Studio(args.workspace, args.live, registration), args.port)
