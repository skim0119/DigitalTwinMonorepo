"""Loopback whole-body experiment studio. Only --live permits physical motion."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import secrets
import sys
import threading
import time

from trajectories import DATA, HERE, PEAK, RATE, limits, make_job, shuffle
import recordings
import presets
import twin

DIST = HERE / "frontend/dist"


class Run:
    def __init__(self, job=None):
        self.session = job["session"] if job else secrets.token_hex(16)
        self.duration = (len(job["targets"]) - 1) / job["rate"] if job else 0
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
        self.cases = presets.catalog()
        self.work = recordings.workspace(work)
        self.registration = registration or {}
        self.lock = threading.Lock()
        self.run = None
        self.reset()
        # Keep Warp scratch on resident threads. Return the first preview without
        # waiting for the whole local shuffle, even on a CPU-only workstation.
        self.pool = ThreadPoolExecutor(max_workers=3)

    def reset(self, measure=False):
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

    def collect(self, run, job, video, batch=None):
        try:
            if batch:
                self.collect_batch(run, video, **batch)
                state = dict(run.state, done=True)
            else:
                result = recordings.collect(self.work, job, video, run.heartbeat)
                state = dict(done=True, result=result)
        except Exception as exc:
            state = dict(run.state, done=True, error=str(exc))
        with self.lock, run.lock:
            run.state = state

    def collect_batch(self, run, video, counts, fit, notes, cases=None):
        plan = cases or [i / 2 for i, count in enumerate(counts, 1) for _ in range(count)]
        progress = dict(id=run.session, total=len(plan), completed=0, recorded_s=0)
        with run.lock:
            run.state["batch"] = progress.copy()
        if not cases:
            history, _ = recordings.history(self.work)
        result = None
        for trial, item in enumerate(plan, 1):
            if run.heartbeat("Generating motion", 0) != b".":
                break
            batch = dict(id=run.session, trial=trial, total=len(plan))
            if cases:
                profile = self.case_profile(item)
                batch["case"] = progress["case"] = item
                job = make_job(profile, fit=fit, batch=batch, notes=notes)
            else:
                seed = secrets.randbits(48)
                profile = shuffle(history, seed, item)[0]["profile"]
                batch["counts"] = counts
                progress["cap"] = item
                job = make_job(profile, fit=fit, seed=seed, candidate=0, batch=batch, notes=notes)
            with run.lock:
                run.check()
                if run.command != b".":
                    break
                run.duration = profile["ticks"][-1] / RATE
                progress.update(trial=trial)
                run.state.update(phase="Preparing recording", elapsed=0, batch=progress.copy())
            result = recordings.collect(self.work, job, video, run.heartbeat)
            progress["recorded_s"] += result.get("recorded_s", 0)
            if result.get("poseQuality"):
                bodies = result["poseQuality"]["aligned"]["bodies"]
                progress["missing"] = {name: body["percent"] for name, body in bodies.items()}
            if result["status"] == "complete":
                progress["completed"] += 1
            with run.lock:
                run.state["batch"] = progress.copy()
            if result["status"] != "complete" or result.get("error") or result.get("videoIssues"):
                break
            if cases:
                continue
            if trial == len(plan) or run.heartbeat("Updating coverage", 0) != b".":
                break
            path = self.work / "recordings" / result["name"] / "controls.jsonl"
            stat = path.stat()
            cells = recordings.recorded_cells(path, stat.st_mtime_ns, stat.st_size)
            if not cells:
                raise ValueError("No recorded targets. Batch stopped.")
            history.add(cells)
        if result is not None:
            with run.lock:
                run.state["result"] = result

    def case_profile(self, name):
        return presets.build(dict(self.cases[name]["options"], case=name))

    def check_revision(self, data):
        if data.get("revision") != self.revision:
            raise ValueError("Workspace or rest changed. Refresh the start pose.")

    def dispatch(self, path, data):
        if path == "/encoding":
            return recordings.video_queue.progress()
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
                return dict(live=self.live, limits=limits(), cases=self.cases, **twin.geometry(),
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
                candidates = shuffle(history, seed, data.get("maxTendon", PEAK))
                return dict(seed=seed, candidates=candidates, **info)
            self.check_revision(data)
            if path == "/preset":
                if data["options"]["kind"] in self.cases:
                    return self.case_profile(data["options"]["kind"])
                return presets.build(data["options"])
            if path in ("/deploy", "/batch"):
                if not self.live:
                    raise ValueError("Offline mode cannot deploy.")
                fit = data["fit"]
                notes = data.get("notes", "")
                if not isinstance(notes, str) or len(notes) > 500:
                    raise ValueError("Use up to 500 characters for notes.")
                if fit not in twin.preview.fits() or type(data.get("video")) is not bool:
                    raise ValueError("Check material and camera settings.")
                batch = job = None
                if path == "/batch" and "cases" in data:
                    cases = data["cases"]
                    if (not isinstance(cases, list) or not cases or "counts" in data
                            or any(not isinstance(k, str) or k not in self.cases for k in cases)
                            or len(set(cases)) != len(cases)):
                        raise ValueError("Choose distinct presets from the current catalog.")
                    batch = dict(counts=None, cases=cases, fit=fit, notes=notes)
                elif path == "/batch":
                    counts = data["counts"]
                    if (not isinstance(counts, list) or len(counts) != int(PEAK * 2)
                            or any(type(n) is not int or n < 0 for n in counts)
                            or not 1 <= sum(counts) <= 1000):
                        raise ValueError("Choose 1–1000 trajectories using whole counts.")
                    batch = dict(counts=counts, fit=fit, notes=notes)
                else:
                    job = make_job(data["profile"], fit=fit, initial=self.rest, seed=data.get("seed"),
                                   source_session=data.get("from"), candidate=data.get("candidate"), notes=notes)
                self.run = Run(job)
                args = (self.run, job, data["video"], batch)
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
