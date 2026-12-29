"""Plan and collect cylinder grasps. Only --live enables browser control."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import select
import shutil
import subprocess
import sys
import threading
import time
from uuid import uuid4

import numpy as np

import rig
import xrkinescope
from index_session import DATA, catalog, organize
from playback import Playback, table
from pi_run import dump, records
from camera_rig import check
from mac_control import request as camera_request

sys.path.insert(0, str(rig.ROOT / "scripts"))
import archive_staging  # noqa: E402

DEFAULT = rig.ROOT / "data/grab-cylinder/setup.json"
REMOTE = [
    "ssh",
    "-T",
    "-o",
    "BatchMode=yes",
    "-o",
    "ConnectTimeout=7",
    "spirob",
    "cd ~/spirob_py_code && .venv/bin/python -u research/grab-cylinder/pi_run.py ",
]


def remote(mode):
    return [*REMOTE[:-1], REMOTE[-1] + mode]


def load(path, calibrated=True):
    cfg = json.loads(path.read_text())
    if calibrated:
        rig.check_config(cfg)
    for cam in cfg["cameras"]:
        cam.pop("calibration_file", None)
        cam.pop("calibration", None)
    check(cfg["cameras"], False)
    return cfg


def snapshot(devices=True):
    s = json.loads(subprocess.check_output(remote("snapshot"), text=True, timeout=15))
    print("\nTracked bodies       World XYZ in mm                  XYZW")
    for name, row in sorted(s["bodies"].items()):
        if name.startswith("arm_"):
            print(
                f"{name:20s}",
                *(f"{x * 1000:8.1f}" for x in row[:3]),
                "   ",
                *(f"{x:6.3f}" for x in row[3:]),
                "" if name in s["updating"] else "frozen",
            )
    if devices:
        print("Pi video devices", *s.get("devices", []), sep="\n  ")
    return s


def present(job):
    t = np.array(job["targets"])
    cfg = job["config"]
    print(
        f"\n{cfg['cylinder']}   {cfg['length_mm']} mm long    {1 / job['ramp_scale']:.2f}× ramp speed"
    )
    print(
        f"Peak {t.max():.3f} kgf    Max slew {abs(np.diff(t, axis=0)).max() * rig.RATE:.3f} kgf/s    "
        f"Trip {cfg['trip_kgf']:.3f} kgf    {len(t) / rig.RATE:.1f} s + settling"
    )
    print(
        "Trial   Goal (side, mm, deg)     Predicted hold (mm, deg)    Turn     Result"
    )
    for i, row in enumerate(job["trials"], 1):
        p = row["prediction"]
        d, z, a = row["goal"]
        pred = (
            f"{p['axial_mm']:+.1f} mm  {p['angle_deg']:.1f}°"
            if p["angle_deg"] is not None
            else "no loaded span"
        )
        label = "matched" if p["matched"] else "wrap" if p["wrapped"] else "attempt"
        print(
            f"{i:3}      {d:+}   {z:+6.1f}   {a:5.1f}°        {pred:20s}   {p['min_turn_deg']:6.1f}°   {label}"
        )
    print("Predicted final posture distances in mm, by trial")
    print(np.round(job["posture_distance_mm"], 1))


def save_plan(job, poses, mode):
    folder = DATA / mode / job["session"]
    folder.mkdir(parents=True)
    dump(folder / "job.json", job)
    if poses is not None:
        try:
            np.savez_compressed(folder / "prediction.npz", poses=poses, hz=240)
        except (OSError, ValueError, RuntimeError) as exc:
            if not rig.reviewed_point(job):
                raise
            print(f"Force profile saved without twin preview: {exc}", file=sys.stderr)
    if "clip_targets" in job["geometry"]:
        from marker_plan import guide

        guide(job, folder, job["geometry"])
    print("Plan saved in", folder)
    return folder


class TestTime:
    def __init__(self):
        self.now = 10**10

    def monotonic_ns(self):
        return self.now

    def sleep(self, seconds):
        self.now += round(seconds * 1e9)


class TestController:
    """Synthetic telemetry solely for exercising the native interface contract."""

    def __init__(self):
        self.loads = np.full(6, rig.PRELOAD)
        self.stopped = False
        self.sent = 0

    def status(self):
        return [(float(v), round((v - rig.PRELOAD) * 100), 0) for v in self.loads]

    def command(self, targets, *, command_timeout_s, target_rates):
        if self.stopped:
            raise AssertionError("Command after stop")
        self.loads += 0.55 * (np.array(targets) - self.loads)
        self.sent += 1

    def ready(self):
        return not self.stopped

    def tightening_steps(self, i):
        return 0

    def stop(self):
        self.stopped = True


def rehearse(workers, winding=None):
    from rig_plan import fixture, prepare

    cfg, s = fixture()
    if winding is not None:
        import marker_mount

        cfg.update(marker_mount.profile())
        cfg["goals"] = [row for row in cfg["goals"] if row[0] == winding]
        for name, i in cfg["marker_links"].items():
            s["bodies"][name] = [0, 0, -marker_mount.DESIGNS[i][0] / 1000, 0, 0, 0, 1]
    job, poses = prepare(cfg, s, workers)
    present(job)
    folder = save_plan(job, poses, "rehearsals")
    clock = TestTime()
    mock = TestController()
    mocap = []
    rng = np.random.default_rng(18)

    def read():
        pose = deepcopy(job["geometry"])
        for name, row in pose.get("clip_targets", {}).items():
            pose["clip_axes"][name] = [row["front"], row["up"]]
        if session.log:
            i = int((session.log[-1]["sample"] or 0) * 4)
            for k, j in cfg["marker_links"].items():
                pose["markers_mm"][k] = (
                    poses[i, j, :3] * 1000 + rng.normal(0, 0.1, 3)
                ).tolist()
        mocap.append(dict(monotonic_ns=clock.monotonic_ns(), geometry=pose))
        return pose

    session = Playback(job, mock, read, lambda: None, clock)
    result = session.execute()
    records(folder / "trials.jsonl", table(job, session))
    records(folder / "controls.jsonl", session.log)
    records(folder / "synthetic_markers.jsonl", mocap)
    dump(
        folder / "summary.json",
        dict(
            simulation=True,
            status=result,
            events=session.events,
            completed=session.completed,
            commands=mock.sent,
            final_status=session.final_status,
        ),
    )
    print(
        f"Offline rehearsal {result}. {len(session.completed)} trials and {mock.sent} force samples. No devices opened."
    )


def export_video(folder, destination):
    if not destination.is_dir():
        raise ValueError("Video destination must be mounted and writable")
    output = destination / folder.name
    output.mkdir()
    for src in folder.iterdir():
        if src.is_dir() and rig.CAMERA.fullmatch(src.name):
            shutil.copytree(src, output / src.name)
            for f in src.iterdir():
                if archive_staging.digest(f) != archive_staging.digest(
                    output / src.name / f.name
                ):
                    raise IOError(f"Video backup mismatch on {f.name}")
    print("Verified video backup in", output)


def spirob_available():
    try:
        return subprocess.run(
            [*REMOTE[:-1], "true"], timeout=4, stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        ).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def home(operator):
    session = str(uuid4())
    result = exchange("home", dict(session=session), operator)
    archive_staging.archive("grab-" + session)
    return result


def exchange(mode, job, operator=None, *, endpoint=None):
    # The job is immutable after launch. Only stop / release and heartbeat bytes follow.
    raw = (json.dumps(job, separators=(",", ":"), allow_nan=False) + "\n").encode()
    proc = subprocess.Popen(
        remote(mode) if endpoint is None else endpoint,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        start_new_session=True,
    )
    data = []
    progress = {}

    def listen():
        for line in proc.stdout:
            if line.startswith(b"@"):
                progress.update(json.loads(line[1:]), received=time.monotonic())
            else:
                data.append(line)

    reader = threading.Thread(target=listen)
    reader.start()
    try:
        proc.stdin.write(raw)
        proc.stdin.flush()
        started = time.monotonic()
        duration = (
            job.get("seconds", len(job.get("targets", [])) / rig.RATE)
            if mode != "check"
            else 5
        )
        if mode == "execute" and operator is None:
            print(
                "Ctrl+C requests a stop. Type release and press Enter for a controlled return."
            )
        message = b"" if mode == "home" else b"."
        while proc.poll() is None:
            try:
                # Never queue permission to move while PID_multi is starting.
                if mode != "home" or progress or message == b"x":
                    proc.stdin.write(message)
                    proc.stdin.flush()
                elapsed = time.monotonic() - started
                eta = duration + 3 - elapsed
                status = mode
                if progress:
                    status = progress["phase"]
                    if progress.get("trial"):
                        status = f"{progress['trial']}/{len(job['trials'])} {status}"
                    eta = progress["remaining"] - (
                        time.monotonic() - progress["received"]
                    )
                print(
                    f"\r{status:26s}  {elapsed:.0f} s elapsed   ~{max(0, eta):.0f} s left + settling and transfer   ",
                    end="",
                    flush=True,
                )
                message = b"."
                if operator is not None:
                    time.sleep(0.15)
                    message = operator(status, max(0, eta))
                elif sys.stdin.isatty() and select.select([sys.stdin], [], [], 0.15)[0]:
                    text = sys.stdin.readline().strip()
                    message = b"r" if text == "release" else b"x"
                elif not sys.stdin.isatty():
                    time.sleep(0.15)
            except KeyboardInterrupt:
                print("\nStopping. Waiting for the Pi to close the session.")
                message = b"x"
            except BrokenPipeError:
                break
    finally:
        try:
            proc.stdin.close()
        except BrokenPipeError:
            pass
        reader.join()
        proc.stdout.close()
        proc.wait()
        print()
    if proc.returncode or not data or not data[0]:
        raise RuntimeError(
            f"Pi connection ended with code {proc.returncode}. Check controller and loads locally."
        )
    return json.loads(data[-1])


def camera_clock():
    """Pair laptop JPEG arrival times with Pi monotonic experiment timestamps."""
    with subprocess.Popen(
        [
            *REMOTE[:-1],
            """python3 -u -c 'import sys,time
for line in sys.stdin: print(time.monotonic_ns())'""",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as proc:
        pairs = []
        try:
            for _ in range(10):
                start = time.monotonic_ns()
                proc.stdin.write("ping\n")
                proc.stdin.flush()
                if not select.select([proc.stdout], [], [], 8)[0]:
                    raise RuntimeError("Pi clock timeout")
                pi = int(proc.stdout.readline())
                end = time.monotonic_ns()
                pairs.append((end - start, pi - (start + end) // 2))
        finally:
            proc.stdin.close()
        rtt, delta = min(pairs)
        return dict(pi_minus_mac_ns=delta, round_trip_ns=rtt)


WORKSPACE = None


def collect(mode, job, dest, mac=False, operator=None):
    from index_session import recording_name

    if mode != "execute":
        return _collect(mode, job, dest, mac, operator)
    data = WORKSPACE or DATA
    if WORKSPACE and not data.is_dir():
        raise ValueError("Recording workspace disconnected. Reconnect it or choose another folder.")
    meta = dict(session=job["session"], wall_ns=time.time_ns(), archive="pending",
                cameras=job.get("xrkinescope", []))
    folder = data / "recordings" / recording_name(meta)
    if folder.parent.is_symlink():
        raise ValueError("Recording directories cannot be links.")
    if any(next((data / group).glob("*_" + job["session"]), None)
           for group in ("recordings", "trash")):
        raise ValueError("Session already exists. Prepare a new recording.")
    folder.mkdir(parents=True)

    def update(**fields):
        meta.update(fields)
        temp = folder / ".session.tmp"
        dump(temp, meta)
        temp.replace(folder / "session.json")

    update(status="preparing")
    try:
        job["external_workspace"] = data != DATA
        prediction = DATA / "plans" / job["session"] / "prediction.npz"
        if prediction.is_file():
            shutil.copy2(prediction, folder / "prediction.npz")
        video = None
        if meta["cameras"]:
            video = folder / "video"
            video.mkdir()
        return _collect(mode, job, dest, mac, operator, data, video, update)
    except BaseException as exc:
        if meta["status"] in ("preparing", "recording"):
            meta["status"] = "failed"
        update(error=str(exc))
        raise


def _collect(mode, job, dest, mac, operator, data=None, video=None, update=None):
    key = "grab-" + job["session"]
    if job.get("xrkinescope") and (mac or job["config"]["cameras"]):
        raise ValueError("Choose only one recording service")
    recording = None
    if mac:
        if job["config"]["cameras"]:
            raise ValueError("Use an empty Pi cameras list with --mac-cameras")
        state = camera_request("status")
        if state["session"]:
            raise RuntimeError("Laptop recorder already in use")
        job["mac_cameras"] = state["cameras"]
        job["camera_clock"] = camera_clock()
        recording = camera_request("start", job["session"])
        print("Laptop video", recording["folder"])
    print("Pi staging session", key, flush=True)
    try:
        try:
            with xrkinescope.record(job if mode == "execute" else {}, video) as issues:
                if update:
                    update(status="recording", takes=job.get("xr_takes", {}))
                summary = (
                    exchange(mode, job, operator) if operator else exchange(mode, job)
                )
            if issues:
                summary["video_interruption"] = " · ".join(issues)
        finally:
            if recording:
                try:
                    recording = camera_request("stop", job["session"])
                except (OSError, RuntimeError, ValueError) as exc:
                    print("Verify laptop recording", recording["folder"], exc)
                    recording["error"] = str(exc)
        if summary["session"] != job["session"] or "closed_ns" not in summary:
            raise RuntimeError("Missing Pi session close report")
        if update:
            update(status=summary["status"], closed_ns=summary["closed_ns"],
                   video_interruption=summary.get("video_interruption"), error=summary.get("error"))
        print(
            f"{summary['status']}    {len(summary.get('completed', []))} completed    "
            f"{summary.get('commands', 0)} commands    {summary['mocap_frames']} mocap frames"
        )
        if summary.get("final_status"):
            print(
                "Final readings in kgf",
                *[f"{r[0]:.3f}" for r in summary["final_status"]],
            )
        if summary.get("aux_missing"):
            print("Missing auxiliary samples", summary["aux_missing"])
        if summary.get("video_interruption"):
            print("Video interruption", summary["video_interruption"])
        if summary.get("error"):
            print("Run issue", summary["error"])
        for c in summary.get("video", []):
            print(
                c["name"],
                c["frames"],
                "frames,",
                c["interval_gaps"],
                "interval gaps",
                c["issue"] or "",
            )
        path = archive_staging.archive(key) / key
        if recording:
            recording["clock"] = job["camera_clock"]
            dump(path / "laptop-video.json", recording)
            video = Path(recording["folder"])
            if video.is_dir():
                dump(video / "clock.json", job["camera_clock"])
                (path / "laptop-video").symlink_to(video, target_is_directory=True)
            for name, info in recording.get("cameras", {}).items():
                print(name, info["frames"], "frames", info["error"] or "saved")
            if recording.get("error") or any(
                info["error"] for info in recording.get("cameras", {}).values()
            ):
                summary["video_interruption"] = "Laptop video incomplete"
                print(summary["video_interruption"])
    except BaseException:
        print(
            f"After verifying all Pi writers have closed, recover any staged files with\npython3 scripts/archive_staging.py {key}"
        )
        raise
    print("Session folder", organize(path, data or DATA))
    if mode == "execute":
        update(archive="verified")
        catalog(data)
    if dest and job["config"]["cameras"]:
        export_video(path, dest)
    return summary


def plan_snapshot(cfg, s, workers):
    from rig_plan import prepare

    if s is None:
        raise ValueError("Refresh the setup first")
    missing = rig.required(cfg) - set(s["updating"])
    if missing:
        raise ValueError(
            "Refresh missing or frozen bodies " + ", ".join(sorted(missing))
        )
    g = rig.geometry(s["bodies"], cfg)
    print(
        "Base-relative center in mm",
        np.round(g["center_mm"], 2),
        "axis",
        np.round(g["axis"], 3),
    )
    job, poses = prepare(cfg, s, workers)
    present(job)
    save_plan(job, poses, "plans")
    return job


def check_clips(job):
    from marker_plan import guide

    state = snapshot()
    missing = rig.required(job["config"]) - set(state["updating"])
    if missing:
        raise ValueError("Missing or frozen bodies " + ", ".join(sorted(missing)))
    measured = rig.geometry(state["bodies"], job["config"])
    if not guide(job, DATA / "plans" / job["session"], measured):
        raise ValueError(
            "Adjust the clips with drives off, then check alignment again."
        )
    rig.consistent(measured, job["geometry"], opening=True)
    print("All four clips aligned.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    for flag, help_text in {
        "init": "Create a local setup template without overwriting an existing one",
        "scan": "Read one Pi mocap snapshot and list camera devices",
        "rehearse": "Exercise the full planner and fake controller offline",
        "plan": "Plan from a live snapshot without opening the controller",
        "check": "Plan and check equipment at rest without sending commands",
        "gui": "Open the simulation planner without physical control",
        "live": "Open the live R20 planner with automatic tip detection and optional XRKineScope",
    }.items():
        mode.add_argument("--" + flag, action="store_true", help=help_text)
    mode.add_argument(
        "--capture", type=float, metavar="SECONDS", help="Only cameras and mocap"
    )
    p.add_argument(
        "--profile",
        type=Path,
        help="Setup JSON. With --live, select the profile-based planner instead of R20.",
    )
    p.add_argument(
        "--video-dir",
        type=Path,
        help="Also copy verified recordings to this mounted directory",
    )
    p.add_argument(
        "--mac-cameras", action="store_true", help="Use the laptop camera service"
    )
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--port", type=int, default=17682)
    p.add_argument(
        "--clip-demo",
        type=int,
        choices=(-1, 1),
        help="Rehearse two grabs with four R2 clips, by winding",
    )
    args = p.parse_args()
    if args.profile is None and (not args.live or args.mac_cameras):
        args.profile = DEFAULT
    if args.clip_demo is not None and not args.rehearse:
        p.error("--clip-demo requires --rehearse")
    if args.video_dir and not args.video_dir.is_dir():
        p.error("Mount the requested video directory first")
    if args.init:
        args.profile.parent.mkdir(parents=True, exist_ok=True)
        with args.profile.open("x") as f:
            json.dump(rig.profile(), f, indent=2)
        print("Fill the measured setup fields in", args.profile)
    elif args.scan:
        snapshot()
    elif args.rehearse:
        rehearse(args.workers, args.clip_demo)
    elif args.live or args.gui:
        import planner_web

        planner_web.serve(args, sys.modules[__name__])
    elif args.capture is not None:
        cfg = load(args.profile, False)
        if not (cfg["cameras"] or args.mac_cameras) or not 0 < args.capture <= 600:
            p.error("Choose cameras and a duration in (0,600] seconds")
        report = collect(
            "capture",
            dict(config=cfg, seconds=args.capture, session=str(uuid4())),
            args.video_dir,
            args.mac_cameras,
        )
        if (
            report["status"] != "captured"
            or report.get("video_interruption")
            or any(c["issue"] for c in report["video"])
        ):
            raise SystemExit(1)
    else:
        job = plan_snapshot(load(args.profile), snapshot(), args.workers)
        if (
            args.check
            and collect("check", job, args.video_dir, args.mac_cameras)["status"]
            != "checked"
        ):
            raise SystemExit(1)


if __name__ == "__main__":
    try:
        main()
    except (
        RuntimeError,
        ValueError,
        KeyError,
        OSError,
        subprocess.SubprocessError,
    ) as error:
        raise SystemExit(str(error)) from error
