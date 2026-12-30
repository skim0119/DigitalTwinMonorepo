"""Workstation acquisition, verified Pi archives and per-workspace history."""

from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np

from trajectories import Coverage, DATA, SCHEMA, features, rig, validate_job
import collect_rig
from index_session import nearest, read
import archive_staging
import xrkinescope
import pose_quality
import experiment_log
from video import encode

BODIES = ("arm_base", "arm_L1", "arm_L2", "arm_L3", "arm_tip")


def endpoint(mode):
    return [*collect_rig.REMOTE[:-1],
            "cd ~/spirob_py_code && .venv/bin/python -u research/whole-body-kinematic/pi_capture.py " + mode]


def snapshot():
    r = subprocess.run(endpoint("snapshot"), text=True, capture_output=True, timeout=14)
    if r.returncode:
        raise RuntimeError((r.stderr.splitlines() or ["No response from spirob."])[-1])
    return json.loads(r.stdout)


def workspace(path):
    root = DATA.parent.resolve()
    folder = Path(path).expanduser().resolve()
    if folder.is_relative_to(root / "archives"):
        raise ValueError("Choose a recording folder outside the verified Pi archives.")
    if not folder.is_relative_to(root) and not folder.is_dir():
        raise ValueError(f"Recording folder unavailable. Connect the drive or create {folder}.")
    if (folder / "recordings").is_symlink():
        raise ValueError("Choose a workspace without a linked recordings folder.")
    (folder / "recordings").mkdir(exist_ok=True, parents=folder.is_relative_to(root))
    return folder


def choose(current):
    result = subprocess.run([
        "osascript", "-e", "on run argv", "-e",
        'POSIX path of (choose folder with prompt "Choose a recording folder" default location POSIX file (item 1 of argv))',
        "-e", "end run", str(current if current.is_dir() else DATA.parent),
    ], text=True, capture_output=True)
    if result.returncode:
        if "(-128)" in result.stderr:
            return current
        raise ValueError("Folder picker unavailable. Set --workspace when launching.")
    return workspace(result.stdout.rstrip("\n"))


def aligned(folder):
    """Retain every controller sample and expose gaps in the nearest pose stream."""
    controls = list(read(folder / "controls.jsonl"))
    mocap = list(read(folder / "mocap.jsonl"))
    times = np.asarray([c["monotonic_ns"] for c in controls], dtype=np.int64)
    stamps = np.asarray([m["monotonic_ns"] for m in mocap], dtype=np.int64)
    raw = np.full((len(mocap), len(BODIES), 7), np.nan)
    for i, frame in enumerate(mocap):
        for j, name in enumerate(BODIES):
            pose = frame["bodies"].get(name)
            if pose is not None and len(pose) == 7:
                raw[i, j] = pose
    pairs = nearest(stamps, times)
    poses = np.full((len(times), len(BODIES), 7), np.nan)
    age = np.full(len(times), np.nan)
    for i, (row, offset) in enumerate(pairs):
        if row == "":
            continue
        age[i] = offset
        if abs(offset) <= pose_quality.MATCH_MS:
            poses[i] = raw[row]
    signals = {key: np.asarray([c[key] for c in controls]).reshape(-1, 6)
               for key in ("target_kgf", "measured_kgf", "motor_steps")}
    samples = np.asarray([c["sample"] for c in controls], dtype=float)
    np.savez_compressed(folder / "samples.npz", monotonic_ns=np.asarray(times, np.int64),
                        sample=samples, body_names=BODIES, world_m_xyzw=poses,
                        pose_minus_command_ms=age, **signals)
    commanded = np.isfinite(samples)
    active_times = times[commanded]
    return dict(samples=int(commanded.sum()),
                recorded_s=float((active_times[-1] - active_times[0]) / 1e9) if len(active_times) else 0,
                poseQuality=pose_quality.report(BODIES, active_times, poses[commanded], stamps, raw),
                poses=dict(zip(BODIES, np.isfinite(poses[commanded]).all(2).sum(0).tolist())))


@lru_cache(maxsize=1024)
def recorded_cells(path, mtime_ns, size):
    rows = [row["target_kgf"] for row in read(path) if row.get("sample") is not None]
    return features(rows) if rows else None


def history(folder):
    coverage = Coverage()
    sessions = []
    skipped = 0
    for file in sorted((folder / "recordings").glob("*/session.json"), reverse=True):
        if file.parent.is_symlink() or file.is_symlink():
            continue
        try:
            meta = json.loads(file.read_text())
            if meta.get("schema") != SCHEMA:
                continue
            if not all(k in meta for k in ("time", "profile", "session", "status")):
                raise ValueError("Incomplete session metadata.")
            path = file.with_name("controls.jsonl")
            if path.is_file() and not path.is_symlink():
                stat = path.stat()
                cells = recorded_cells(path, stat.st_mtime_ns, stat.st_size)
                if cells:
                    coverage.add(cells)
            sessions.append(meta)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            skipped += 1
    return coverage, dict(recordings=sessions, skipped=skipped, bins=len(coverage.counts[0]),
                          workspace=str(folder), defaultWorkspace=str(DATA))


def finalize_video(folder, takes):
    """Wait for camera writers to close before encoding independent takes."""
    deadline = time.monotonic() + 60
    while True:
        cameras = {c["id"]: c for c in xrkinescope.request()["cameras"]}
        if all(cam in cameras and not cameras[cam].get("saving")
               and not cameras[cam]["recording"] for cam in takes):
            break
        if time.monotonic() >= deadline:
            raise RuntimeError("Camera still busy or disconnected. Check the original video folders.")
        time.sleep(.25)

    def finish(cam):
        take = takes[cam]
        source = folder / cam
        if source.name != cam or cam in (".", "..") or source.is_symlink():
            raise ValueError("Invalid camera folder.")
        files = list(source.glob("clip-*.json"))
        if len(files) != 1:
            raise ValueError(f"Expected one camera metadata file in {source}.")
        sidecar = files[0]
        clip = sidecar.with_suffix(".mp4")
        if sidecar.is_symlink() or clip.is_symlink() or not clip.is_file():
            raise ValueError(f"Expected a local recording in {source}.")
        data = json.loads(sidecar.read_text())
        if (data["camera"] != cam or data["takeId"] != take["takeId"]
                or data["file"] != str(clip.relative_to(folder)) or not clip.stat().st_size):
            raise ValueError(f"Check camera and take ID for {sidecar}.")
        dest = folder / f"{cam}_{clip.name}"
        if dest.exists() or dest.is_symlink() or dest.with_suffix(".json").exists():
            raise FileExistsError(dest)
        bitrate = encode(clip, dest)
        data["file"] = dest.name
        target = dest.with_suffix(".json")
        with target.open("x") as stream:
            json.dump(data, stream, separators=(",", ":"), allow_nan=False)
        take.update(file="video/" + dest.name, metadata="video/" + target.name,
                    target_bps=8_000_000, saved_bps=bitrate)
        clip.unlink()
        sidecar.unlink()
        if not any(source.iterdir()):
            source.rmdir()

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(finish, takes))


def collect(work, job, video, operator):
    validate_job(job)
    if not work.is_dir() or workspace(work) != work:
        raise ValueError("Recording folder disconnected. Choose a workspace again.")
    session = job["session"]
    key = "whole-" + session
    now = datetime.now(timezone.utc)
    folder = work / "recordings" / (now.strftime("%Y%m%d_%H%M%SZ_") + session)
    folder.mkdir()
    if not work.is_relative_to(DATA.parent.resolve()):
        # Also keep recordings private when the selected drive contains a Git checkout.
        (folder / ".gitignore").write_text("*\n")
    meta = dict(schema=SCHEMA, session=session, time=now.isoformat(), name=folder.name,
                batch=job.get("batch"), notes=job.get("notes", ""), commit=experiment_log.revision(),
                profile=job["profile"], fit=job.get("fit"), video=video, archive="pending")

    def update(**fields):
        meta.update(fields)
        path = folder / ".session.tmp"
        path.write_text(json.dumps(meta, allow_nan=False, indent=2))
        path.replace(folder / "session.json")

    update(status="preparing")
    try:
        for suffix in ("jsonl", "csv"):
            log = work / ("experiment_log." + suffix)
            if log.is_symlink():
                raise ValueError("Choose a workspace without linked experiment logs.")
            with log.open("a"):
                pass
    except Exception as exc:
        update(status="failed", error=str(exc))
        raise
    try:
        if video:
            if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
                raise RuntimeError("Install FFmpeg and ffprobe for 8 Mbps video recording.")
            job["xrkinescope"] = xrkinescope.available()
            (folder / "video").mkdir()
        interrupted = None
        with xrkinescope.record(job, folder / "video") as issues:
            if operator("connecting", 0) != b".":
                raise RuntimeError("Operator disconnected before deployment.")
            update(status="recording", takes=job.get("xr_takes", {}))
            try:
                report = collect_rig.exchange("execute", job, operator, endpoint=endpoint("execute"))
                if report["session"] != session or "closed_ns" not in report:
                    raise RuntimeError("Missing Pi close report.")
            except Exception as exc:
                # Never replay the request. A closed session may still be
                # recoverable via the archive helper's independent locked SSH.
                interrupted = str(exc)
                report = dict(status="interrupted", error=interrupted)
        update(status=report["status"], error=report.get("error"), videoIssues=issues,
               mocapError=report.get("mocap_error"), final=report.get("final_status"))
        operator("archiving", 0)
        archive = archive_staging.archive(key) / key
        update(archive=str(archive))
        for source in archive.iterdir():
            shutil.copy2(source, folder / source.name)
        if interrupted and (folder / "summary.json").is_file():
            closed = json.loads((folder / "summary.json").read_text())
            update(status=closed["status"], final=closed.get("final_status"),
                   mocapError=closed.get("mocap_error"))
        if video and not issues:
            operator("Encoding video at 8 Mbps", 0)
            try:
                finalize_video(folder / "video", job["xr_takes"])
            except Exception as exc:
                issues.append(f"Check video folder · {exc}")
        update(**aligned(folder))
        return meta
    except Exception as exc:
        if meta["status"] == "recording" or ("final" in meta and meta["archive"] == "pending"):
            error = " ".join(filter(None, (meta.get("error"), str(exc),
                     f"Verify controller and closed files on spirob in data/staging/{key}.")))
        else:
            error = str(exc)
        update(status="failed" if "final" not in meta else meta["status"], error=error)
        raise RuntimeError(error) from exc
    finally:
        experiment_log.append(work, job, meta, BODIES)
