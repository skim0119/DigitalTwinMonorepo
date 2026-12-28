"""Match the measured tip to the predicted ball at the commanded sample."""

import json
import stat
from zipfile import BadZipFile
import numpy as np

import preview
import rig
from point_trial import ball


def recording_sizes(folder):
    """Logical bytes in this recording, excluding links to external files."""
    streams = {"mocap.jsonl": "mocap", "controls.jsonl": "controls",
               "auxiliary.jsonl": "auxiliary"}
    sizes = {"total": 0}
    try:
        for path in folder.rglob("*"):
            info = path.lstat()
            if stat.S_ISREG(info.st_mode):
                sizes["total"] += info.st_size
                if path.parent == folder and path.name in streams:
                    sizes[streams[path.name]] = info.st_size
    except OSError:
        return None
    return sizes


def recordings(data, *, trash=False, archives=True):
    deleted = {path.parent.name.rsplit("_", 1)[-1]: path
               for path in (data / "trash").glob("*/summary.json")}
    if trash:
        paths = deleted
    else:
        paths = {path.parent.name.removeprefix("grab-"): path
                 for path in (data.parent / "archives").glob("grab-*/grab-*/summary.json")} if archives else {}
        for path in (data / "recordings").glob("*/summary.json"):
            paths[path.parent.name.rsplit("_", 1)[-1]] = path
        for uid in deleted:
            paths.pop(uid, None)
    for path in sorted(paths.values(), key=lambda p: p.stat().st_mtime, reverse=True):
        folder = path.parent
        summary = json.loads(path.read_text())
        if summary.get("mode") != "execute" or summary.get("simulation", True):
            continue
        session = rig.identity(summary["session"])
        try:
            job = json.loads((folder / "job.json").read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            # An incomplete archive cannot supply a profile for reuse.
            continue
        if job.get("external_workspace") and folder.name.startswith("grab-"):
            continue
        if (
            job["session"] == session
            and job["config"].get("point_tip")
            and len(job["trials"]) == 1
        ):
            yield (
                dict(
                    id=session,
                    bytes=recording_sizes(folder),
                    managed=folder.parent == data / "recordings",
                    tracking=bool(job.get("feedback")),
                    side=job["trials"][0].get("approach"),
                    status=summary["status"],
                    commands=summary.get("commands", 0) if job.get("record", {}).get("controls", True) else 0,
                    wall_ms=summary["wall_ns"] // 1_000_000,
                ),
                folder,
            )


def interpolate(query, t, xyz, gap):
    """Never fill long dropouts or extrapolate after an early stop."""
    valid = (query >= t[0]) & (query <= t[-1])
    right = np.searchsorted(t, query).clip(1, len(t) - 1)
    valid &= (
        (t[right] - t[right - 1] <= gap) | (query == t[right]) | (query == t[right - 1])
    )
    result = np.column_stack([np.interp(query, t, value) for value in xyz.T])
    result[~valid] = np.nan
    return result


def valid_poses(poses, samples):
    return (isinstance(poses, np.ndarray) and poses.ndim == 3
            and poses.shape[:2] == (samples * 4, len(preview.LENGTHS))
            and poses.shape[2] >= 3 and poses.dtype.kind == "f"
            and np.isfinite(poses).all())


def saved_poses(data, job, folder=None):
    """A missing or damaged comparison file does not invalidate recorded forces."""
    try:
        path = data / "plans" / rig.identity(job["session"]) / "prediction.npz"
        if folder and (folder / "prediction.npz").is_file():
            path = folder / "prediction.npz"
        with np.load(path) as plan:
            poses = plan["poses"]
    except (OSError, ValueError, KeyError, EOFError, BadZipFile):
        return None
    return poses if valid_poses(poses, len(job["targets"])) else None


def historical_view(data, job, previous=None):
    """Display an archived rollout without attaching it to the new rig job."""
    trial = job["trials"][0]
    parent = (trial.get("source") or {}).get("parent_session")
    seen = set()
    while isinstance(parent, str) and parent not in seen:
        seen.add(parent)
        try:
            folder = data / "plans" / rig.identity(parent)
            if previous is None:
                previous = json.loads((folder / "job.json").read_text())
            old = previous["trials"][0]
            if (previous["session"] != parent or len(previous["targets"]) != len(job["targets"])
                    or any(old.get(k) != trial.get(k) for k in ("start", "hold", "release", "stop"))):
                break
            poses = saved_poses(data, previous)
            if poses is not None:
                result = view(job, poses, reference_config=previous["config"])
                result["trials"][0]["trajectory_session"] = parent
                return result
            parent = (old.get("source") or {}).get("parent_session")
            previous = None
        except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError):
            break
    return view(job, None)


def view(job, poses, folder=None, *, reference_config=None):
    tr = job["trials"][0]
    cfg = job["config"]
    has_preview = valid_poses(poses, len(job["targets"]))
    points = ball(poses, reference_config or cfg) if has_preview else None
    frames = preview.frames(poses, tr) if has_preview else []
    data = dict(
        trials=[dict(tr, frames=frames,
                     planned=points[3::12].round(2).tolist() if has_preview else None)],
        peak=float(np.max(job["targets"])),
        duration=len(job["targets"]) / rig.RATE,
    )
    if folder is None:
        import point_profile

        return dict(data, session=job["session"], profile=point_profile.describe(job))

    feedback = job.get("feedback") or {}
    reference = feedback.get("reference_mm")
    if reference is not None:
        data["trials"][0]["planned"] = reference[::3]
        data["trials"][0]["frames"] = feedback.get("frames_mm", frames)

    def read(name):
        with (folder / (name + ".jsonl")).open() as f:
            for line in f:
                yield json.loads(line)

    record = job.get("record", {})
    controls = record.get("controls", True)
    mocap = record.get("mocap", True)
    ctrl = [
        c
        for c in read("controls" if controls else "timing")
        if c["trial"] == tr["uuid"] and c["sample"] is not None
    ] if controls or mocap else []
    names = rig.required(cfg)
    rows = [z for z in read("mocap") if names <= z["bodies"].keys()] if mocap else []
    info = json.loads((folder / "summary.json").read_text())
    data["recording"] = dict(
        session=job["session"],
        tracking=reference is not None,
        status=info["status"],
        path=str(folder),
        valid=len(rows),
        frames=info["mocap_frames"],
        error=info.get("error"),
        cameras=job.get("xrkinescope", []),
        record=record,
        commands=len(ctrl),
    )
    if ctrl:
        data["recording"].update(
            command_seconds=(ctrl[-1]["monotonic_ns"] - ctrl[0]["monotonic_ns"]) * 1e-9,
            plan_seconds=(ctrl[-1]["sample"] - tr["start"]) / rig.RATE,
        )
    if controls and ctrl:
        data["recording"]["peak"] = float(np.max([z["measured_kgf"] for z in ctrl]))
    if len(ctrl) < 2 or len(rows) < 2:
        return data
    poses_mm = [rig.geometry(z["bodies"], cfg) for z in rows]
    xyz = np.array([g["markers_mm"]["arm_tip"] for g in poses_mm])
    sample = np.array([c["sample"] for c in ctrl])
    timeline = np.array([z["monotonic_ns"] for z in ctrl])
    times = np.array([z["monotonic_ns"] for z in rows])
    if "r20_balls_mm" in poses_mm[0]:
        # Only reported pairs during actual commands. Never bridge a dropout.
        active = (times >= timeline[0]) & (times <= timeline[-1])
        if active.any():
            centers = np.array([g["r20_balls_mm"] for g in poses_mm])
            gaps = np.linalg.norm(xyz[:, None] - centers, axis=2).min(axis=1)
            closest = int(np.argmin(np.where(active, gaps, np.inf)))
            data["recording"].update(
                marker_spacing_mm=float(gaps[closest]),
                closest_sample=float(np.interp(times[closest], timeline, sample)),
            )
    measured = interpolate(timeline, times, xyz, 50_000_000)
    ticks = np.arange(0 if reference is not None else .75, len(job["targets"]), 3)
    track = interpolate(ticks, sample, measured, 4)
    data["trials"][0]["measured"] = [
        p.round(2).tolist() if np.isfinite(p).all() else None for p in track
    ]
    if reference is not None:
        predicted = interpolate(sample, np.arange(len(reference)), np.asarray(reference), 1)
    elif not has_preview:
        return data
    else:
        predicted = interpolate(sample, np.arange(len(points)) / 4, points, 1)
    errors = np.linalg.norm(predicted - measured, axis=1)
    good = np.isfinite(errors)
    held = good & (sample >= tr["hold"]) & (sample < tr["release"])
    if good.any():
        data["recording"].update(
            rms_mm=float(np.sqrt(np.mean(errors[good] ** 2))),
            hold_mm=float(errors[held].mean()) if held.any() else None,
            matched=int(good.sum()),
        )
    return data


def replay(data, session, *, archives=True):
    for entry, folder in recordings(data, archives=archives):
        if entry["id"] == session:
            job = json.loads((folder / "job.json").read_text())
            return job, view(job, saved_poses(data, job, folder), folder)
    raise ValueError("No verified recording with this session ID.")
