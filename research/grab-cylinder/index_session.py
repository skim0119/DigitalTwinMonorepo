"""Derive experiment and timing tables without writing to a verified archive."""

import argparse
import csv
import filecmp
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np

import rig

DATA = rig.ROOT / "data/grasp-planner"


def nearest(times, queries):
    """Return zero-based row and signed stream-minus-command offset in ms."""
    times = np.array(times, dtype=np.int64)
    if not len(times):
        return [("", "")] * len(queries)
    order = times.argsort(kind="stable")
    times = times[order]
    q = np.array(queries, dtype=np.int64)
    b = np.searchsorted(times, q)
    a = np.maximum(0, b - 1)
    b = np.minimum(len(times) - 1, b)
    near = np.where(abs(times[a] - q) <= abs(times[b] - q), a, b)
    return list(zip(order[near], (times[near] - q) * 1e-6))


def read(path):
    if path.exists():
        with path.open() as f:
            for line in f:
                yield json.loads(line)


def index(folder, root=DATA / "index", *, output=None):
    job = json.loads((folder / "job.json").read_text())
    report = json.loads((folder / "summary.json").read_text())
    cfg = job["config"]
    result = output or root / rig.identity(job["session"])
    result.mkdir(parents=True, exist_ok=True)
    control = list(read(folder / "controls.jsonl"))
    timestamps = [r["monotonic_ns"] for r in control]
    streams = {}
    for name in ("mocap", "auxiliary"):
        streams[name] = [r["monotonic_ns"] for r in read(folder / (name + ".jsonl"))]
    # Older Pi archives may include camera timing tables.
    for camera in cfg.get("cameras", []):
        name = camera["name"]
        frames = folder / name / "frames.csv"
        if frames.exists():
            with frames.open() as f:
                streams[name] = [int(r["monotonic_ns"]) for r in csv.DictReader(f)]
    with (result / "alignment.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(
            [
                "control_row",
                "monotonic_ns",
                "trial",
                "phase",
                *(col for name in streams for col in (name + "_row", name + "_dt_ms")),
            ]
        )
        joins = [nearest(times, timestamps) for times in streams.values()]
        for i, r in enumerate(control):
            out.writerow(
                [
                    i,
                    timestamps[i],
                    r["trial"],
                    r["phase"],
                    *(v for pairs in joins for v in pairs[i]),
                ]
            )
    with (result / "trials.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(
            [
                "session",
                "setup",
                "run",
                "mode",
                "status",
                "cylinder",
                "radius_mm",
                "length_mm",
                "goal",
                "round",
                "winding",
                "axial_mm",
                "angle_deg",
                "predicted_turn_deg",
                "predicted_wrap",
                "command_rows",
                "tension_rmse_kgf",
                "archive",
                "angle_convention",
            ]
        )
        for row in read(folder / "trials.jsonl"):
            errors = [
                np.subtract(r["target_kgf"], r["measured_kgf"])
                for r in control
                if r["trial"] == row["uuid"]
            ]
            pred = row["predicted"]
            out.writerow(
                [
                    job["session"],
                    job["setup"],
                    row["uuid"],
                    report["mode"],
                    row["status"],
                    cfg["cylinder"],
                    rig.radius(cfg["cylinder"]),
                    cfg["length_mm"],
                    row["goal_id"],
                    row["repetition"],
                    *row["goal"],
                    pred.get("min_turn_deg"),
                    pred.get("wrapped"),
                    len(errors),
                    np.sqrt(np.mean(np.square(errors))) if errors else "",
                    folder,
                    pred.get("angle_convention", "acute_0_90"),
                ]
            )
    return result


def recording_name(report):
    stamp = datetime.fromtimestamp(report["wall_ns"] / 1e9, timezone.utc)
    return f"{stamp:%Y-%m-%d_%H%M%SZ}_{rig.identity(report['session'])}"


def move_recording(data, session, *, restore=False):
    """Move one closed planner copy. The original Pi archive stays in place."""
    import point_replay

    uid = rig.identity(str(session))
    active, trash = data / "recordings", data / "trash"
    source, destination = (trash, active) if restore else (active, trash)
    if source.is_symlink() or destination.is_symlink():
        raise ValueError("Recording directories cannot be links.")
    for entry, folder in point_replay.recordings(data, trash=restore, archives=False):
        if entry["id"] != uid or folder.parent != source or folder.is_symlink():
            continue
        target = destination / folder.name
        if not folder.name.endswith("_" + uid) or target.exists() or target.is_symlink():
            raise ValueError("Conflicting recording folders. Check the recording ID.")
        destination.mkdir(exist_ok=True)
        folder.rename(target)
        try:
            catalog(data)
        except Exception:
            target.rename(folder)
            raise
        return
    raise ValueError("Recording unavailable. Refresh the recordings list.")


def organize(folder, data=DATA):
    """Publish a working copy only after checking it against the Pi manifest."""
    report = json.loads((folder / "summary.json").read_text())
    uid = rig.identity(report["session"])
    group = {"execute": "recordings", "check": "checks", "capture": "captures"}[report["mode"]]
    if folder.name != "grab-" + uid or report.get("simulation", True):
        raise ValueError("Expected a physical grasp archive matching its session ID")
    target = data / group / recording_name(report)
    if group == "recordings":
        for parent in (data / "trash", data / group):
            if parent.is_symlink():
                raise ValueError("Recording directories cannot be links.")
            for known in parent.glob("*_" + uid):
                if known.is_symlink():
                    raise ValueError("Recording cannot be a link.")
                if (known / "summary.json").is_file():
                    return known
                if parent == target.parent and (known / "session.json").is_file():
                    target = known
    if (target / "summary.json").is_file():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=data) as tmp:
        work = Path(tmp) / uid
        shutil.copytree(folder, work, symlinks=True)
        for line in (folder.parent / "SHA256SUMS").read_text().splitlines():
            expected, name = line.split("  ", 1)
            relative = Path(name).relative_to(folder.name)
            if ".." in relative.parts:
                raise ValueError("Invalid archive path")
            with (work / relative).open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                    raise ValueError(f"Checksum mismatch for {relative}")
        if group == "recordings" and (work / "controls.jsonl").exists():
            index(folder, output=work)
        if target.exists():
            # Preserve streaming video and publish summary last for readers.
            for item in sorted(work.iterdir(), key=lambda p: p.name == "summary.json"):
                dest = target / item.name
                if dest.exists() or dest.is_symlink():
                    if (not dest.is_symlink() and dest.is_file() and item.is_file()
                            and filecmp.cmp(item, dest, shallow=False)):
                        continue
                    raise FileExistsError(dest)
                item.rename(dest)
        else:
            work.rename(target)
    return target


def catalog(data=DATA):
    """List attempts separately from equipment checks, newest first."""
    data.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=data) as tmp:
        path = Path(tmp) / "recordings.csv"
        with path.open("w", newline="") as stream:
            out = csv.writer(stream)
            out.writerow(["started_utc", "status", "cylinder", "winding", "position_mm",
                          "angle_deg", "commands", "session", "folder"])
            for summary in sorted((data / "recordings").glob("*/summary.json"), reverse=True):
                report = json.loads(summary.read_text())
                job = json.loads((summary.parent / "job.json").read_text())
                when = datetime.fromtimestamp(report["wall_ns"] / 1e9, timezone.utc)
                goal = job["trials"][0]["goal"] if len(job["trials"]) == 1 else [None]*3
                out.writerow([when.isoformat(timespec="seconds"), report["status"],
                              job["config"]["cylinder"], {-1:"CW", 1:"CCW"}.get(goal[0], "batch"),
                              *goal[1:], report.get("commands", 0), report["session"],
                              summary.parent.relative_to(data)])
        path.replace(data / path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?")
    parser.add_argument("--import-archives", action="store_true")
    args = parser.parse_args()
    if args.import_archives:
        for summary in (DATA.parent / "archives").glob("grab-*/grab-*/summary.json"):
            job = summary.parent / "job.json"
            if job.is_file() and json.loads(job.read_text()).get("external_workspace"):
                continue
            print(organize(summary.parent))
        catalog()
    elif args.folder:
        print(index(args.folder))
    else:
        parser.error("Supply an archive folder or --import-archives")
