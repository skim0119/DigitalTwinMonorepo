"""One workspace log entry for each finished recording attempt."""

from collections import Counter
import csv
from datetime import datetime, timezone
import fcntl
import json
import os
import subprocess

from trajectories import HERE


def revision():
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True, text=True)
    return result.stdout.strip() or None


def append(work, job, meta, bodies):
    profile = job["profile"]
    batch = job.get("batch", {})
    path = "recordings/" + meta["name"]
    row = dict(time=meta["time"], finished=datetime.now(timezone.utc).isoformat(),
               session=job["session"], batch=batch.get("id"), trial=batch.get("trial"),
               total=batch.get("total"), status=meta["status"], error=meta.get("error"),
               recording=path, archive=meta["archive"], commit=meta["commit"], model=meta["fit"],
               controller=job["config"], preset=profile.get("preset"), seed=job.get("seed"),
               candidate=job.get("candidate"), source_session=job.get("source_session"),
               max_tendon_kgf=profile.get("shuffle_max_kgf"),
               planned_s=profile["ticks"][-1] / job["rate"], recorded_s=meta.get("recorded_s"),
               commands=meta.get("samples"), video=meta["video"],
               video_folder=path + "/video" if meta["video"] else None,
               cameras=job.get("xrkinescope"), takes=job.get("xr_takes"),
               video_issues=meta.get("videoIssues"), mocap_error=meta.get("mocapError"),
               notes=job.get("notes", ""))
    for i, values in enumerate(zip(*profile["values"]), 1):
        row[f"M{i}_target_peak_kgf"] = max(values)
    quality = meta.get("poseQuality", {})
    for name in bodies:
        aligned = quality.get("aligned", {}).get("bodies", {}).get(name)
        raw = quality.get("mocap", {}).get("bodies", {}).get(name)
        row[name + "_aligned_missing_pct"] = aligned and aligned["percent"]
        row[name + "_motive_missing_pct"] = raw and raw["percent"]
        counts = Counter(g["label"] for g in aligned["intervals"]) if aligned else None
        for label in ("fixable", "uncertain", "lost"):
            row[name + "_" + label] = counts[label] if counts is not None else None

    with (work / "experiment_log.jsonl").open("a", encoding="utf-8") as log:
        fcntl.flock(log, fcntl.LOCK_EX)
        log.write(json.dumps(row, allow_nan=False) + "\n")
        log.flush()
        os.fsync(log.fileno())
        with (work / "experiment_log.csv").open("a", newline="", encoding="utf-8") as out:
            writer = csv.writer(out)
            if out.tell() == 0:
                writer.writerow(row)
            for key, value in row.items():
                if isinstance(value, (list, dict)):
                    row[key] = json.dumps(value)
                elif isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
                    row[key] = "'" + value
            writer.writerow(row.values())
