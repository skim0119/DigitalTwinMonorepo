"""Freeze planner provenance independently of the mutable browser and rig."""
from copy import deepcopy
import json
import subprocess
from pathlib import Path
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    cfg: dict
    server: object
    search: dict

    def __iter__(self):
        yield self.cfg
        yield self.server


def require_metadata(job):
    for trial in job.get("trials", []):
        source = trial.get("source") or {}
        if source.get("plan_id") and not (trial.get("planning") or {}).get("search"):
            raise ValueError("Missing planning snapshot. Restart the planner, replan and deploy again.")


def revision():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
            stderr=subprocess.DEVNULL, text=True, timeout=2).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def snapshot(result, cfg, geom, server):
    """Keep the search graph and evaluated profiles without duplicating animations."""
    search = {k: result[k] for k in (
        "plan_id", "algorithm", "speed", "elapsed_s", "free_winding", "waypoints",
        "graph", "search_settings", "search_history", "timing") if k in result}
    search.update(revision=revision(), server=server, geometry=geom,
                  inputs={k: cfg[k] for k in (
                      "cylinder", "length_mm", "goals", "simulation_fit", "rest_bends",
                      "target_limit_kgf", "slew_kgf_s", "rounds", "speed") if k in cfg},
                  candidates=[{k: v for k, v in row.items() if k not in (
                      "frames", "trackingFrames", "comparison", "_trace")}
                              for row in result["trials"]])
    return deepcopy(search)


def attach(job, search, index):
    if search is not None and job.get("trials"):
        job["trials"][0]["planning"] = dict(search=search, selected_index=index)


def write(folder, job, status, log):
    """Called after controller shutdown, also for failed and partial attempts."""
    trials = []
    for trial in job.get("trials", []):
        goal = trial.get("goal")
        row = dict(trial)
        if goal is not None:
            row["requested_goal"] = dict(zip(("winding", "axial_mm", "angle_deg"), goal))
        trials.append(row)
    record = dict(schema="spirob.planning.v1", session=job["session"], status=status,
                  snapshot=job.get("snapshot"), job_schema=job.get("schema"),
                  setup=job.get("setup"), geometry=job.get("geometry"), config=job.get("config"),
                  trials=trials, rate_hz=job.get("rate"), units=job.get("units"),
                  guide_to_motor=job.get("mapping"), targets=job.get("targets"),
                  original_targets=job.get("original_targets"), feedback=job.get("feedback"),
                  command_order="motor", commands=[
                      {k: row.get(k) for k in ("monotonic_ns", "trial", "phase", "sample",
                                               "target_kgf", "target_rate_kgf_s")}
                      for row in log])
    tmp = folder / "planning.json.tmp"
    tmp.write_text(json.dumps(record, allow_nan=False, separators=(",", ":")))
    tmp.replace(folder / "planning.json")
