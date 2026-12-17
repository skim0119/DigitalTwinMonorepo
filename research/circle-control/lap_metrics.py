"""Gate crossings and roughness at uniform sampling from completed physical logs."""

import json
from pathlib import Path
import sys
import numpy as np


def metrics(records):
    rows = [
        r
        for r in records
        if r["kind"] == "sample" and r["acquired"] and not r.get("unloading")
    ]
    if len(rows) < 3:
        return []
    stamps = np.array([r["stamp"] for r in rows], np.int64)
    keep = np.r_[True, np.diff(stamps) > 0]
    t = (stamps[keep] - stamps[0]) * 1e-9
    if np.any(np.diff(t) <= 0):
        raise ValueError("Nonmonotonic mocap stream")

    def col(key):
        return np.array([r[key] for r in rows])[keep]

    xy = col("world_xyz_mm")[:, :2]
    phase = np.unwrap(np.arctan2(xy[:, 1], xy[:, 0])) + np.pi / 2
    crossings = []
    gate = np.deg2rad(12)
    for i in np.flatnonzero(np.diff(phase) > 0):
        if phase[i] < gate <= phase[i + 1]:
            crossings.append(np.interp(gate, phase[i : i + 2], t[i : i + 2]))
            gate += 2 * np.pi
    result = []
    for start, stop in zip(crossings, crossings[1:]):
        times = np.arange(start, stop, 0.1)

        def grid(x):
            return np.array([np.interp(times, t, y) for y in x.T]).T

        load = grid(col("load")) * 9.80665
        cmd = grid(col("command")) * 9.80665
        tip = grid(xy)

        def rms(x):
            return float(np.sqrt(np.mean(x * x)))

        # Report phase memory separately from the immediate event count.
        neural = [
            r["neural"]
            for r in rows
            if r.get("neural") and start <= (r["stamp"] - stamps[0]) * 1e-9 < stop
        ]
        learned = [max(a.get("learned_kgf", [0])) for a in neural]
        result.append(
            dict(
                lap_s=stop - start,
                peak_learned_relief_request_N=float(max(learned, default=0) * 9.80665),
                reflex_events=sum(int(a["event"]) for a in neural),
                load_slew_rms_N_s=rms(np.diff(load, axis=0) / 0.1),
                command_slew_rms_N_s=rms(np.diff(cmd, axis=0) / 0.1),
                peak_N=float(col("load")[(t >= start) & (t < stop)].max() * 9.80665),
                xy_rms_mm=rms(np.linalg.norm(tip - grid(col("reference_xy")), axis=1)),
                median_radius_mm=float(np.median(np.linalg.norm(tip, axis=1))),
                summed_tension_integral_N_s=float(
                    np.mean(load.sum(axis=1)) * (stop - start)
                ),
            )
        )
    return result


def audit(path):
    with Path(path).open() as stream:
        records = [
            r
            for r in map(json.loads, stream)
            if r["kind"] not in ("arm_poses", "marker_cloud")
        ]
    if not any(r["kind"] == "protocol" for r in records):
        return dict(
            file=str(path), complete_and_valid=False, faults=["Incomplete preflight"]
        )
    protocol = next(r for r in records if r["kind"] == "protocol")
    neural = [r["neural"] for r in records if r.get("neural")]
    laps = metrics(records)
    accepted = [r for r in neural if r.get("status") == "accepted"]
    teacher = bool(neural and "teacher" in neural[0])
    replies = [q for r in neural for q in r.get("teacher", [])]
    count = len(replies) if teacher else len(accepted)
    matches = sum(
        q["source"] == i and i < len(neural) and q["bits"] == neural[i]["sensory"]
        for i, q in enumerate(replies)
    )
    faults = [
        r["kind"]
        for r in records
        if r["kind"] in ("load_pause", "abort", "early_unload")
    ]
    condition = next(
        (r["condition"] for r in records if r["kind"] == "adaptive_preflight"), None
    )
    preload = records[-1].get("loads", [])
    ok = bool(
        records[-1]["kind"] == "preload_checked"
        and len(preload) == 6
        and np.all(abs(np.array(preload) - 0.1) < 0.065)
        and len(laps) == protocol["laps"]
        and not faults
        and matches == len(replies)
        and count >= 0.9 * len(neural) > 0
        and all(x["median_radius_mm"] >= 35 for x in laps)
    )
    # Report the direction of change independently of whether the trial passed.
    changes = {}
    if len(laps) >= 2:
        changes = {k: laps[-1][k] - v for k, v in laps[0].items()}
    event_angles = [
        round(float(np.degrees(r["event_phase_rad"]) % 360), 1)
        for r in neural
        if r.get("event_phase_rad") is not None
    ]
    learned = sum(any(r.get("learned_kgf", [])) for r in neural)
    improved = bool(
        ok
        and condition == "adaptive"
        and learned
        and changes
        and all(
            changes[k] < 0
            for k in ("lap_s", "load_slew_rms_N_s", "command_slew_rms_N_s")
        )
        and changes["xy_rms_mm"] <= 2
        and changes["median_radius_mm"] >= -2
    )
    return dict(
        file=str(path),
        condition=condition,
        final_kgf=preload,
        last_minus_first=changes,
        event_deg_from_start=event_angles,
        learned_updates=learned,
        meets_demo_target=improved,
        complete_and_valid=ok,
        laps=laps,
        teacher=teacher,
        matched_teaching_replies=matches,
        max_teaching_delay_s=max((q["age_s"] for q in replies), default=None),
        teaching_events=sum(q["event"] for q in replies),
        accepted=count,
        updates=len(neural),
        events=sum(r["event"] for r in neural),
        faults=faults,
    )


def compare(reports):
    by_kind = {r["condition"]: r for r in reports if r["complete_and_valid"]}
    if not {"fixed", "adaptive", "clear"} <= by_kind.keys():
        raise ValueError("Need valid clear, fixed and adaptive runs")
    a = by_kind["adaptive"]
    f = by_kind["fixed"]
    residual = {
        k: x - f["last_minus_first"][k] for k, x in a["last_minus_first"].items()
    }
    return dict(
        adaptive_change_minus_fixed_change=residual,
        clear_triggers=by_kind["clear"]["events"],
        passes_paired_demo=bool(
            a["meets_demo_target"]
            and len({v["teacher"] for v in by_kind.values()}) == 1
            and not by_kind["clear"]["teaching_events"]
            and not by_kind["clear"]["events"]
            and a["events"]
            and f["events"]
            and all(
                residual[k] < 0
                for k in ("lap_s", "load_slew_rms_N_s", "command_slew_rms_N_s")
            )
            and residual["xy_rms_mm"] <= 2
            and residual["median_radius_mm"] >= -2
        ),
    )


if __name__ == "__main__":
    reports = [audit(path) for path in sys.argv[1:]]
    for report in reports:
        print(json.dumps(report, indent=2))
    if len(reports) == 3:
        print(json.dumps(compare(reports), indent=2))
    if not all(r["complete_and_valid"] for r in reports):
        raise SystemExit(1)
