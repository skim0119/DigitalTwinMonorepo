"""Goal-free, verified grasp families. No hardware access."""
import numpy as np

import pathway
from path_rollout import NEWTONS_PER_KGF, RATE
import rrt


def signature(cfg, trial):
    """Use actual quantized motor order. Exclude the entire release."""
    from pathway_web import motor_table
    table, _ = motor_table(cfg, trial)
    end = trial["release"]
    hold = table[end-RATE+1:end+1].mean(axis=0)
    end_approach = trial["profile"]["ticks"][trial["profile"]["release"]-1]
    samples = np.rint(np.linspace(0, end_approach, 64)).astype(int)
    return hold, table[samples]


def compare(cfg, a, b):
    """Compare two motions from the same scene and preload."""
    pa, pb = a["prediction"], b["prediction"]
    ha, ua = signature(cfg, a)
    hb, ub = signature(cfg, b)
    shape = float(pathway.rms(np.array(a["hold_xyz_mm"]), np.array(b["hold_xyz_mm"])))
    station = abs(pa["axial_mm"]-pb["axial_mm"])
    pitch = abs(pa["angle_deg"]-pb["angle_deg"])
    closing = float(np.sqrt(np.mean((ha-hb)**2)))
    approach = float(np.sqrt(np.mean((ua-ub)**2)))
    same = (a["path_ok"] and b["path_ok"] and pa["winding"] == pb["winding"]
            and max(shape, station, pitch) <= 5)
    return dict(shape_rms_mm=shape, station_mm=station, pitch_deg=pitch,
                hold_rms_kgf=closing, approach_rms_kgf=approach,
                same_grasp=same, distinct_hold=same and closing >= .15,
                distinct_approach=same and approach >= .15)


def variations(study, original):
    """Test reference loads and single-guide adjustments from the same preload."""
    prefix = np.array(original["path_kgf"][:original["profile"]["release"]])
    speed = study.cfg["speed"]
    if speed != 1:
        prefix[:, 6] = np.floor(prefix[:, 6]*RATE*speed+1e-8)/RATE
    limit = min(rrt.load_limit(study), study.cfg["target_limit_kgf"])
    last = prefix[-1, :6]
    loads = [np.asarray(ref["force_n"])/NEWTONS_PER_KGF for ref in study.load_refs]
    loads.extend(last + step*axis for axis in np.eye(6) for step in (.5, -.5))
    # Opposing guides approximately cancel the change in bending moment.
    # Check the coupled dynamics even if this linear approximation is exact.
    paired = []
    for i in range(3):
        for step in (.30, -.30):
            load = last.copy()
            load[[i, i+3]] += step
            if load.min() >= 0 and load.max() <= limit:
                paired.append(load)
    for i in range(6):
        load = last.copy()
        load[[(i-1) % 6, i, (i+1) % 6]] += [.25, -.25, .25]
        if load.min() >= 0 and load.max() <= limit:
            paired.append(load)
    paired.append(last*.91)
    loads.extend(paired)
    paths = []
    for load in loads:
        path = prefix.copy()
        path[-2:, :6] = np.clip(load, 0, limit)
        if np.linalg.norm(path[-1, :6]-last) >= .4:
            paths.append(path)
    # Transfer load after contact too, without changing the original entry.
    for load in paired:
        if np.linalg.norm(load-last) >= .4:
            paths.append(np.vstack((prefix[:-1], [*load, 0], [*load, prefix[-1, 6]])))
    # Also change the history before contact while preserving the closing loads.
    if len(prefix) > 2:
        for step in (-.7, .7):
            for i in np.argsort(prefix[0, :6])[-2:]:
                path = prefix.copy()
                path[0, i] = np.clip(path[0, i]+step, 0, limit)
                if abs(path[0, i]-prefix[0, i]) > .3:
                    paths.append(path)
    return paths


def search(study):
    """A shared RRT uses the force vector attached to each sampled reference."""
    first = rrt.coverage(study)
    study.solutions = [first]
    if not first["path_ok"]:
        return first
    paths = variations(study, first)
    if not paths:
        return first
    runs = study.run("Checking alternate tendon histories", paths)
    target = np.asarray(first["hold_xyz_mm"])
    candidates = []
    for path, trace in zip(paths, runs, strict=True):
        report = pathway.measure(trace, study.sign, target)
        if pathway.held(report) and rrt.reachable(study, path, trace) is not None:
            candidates.append((report["rms_mm"], path))
    for _, path in sorted(candidates, key=lambda x: x[0])[:6]:
        row = study.release(path)
        if not row["path_ok"]:
            continue
        differences = [compare(study.cfg, prev, row) for prev in study.solutions]
        if all(d["distinct_hold"] or d["distinct_approach"] for d in differences):
            row["differences"] = differences
            d = differences[0]
            row["path_note"] += (f" · Compared with first plan of this winding"
                                 f" · Hold {d['hold_rms_kgf']:.2f} kgf RMS"
                                 f" · Approach {d['approach_rms_kgf']:.2f} kgf RMS")
            study.solutions.append(row)
        if len(study.solutions) == 4:
            break
    return first


def quality(row):
    p = row["prediction"]
    return (row["path_ok"], row["route_clear"], p["admissible"], p["rest"]["ready"],
            p["min_turn_deg"], -p["hold_drift_mm"])
