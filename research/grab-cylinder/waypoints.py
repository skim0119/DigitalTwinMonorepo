"""Forward-only waypoint beam search. All input commands are in motor order."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np

import pathway
import rig
import rrt
from path_rollout import HZ, MAPPING, RATE, REST, STEP, command_table

MAX_POINTS = 6
FINAL_MM = 5.


def limits(cfg):
    # Measured profiles can include explicit nulls for unset point limits.
    if cfg.get("target_limit_kgf") is None:
        cfg["target_limit_kgf"] = rig.POINT_TARGET
    if cfg.get("slew_kgf_s") is None:
        cfg["slew_kgf_s"] = rig.POINT_SLEW
    return min(cfg["target_limit_kgf"], rig.POINT_TARGET)


def decode(points, study, preview=False):
    if not isinstance(points, list) or not 1 <= len(points) <= MAX_POINTS:
        raise ValueError(f"Capture a final grasp and up to {MAX_POINTS-1} intermediate poses.")
    peak = min(limits(study.cfg), rrt.load_limit(study))
    rows, targets = [], []
    for i, point in enumerate(points):
        if not isinstance(point, dict):
            raise ValueError("Invalid waypoint.")
        if not preview and point.get("final") is not (i == len(points)-1):
            raise ValueError("End the waypoint sequence with exactly one final grasp.")
        try:
            motor = np.asarray(point.get("motor"), dtype=float)
            duration = float(point.get("seconds", 0))
            xyz = np.asarray(point.get("xyz"), dtype=float)
        except (TypeError, ValueError, OverflowError):
            raise ValueError("Use numeric motor targets, durations and link coordinates.") from None
        if (motor.shape != (6,) or not np.isfinite(motor).all()
                or motor.min() < 0 or motor.max() > peak+1e-9):
            raise ValueError(f"Pose {i+1} needs six motor targets from 0 to {peak:g} kgf at this speed.")
        if not 0 <= duration <= min(10., 30*study.cfg["speed"]):
            raise ValueError(f"Shorten the ramp for pose {i+1} or increase motion speed.")
        if not preview and (xyz.shape != (20, 3) or not np.isfinite(xyz).all()
                            or np.max(abs(xyz)) > 500):
            raise ValueError(f"Capture the arm shape for pose {i+1} again.")
        rows.append([*motor[list(MAPPING)], duration])
        targets.append(xyz)
    return np.asarray(rows), targets


def with_hold(path, speed):
    return np.vstack((path, [*path[-1, :6], 8*speed]))


def ideal_posture(cfg, geom, requested):
    """Fit alternative entry links without motor commands or dynamics."""
    import posture
    rig.check_goal(cfg, requested)
    sign, station, angle = requested
    target = posture.scene(cfg, geom)
    slope = np.cos(np.radians(angle))
    candidates = []
    for first in (5, 7, 9, 11):
        q, residual = posture.geometry(target, sign, first, slope, 0,
                                       station=station, preview=True)
        xyz = posture.seed_pose(q)[0, :, :3]*1000
        centers = (xyz + np.vstack((np.zeros(3), xyz[:-1])))/2
        local = (centers-target.position*1000) @ target.rotation.as_matrix()
        angles = np.unwrap(np.arctan2(local[:, 1], local[:, 0]))
        turn = np.degrees(sign*(angles[18]-angles[first]))
        gap = np.linalg.norm(local[:, :2], axis=1)-target.radius_mm-posture.R
        i, j = np.triu_indices(20, 3)
        sep = np.linalg.norm(centers[i]-centers[j], axis=1)-posture.R[i]-posture.R[j]
        fit = np.linalg.norm(residual[:3*(19-first)])/np.sqrt(19-first)
        outside = np.maximum(abs(local[first:19, 2])-target.height_mm/2, 0)
        overlap = max(0., -gap.min(), -sep.min())
        cost = (np.linalg.norm(residual) + 12*overlap + 4*np.linalg.norm(outside)
                + .5*max(0., 195-turn))
        candidates.append((cost, dict(q=q.tolist(), xyz=xyz.tolist(), first=first,
                                     turn=float(turn), fit=float(fit), overlap=float(overlap),
                                     outside=float(outside.max()))))
    return min(candidates, key=lambda pair: pair[0])[1]


def tension_seeds(target, ideal, peak):
    """Rotate patterns in circumferential tendon order, before motor mapping."""
    import posture
    q = np.array(ideal["q"])
    inverse = posture.inverse_load(target, q, ideal["first"])
    x, y, _ = q[10:18].mean(0)
    phase = np.arctan2(x, -y)
    sector = np.arange(6)*np.pi/3
    yield inverse
    for k in range(1, 6):
        yield np.roll(inverse, k)
    for k in range(12):
        weights = np.maximum(0, np.cos(sector-phase-k*np.pi/6))
        yield peak*weights/weights.max()


def optimize_hold(cfg, geom, server, progress, requested, ideal, *, checkpoint=lambda: None):
    """Every trial starts in the same geometric shape with fresh material state."""
    import posture
    import twin_compute
    peak = limits(cfg)*posture.NEWTONS_PER_KGF
    target = posture.scene(cfg, geom)
    wanted = np.array(ideal["xyz"])
    sign, z, angle = requested
    rng = np.random.default_rng(42)
    hosts = server if isinstance(server, list) else [server]
    if not 1 <= len(hosts) <= 8:
        raise ValueError("Select one to eight digital twins.")
    for host in hosts:
        if host is not None:
            twin_compute.check_host(host)

    stages = []

    def evaluate(loads, final):
        started = perf_counter()
        batch = np.unique([posture.quantized(np.clip(f, 0, peak)) for f in loads], axis=0)
        batch = np.minimum(batch, np.floor(peak/posture.STEP)*posture.STEP)
        args = dict(rows=[(ideal["q"], f.tolist()) for f in batch],
                    sign=sign, final=final, shapes=True)
        checkpoint()
        if len(hosts) > 1:
            runs = twin_compute.distribute_rows(hosts, "posture_rows", cfg, geom, progress, args,
                                                checkpoint=checkpoint)
        else:
            runs = twin_compute.compute(hosts[0], "posture_rows", cfg, geom, 1,
                                        progress, **args)["reports"]
        checkpoint()
        results = []
        for f, (r, pose) in zip(batch, runs, strict=True):
            xyz = np.array(pose)[:, :3]*1000
            rms = float(pathway.rms(xyz, wanted))
            loc, tilt = r["axial_mm"], r["angle_deg"]
            valid = loc is not None and tilt is not None
            matched = valid and abs(loc-z) <= 5 and abs(tilt-angle) <= 5
            contact = abs(loc-z)+.5*abs(tilt-angle) if valid else 60.
            loss = (rms + contact + .35*max(0, 185-r["turn"]) +
                    8*max(0, 3-r["links"]) + 2*r["drift_mm"] +
                    20*r["overlap_mm"] + 20*max(0, -r["nonlocal_gap_mm"]))
            held = posture.held(r)
            results.append(dict(force_n=f.tolist(), pose=pose, report=r, held=held,
                                rms=rms, rank=(not (held and matched), not held, loss)))
        stages.append(dict(stage="hold_verification" if final else "hold_screen",
                           count=len(batch), seconds=perf_counter()-started))
        return results

    pool = list(tension_seeds(target, ideal, peak))
    archive = []
    for i in range(3):
        progress(f"Matching geometric posture · {i+1} of 3")
        archive.extend(evaluate(pool, False))
        archive.sort(key=lambda row: row["rank"])
        elite = np.array([row["force_n"] for row in archive[:5]])
        sigma = np.maximum(elite.std(0), peak*.06)
        pool = [elite.mean(0), *rng.normal(elite.mean(0), sigma, (11, 6))]
    progress("Verifying eight-second holds")
    finalists = list(dict.fromkeys(tuple(row["force_n"]) for row in archive))[:8]
    best = min(evaluate(finalists, True), key=lambda row: row["rank"])
    return dict(best, stages=stages)


def endpoints(cfg, geom, server, progress, requested, *, checkpoint=lambda: None):
    """Solve the supported posture independently of the route from preload."""
    from pathway_web import Search
    from policy import NEWTONS_PER_KGF

    rig.check_goal(cfg, requested)
    winding = int(requested[0])
    limits(cfg)
    study = Search(cfg, geom, server, winding, requested, progress)
    study.knot_cache = True
    checkpoint()
    start = perf_counter()
    study.run("Loading preload posture", [np.array([[*REST, 0.]])])
    loaded = perf_counter()
    checkpoint()

    ideal = ideal_posture(cfg, geom, requested)
    fitted = perf_counter()
    checkpoint()
    ref = optimize_hold(cfg, geom, server, study.progress, requested, ideal, checkpoint=checkpoint)
    solved = perf_counter()
    measured = [ref["report"][key] for key in ("axial_mm", "angle_deg")]
    matched = all(x is not None and abs(x-y) <= 5 for x, y in zip(measured, requested[1:]))
    motor = np.empty(6)
    motor[list(MAPPING)] = np.asarray(ref["force_n"]) / NEWTONS_PER_KGF
    goal = dict(motor=motor.tolist(), final=True,
                grasp_timing=dict(preload_s=loaded-start, geometry_s=fitted-loaded,
                                  actuation_s=solved-fitted, total_s=solved-start,
                                  stages=ref.get("stages", [])),
                xyz=(np.asarray(ref["pose"])[:, :3]*1000).tolist(),
                held=bool(ref["held"]), matched=bool(matched), measured=measured,
                ideal=ideal["xyz"], rms=ref["rms"])
    decode([goal], study)
    return dict(start=(np.asarray(study.start)[:, :3]*1000).tolist(), goal=goal)


def preview(cfg, geom, server, progress, points, final):
    from pathway_web import Search

    study = Search(cfg, geom, server, 1, None, progress)
    study.knot_cache = True
    path, _ = decode(points, study, preview=True)
    if final:
        path = with_hold(path, cfg["speed"])
    trace, = study.run("Previewing linear motor ramps", [path])
    valid = rrt.reachable(study, path, trace) is not None
    return dict(xyz=trace["xyz"][-1].round(3).tolist(), clear=valid,
                turn=float(trace["turn"][-1]), elapsed=len(trace["turn"])/HZ)


def projections(nodes):
    """One centered PCA basis per space, fixed throughout the stage replay."""
    views = {}
    for key in ("xyz", "motor"):
        x = np.array([n[key] for n in nodes]).reshape(len(nodes), -1)
        u, s, _ = np.linalg.svd(x-x.mean(0), full_matrices=False)
        views[key] = dict(points=(u[:, :2]*s[:2]).tolist(),
                          variance=(100*s[:2]**2/max(s@s, 1e-12)).round(1).tolist())
    return views


@dataclass
class Branch:
    node: int
    path: np.ndarray
    error: float
    sign: int
    held: bool = False


def proposals(study, parent, row):
    # Keep the user's command first. Try a weaker and stronger pull, varying
    # timing too. A full prefix is retained even when two shapes coincide.
    peak = min(rrt.load_limit(study), limits(study.cfg))
    vector = row[:6]
    axis = vector/max(vector.max(), .1)
    for delta in (0., -.22, .22):
        # Alternate small steering corrections between the retained prefixes.
        lateral = np.roll(axis, 1 if parent.node % 2 else -1)
        perturbation = axis if delta <= 0 else .5*(axis+lateral)
        load = np.clip(vector+delta*perturbation, 0, peak)
        duration = row[6]
        if delta >= 0:
            previous = parent.path[-1, :6] if len(parent.path) else REST
            ramp = np.max(abs(previous-load))/rig.POINT_SLEW
            if delta == 0:
                yield np.vstack((parent.path, [*load, duration]))
            duration = min(30*study.cfg["speed"], max(duration, ramp)+.25)
        yield np.vstack((parent.path, [*load, duration]))


def search(study, points, winding):
    """Share all simulations across windings. Select the sign on the final hold."""
    from pathway_web import motor_table

    start = perf_counter()
    rows, targets = decode(points, study)
    study.knot_cache = True
    study.waypoint_targets = targets
    study.targets = [targets[-1]]
    nodes = []
    beam = [Branch(0, np.empty((0, 7)), 0., winding)]
    for stage, (row, target) in enumerate(zip(rows, targets, strict=True), 1):
        final = stage == len(rows)
        paths, parents, seen = [], [], set()
        for parent in beam:
            for p in proposals(study, parent, row):
                if final:
                    p = with_hold(p, study.cfg["speed"])
                key = np.rint(p[:, :6]/STEP).tobytes(), np.rint(p[:, 6]*RATE).tobytes()
                if key not in seen:
                    seen.add(key)
                    paths.append(p)
                    parents.append(parent)
        traces = study.run(f"Waypoint {stage} of {len(rows)}", paths)
        if not nodes:
            nodes.append(dict(parent=None, stage=0, motor=REST.tolist(), status="Preload",
                              xyz=(np.asarray(study.start)[:, :3]*1000).tolist(), error=0.))
        pool = []
        for p, t, parent in zip(paths, traces, parents, strict=True):
            xyz = t["xyz"][-1]
            error = float(pathway.rms(xyz, target))
            clear = rrt.reachable(study, p, t) is not None
            motor = command_table(p)[0][-1].tolist()
            sign = winding or (1 if t["turn"][-1] >= 0 else -1)
            held = final and pathway.held(pathway.measure(t, sign, target))
            if held and getattr(study, "goal", None):
                held = "grasp" in t and np.all(np.abs(np.asarray(t["grasp"])-study.goal[1:]) <= 5)
            branch = Branch(len(nodes), p, parent.error + error*(3 if final else 1), sign, held)
            nodes.append(dict(stage=stage, parent=parent.node, motor=motor, error=error,
                              xyz=xyz.round(3).tolist(), status="Alternative" if clear else "Blocked"))
            if clear:
                pool.append(branch)
        if not pool:
            return dict(trials=[], speed=study.cfg["speed"], algorithm="waypoints",
                        blocked=stage, graph=dict(nodes=nodes, views=projections(nodes)))
        pool.sort(key=lambda b: (not b.held, final and nodes[b.node]["error"] > FINAL_MM,
                                 b.error, len(command_table(b.path)[0])))
        beam = pool[:2]
        for b in beam:
            nodes[b.node]["status"] = "Retained"

    trials = []
    for b in beam:
        if trials and not b.held:
            break
        study.sign = b.sign
        trial = study.release(b.path)
        motor_table(study.cfg, trial)
        trial["waypoint_node"] = b.node
        nodes[b.node]["status"] = "Verified" if trial["path_ok"] else "Attempt"
        trials.append(trial)
        if trial["path_ok"]:
            break
    trials.sort(key=lambda t: (not t["path_ok"], t["terminal_rms_mm"]))
    return dict(trials=trials, speed=study.cfg["speed"], algorithm="waypoints",
                waypoints=points, elapsed_s=perf_counter()-start,
                graph=dict(nodes=nodes, views=projections(nodes)))
