"""Continuous guided approach. CEM samples whole trajectories, never pose-by-pose."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.interpolate import PchipInterpolator

import motion
import pathway
import rig
import rrt
import waypoints
from path_rollout import HZ, RATE, REST, STEP, SUB, command_table

KNOTS = 5
SUBDIVISIONS = 3
POPULATION = 24
GENERATIONS = 5
ELITES = 6
FINALISTS = 3
SCREEN_HOLD = 1.5
RETURN_ROUNDS = 3
RETURN_BATCH = 12
GUIDED_BATCH = 8
APPROACH_SEED = 42
RETURN_SEED = 71
VIA_MM = 10.


def stage(study, label, count, function, *args, **kwargs):
    start = perf_counter()
    result = function(*args, **kwargs)
    if hasattr(study, "timing"):
        study.timing["stages"].append(dict(stage=label, count=count, seconds=perf_counter()-start))
    return result


def passages(xyz, targets):
    """Minimum total endpoint RMS with strictly increasing free passage times.

    Each row of the dynamic program adds one pose. Prefix minima over the
    previous row avoid a quadratic search over pairs of frames.
    """
    if not len(targets):
        return np.empty(0, dtype=int), np.empty(0)
    if len(xyz) < len(targets):
        raise ValueError("Too few approach frames for these waypoints.")
    distances = np.stack([pathway.rms(xyz, goal) for goal in targets])
    cost = distances[0]
    parents = []
    for error in distances[1:]:
        best = np.minimum.accumulate(cost)
        previous = np.maximum.accumulate(np.where(cost == best, np.arange(len(cost)), 0))
        parents.append(previous)
        cost = error + np.r_[np.inf, best[:-1]]
    indices = [int(cost.argmin())]
    for previous in reversed(parents):
        indices.append(int(previous[indices[-1]-1]))
    ids = np.array(indices[::-1])
    return ids, distances[np.arange(len(ids)), ids]


def match(trace, targets, hold_index, end_tick):
    """Only approach samples can satisfy intermediate poses, even on full replay."""
    # ends includes the initial preload command. The next segment is the hold.
    cutoff = int(trace["ends"][hold_index-1])-SUB
    ticks = trace["ticks"]
    eligible = np.flatnonzero((ticks > SUB) & (ticks <= cutoff))
    ids, errors = passages(trace["xyz"][eligible], targets[:-1])
    last = int(np.searchsorted(ticks, end_tick, side="right"))-1
    sample = np.r_[eligible[ids], last]
    actual = trace["xyz"][sample]
    final = pathway.rms(actual[-1], targets[-1])
    return dict(waypoint_times_s=(ticks[sample]/HZ).tolist(),
                waypoint_errors_mm=[*errors.tolist(), float(final)],
                waypoint_xyz_mm=actual.round(3).tolist())


def initial(study, final, rng):
    """Seed the closing pull and alternative approaches independently of waypoint commands."""
    straight = np.linspace(REST, final, KNOTS+1)[1:]
    rows = [np.r_[straight.ravel(), 4., .4]]
    sweeps = list(rrt.sweep_paths(study))
    for i in np.linspace(0, len(sweeps)-1, POPULATION//2, dtype=int):
        pulls = np.vstack((REST, sweeps[i][:, :6], final))
        curve = PchipInterpolator(np.linspace(0, 1, len(pulls)), pulls)
        rows.append(np.r_[curve(np.linspace(0, 1, KNOTS+1)[1:]).ravel(), 5., .4])
    while len(rows) < POPULATION:
        # Correlated offsets avoid producing five unrelated opposing pulls.
        offset = rng.normal(0, .65, (3, 6))
        noise = PchipInterpolator([0, .5, 1], offset)(np.linspace(0, 1, KNOTS))
        noise[-1] *= .3
        rows.append(np.r_[(straight+noise).ravel(), rng.uniform(3, 7), rng.uniform(.2, .6)])
    return np.array(rows)


def resample(elite, rng, count=POPULATION):
    """Regularized CEM, preserving coordination between tendons and across time."""
    mean = elite.mean(axis=0)
    centered = elite-mean
    deviation = np.maximum(elite.std(axis=0), np.r_[np.full(6*KNOTS, .16), .4, .06])
    # Low-rank empirical covariance plus independent exploration in every dimension.
    population = mean + .8*rng.normal(size=(count, len(elite))) @ centered/np.sqrt(len(elite))
    population += .6*rng.normal(size=population.shape)*deviation
    population[0] = mean
    population[1] = elite[0]
    population[2:6] = elite[0] + .25*rng.normal(size=(4, len(mean)))*deviation
    return population


def approach(vector, peak, slew):
    """Convert five free six-tendon knots and two timing parameters to linear ramps."""
    loads = np.vstack((REST, vector[:-2].reshape(KNOTS, 6)))
    duration, closure = vector[-2:]
    times = np.r_[np.linspace(0, 1-closure, 4), 1-closure/2, 1.]*duration
    grid = np.interp(np.arange(KNOTS*SUBDIVISIONS+1)/SUBDIVISIONS,
                     np.arange(KNOTS+1), times)
    curve = PchipInterpolator(times, loads)(grid)
    steps = np.clip(np.rint(curve/STEP), 0, np.floor(peak/STEP))
    per_tick = int(slew/RATE/STEP)
    if per_tick < 1:
        raise ValueError("Slew limit is below one motor step per tick.")
    minimum = np.ceil(np.abs(np.diff(steps, axis=0)).max(axis=1)/per_tick)
    ticks = np.maximum(minimum, np.maximum(1, np.rint(np.diff(grid)*RATE)))
    return np.column_stack((steps[1:]*STEP, ticks/RATE))


def return_passes(trace, targets, boundary):
    """Match reversed intermediate shapes only between the hold and settling."""
    ticks = trace["ticks"]
    moving = np.flatnonzero((ticks > trace["ends"][boundary-1]) &
                            (ticks <= trace["ends"][-2]))
    ids, errors = passages(trace["xyz"][moving], targets[-2::-1])
    samples = np.r_[moving[ids], len(ticks)-1]
    return dict(_return_samples=list(zip((ticks[samples]/HZ).tolist(),
                                         trace["xyz"][samples].round(3).tolist())),
                return_times_s=(ticks[moving[ids]]/HZ).tolist(),
                return_errors_mm=errors.tolist())


def shape_cost(errors):
    """Keep one badly missed pose from disappearing in the average."""
    return float(np.mean(errors) + max(errors)) if len(errors) else 0.


def guided_paths(rows, elite, peak, slew, rng):
    """Search a second family of continuous ramps around the editor demonstration."""
    if elite:
        mean = np.mean(elite, axis=0)
        sigma = np.maximum(np.std(elite, axis=0), [.08]*6+[.12])
        population = rng.normal(mean, sigma, (GUIDED_BATCH, *rows.shape))
        population[0] = elite[0]
    else:
        population = np.tile(rows, (GUIDED_BATCH, 1, 1))
        # First try the exact preview prefix, varying only the closing pull.
        for path, offset in zip(population[1:6], (1, -1, 2, -2, 3), strict=True):
            path[-1, :6] = np.roll(rows[-1, :6], offset)
    for path in population:
        steps = np.clip(np.rint(path[:, :6]/STEP), 0, np.floor(peak/STEP))
        delta = np.diff(np.vstack((np.rint(REST/STEP), steps)), axis=0)
        minimum = np.ceil(abs(delta).max(axis=1)/int(slew/RATE/STEP))/RATE
        path[:, :6] = steps*STEP
        path[:, 6] = np.maximum(minimum, np.clip(path[:, 6], 0, 3))
    return list(population)


def reverse_release(study, prefix):
    """Optimize the return from the held state, keeping the entire approach fixed."""
    # Full verification first. Splitting the replay at the exact held state
    # also gives the recovery search a shared checkpoint if unloading fails.
    boundary = len(prefix)
    loads = np.vstack((prefix[-3::-1, :6], REST))
    tail = np.column_stack((loads, prefix[-2::-1, 6]))
    direct = np.vstack((prefix, tail, [*REST, 3.]))
    first, checkpoint = stage(
        study, "direct_verification", 1, study.check_direct_return, study.timed(direct), boundary
    )
    report = first["prediction"]
    history = [dict(round=0, direct=True, suffix_kgf=direct[boundary:].tolist(),
                    _return_samples=first["_return_samples"],
                    path_ok=first["path_ok"], note=first["path_note"],
                    return_errors_mm=first["return_errors_mm"], return_times_s=first["return_times_s"])]
    def finish(trial):
        trial["release_search"] = dict(seed=RETURN_SEED, rounds=history[-1]["round"],
                                       batch=RETURN_BATCH, history=history)
        return trial

    # A suffix cannot repair a missed grasp. A successful direct release
    # needs no refinement even when the reverse pose errors are large.
    if (first["path_ok"] or not report["wrapped"] or not report["matched"]
            or report["hold_drift_mm"] > 2 or first["terminal_rms_mm"] > waypoints.FINAL_MM
            or report["approach_gap_mm"] <= 3):
        return finish(first)
    peak = min(waypoints.limits(study.cfg), rrt.load_limit(study))
    slew = min(study.cfg["slew_kgf_s"], rig.POINT_SLEW)
    # Parameterize in approach order so that reversing the ramps locks both
    # ends. Only the optimized approach seeds the search, never editor loads.
    knots = np.vstack((REST, prefix[:-1, :6]))
    seed = PchipInterpolator(np.linspace(0, 1, len(knots)), knots)(
        np.linspace(0, 1, KNOTS+1)[1:])
    rng = np.random.default_rng(RETURN_SEED)
    center = np.r_[seed.ravel(), 4., .4]
    pop = rng.normal(center, np.r_[np.full(6*KNOTS, .32), .8, .08],
                     (RETURN_BATCH, len(center)))
    pop[0] = center
    archive = {}
    verified = [first]
    checked = set()
    for generation in range(RETURN_ROUNDS):
        pop[:, :-2] = np.clip(pop[:, :-2], 0, peak)
        pop[:, -8:-2] = prefix[-1, :6]
        pop[:, -2] = np.clip(pop[:, -2], 2., 10.)
        pop[:, -1] = np.clip(pop[:, -1], .18, .7)
        paths = []
        for vector in pop:
            ramps = approach(vector, peak, slew)
            loads = np.vstack((ramps[-2::-1, :6], REST))
            tail = np.column_stack((loads, ramps[::-1, 6]))
            paths.append(np.vstack((prefix, tail, [*REST, 3.])))
        traces = stage(
            study, "release_cem", len(paths), study.run,
            f"Reverse waypoints · {generation+1} of {RETURN_ROUNDS}", paths, resume=checkpoint
        )
        for i, (path, trace) in enumerate(zip(paths, traces, strict=True)):
            passes = return_passes(trace, study.waypoint_targets, len(prefix))
            gap = trace["gap"][-HZ//2:].min()
            xyz = trace["xyz"]
            drift = np.linalg.norm(xyz[trace["ticks"] > trace["ends"][-1]-HZ//4]-xyz[-1],
                                   axis=-1).max()
            clear = rrt.reachable(study, path, trace) is not None
            free = gap > 5 and not trace["links"][-HZ//2:].any() and drift <= 4
            duration = (trace["ends"][-1]-trace["ends"][len(prefix)-1])/HZ
            cost = (shape_cost(passes["return_errors_mm"]) + .4*duration +
                    4*max(0., 5-gap) + 5*max(0., drift-4))
            rank = (not clear, not free, cost)
            history.append(dict(round=generation+1, direct=False,
                                suffix_kgf=path[len(prefix):].tolist(),
                                rank=[bool(rank[0]), bool(rank[1]), float(cost)], **passes))
            archive[path.tobytes()] = (rank, pop[i].copy(), path)
        if study.search_preview:
            batch = [study.preview_start]
            table, _ = command_table(first["path_kgf"])
            grasp = append_route(batch, table, first, "Held", None)
            for row, path in zip(history[-len(paths):], paths, strict=True):
                commands, _ = command_table(study.timed(path))
                status = "Attempt" if any(row["rank"][:2]) else "Alternative"
                append_return(batch, grasp, row, commands, status)
            study.search_preview(batch, f"Release {generation+1}")
        ranked = sorted(archive.values(), key=lambda item: item[0])
        # Never count a suffix screen as verification. Always replay from preload.
        for rank, _, candidate in ranked:
            key = candidate.tobytes()
            if key in checked or len(checked)>=2:
                continue
            if any(rank[:2]) and generation+1 < RETURN_ROUNDS:
                break
            checked.add(key)
            trial = stage(study, "release_verification", 1, study.evaluate,
                          [study.timed(candidate)], release_knot=boundary)
            verified.append(trial)
            if trial["path_ok"]:
                return finish(trial)
            if generation+1 < RETURN_ROUNDS:
                break
        if len(checked)>=2:
            break
        pop = resample(np.stack([v for _, v, _ in ranked[:4]]), rng, RETURN_BATCH)
    return finish(min(verified, key=motion.return_rank))


@dataclass
class Candidate:
    vector: np.ndarray
    path: np.ndarray
    rank: tuple
    end: int
    via: float


def score(study, path, trace, matches):
    """Score the entire history. Keep physics active if contact starts early."""
    report = pathway.measure(trace, study.sign, study.targets[0])
    clear = rrt.reachable(study, path, trace) is not None
    valid = study.accepts(report, trace) and report["rms_mm"] <= waypoints.FINAL_MM
    errors = matches["waypoint_errors_mm"]
    via = shape_cost(errors[:-1])
    closing = int(trace["ends"][3*SUBDIVISIONS-1 if len(path)==KNOTS*SUBDIVISIONS else -3])
    early = np.count_nonzero(trace["links"][:closing])/HZ
    clearance = max(0., 3.-float(trace["gap"][:round(.9*HZ)].min()))
    durations = np.diff(np.r_[SUB, trace["ends"][:-1]])/HZ
    slope = np.diff(np.vstack((REST, path[:, :6])), axis=0)/durations[:, None]
    roughness = np.mean(np.square(np.diff(slope, axis=0)))
    loss = (2*via + 2*report["rms_mm"] + .6*study.goal_cost(trace)
            + .25*max(0., 185-report["turn"]) + 6*max(0, 3-report["links"])
            + 3*report["drift_mm"] + 5*early + 15*clearance
            + 50*report["overlap_mm"] + 100*max(0., -report["nonlocal_gap_mm"])
            + .5*report["duration_s"] + 3*roughness)
    return not clear, not valid, float(loss)


def append_route(nodes, table, matches, status, generation):
    """Connect actual matched frames from one trajectory for the PCA viewer."""
    parent = 0
    for stage, (xyz, seconds, error) in enumerate(zip(
            matches["waypoint_xyz_mm"], matches["waypoint_times_s"],
            matches["waypoint_errors_mm"], strict=True), 1):
        tick = (round(seconds*HZ)-1)//SUB
        nodes.append(dict(parent=parent, stage=stage, xyz=xyz, motor=table[tick].tolist(),
                          error=error, status=status, seconds=seconds, generation=generation))
        parent = len(nodes)-1
    return parent


def append_return(nodes, grasp, row, commands, status):
    parent = grasp
    for index, (seconds, xyz) in enumerate(row["_return_samples"]):
        stage = nodes[grasp]["stage"] - index - 1
        tick = (round(seconds*HZ)-1)//SUB
        nodes.append(dict(parent=parent, stage=stage, xyz=xyz, motor=commands[tick].tolist(),
                          error=row["return_errors_mm"][index] if stage else None,
                          status=status, seconds=seconds, generation=row.get("round"),
                          release=grasp))
        parent = len(nodes)-1
    return parent


def append_releases(nodes, trial, prefix, study, table):
    """Branch each return from its own held grasp, ending at simulated rest."""
    grasp = trial["waypoint_node"]
    history = trial.get("release_search", {}).get("history", [])
    for row in [*history, trial]:
        final = row is trial
        if final:
            commands = table
            status = nodes[grasp]["status"]
        else:
            path = np.vstack((prefix, row["suffix_kgf"]))
            commands, _ = command_table(study.timed(path))
            failed = not row["path_ok"] if row["direct"] else any(row["rank"][:2])
            status = "Attempt" if failed else "Alternative"
        parent = append_return(nodes, grasp, row, commands, status)
        del row["_return_samples"]
        if final:
            trial["return_node"] = parent
        elif not row["direct"]:
            nodes[parent]["cost"] = row["rank"][2]


def search_views(nodes, points):
    """Project editor references and simulated matches onto the same fixed axes."""
    views = waypoints.projections([*nodes, *points])
    for view in views.values():
        view["targets"] = view["points"][len(nodes):]
        del view["points"][len(nodes):]
    return views


def live_projection(points, publish):
    """Keep the first batch's PCA axes fixed until the full replay is available."""
    bases = {}

    def update(batch, label):
        views = {}
        for key in ("xyz", "motor"):
            rows = [*batch, *points]
            x = np.asarray([row[key] for row in rows], dtype=float).reshape(len(rows), -1)
            x -= x[0].copy()
            if key not in bases:
                bases[key] = np.linalg.svd(x-x.mean(0), full_matrices=False)[2][:2].T
            xy = (x @ bases[key]).round(3).tolist()
            views[key] = dict(points=xy[:len(batch)], targets=xy[len(batch):])
        nodes = [{k: n[k] for k in ("parent", "status", "release") if k in n} for n in batch]
        publish(dict(nodes=nodes, views=views, label=label))

    return update


def search(study, points):
    start = perf_counter()
    study.timing = timing = dict(stages=[], first_feasible_s=None, first_verified_s=None)
    rows, targets = waypoints.decode(points, study)
    if study.search_preview:
        study.search_preview = live_projection(points, study.search_preview)
    study.waypoint_targets = targets
    study.targets = [targets[-1]]
    peak = min(waypoints.limits(study.cfg), rrt.load_limit(study))
    slew = min(study.cfg["slew_kgf_s"], rig.POINT_SLEW)
    rng = np.random.default_rng(APPROACH_SEED)
    population = initial(study, rows[-1, :6], rng)
    local_elite = []
    nodes, archive, history = [], {}, []
    trials, tried = [], set()

    def verify(c):
        tried.add(c.path.tobytes())
        prefix = waypoints.with_hold(c.path, study.cfg["speed"])
        if len(rows)>1:
            trial = study.release(prefix)
        else:
            trial = stage(study, "direct_verification", 1, study.release, prefix)
        table, _ = motion.motor_table(study.cfg, trial)
        status = "Verified" if trial["path_ok"] else "Attempt"
        trial["waypoint_node"] = append_route(nodes, table, trial, status, None)
        append_releases(nodes, trial, prefix, study, table)
        trial["screen_node"] = c.end
        trials.append(trial)
        if trial["path_ok"] and timing["first_verified_s"] is None:
            timing["first_verified_s"] = perf_counter()-start
        return trial["path_ok"] and max(trial["waypoint_errors_mm"][:-1], default=0.) <= VIA_MM

    done = False
    for generation in range(0 if len(rows)>1 else 1, GENERATIONS+1):
        population[:, :-2] = np.clip(population[:, :-2], 0, peak)
        population[:, -2] = np.clip(population[:, -2], 2., 12.)
        population[:, -1] = np.clip(population[:, -1], .18, .7)
        if generation == 0:
            paths = guided_paths(rows, [], peak, slew, rng)
            # Keep the demonstration and five closures. Also try a slower
            # approach and a slower closing ramp before broad exploration.
            for path, section in zip(paths[-2:], (slice(None,-1), -1), strict=True):
                path[:] = paths[0]
                path[section,6] = np.minimum(30*study.cfg["speed"], 1.3*path[section,6])
        else:
            paths = [approach(v, peak, slew) for v in population]
        if generation and len(rows)>1:
            paths[-GUIDED_BATCH:] = guided_paths(rows, local_elite, peak, slew, rng)
        short = [np.vstack((p, [*p[-1, :6], SCREEN_HOLD*study.cfg["speed"]])) for p in paths]
        label = f"Trajectory CEM · {generation} of {GENERATIONS}" if generation else "Checking demonstrated route"
        traces = stage(study, "forward_cem" if generation else "demonstration",
                       len(short), study.run, label, short)
        if not nodes:
            nodes.append(dict(parent=None, stage=0, motor=REST.tolist(), status="Preload",
                              xyz=(np.asarray(study.start)[:, :3]*1000).tolist(), error=0.))
        batch = []
        for v, p, screened, trace in zip(population[:len(paths)], paths, short, traces, strict=True):
            matches = match(trace, targets, -1, len(trace["turn"]))
            rank = score(study, p, trace, matches)
            table, _ = command_table(study.timed(screened))
            end = append_route(nodes, table, matches,
                               "Blocked" if rank[0] else "Alternative", generation)
            nodes[end]["cost"] = rank[2]
            history.append(dict(round=generation, node=end, path_kgf=screened.tolist(),
                                rank=[bool(rank[0]), bool(rank[1]), rank[2]]))
            candidate = Candidate(v.copy(), p, rank, end, shape_cost(matches["waypoint_errors_mm"][:-1]))
            batch.append(candidate)
            archive[p.tobytes()] = candidate
        split = len(batch)-GUIDED_BATCH if len(rows)>1 else len(batch)
        elite = sorted(batch[:split], key=lambda c: c.rank)[:ELITES]
        local = sorted(batch[split:], key=lambda c: c.rank)[:3]
        local_elite = [c.path for c in local]
        for c in elite+local:
            if not c.rank[0]:
                for node in nodes[c.end-len(targets)+1:c.end+1]:
                    node["status"] = "Retained"
        if study.search_preview:
            study.preview_start = nodes[0]
            current = nodes[-len(batch)*len(targets):]
            offset = len(nodes)-len(current)-1
            preview = [nodes[0], *(dict(n, parent=n["parent"]-offset if n["parent"] else 0)
                                   for n in current)]
            study.search_preview(preview, f"Approach {generation}" if generation else "Demonstration")
        if elite:
            population = resample(np.stack([c.vector for c in elite]), rng)
        feasible = [c for c in batch if not any(c.rank[:2]) and
                    max((n["error"] for n in nodes[c.end-len(targets)+1:c.end]), default=0.) <= VIA_MM
                    and c.path.tobytes() not in tried]
        if feasible and timing["first_feasible_s"] is None:
            timing["first_feasible_s"] = perf_counter()-start
        if feasible and len(tried)<FINALISTS-1:
            done = verify(min(feasible, key=lambda c:c.rank))
            if done:
                break

    clear = sorted((c for c in archive.values() if not c.rank[0]), key=lambda c:c.rank)
    remaining = [c for c in clear if c.path.tobytes() not in tried]
    finalists = remaining[:FINALISTS-len(trials)]
    if len(rows)>1 and finalists and len(finalists)>1:
        closest = min(clear, key=lambda c:(c.via, c.rank))
        if closest.path.tobytes() not in tried and all(c is not closest for c in finalists):
            finalists[-1] = closest
    for c in finalists:
        if done or verify(c):
            break
    trials.sort(key=lambda t: (not t["path_ok"], shape_cost(t["waypoint_errors_mm"])
                               + .5*shape_cost(t.get("return_errors_mm", []))))
    views = stage(study, "pca", len(nodes), search_views, nodes, points)
    elapsed = perf_counter()-start
    timing.update(total_s=elapsed, grasp=points[-1].get("grasp_timing"),
                  batches=study.log, forward_evaluations=len(history),
                  other_s=elapsed-sum(s["seconds"] for s in timing["stages"]),
                  stopped_early=generation<GENERATIONS, completed_rounds=generation,
                  previous_forward_budget=POPULATION*GENERATIONS)
    result = dict(trials=trials, algorithm="guided_cem", speed=study.cfg["speed"], timing=timing,
                  search_history=history,
                  search_settings=dict(seed=APPROACH_SEED, rounds=GENERATIONS,
                                       population=POPULATION, elites=ELITES, knots=KNOTS,
                                       subdivisions=SUBDIVISIONS, screen_hold_s=SCREEN_HOLD,
                                       guided_batch=GUIDED_BATCH if len(rows)>1 else 0,
                                       early_waypoint_mm=VIA_MM, finalists=FINALISTS, final_rms_mm=waypoints.FINAL_MM),
                  waypoints=points, elapsed_s=elapsed,
                  graph=dict(nodes=nodes, views=views, continuous=True))
    if not trials:
        result["blocked"] = len(targets)
    return result
