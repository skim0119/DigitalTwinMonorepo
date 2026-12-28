"""Continuous guided approach. CEM samples whole trajectories, never pose-by-pose."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.interpolate import PchipInterpolator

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
    return dict(return_times_s=(ticks[moving[ids]]/HZ).tolist(),
                return_errors_mm=errors.tolist())


def reverse_release(study, prefix):
    """Optimize the return from the held state, keeping the entire approach fixed."""
    peak = min(waypoints.limits(study.cfg), rrt.load_limit(study))
    slew = min(study.cfg["slew_kgf_s"], rig.POINT_SLEW)
    # Parameterize in approach order so that reversing the ramps locks both
    # ends. Only the optimized approach seeds the search, never editor loads.
    knots = np.vstack((REST, prefix[:-1, :6]))
    seed = PchipInterpolator(np.linspace(0, 1, len(knots)), knots)(
        np.linspace(0, 1, KNOTS+1)[1:])
    rng = np.random.default_rng(71)
    center = np.r_[seed.ravel(), 4., .4]
    pop = rng.normal(center, np.r_[np.full(6*KNOTS, .32), .8, .08],
                     (RETURN_BATCH, len(center)))
    pop[0] = center
    archive = {}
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
        traces = study.run(f"Reverse waypoints · {generation+1} of {RETURN_ROUNDS}", paths)
        for vector, path, trace in zip(pop, paths, traces, strict=True):
            passes = return_passes(trace, study.waypoint_targets, len(prefix))
            gap = trace["gap"][-HZ//2:].min()
            xyz = trace["xyz"]
            drift = np.linalg.norm(xyz[trace["ticks"] > len(trace["gap"])-HZ//4]-xyz[-1],
                                   axis=-1).max()
            clear = rrt.reachable(study, path, trace) is not None
            free = gap > 5 and not trace["links"][-HZ//2:].any() and drift <= 4
            duration = (trace["ends"][-1]-trace["ends"][len(prefix)-1])/HZ
            cost = (np.mean(passes["return_errors_mm"]) + .4*duration +
                    4*max(0., 5-gap) + 5*max(0., drift-4))
            archive[path.tobytes()] = ((not clear, not free, cost), vector.copy(), path)
        ranked = sorted(archive.values(), key=lambda item: item[0])
        pop = resample(np.stack([v for _, v, _ in ranked[:4]]), rng, RETURN_BATCH)
    # Recheck the best two from preload with full contact and clearance checks.
    return study.evaluate([study.timed(p) for _, _, p in ranked[:2]], release_knot=len(prefix))


@dataclass
class Candidate:
    vector: np.ndarray
    path: np.ndarray
    rank: tuple
    end: int


def score(study, path, trace, matches):
    """Score the entire history. Keep physics active if contact starts early."""
    report = pathway.measure(trace, study.sign, study.targets[0])
    clear = rrt.reachable(study, path, trace) is not None
    valid = study.accepts(report, trace) and report["rms_mm"] <= waypoints.FINAL_MM
    errors = matches["waypoint_errors_mm"]
    via = np.mean(errors[:-1]) if len(errors) > 1 else 0.
    # The first three spline intervals are the nominal free-space approach.
    closing = int(trace["ends"][3*SUBDIVISIONS-1])
    early = np.count_nonzero(trace["links"][:closing])/HZ
    clearance = max(0., 3.-float(trace["gap"][:round(.9*HZ)].min()))
    slope = np.diff(np.vstack((REST, path[:, :6])), axis=0)/path[:, 6, None]
    roughness = np.mean(np.square(np.diff(slope, axis=0)))
    loss = (via + 2*report["rms_mm"] + .6*study.goal_cost(trace)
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


def search(study, points):
    from pathway_web import motor_table

    start = perf_counter()
    rows, targets = waypoints.decode(points, study)
    study.waypoint_targets = targets
    study.targets = [targets[-1]]
    study.pass_through = True
    peak = min(waypoints.limits(study.cfg), rrt.load_limit(study))
    slew = min(study.cfg["slew_kgf_s"], rig.POINT_SLEW)
    rng = np.random.default_rng(42)
    population = initial(study, rows[-1, :6], rng)
    nodes, archive = [], {}
    for generation in range(1, GENERATIONS+1):
        population[:, :-2] = np.clip(population[:, :-2], 0, peak)
        population[:, -2] = np.clip(population[:, -2], 2., 12.)
        population[:, -1] = np.clip(population[:, -1], .18, .7)
        paths = [approach(v, peak, slew) for v in population]
        short = [np.vstack((p, [*p[-1, :6], SCREEN_HOLD*study.cfg["speed"]])) for p in paths]
        traces = study.run(f"Trajectory CEM · {generation} of {GENERATIONS}", short)
        if not nodes:
            nodes.append(dict(parent=None, stage=0, motor=REST.tolist(), status="Preload",
                              xyz=(np.asarray(study.start)[:, :3]*1000).tolist(), error=0.))
        batch = []
        for v, p, screened, trace in zip(population, paths, short, traces, strict=True):
            matches = match(trace, targets, -1, len(trace["turn"]))
            rank = score(study, p, trace, matches)
            table, _ = command_table(study.timed(screened))
            end = append_route(nodes, table, matches,
                               "Blocked" if rank[0] else "Alternative", generation)
            candidate = Candidate(v.copy(), p, rank, end)
            batch.append(candidate)
            archive[p.tobytes()] = candidate
        elite = sorted(batch, key=lambda c: c.rank)[:ELITES]
        for c in elite:
            if not c.rank[0]:
                for node in nodes[c.end-len(targets)+1:c.end+1]:
                    node["status"] = "Retained"
        population = resample(np.stack([c.vector for c in elite]), rng)

    trials = []
    for c in sorted(archive.values(), key=lambda item: item.rank)[:FINALISTS]:
        if c.rank[0]:
            break
        # Forward replay from preload, including the long hold and release.
        trial = study.release(waypoints.with_hold(c.path, study.cfg["speed"]))
        table, _ = motor_table(study.cfg, trial)
        status = "Verified" if trial["path_ok"] else "Attempt"
        trial["waypoint_node"] = append_route(nodes, table, trial, status, None)
        trials.append(trial)
        if trial["path_ok"]:
            break
    trials.sort(key=lambda t: (not t["path_ok"], t["terminal_rms_mm"],
                               sum(t["waypoint_errors_mm"])))
    result = dict(trials=trials, algorithm="guided_cem", speed=study.cfg["speed"],
                  waypoints=points, elapsed_s=perf_counter()-start,
                  graph=dict(nodes=nodes, views=waypoints.projections(nodes), continuous=True))
    if not trials:
        result["blocked"] = len(targets)
    return result
