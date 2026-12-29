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
TERMINAL_SIGMA = .10  # kgf per tendon
TERMINAL_WEIGHT = 8.  # loss per mean squared kgf
ENTRY_KNOTS = 2
SCREEN_HZ = 40
TRAVEL_WEIGHT = .08
ACCELERATION_WEIGHT = .06
POLISH_BATCH = 12
APPROACH_SEED = 42
RETURN_SEED = 71
CLOSING_SEED = 73
CLOSING_BATCH = 12
CLOSING_ROUNDS = 4
VIA_MM = 10.


def stage(study, label, count, function, *args, **kwargs):
    start = perf_counter()
    result = function(*args, **kwargs)
    if hasattr(study, "timing"):
        study.timing["stages"].append(dict(stage=label, count=count, seconds=perf_counter()-start))
    return result


def passages(xyz, targets):
    """Minimize squared posture errors with strictly increasing free passage times.

    Each row of the dynamic program adds one pose. Prefix minima over the
    previous row avoid a quadratic search over pairs of frames.
    """
    if not len(targets):
        return np.empty(0, dtype=int), np.empty(0)
    if len(xyz) < len(targets):
        raise ValueError("Too few approach frames for these waypoints.")
    distances = np.stack([pathway.rms(xyz, goal) for goal in targets])
    cost = distances[0]**2
    parents = []
    for error in distances[1:]:
        best = np.minimum.accumulate(cost)
        previous = np.maximum.accumulate(np.where(cost == best, np.arange(len(cost)), 0))
        parents.append(previous)
        cost = error**2 + np.r_[np.inf, best[:-1]]
    indices = [int(cost.argmin())]
    for previous in reversed(parents):
        indices.append(int(previous[indices[-1]-1]))
    ids = np.array(indices[::-1])
    return ids, distances[np.arange(len(ids)), ids]


def motion_metrics(trace, end):
    """Measure arm travel at 20 Hz and acceleration over 100 ms intervals.

    Use a uniform time grid so extra knot samples and the full verification
    rate do not change a trajectory's smoothness score. Exclude the hold.
    """
    ticks = trace["ticks"]
    grid = np.arange(HZ//20, end+1, HZ//20)
    if len(grid) < 2:
        return dict(travel_mm=0., acceleration_mm_s2=0.)
    # Screening includes every grid tick. Interpolate for resumed suffixes,
    # whose sample clock starts at the checkpoint.
    right = np.searchsorted(ticks, grid).clip(0, len(ticks)-1)
    left = np.maximum(0, right-1)
    weight = ((grid-ticks[left])/np.maximum(1, ticks[right]-ticks[left])).clip(0, 1)
    xyz = trace["xyz"]
    samples = xyz[left] + weight[:, None, None]*(xyz[right]-xyz[left])
    travel = pathway.rms(samples[1:], samples[:-1]).sum()
    acceleration = (samples[4:] - 2*samples[2:-2] + samples[:-4]) / .1**2
    rms = np.sqrt(np.mean(np.sum(acceleration**2, axis=-1))) if len(acceleration) else 0.
    return dict(travel_mm=float(travel), acceleration_mm_s2=float(rms))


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
    return dict(approach_motion=motion_metrics(trace, cutoff+SUB),
                waypoint_times_s=(ticks[sample]/HZ).tolist(),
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
    """Same minimizer as passages, in mm and on the previous equal-error scale."""
    return float(2*np.sqrt(np.mean(np.square(errors)))) if len(errors) else 0.


def time_ramps(population, peak, slew):
    """Quantize in guide order, extending individual ramps to respect slew."""
    per_tick = int(slew/RATE/STEP)
    if per_tick < 1:
        raise ValueError("Slew limit is below one motor step per tick.")
    for path in population:
        steps = np.clip(np.rint(path[:, :6]/STEP), 0, np.floor(peak/STEP))
        delta = np.diff(np.vstack((np.rint(REST/STEP), steps)), axis=0)
        minimum = np.ceil(abs(delta).max(axis=1)/per_tick)/RATE
        path[:, :6] = steps*STEP
        path[:, 6] = np.maximum(minimum, np.clip(path[:, 6], 0, 3))
    return list(population)


def demonstration(rows, peak, slew):
    """Keep the fast direct check before searching more flexible approaches."""
    paths = np.tile(rows, (GUIDED_BATCH, 1, 1))
    for path, offset in zip(paths[1:6], (1, -1, 2, -2, 3), strict=True):
        path[-1, :6] = np.roll(rows[-1, :6], offset)
    return time_ramps(paths, peak, slew)


def terminal_groups(loads, goal, rng):
    """Anchor one third, perturb one third and leave one third free."""
    count = len(loads) // 3
    loads[:count] = goal
    loads[count:2*count] = goal + rng.normal(0, TERMINAL_SIGMA, (count, 6))


def expand_prefix(path):
    """Add a free midpoint on each demonstrated ramp before the closing pull."""
    prefix = path[:-1]
    loads = np.vstack((REST, prefix[:, :6]))
    expanded = np.repeat(prefix, 2, axis=0)
    expanded[::2, :6] = (loads[:-1]+loads[1:])/2
    expanded[:, 6] *= .5
    return expanded


def demonstrated_population(demo, rng):
    """Expand a demonstrated ramp into two free entry knots and a closing pull."""
    ordered = sorted(demo, key=lambda c: c.rank)
    seed = demo[0].path
    prefix = expand_prefix(seed)
    entry = prefix[-1, :6]
    goal = seed[-1, :6]
    paths = np.empty((POPULATION, len(prefix)+1+ENTRY_KNOTS, 7))
    paths[:, :len(prefix)] = prefix
    # Seed every group with a shape-preserving spline through the demonstration.
    # All midpoint and waypoint commands remain free in subsequent generations.
    anchors = np.vstack((REST, seed[:-1, :6]))
    times = np.r_[0., np.cumsum(np.maximum(seed[:-1, 6], 1/RATE))]
    curve = PchipInterpolator(times, anchors)
    paths[2::4, :len(prefix):2, :6] = curve((times[1:]+times[:-1])/2)
    paths[1::2, :len(prefix)] += rng.normal(
        0, [.09]*6+[.12], paths[1::2, :len(prefix)].shape)
    for i, path in enumerate(paths):
        closing = ordered[i % len(ordered)].path[-1, :6]
        path[-1] = [*closing, seed[-1, 6]/3]
        if i % GUIDED_BATCH == 0:
            path[-3:-1, :6] = np.linspace(entry, closing, 4)[1:-1]
        else:
            # Vary the direction and amount of unloading before contact.
            relaxed = REST + (.25, .55, .85)[i % 3]*(entry-REST)
            bearing = np.roll(goal, i % GUIDED_BATCH - 1)
            path[-3, :6] = relaxed
            path[-2, :6] = .35*relaxed + .65*bearing
        path[-3:-1, 6] = [.6, .8]
    return paths


def refine_demonstration(elite, rng):
    """Share all elite histories, including the entry knots, across terminal groups."""
    paths = np.stack([c.path for c in elite])
    mean = paths.mean(axis=0)
    spread = np.maximum(paths.std(axis=0), [.08]*6+[.12])
    weights = rng.normal(size=(POPULATION, len(paths))) / np.sqrt(len(paths))
    population = mean + .8*np.einsum("ij,jkl->ikl", weights, paths-mean)
    population += .6*rng.normal(size=population.shape)*spread
    # Keep a local neighborhood of the best history in each group.
    for group in np.split(population, 3):
        group[0] = paths[0]
        group[1:4] = paths[0] + .25*rng.normal(size=group[1:4].shape)*spread
    return population


def polish_paths(path, peak, slew, rng):
    """Compare a verified incumbent to nearby time and bend adjustments."""
    paths = np.tile(path, (POLISH_BATCH, 1, 1))
    # Smooth the free controls toward neighboring ramps without moving
    # the closing command. Leave the first path unchanged for comparison.
    loads = np.vstack((REST, path[:, :6]))
    adjustment = (loads[2:]+loads[:-2])/2-loads[1:-1]
    paths[1:4, :-1, :6] += np.array([.04, .1, .2])[:, None, None]*adjustment
    paths[4:7, :, 6] *= np.array([1.05, 1.12, 1.2])[:, None]
    paths[7:, :-1] += rng.normal(0, [.035]*6+[.08], paths[7:, :-1].shape)
    return [path, *time_ramps(paths[1:], peak, slew)]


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


def score(study, path, trace, matches, terminal_load):
    """Score the entire history. Keep physics active if contact starts early."""
    report = pathway.measure(trace, study.sign, study.targets[0])
    clear = rrt.reachable(study, path, trace) is not None
    valid = study.accepts(report, trace) and report["rms_mm"] <= waypoints.FINAL_MM
    errors = matches["waypoint_errors_mm"]
    via = shape_cost(errors[:-1])
    if len(errors)>1 and "waypoint_times_s" in matches:
        closing = round(matches["waypoint_times_s"][-2]*HZ)
    else:
        closing = int(trace["ends"][3*SUBDIVISIONS-1 if len(path)==KNOTS*SUBDIVISIONS else -3])
    early = np.count_nonzero(trace["links"][:closing])/HZ
    clearance = max(0., 3.-float(trace["gap"][:round(.9*HZ)].min()))
    durations = np.diff(np.r_[SUB, trace["ends"][:-1]])/HZ
    slope = np.diff(np.vstack((REST, path[:, :6])), axis=0)/durations[:, None]
    roughness = np.mean(np.square(np.diff(slope, axis=0))) if len(slope)>1 else 0.
    loss = (2*via + 2*report["rms_mm"] + .6*study.goal_cost(trace)
            + .25*max(0., 185-report["turn"]) + 6*max(0, 3-report["links"])
            + 3*report["drift_mm"] + 5*early + 15*clearance
            + 50*report["overlap_mm"] + 100*max(0., -report["nonlocal_gap_mm"])
            + .5*report["duration_s"] + 3*roughness)
    loss += TERMINAL_WEIGHT * np.mean(np.square(path[-1, :6]-terminal_load))
    metrics = matches.get("approach_motion") or motion_metrics(trace, trace["ends"][-2])
    loss += TRAVEL_WEIGHT*metrics["travel_mm"] + ACCELERATION_WEIGHT*metrics["acceleration_mm_s2"]
    return not clear, not valid, float(loss)


def verified_loss(study, path, trace, trial, release_knot):
    """Rescore the complete approach and hold, excluding release from forward costs."""
    end = trial["release"]*SUB
    forward = {k: trace[k][:end] for k in ("turn", "links", "gap", "sep", "xyz", "ticks")}
    forward["ends"] = trace["ends"][:release_knot]
    prediction = trial["prediction"]
    station = prediction.get("axial_mm")
    angle = prediction.get("angle_deg")
    if station is not None and angle is not None:
        forward["grasp"] = np.array([station, angle])
    return score(study, path[:release_knot-1], forward, trial, study.terminal_load)[2]


def selection_key(trial):
    """A failed replay cannot displace a verified one. Prefer a completed grasp among misses."""
    prediction = trial["prediction"]
    cost = trial["approach_cost"] + .1*shape_cost(trial.get("return_errors_mm", []))
    return not trial["path_ok"], not prediction["matched"], cost


def closing_seeds(entry, goal, previous, *, wide=False):
    """Relax the current bend, sweep toward the barrel, then load the grasp."""
    seeds = []
    for fraction in (.25, .65):
        relaxed = REST + fraction*(entry-REST)
        for shift in (0, 1, -1, 2, -2, 3):
            lean = .35*relaxed + .65*np.roll(goal, shift)
            seeds.append([[*relaxed, .6], [*lean, .8], [*goal, 1.]])
    population = np.asarray(seeds)
    # Preserve the partial wrap discovered by the whole-path search. A
    # straight pull toward the static hold can pass on the wrong side.
    for i, mix in enumerate((0., .25, .5)):
        end = (1-mix)*previous + mix*goal
        population[i, :, :6] = np.linspace(entry, end, 4)[1:]
        population[i, :, 6] = max(.2, np.max(abs(end-entry))/3)
    if not wide:
        return population
    # Sweep every 30 degrees in guide order. Interpolate adjacent guides
    # for intermediate bearings and keep the last pull that earned contact.
    sweep = []
    guides = np.arange(6)
    for i in range(12):
        rotated = np.interp(guides-i/2, guides, previous, period=6)
        fraction = (0., .35, .7, .95)[i % 4]
        relaxed = REST + fraction*(entry-REST)
        lean = .35*relaxed + .65*rotated
        sweep.append([[*relaxed, .6], [*lean, .8], [*previous, 1.]])
        # Small directional corrections during the original closing ramp.
        ramp = population[0].copy()
        ramp[0, :6] *= .9
        ramp[1, :6] += .18*(rotated-previous)
        sweep.append(ramp)
    return np.concatenate((population, sweep))


def joined_trace(before, after, boundary):
    """Resumed traces carry absolute ticks and all knot ends, but only suffix samples."""
    keep = before["ticks"] <= boundary
    trace = after.copy()
    for key in ("ticks", "xyz"):
        trace[key] = np.concatenate((before[key][keep], after[key]))
    for key in ("turn", "links", "gap", "sep"):
        trace[key] = np.concatenate((before[key][:boundary], after[key]))
    return trace


def show_batch(study, nodes, batch, elite, stages, label):
    """Mark the retained paths and publish just this batch with local parent IDs."""
    for candidate in elite:
        if not candidate.rank[0]:
            for node in nodes[candidate.end-stages+1:candidate.end+1]:
                node["status"] = "Retained"
    if study.search_preview:
        study.preview_start = nodes[0]
        current = nodes[-len(batch)*stages:]
        offset = len(nodes)-len(current)-1
        preview = [nodes[0], *(dict(n, parent=n["parent"]-offset if n["parent"] else 0)
                               for n in current)]
        study.search_preview(preview, label)


def contact_closing(study, candidate, goal, nodes, history, peak, slew):
    """Branch from the command knot closest to the last intermediate passage."""
    terminal_load = np.clip(np.rint(goal/STEP), 0, np.floor(peak/STEP))*STEP
    path = candidate.path
    last = nodes[nodes[candidate.end]["parent"]]["seconds"]
    _, ends = command_table(study.timed(path))
    knot = int(np.argmin(abs(ends-last*HZ))) + 1
    prefix = path[:knot]
    hold = SCREEN_HOLD*study.cfg["speed"]
    # Capture the complete material state once. The short tail is discarded.
    probe = np.vstack((prefix, [*prefix[-1, :6], 1/RATE]))
    before, = stage(study, "closing_checkpoint", 1, study.run,
                    "Saving last waypoint", [probe], freeze_knot=knot)
    checkpoint = before.pop("held_origin")
    boundary = int(before["ends"][knot-1])
    rng = np.random.default_rng(CLOSING_SEED)
    population = closing_seeds(prefix[-1, :6], goal, path[-1, :6],
                               wide=study.cfg.get("wide_closing", False))
    study.timing["closing_initial_candidates"] = len(population)
    best = None
    targets = study.waypoint_targets
    for iteration in range(1, CLOSING_ROUNDS+1):
        terminal_groups(population[:, -1, :6], goal, rng)
        # Preserve the selected closing history in the free terminal group.
        # Anchoring the first third to the static goal would overwrite it.
        if best is not None:
            population[-1] = best.vector
        elif len(path)-knot == 3:
            population[-1] = path[knot:]
        else:
            population[-1] = population[0]
            population[-1, -1, :6] = path[-1, :6]
        paths = []
        for suffix in population:
            suffix[:, :6] = np.clip(np.rint(suffix[:, :6]/STEP), 0, np.floor(peak/STEP))*STEP
            delta = np.diff(np.vstack((prefix[-1, :6], suffix[:, :6])), axis=0)
            ticks = np.ceil(np.rint(abs(delta)/STEP).max(axis=1)/int(slew/RATE/STEP))
            suffix[:, 6] = np.maximum(ticks/RATE, np.clip(suffix[:, 6], .2, 3.))
            paths.append(np.vstack((prefix, suffix, [*suffix[-1, :6], hold])))
        label = f"Contact closing · {iteration} of {CLOSING_ROUNDS}"
        traces = stage(study, "closing_cem", len(paths), study.run, label, paths,
                       resume=checkpoint)
        batch = []
        for index, (suffix, screened, tail) in enumerate(zip(population, paths, traces, strict=True)):
            trace = joined_trace(before, tail, boundary)
            matches = match(trace, targets, -1, len(trace["turn"]))
            blocked, missed, loss = score(study, screened[:-1], trace, matches, terminal_load)
            loss += pathway.cylinder_cost(trace, targets[-1], study.geom, study.sign)
            table, _ = command_table(study.timed(screened))
            generation = GENERATIONS + iteration
            end = append_route(nodes, table, matches,
                               "Blocked" if blocked else "Alternative", generation)
            nodes[end]["cost"] = loss
            history.append(dict(round=generation, stage="closing", node=end, index=index,
                                turn_deg=float((study.sign*tail["turn"][-HZ:]).min()),
                                contact_links=int(tail["links"][-HZ:].min()),
                                prefix_node=candidate.end, prefix_knots=knot, path_kgf=screened.tolist(),
                                rank=[bool(blocked), bool(missed), loss]))
            batch.append(Candidate(suffix, screened[:-1], (blocked, missed, loss), end,
                                   shape_cost(matches["waypoint_errors_mm"][:-1])))
        batch.sort(key=lambda c: c.rank)
        elite = batch[:4]
        show_batch(study, nodes, batch, elite, len(targets), label)
        if best is None or elite[0].rank < best.rank:
            best = elite[0]
        if not any(best.rank[:2]):
            break
        values = np.stack([c.vector for c in elite])
        sigma = np.maximum(values.std(axis=0), [.12]*6+[.15])
        population = rng.normal(values.mean(axis=0), sigma, (CLOSING_BATCH, 3, 7))
        population[-4:-1] = rng.normal(best.vector, .3*sigma, (3, 3, 7))
    return best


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
    guided = len(rows) > 1
    goal = np.clip(np.rint(rows[-1, :6]/STEP), 0, np.floor(peak/STEP))*STEP
    study.terminal_load = goal
    study.screen_hz = SCREEN_HZ
    if not guided:
        population = initial(study, goal, rng)
    nodes, archive, history = [], {}, []
    trials, tried = [], set()
    verified_inputs = {}

    def verify(c):
        tried.add(c.path.tobytes())
        verified_inputs[c.end] = c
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

    def screen(paths, generation, label, phase, vectors=None):
        short = [np.vstack((p, [*p[-1, :6], SCREEN_HOLD*study.cfg["speed"]])) for p in paths]
        traces = stage(study, phase, len(short), study.run, label, short)
        if not nodes:
            nodes.append(dict(parent=None, stage=0, motor=REST.tolist(), status="Preload",
                              xyz=(np.asarray(study.start)[:, :3]*1000).tolist(), error=0.))
        batch = []
        for i, (p, screened, trace) in enumerate(zip(paths, short, traces, strict=True)):
            matches = match(trace, targets, -1, len(trace["turn"]))
            rank = score(study, p, trace, matches, goal)
            table, _ = command_table(study.timed(screened))
            end = append_route(nodes, table, matches,
                               "Blocked" if rank[0] else "Alternative", generation)
            nodes[end]["cost"] = rank[2]
            history.append(dict(round=generation, stage=phase, node=end, path_kgf=screened.tolist(),
                                motion=matches["approach_motion"],
                                rank=[bool(rank[0]), bool(rank[1]), rank[2]]))
            vector = p if vectors is None else vectors[i].copy()
            candidate = Candidate(vector, p, rank, end, shape_cost(matches["waypoint_errors_mm"][:-1]))
            batch.append(candidate)
            archive[p.tobytes()] = candidate
        return batch

    done = False
    for generation in range(0 if guided else 1, GENERATIONS+1):
        if generation == 0:
            paths = demonstration(rows, peak, slew)
            # Keep the demonstration and five closures. Also try a slower
            # approach and a slower closing ramp before broad exploration.
            for path, section in zip(paths[-2:], (slice(None,-1), -1), strict=True):
                path[:] = paths[0]
                path[section,6] = np.minimum(30*study.cfg["speed"], 1.3*path[section,6])
        elif guided:
            terminal_groups(population[:, -1, :6], goal, rng)
            paths = time_ramps(population, peak, slew)
        else:
            terminal_groups(population[:, -8:-2], goal, rng)
            population[:, :-2] = np.clip(population[:, :-2], 0, peak)
            population[:, -2] = np.clip(population[:, -2], 2., 12.)
            population[:, -1] = np.clip(population[:, -1], .18, .7)
            paths = [approach(v, peak, slew) for v in population]
        label = f"Trajectory CEM · {generation} of {GENERATIONS}" if generation else "Checking demonstrated route"
        batch = screen(paths, generation, label, "forward_cem" if generation else "demonstration",
                       None if guided else population)
        elite = sorted(batch, key=lambda c: c.rank)[:ELITES]
        show_batch(study, nodes, batch, elite, len(targets),
                   f"Approach {generation}" if generation else "Demonstration")
        if generation == 0:
            population = demonstrated_population(batch, rng)
        elif guided:
            population = refine_demonstration(elite, rng)
        else:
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
    if guided and len(finalists)>1:
        # Reserve a full hold for the best joint posture match. A perfect
        # intermediate prefix alone says nothing about the closing ramp.
        closest = min(remaining, key=lambda c: (c.rank[1], c.via + nodes[c.end]["error"], c.rank))
        if all(c is not closest for c in finalists):
            finalists[-1] = closest
    for c in finalists:
        if done or verify(c):
            break
    if len(rows) > 1 and trials and not any(t["path_ok"] for t in trials):
        # Choose the approach by its full hold replay, since a short screen
        # can hide drift or the loss of a partial wrap.
        closest = min(trials, key=lambda t: shape_cost(t["waypoint_errors_mm"]))
        seed = verified_inputs[closest["screen_node"]]
        closing = contact_closing(study, seed, rows[-1, :6], nodes, history, peak, slew)
        if not closing.rank[0] and closing.path.tobytes() not in tried:
            if not closing.rank[1] and timing["first_feasible_s"] is None:
                timing["first_feasible_s"] = perf_counter()-start
            verify(closing)
    if guided and any(t["path_ok"] for t in trials):
        incumbent = verified_inputs[min(trials, key=selection_key)["screen_node"]]
        paths = polish_paths(incumbent.path, peak, slew, rng)
        label = "Refining verified motion"
        batch = screen(paths, history[-1]["round"]+1, label, "polish")
        best = min(batch, key=lambda c: c.rank)
        show_batch(study, nodes, batch, [best], len(targets), label)
        if not best.rank[0] and best.rank < batch[0].rank and best.path.tobytes() not in tried:
            verify(best)
    trials.sort(key=selection_key)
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
                                       closing_seed=CLOSING_SEED, closing_rounds=CLOSING_ROUNDS,
                                       closing_batch=CLOSING_BATCH,
                                       wide_closing=study.cfg.get("wide_closing", False),
                                       terminal_sigma_kgf=TERMINAL_SIGMA, terminal_weight=TERMINAL_WEIGHT,
                                       terminal_group_size=POPULATION//3, entry_knots=ENTRY_KNOTS if guided else 0,
                                       population=POPULATION, elites=ELITES,
                                       knots=2*(len(rows)-1)+1+ENTRY_KNOTS if guided else KNOTS,
                                       screen_hz=SCREEN_HZ, polish_batch=POLISH_BATCH,
                                       travel_weight=TRAVEL_WEIGHT, acceleration_weight=ACCELERATION_WEIGHT,
                                       subdivisions=1 if guided else SUBDIVISIONS, screen_hold_s=SCREEN_HOLD,
                                       guided_batch=GUIDED_BATCH if len(rows)>1 else 0,
                                       early_waypoint_mm=VIA_MM, finalists=FINALISTS, final_rms_mm=waypoints.FINAL_MM),
                  waypoints=points, elapsed_s=elapsed,
                  graph=dict(nodes=nodes, views=views, continuous=True))
    if not trials:
        result["blocked"] = len(targets)
    return result
