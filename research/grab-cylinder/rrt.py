"""Batched, goal-biased kinodynamic RRT for tendon-driven cylinder grasps."""

from dataclasses import dataclass

import numpy as np

import cylinder_r20
import pathway
import rig
from path_rollout import NEWTONS_PER_KGF, POINT_TARGET, RATE, REST, SLEW, STEP
from plant import RADII

TARGET_ARC = 200.  # degrees, with margin over the 180° wrap threshold
WIDE_BENDS = ((2.1, 2.5), (2.4, 2.9), (2.75, 2.9))


class NoApproach(ValueError):
    """All prefixes, including extensions from preload, were obstructed."""


@dataclass(frozen=True)
class Budget:
    seed: int = 18
    rounds: int = 5
    samples: int = 5
    finalists: int = 8
    action_weight: float = 0.
    coverage: bool = False

    def __post_init__(self):
        if not np.isfinite(self.action_weight) or self.action_weight < 0:
            raise ValueError("Action weight must be finite and nonnegative.")


HYBRID_BUDGET = Budget(action_weight=1.)


def action_cost(path):
    """Total absolute tension change plus excess travel from reversals (kgf).

    Each motor ramp is monotone after quantization, so its total variation
    equals the difference between its endpoints regardless of speed.
    """
    loads = np.rint(np.vstack((REST, path[:, :6])) / STEP)
    travel = np.abs(np.diff(loads, axis=0)).sum()
    direct = np.abs(loads[-1] - loads[0]).sum()
    return float((2 * travel - direct) * STEP)


@dataclass
class Node:
    # Retain the entire prefix for exact checkpoint lookup and cold workers.
    path: np.ndarray
    xyz: np.ndarray
    turn: float
    complete_seed: bool = False

    def distance(self, xyz, turn, radius):
        """Squared distance in mm² from shape RMS, tip and signed contact arc."""
        delta = self.xyz - xyz
        return (np.square(delta).sum() / len(delta) + .16 * (delta[-1] @ delta[-1])
                + (radius * np.radians(self.turn - turn)) ** 2)

    def cost(self, query, radius, weight):
        distance = self.distance(*query, radius)
        if not weight:
            return distance
        return np.sqrt(distance) + weight * action_cost(self.path)


def sample(nodes, targets, rng, goal):
    if goal:
        # A reference pose can itself be only a partial wrap.
        return targets[rng.integers(len(targets))], TARGET_ARC
    # Explore near previously reached shapes. Displace the distal links
    # together, keeping the base fixed. Samples are queries, never states.
    base = nodes[rng.integers(len(nodes))]
    weights = np.linspace(0, 1, len(base.xyz))[:, None]
    return base.xyz + weights * rng.normal(0, 45, 3), rng.uniform(-45, 230)


def load_limit(study):
    # Even the slowest preview must fit a full reversal inside the
    # 30-second segment limit in path_rollout.controls, including release.
    ticks = np.floor(30 * study.cfg["speed"] * RATE)
    return min(POINT_TARGET, ticks * SLEW * STEP)


def steer(study, node, goal, rng, target=None):
    """Shoot two controls from the same node, one informed and one random."""
    last = node.path[-1, :6] if len(node.path) else REST
    if goal:
        reference = study.ref
        if getattr(study, "load_refs", None) and target is not None:
            reference = next(ref for xyz, ref in zip(study.targets, study.load_refs, strict=True)
                             if xyz is target)
        desired = np.asarray(reference["force_n"]) / NEWTONS_PER_KGF
    else:
        desired = last
    local = desired + rng.normal(0, .35, 6)
    pull = pathway.pull(rng.uniform(0, 360), rng.uniform(1., POINT_TARGET))
    for load in (local, pull):
        # Bound the extension in load space. The common motor table enforces
        # quantization, speed and slew even for simultaneous tendon changes.
        delta = load - last
        scale = min(1., rng.uniform(.55, 1.65) / max(abs(delta).max(), 1e-9))
        end = np.clip(last + scale * delta, 0, load_limit(study))
        yield np.vstack((node.path, [*end, .35]))


def reachable(study, path, trace):
    """Return a forward endpoint only for a clear, admissible prefix."""
    if not (trace["gap"].min() > -.6 and trace["sep"].min() > 0):
        return None
    if "r20_side_z_mm" in study.cfg:
        try:
            cylinder_r20.check_path(trace["xyz"] / 1000, study.geom, study.cfg, RADII)
        except ValueError:
            return None
    return Node(path, trace["xyz"][-1], study.sign * trace["turn"][-1])


def seed_paths(study):
    """Cover both a tight curl and a wider swing past the free end."""
    primitives = list(pathway.primitives(study.family))
    count = 4 if study.family == -1 else 8
    for i in np.linspace(0, len(primitives)-1, count, dtype=int):
        yield study.orient(primitives[i])
    if study.family == -1:
        # Uncurl on the far side before reversing. A tight reversal can
        # cross the mount guard even when the cylinder itself is clear.
        for bearing in (135, 140, 145, 150):
            yield study.orient(pathway.knots([
                (0, 1.85), (45, 1.75), (90, 1.85), (bearing, 1.3), (270, 2.65)
            ]))


def sweep_paths(study):
    """Approach tangentially, then rotate the bend around the loaded barrel.

    For an upright cylinder the entry tangent is horizontal. Its direction
    reverses with either the winding or the cylinder axis. As the cylinder
    tips down, the entry and closing pulls move toward the barrel normal.
    Generate loads in the actual guide frame, avoiding interpolation of two
    already saturated loads. The solver checks every intermediate motion.
    """
    axis = np.asarray(study.geom["axis"])
    normal = cylinder_r20.approach_normal(study.geom, study.cfg["length_mm"])
    yaw = np.degrees(np.arctan2(normal[1], normal[0]))
    tilt = study.sign*np.degrees(np.arcsin(np.clip(axis[2], -1., 1.)))
    direction = np.clip(tilt/30, -1., 1.)
    radius = rig.radius(study.cfg["cylinder"])
    # A larger barrel needs less curl before it intercepts the arm.
    scale = np.sqrt(30 / (radius+10))

    def bend(entries):
        return pathway.knots([(yaw+angle, force) for angle, force in entries])

    for offset in (-12, 0, 12):
        yield bend([(offset-.4*tilt, 2.8*scale), (.65*tilt, 3.45)])
    for offset in (-5, 5):
        yield bend([(offset, 2.85*scale), (0, POINT_TARGET)])
    for peak in (2.7, 3.45):
        yield bend([(0, peak)])
    # A counterbend changes the starting curvature and friction history
    # before the first loaded link pins the arm against the near surface.
    for peak in (1.85, 2.4):
        for offset in (-15, 15):
            yield bend([(180, peak*scale), (offset, 2.8*scale), (0, POINT_TARGET)])
    # Near a wide barrel the first links can touch early. A stronger
    # counterbend delays that contact while the distal links swing around.
    reach = np.linalg.norm(study.geom["center_mm"][:2])
    if radius >= 40 and reach <= radius+28 and abs(tilt) <= 35:
        for peak, entry in WIDE_BENDS:
            for offset in (-30, 30):
                yield bend([(180, peak), (offset, entry), (0, POINT_TARGET)])
    for lift in (1.5, 2.05):
        yield bend([(-145*direction, lift), (-35*direction, 1.8*scale),
                    (15*direction, 1.92*scale), (80*tilt/90, 3.4)])
    for close, peak in ((75, 3.), (82.5, 3.16), (84, 2.94), (87, 3.), (95, 3.)):
        yield bend([(-110*direction, 1.5), (-10*direction, 1.65*scale),
                    (40*direction, 2.2*scale), (close*direction, peak)])
    for entry, lift in ((-5, 1.65), (8, 1.9)):
        for sweep, peak in ((52, 3.4), (70, 2.6), (70, 3.4)):
            yield bend([(-85*direction, 1.1), (entry*direction, lift*scale),
                        (sweep*tilt/90, 2.4*scale), (82*tilt/90, peak)])

    # For a turn that needs upward motion at first contact, go past
    # the free end and then reverse. Aim at the actual translated tip.
    if study.sign*np.cross(axis, normal)[2] < 0:
        tip = np.asarray(study.geom["center_mm"]) + .5*study.cfg["length_mm"]*axis
        bearing = np.degrees(np.arctan2(tip[1], tip[0]))
        offset = (bearing-yaw+180) % 360 - 180
        side = 1 if offset > 0 else -1
        for lift in (1.8, 2.4):
            for reversal in (65, 105):
                yield bend([(offset+side*25, lift), (offset*.6, lift),
                            (0, lift), (-side*reversal, 2.2), (180, 3.35)])


def seed_tree(study, coverage=False):
    paths = list(sweep_paths(study) if coverage else seed_paths(study))
    limit = load_limit(study)
    if coverage:
        limit = min(limit, study.cfg.get("target_limit_kgf", POINT_TARGET))
    for path in paths:
        path[:, :6] = np.minimum(path[:, :6], limit)
    complete = {}
    if coverage:
        complete = {p.tobytes(): p for p in paths}
        paths = list(complete.values())
    traces = study.run("RRT · Seeding approaches", paths)
    root = Node(np.empty((0, 7)), np.asarray(study.start)[:, :3] * 1000, 0.)
    nodes = [root]
    plot = getattr(study, "tree_plot", None)
    if plot:
        plot.add(None, root.xyz, REST, "Preload")
    seen = set()
    for path, trace in zip(paths, traces, strict=True):
        # Preserve viable intermediate knots even if the remainder collides.
        for i, end in enumerate(trace["ends"], 1):
            prefix = path[:i]
            key = prefix.tobytes()
            if key in seen:
                continue
            part = {k: trace[k][:end] for k in ("gap", "sep", "turn")}
            part["xyz"] = trace["xyz"][trace["ticks"] <= end]
            node = reachable(study, prefix, part)
            if plot:
                plot.branch(prefix, part["xyz"][-1], "Blocked" if node is None else "Retained")
            if node is None:
                break
            node.complete_seed = key in complete
            seen.add(key)
            nodes.append(node)
    if plot:
        plot.growth("RRT seeds", 1)
    return nodes


def grow(study, budget):
    """Seed from the preloaded root, then repeatedly extend nearest nodes."""
    rng = np.random.default_rng(budget.seed)
    radius = rig.radius(study.cfg["cylinder"])
    nodes = seed_tree(study, budget.coverage)
    plot = getattr(study, "tree_plot", None)
    for step in range(budget.rounds):
        # Sample without replacement within a batch to avoid spending the
        # whole batch on one attractive but potentially trapped parent.
        available = nodes.copy()
        queries, paths = [], []
        for j in range(budget.samples):
            goal = j == 0 or rng.random() < .45
            if j == 0 and getattr(study, "load_refs", None):
                query = study.targets[step % len(study.targets)], TARGET_ARC
            else:
                query = sample(nodes, study.targets, rng, goal)
            idx = min(range(len(available)), key=lambda i: available[i].distance(*query, radius))
            parent = available.pop(idx)
            if not available:
                available = nodes.copy()
            queries.append(query)
            paths.extend(steer(study, parent, goal, rng, query[0]))
        runs = study.run(f"RRT · Growing tree {step+1}/{budget.rounds}", paths)
        if plot:
            first = len(plot.nodes)
        for j, query in enumerate(queries):
            pair = slice(2*j, 2*j+2)
            children = [reachable(study, p, t) for p, t in zip(paths[pair], runs[pair], strict=True)]
            valid = [n for n in children if n is not None]
            chosen = min(valid, key=lambda n: n.cost(query, radius, budget.action_weight), default=None)
            if chosen is not None:
                nodes.append(chosen)
            if plot:
                for path, trace, child in zip(paths[pair], runs[pair], children, strict=True):
                    status = "Blocked" if child is None else "Retained" if child is chosen else "Alternative"
                    plot.branch(path, trace["xyz"][-1], status)
        if plot:
            plot.growth(f"RRT growth {step+1}/{budget.rounds}", first)
    return nodes[1:]


def finalists(study, budget):
    nodes = grow(study, budget)
    if not nodes:
        raise NoApproach("RRT found no clear approach. Check the placement or change the goal.")
    radius = rig.radius(study.cfg["cylinder"])
    nodes.sort(key=lambda n: min(n.cost((t, TARGET_ARC), radius, budget.action_weight)
                                 for t in study.targets))
    # Time at closing tension can reorder the approaches. Screen complete
    # seeds alongside the tree finalists before dropping distinct histories.
    return [n.path for i, n in enumerate(nodes) if i < budget.finalists or n.complete_seed]


def verify(study, approaches, budget, holds=None):
    # A promising instant is not a hold. Extend finalists at constant load
    # and judge the last second before checking the complete release.
    paths = [np.vstack((path, [*path[-1, :6], 8 * study.cfg["speed"]]))
             for path in approaches]
    # Recovery CEM has already simulated these exact eight-second holds.
    # Always replay the winner together with its exit at full frequency.
    if holds is None:
        runs = study.run("RRT · Checking extended holds", paths)
    else:
        runs = [holds[p.tobytes()] for p in approaches]

    def rank(pair):
        path, trace = pair
        target = pathway.nearest_target(study, trace)
        report = pathway.measure(trace, study.sign, target)
        held = pathway.held(report)
        matched = (held and study.goal is not None and "grasp" in trace
                   and np.all(abs(trace["grasp"] - study.goal[1:]) <= 5))
        score = (report["turn"] - study.goal_cost(trace) - .5 * report["rms_mm"]
                 - 4 * report["drift_mm"] - budget.action_weight * action_cost(path))
        if budget.coverage:
            clear = reachable(study, path, trace) is not None
            start_clear = trace["gap"][:round(.9*pathway.HZ)].min() > 3
            return clear, matched and start_clear, matched, held, report["turn"] > 0, score
        return matched, held, report["admissible"], report["turn"] > 0, score

    best, _ = max(zip(paths, runs, strict=True), key=rank)
    plot = getattr(study, "tree_plot", None)
    if plot:
        plot.closures("Extended holds", approaches, runs, {best[:-1].tobytes()})
    return study.release(best)


def search(study, budget=Budget()):
    return verify(study, finalists(study, budget), budget)


def hybrid(study, budget=HYBRID_BUDGET):
    """Refine the closing ramp without averaging incompatible RRT histories."""
    roots = finalists(study, budget)
    rng = np.random.default_rng(budget.seed)
    speed = study.cfg["speed"]
    limit = min(load_limit(study), study.cfg.get("target_limit_kgf", POINT_TARGET))
    archive = []
    holds = {} if budget.coverage else None
    population = roots
    plot = getattr(study, "tree_plot", None)
    for generation in range(3):
        # Long relaxation can change the active links after a promising
        # two-second screen. Score recovery candidates on the actual hold.
        duration = 8 if budget.coverage else 2
        tests = [np.vstack((p, [*p[-1, :6], duration*speed])) for p in population]
        traces = study.run(f"RRT + CEM · Refining closure {generation+1}/3", tests)
        blocked = set()
        for path, trace in zip(population, traces, strict=True):
            if holds is not None:
                holds[path.tobytes()] = trace
            if reachable(study, path, trace) is None:
                if plot:
                    blocked.add(path.tobytes())
                continue
            target = pathway.nearest_target(study, trace)
            score, report = pathway.objective(trace, study.sign, target, [target], study.geom)
            match = study.goal is not None and study.accepts(report, trace)
            if budget.coverage and match:
                match = trace["gap"][:round(.9*pathway.HZ)].min() > 3
            cost = study.goal_cost(trace)
            if budget.coverage and not pathway.held(report):
                # First get around the cylinder. A promising partial wrap
                # can be far from the target station before the tip loads.
                cost *= .25
            # Penalize the entire approach, including the sampled closing ramp.
            # A matched or sustained grasp still outranks a cheaper miss.
            score -= budget.action_weight * action_cost(path)
            archive.append(((match, pathway.held(report), score-cost), path))
        archive.sort(key=lambda item: item[0], reverse=True)
        if plot:
            plot.closures(f"CEM closure {generation+1}/3", population, traces,
                          {p.tobytes() for _, p in archive[:4]}, blocked)
        if not archive or generation == 2 or archive[0][0][0]:
            break
        elite = [p for _, p in archive[:4]]
        loads = np.array([p[-1, :6] for p in elite])
        mean = loads.mean(axis=0)
        spread = np.maximum(loads.std(axis=0), .18 * .7**generation)
        population = []
        for i in range(2*budget.finalists):
            path = elite[i % len(elite)].copy()
            if budget.coverage and (i//len(elite)) % 2:
                # Keep the parent approach, rotating the final pull as a
                # unit. Near saturation independent noise often weakens it.
                heading = np.angle(path[-1, :6] @ np.exp(1j*np.arange(6)*np.pi/3), deg=True)
                peak = rng.uniform(.8, 1.)*limit
                path[-1, :6] = pathway.pull(heading+rng.normal(0, 16*.65**generation), peak)
                population.append(path)
                continue
            # Alternate a population draw with local changes near each parent.
            center = mean if (i//len(elite)) % 2 == 0 else path[-1, :6]
            path[-1, :6] = np.clip(rng.normal(center, spread), 0, limit)
            population.append(path)
    # Keep the strongest unmodified RRT approach in the long-hold comparison.
    unique = {roots[0].tobytes(): roots[0]}
    for path in [p for _, p in archive] + roots:
        unique.setdefault(path.tobytes(), path)
    return verify(study, list(unique.values())[:budget.finalists], budget, holds)


def early_counterbend(study):
    """Verify common under-barrel seeds before spending a whole tree on them."""
    radius = rig.radius(study.cfg["cylinder"])
    axis = np.asarray(study.geom["axis"])
    if radius not in (20, 40) or abs(axis[2]) > np.sin(np.deg2rad(20)):
        return None
    center = study.geom["center_mm"]
    normal = cylinder_r20.approach_normal(study.geom, study.cfg["length_mm"])
    # The arm initially travels downwards. At the near contact, only one
    # winding lets that motion continue around the barrel without reversing.
    if study.sign*np.cross(axis, normal)[2] <= 0:
        return None
    reach, depth = (62, 120) if radius == 20 else (68, 70)
    if np.linalg.norm(center[:2]) > reach or not 0 < -center[2] <= depth:
        return None
    yaw = np.degrees(np.arctan2(normal[1], normal[0]))
    limit = min(load_limit(study), study.cfg.get("target_limit_kgf", POINT_TARGET))
    entries = ((2.4, 2.8),) if radius == 20 else WIDE_BENDS[:2]
    offset = -15 if radius == 20 else -30
    best = None
    for peak, entry in entries:
        path = pathway.knots([(yaw+180, peak), (yaw+offset, entry), (yaw, POINT_TARGET)],
                             hold=8*study.cfg["speed"])
        path[:, :6] = np.minimum(path[:, :6], limit)
        row = study.release(path)
        if row["path_ok"]:
            row["wider_approach"] = True
            row["early_counterbend"] = True
            if not study.goal or row["prediction"]["success"]:
                return row
            if best is None:
                best = row
    return best


def lateral_hold(study):
    """Check steep R20 seeds that can finish settling after the usual 8 s.

    At vertical, the projection of the cylinder axis into XY vanishes.
    Use the bearing to the barrel for entry.
    """
    axis_z = study.geom["axis"][2]
    if rig.radius(study.cfg["cylinder"]) != 20 or abs(axis_z) < np.cos(np.deg2rad(20)):
        return None
    normal = cylinder_r20.approach_normal(study.geom, study.cfg["length_mm"])
    yaw = np.degrees(np.arctan2(normal[1], normal[0]))
    side = study.sign*np.sign(axis_z)
    limit = min(load_limit(study), study.cfg.get("target_limit_kgf", POINT_TARGET))

    def pull(angle, force):
        return pathway.pull(yaw+side*angle, min(limit, force))

    entry = [(-90, 2.45), (-45, 2.3), (0, 2.48), (10, 2.48)]
    approaches = []
    for close, peak, settle in ((58, 3.05, 12), (63, 2.78, 14), (58, 2.78, 14),
                                (63, 3.05, 14), (68, 3.05, 10)):
        path = [[*pull(a, f), 0.] for a, f in [*entry, (close, peak)]]
        approaches.append(np.array([*path, [*path[-1][:6], settle*study.cfg["speed"]]]))
    runs = study.run("RRT · Checking lateral holds", approaches)
    candidates = []
    for path, trace in zip(approaches, runs, strict=True):
        report = pathway.measure(trace, study.sign, trace["xyz"][-1])
        if not pathway.held(report) or reachable(study, path, trace) is None:
            continue
        candidates.append((study.goal_cost(trace), path))

    best = None
    for _, path in sorted(candidates, key=lambda pair: pair[0]):
        row = study.release(path)
        if row["path_ok"]:
            row["wider_approach"] = True
            row["lateral_hold"] = True
            if not study.goal or row["prediction"]["success"]:
                return row
            if best is None:
                best = row
    return best


def align_hold(study, trial):
    """Polish a close, releasable grasp without disturbing the entry ramps."""
    if not trial["path_ok"] or not study.goal or trial["prediction"]["success"]:
        return trial
    p = trial["prediction"]
    error = np.abs(np.array([p["axial_mm"], p["angle_deg"]])-study.goal[1:])
    if error.max() > 15 or p["approach_gap_mm"] <= 3:
        return trial
    prefix = np.array(trial["path_kgf"][:trial["profile"]["release"]])
    # The published profile has already been slowed. Recover the original
    # minimum ticks before Search.timed applies its ceil(ticks / speed).
    speed = study.cfg["speed"]
    if speed != 1:
        prefix[:, 6] = np.floor(prefix[:, 6]*RATE*speed+1e-8)/RATE
    limit = min(load_limit(study), study.cfg.get("target_limit_kgf", POINT_TARGET))
    seen = {prefix.tobytes()}
    for step in (.15, .35):
        # CEM may have saturated one side of the bend. Vary a single guide
        # at a time, keeping the last ramp and the constant hold linked.
        paths = []
        for i in range(6):
            for delta in (-step, step):
                path = prefix.copy()
                path[-2:, i] = np.clip(path[-1, i]+delta, 0., limit)
                key = path.tobytes()
                if key not in seen:
                    paths.append(path)
                    seen.add(key)
        if not paths:
            continue
        traces = study.run("RRT + CEM · Adjusting grasp station and pitch", paths)
        matches = []
        for path, trace in zip(paths, traces, strict=True):
            report = pathway.measure(trace, study.sign, trace["xyz"][-1])
            if study.accepts(report, trace) and reachable(study, path, trace) is not None:
                matches.append((study.goal_cost(trace), path))
        for _, path in sorted(matches, key=lambda pair: pair[0])[:2]:
            candidate = study.release(path)
            if candidate["path_ok"] and candidate["prediction"]["success"]:
                candidate.update(wider_approach=True, aligned_hold=True)
                return candidate
    return trial


def coverage(study):
    """Retain verified successes. Retry misses from the identical preload."""
    trials = []
    for budget in (Budget(), Budget(coverage=True)):
        seed = lateral_hold(study) if budget.coverage else early_counterbend(study)
        if seed is not None:
            if not study.goal or seed["prediction"]["success"]:
                return seed
            trials.append(seed)
        try:
            row = hybrid(study, budget)
        except NoApproach:
            if budget.coverage and not trials:
                raise
            continue
        row["wider_approach"] = budget.coverage
        trials.append(row)
        if row["path_ok"] and (not study.goal or row["prediction"]["success"]):
            return row

    def rank(row):
        p = row["prediction"]
        error = 0.
        if row["path_ok"] and study.goal:
            error = abs(p["axial_mm"]-study.goal[1]) + abs(p["angle_deg"]-study.goal[2])
        return (row["path_ok"], row["route_clear"], p["admissible"], p["rest"]["ready"],
                p["matched"], p["wrapped"], -error, p["min_turn_deg"])

    return align_hold(study, max(trials, key=rank))
