"""Batched, goal-biased kinodynamic RRT for tendon-driven cylinder grasps."""

from dataclasses import dataclass

import numpy as np

import cylinder_r20
import pathway
import rig
from path_rollout import NEWTONS_PER_KGF, POINT_TARGET, RATE, REST, SLEW, STEP
from plant import RADII

TARGET_ARC = 200.  # degrees, with margin over the 180° wrap threshold


@dataclass(frozen=True)
class Budget:
    seed: int = 18
    rounds: int = 5
    samples: int = 5
    finalists: int = 8
    action_weight: float = 0.

    def __post_init__(self):
        if not np.isfinite(self.action_weight) or self.action_weight < 0:
            raise ValueError("Action weight must be finite and nonnegative.")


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


def steer(study, node, goal, rng):
    """Shoot two controls from the same node, one informed and one random."""
    last = node.path[-1, :6] if len(node.path) else REST
    if goal:
        desired = np.asarray(study.ref["force_n"]) / NEWTONS_PER_KGF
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


def seed_tree(study):
    paths = list(seed_paths(study))
    for path in paths:
        path[:, :6] = np.minimum(path[:, :6], load_limit(study))
    traces = study.run("RRT · Seeding approaches", paths)
    root = Node(np.empty((0, 7)), np.asarray(study.start)[:, :3] * 1000, 0.)
    nodes = [root]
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
            if node is None:
                break
            seen.add(key)
            nodes.append(node)
    return nodes


def grow(study, budget):
    """Seed from the preloaded root, then repeatedly extend nearest nodes."""
    rng = np.random.default_rng(budget.seed)
    radius = rig.radius(study.cfg["cylinder"])
    nodes = seed_tree(study)
    for step in range(budget.rounds):
        # Sample without replacement within a batch to avoid spending the
        # whole batch on one attractive but potentially trapped parent.
        available = nodes.copy()
        queries, paths = [], []
        for j in range(budget.samples):
            goal = j == 0 or rng.random() < .45
            query = sample(nodes, study.targets, rng, goal)
            idx = min(range(len(available)), key=lambda i: available[i].distance(*query, radius))
            parent = available.pop(idx)
            if not available:
                available = nodes.copy()
            queries.append(query)
            paths.extend(steer(study, parent, goal, rng))
        runs = study.run(f"RRT · Growing tree {step+1}/{budget.rounds}", paths)
        for j, query in enumerate(queries):
            pair = slice(2*j, 2*j+2)
            children = [reachable(study, p, t) for p, t in zip(paths[pair], runs[pair], strict=True)]
            valid = [n for n in children if n is not None]
            if valid:
                nodes.append(min(valid, key=lambda n: n.cost(query, radius, budget.action_weight)))
    return nodes[1:]


def finalists(study, budget):
    nodes = grow(study, budget)
    if not nodes:
        raise ValueError("RRT found no clear approach. Check the placement or change the goal.")
    radius = rig.radius(study.cfg["cylinder"])
    nodes.sort(key=lambda n: min(n.cost((t, TARGET_ARC), radius, budget.action_weight)
                                 for t in study.targets))
    return [n.path for n in nodes[:budget.finalists]]


def verify(study, approaches, budget):
    # A promising instant is not a hold. Extend finalists at constant load
    # and judge the last second before checking the complete release.
    paths = [np.vstack((path, [*path[-1, :6], 8 * study.cfg["speed"]]))
             for path in approaches]
    runs = study.run("RRT · Checking extended holds", paths)

    def rank(pair):
        path, trace = pair
        target = pathway.nearest_target(study, trace)
        report = pathway.measure(trace, study.sign, target)
        held = pathway.held(report)
        matched = (held and study.goal is not None and "grasp" in trace
                   and np.all(abs(trace["grasp"] - study.goal[1:]) <= 5))
        score = (report["turn"] - study.goal_cost(trace) - .5 * report["rms_mm"]
                 - 4 * report["drift_mm"] - budget.action_weight * action_cost(path))
        return matched, held, report["admissible"], report["turn"] > 0, score

    best, _ = max(zip(paths, runs, strict=True), key=rank)
    return study.release(best)


def search(study, budget=Budget()):
    return verify(study, finalists(study, budget), budget)


def hybrid(study, budget=Budget()):
    """Refine the closing ramp without averaging incompatible RRT histories."""
    roots = finalists(study, budget)
    rng = np.random.default_rng(budget.seed)
    speed = study.cfg["speed"]
    limit = min(load_limit(study), study.cfg.get("target_limit_kgf", POINT_TARGET))
    archive = []
    population = roots
    for generation in range(3):
        tests = [np.vstack((p, [*p[-1, :6], 2*speed])) for p in population]
        traces = study.run(f"RRT + CEM · Refining closure {generation+1}/3", tests)
        for path, trace in zip(population, traces, strict=True):
            if reachable(study, path, trace) is None:
                continue
            target = pathway.nearest_target(study, trace)
            score, report = pathway.objective(trace, study.sign, target, [target], study.geom)
            match = study.goal is not None and study.accepts(report, trace)
            archive.append(((match, pathway.held(report), score-study.goal_cost(trace)), path))
        if not archive:
            break
        archive.sort(key=lambda item: item[0], reverse=True)
        if generation == 2 or archive[0][0][0]:
            break
        elite = [p for _, p in archive[:4]]
        loads = np.array([p[-1, :6] for p in elite])
        mean = loads.mean(axis=0)
        spread = np.maximum(loads.std(axis=0), .18 * .7**generation)
        population = []
        for i in range(2*budget.finalists):
            path = elite[i % len(elite)].copy()
            # Alternate a population draw with local changes near each parent.
            center = mean if (i//len(elite)) % 2 == 0 else path[-1, :6]
            path[-1, :6] = np.clip(rng.normal(center, spread), 0, limit)
            population.append(path)
    # Keep the strongest unmodified RRT approach in the long-hold comparison.
    unique = {roots[0].tobytes(): roots[0]}
    for path in [p for _, p in archive] + roots:
        unique.setdefault(path.tobytes(), path)
    return verify(study, list(unique.values())[:budget.finalists], budget)


def regularized(study):
    """Charge one mm during steering and one hold-score point per kgf."""
    return search(study, Budget(action_weight=1.))
