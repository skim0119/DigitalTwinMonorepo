"""Goal-conditioned shooting with one continuous release into the next rest.

No robot interfaces. A transition starts at preload or at the preceding hold,
then finishes at the next hold. Scheduling a whole batch ahead of playback
allows the preceding release to account for the following goal.
"""

from collections import deque
from concurrent.futures import Executor, ThreadPoolExecutor
from contextvars import ContextVar
from dataclasses import dataclass, replace
import os

import numpy as np
from opposite import PLANS
from plant import Arm, LENGTHS
from policy import FPS, MOTOR, NEWTONS_PER_KGF, inputs, observe, pulls, quantize
from target import axis
from task import INDICES

PRELOAD_KGF = 0.1
BASE = PRELOAD_KGF * NEWTONS_PER_KGF
DELAY = int(np.ceil(MOTOR["command_delay_s"] * FPS))
HZ = 240
HOLD = FPS
GRAB = round(3.4 * FPS)
SETTLE = FPS
WARM = np.rint(
    np.minimum(1, np.arange(1, 91)[:, None] / 24)
    * np.ones((1, 6))
    * PRELOAD_KGF
    / MOTOR["force_kgf_per_step"]
)
VERTICAL_MM = np.array([0, 0, -sum(LENGTHS) * 1000])


@dataclass(frozen=True)
class Goal:
    winding: int
    axial_mm: float
    angle_deg: float

    def __post_init__(self):
        if (
            self.winding not in (-1, 1)
            or not (0 <= self.angle_deg <= 180)
            or not np.isfinite(self.axial_mm)
        ):
            raise ValueError(
                "Specify a winding of ±1, finite axial position and angle from 0 to 180 degrees"
            )


# Two distinct terminal shapes for opposite.case(), in cylinder coordinates.
DEFAULTS = (Goal(-1, 42, 72), Goal(1, 28, 75))


def ramp(times, vectors):
    """Linearly interpolate guide forces, quantize and check motor limits."""
    return tendon_ramp(times, pulls(vectors))


def tendon_ramp(times, effort):
    """Interpolate six independent guide loads above preload, in newtons."""
    t = np.arange(1, round(times[-1] * FPS) + 1) / FPS
    desired = np.column_stack(
        [np.interp(t, times, column) for column in effort.T]
    )
    # The leading preload sample makes the rate check valid for nonzero starts.
    return quantize(np.vstack((np.zeros(6), desired)) + BASE)[0][1:]


def approach(vectors):
    return ramp([0, 0.9, 1.55, 2.15, 3.4], [[0, 0], *vectors, vectors[-1]])


def release(closing, bend):
    """Blend directly out of the wrap, hold one counterbend and return to preload."""
    mag, direction, dwell = bend
    op = [mag, direction]
    # Include a synthetic ramp up to the starting hold just for the rate check.
    return ramp(
        [0, 1, 2, 2 + dwell, 2.8 + dwell, 2.8 + dwell + SETTLE / FPS],
        [[0, 0], closing, op, op, [0, 0], [0, 0]],
    )[FPS:]


def forces(steps, history):
    """Preserve the last applied sample and every pending delayed command."""
    previous = history[-DELAY - 1 :]
    return inputs(np.vstack((previous, steps)), MOTOR, HZ)[
        len(previous) * (HZ // FPS) :
    ]


def trace(arm, f, stride=1):
    p, n = arm.advance(f, stride)
    return observe_trace(arm, f, stride, p, n)


def observe_trace(arm, f, stride, p, n):
    h = arm.surface(p)
    return dict(
        poses=p,
        normal_n=n,
        contact=h,
        forces_n=f[stride - 1 :: stride],
        **observe(arm.target, p, n, h),
    )


@dataclass
class BatchHelper:
    """Accounting belongs to one request, even when the GPU process is reused."""

    pool: Executor
    completed: int = 0
    failed: bool = False


batch_helper = ContextVar("batch_helper", default=None)


def schedule_rows(fn, rows, *args):
    """Feed contiguous groups to resident GPUs as they finish, preserving row order."""
    helper = batch_helper.get()
    n = len(rows)
    if not helper or helper.failed or n < 2:
        return [(0, n, fn(rows, *args))]
    # Keep sibling closures together to reuse their simulation checkpoints.
    width = max(1, (n + 3) // 4)
    pending = deque(range(0, n, width))
    results = {}

    def consume(device, first):
        i = first
        while True:
            group = rows[i:i+width]
            if device:
                try:
                    value = helper.pool.submit(fn, group, *args).result()
                except Exception:
                    helper.failed = True
                    pending.appendleft(i)
                    return
                helper.completed += 1
            else:
                value = fn(group, *args)
            results[i] = (device, len(group), value)
            try:
                i = pending.popleft()
            except IndexError:
                return

    # Keep the primary on the calling thread for Warp and its thread-local cache.
    primary, secondary = pending.popleft(), pending.popleft()
    with ThreadPoolExecutor(1) as feeder:
        other = feeder.submit(consume, 1, secondary)
        consume(0, primary)
        other.result()
    if pending:  # helper failed after the primary drained the queue
        consume(0, pending.popleft())
    return [results[i] for i in sorted(results)]


def _groups(items, width, arm, commands, stride):
    for start in range(0, len(items), width):
        group = items[start:start + width]
        valid = {}
        for i, item in enumerate(group):
            try:
                valid[i] = arm.validate(commands(item), stride)
            except (ValueError, RuntimeError, FloatingPointError):
                # Preserve the serial evaluator's rejection reason.
                continue
        yield group, valid


def _predict_groups(groups, arm, stride):
    """Run whole batches on separate GPUs. Only transfer host arrays."""
    helper = batch_helper.get()

    def primary(batch):
        try:
            return arm.predict_many(list(batch[1].values()), stride)
        except FloatingPointError:
            return None

    for first in groups:
        second = next(groups, None) if helper and not helper.failed else None
        if second is None:
            yield first, primary(first)
            continue

        try:
            pending = helper.pool.submit(arm.predict_many, list(second[1].values()), stride)
        except (RuntimeError, OSError):
            helper.failed = True
            yield first, primary(first)
            yield second, primary(second)
            continue
        yield first, primary(first)
        # The viewer shares the other GPU. If it is still busy, do another
        # batch locally, holding at most one extra batch for ordered scoring.
        third = None if pending.done() else next(groups, None)
        if third is not None:
            extra = primary(third)
        try:
            result = pending.result()
        except FloatingPointError:
            result = None
        except (RuntimeError, OSError):
            # A lost helper must not drop candidates or change their scores.
            helper.failed = True
            result = primary(second)
        else:
            helper.completed += 1
        yield second, result
        if third is not None:
            yield third, extra


def predict_map(pool, arm, items, commands, score, stride=1):
    """Keep scoring, tie breaking and optimizer updates in input order."""
    width = int(os.environ.get("SPIROB_BATCH_SIZE", "16"))
    if not str(arm.device).startswith("cuda") or width <= 1:
        yield from pool.map(score, items)
        return
    items = list(items)
    helper = batch_helper.get()
    # The viewer shares GPU 0. For large searches the primary can take a
    # third batch while waiting. With only two batches, give it ~2/3 up front.
    if (
        helper and not helper.failed
        and "SPIROB_BATCH_SIZE" not in os.environ
        and width < len(items) <= 2 * width
    ):
        width = max(width, len(items) - len(items) // 3)
    groups = _groups(items, width, arm, commands, stride)
    for (group, valid), results in _predict_groups(groups, arm, stride):
        if results is None:
            # Isolate divergent trajectories so one failure cannot reject its peers.
            for item in group:
                yield score(item)
            continue
        predictions = iter(results)
        for i, item in enumerate(group):
            if i not in valid:
                yield score(item)
            else:
                sim = observe_trace(arm, valid[i], stride, *next(predictions))
                yield score(item, sim)


def window(sim, a, b):
    return {k: v[a:b] for k, v in sim.items()}


def measure(target, sim, goal, hz):
    """Measure the section between the outermost loaded links over the hold."""
    active = sim["active"][-hz:]
    count = active.sum(1)
    first = active.argmax(1)
    last = active.shape[1] - 1 - active[:, ::-1].argmax(1)
    ids = np.arange(active.shape[1])
    section = (ids >= first[:, None]) & (ids <= last[:, None]) & (count[:, None] >= 2)
    weights = section * LENGTHS
    weights /= np.maximum(weights.sum(1, keepdims=True), 1e-12)
    links = np.diff(sim["poses"][-hz:, :, :3], prepend=0, axis=1)
    # Arm tangents run from base to tip. Keep the sign of the projection
    # onto the mount-to-tip cylinder axis, independent of winding.
    along = (links @ axis(target)) / LENGTHS
    angles = np.degrees(np.arccos(np.clip(along, -1, 1)))
    z = (weights * sim["axial_mm"][-hz:]).sum(1)
    angle = (weights * angles).sum(1)
    valid = count >= 2
    turn = float((goal.winding * sim["turn_deg"][-hz:]).min())
    wrapped = bool(turn > 180 and count.min() >= 3)
    loc = float(z[valid].mean()) if valid.any() else None
    tilt = float(angle[valid].mean()) if valid.any() else None
    matched = (
        wrapped and abs(loc - goal.axial_mm) <= 5 and abs(tilt - goal.angle_deg) <= 5
    )
    return dict(
        min_turn_deg=turn,
        min_links=int(count.min()),
        axial_mm=loc,
        angle_deg=tilt,
        angle_convention="directed_0_180",
        wrapped=wrapped,
        matched=matched,
        variation=float(z[valid].std() + angle[valid].std()) if valid.any() else None,
    )


def rest_metrics(sim, hz):
    p = sim["poses"][-1, :, :3] * 1000
    marker = sim["poses"][-hz // 4 :, INDICES, :3] * 1000
    drift = float(np.linalg.norm(marker - marker[-1], axis=2).max())
    gap = float(sim["gap_mm"][-hz // 2 :].min())
    unloaded = bool(np.allclose(sim["forces_n"][-hz // 2 :], BASE, atol=1e-8))
    released = bool(gap > 5 and not sim["normal_n"][-hz // 2 :].any())
    return dict(
        tip_mm=p[-1].tolist(),
        displacement_mm=float(np.linalg.norm(p[-1] - VERTICAL_MM)),
        drift_mm=drift,
        gap_mm=gap,
        at_preload=unloaded,
        released=released,
        ready=bool(released and unloaded and drift <= 4),
    )


def limits(sim):
    gap = float(sim["separation_mm"].min())
    overlap = float(max(0, -sim["gap_mm"].min()))
    return dict(
        overlap_mm=overlap, nonlocal_gap_mm=gap, admissible=gap > 0 and overlap < 0.6
    )


def recovery_cost(rest):
    # A set of clear, slowly drifting configurations, not a straight pose constraint.
    distance = rest["displacement_mm"]
    return (
        0.18 * distance
        + 1.5 * max(0, distance - 72)
        + 10 * max(0, 10 - rest["gap_mm"])
        + 25 * max(0, rest["drift_mm"] - 4)
    )


def cost(sim, hz, target, goal, grab=GRAB):
    margin = limits(sim)
    start = len(sim["poses"]) - grab * (hz // FPS) if goal else len(sim["poses"])
    loss = 150 * max(0, margin["overlap_mm"] - 0.4) + 40 * max(
        0, 3 - margin["nonlocal_gap_mm"]
    )
    admissible = margin["admissible"]
    if start:
        rest = rest_metrics(window(sim, 0, start), hz)
        loss += recovery_cost(rest)
        admissible &= rest["ready"]
    if goal:
        info = measure(target, sim, goal, hz)
        entry = sim["gap_mm"][start : start + round(0.9 * hz)].min()
        loss += 50 * max(0, 3 - entry)
        turn = info["min_turn_deg"]
        links = info["min_links"]
        loss += (
            1.8 * max(0, 190 - turn)
            + max(0, 204 - turn)
            + 20 * max(0, 3 - links)
            + 0.5 * max(0, 4 - links)
        )
        if info["axial_mm"] is None:
            loss += 200
        else:
            loss += (
                2 * abs(info["axial_mm"] - goal.axial_mm)
                + 3 * abs(info["angle_deg"] - goal.angle_deg)
                + 0.4 * info["variation"]
            )
    return float(loss), admissible


def commands(previous, row, final=False):
    chunks = []
    if previous is not None:
        chunks.append(release(previous, row[:3]))
    if not final:
        chunks.append(approach(row[3:].reshape(3, 2)))
    return np.vstack(chunks)


def initial_distribution(previous, goal):
    # The two seed approach families are calibrated for the inclined demo scene.
    sign = goal.winding if goal else (-1 if previous[1] > 45 else 1)
    mean = [
        47,
        252 if sign < 0 else 210,
        1.25 if sign < 0 else 1,
        *np.ravel(PLANS[sign][:3]),
    ]
    mean[-2] = 48
    return mean, [3, 13, 0.4, 7, 42, 7, 24, 3, 12]


def search(pool, models, history, previous, goal, seed, rounds=5, program=None):
    """Screen at 60 Hz, then rank finalists using full-rate perturbed predictions."""
    mean, sd = initial_distribution(previous, goal)
    build = commands if program is None else program.commands
    grab = GRAB if program is None else program.grab
    offset = 0 if program is None else program.azimuth
    for k in (1, 4, 6, 8):
        mean[k] += offset
    rng = np.random.default_rng(seed)
    elite = []
    arm = models[0]

    def evaluate(sim, hz, model):
        loss, allowed = cost(sim, hz, model.target, goal, grab)
        if program is not None:
            try:
                program.check_route(sim)
            except ValueError:
                allowed = False
            # Rank predicted misses behind clear candidates for physical
            # trials. A finite miss is still useful for system identification.
            if not allowed:
                loss += 10_000
        return loss, allowed

    def screen(row):
        try:
            steps = build(previous, row, goal is None)
            f = forces(steps, history)
            sim = trace(arm.fork(), f, HZ // FPS)
            return evaluate(sim, FPS, arm)
        except (ValueError, RuntimeError):
            return np.inf, False

    # Slower trajectories cost more integration steps per sample.
    size = 80 if program is None else max(16, round(80 / program.stretch))
    keep = max(4, size // 8)
    for _ in range(rounds if goal else 2):
        rows = rng.normal(mean, sd, (size, 9))
        cols = [0, 2, 3, 5, 7]
        rows[:, cols] = np.clip(
            rows[:, cols], [34, 0.2, 1, 4, 30], [48, 2.2, 30, 43, 49]
        )
        rows[:, 1] = np.clip(rows[:, 1], 155 + offset, 298 + offset)
        rows[:, 2] = np.rint(rows[:, 2] * FPS) / FPS
        elite.extend(zip(pool.map(screen, rows), rows))
        elite.sort(key=lambda pair: pair[0][0])
        top = np.stack([row for _, row in elite[:keep]])
        mean = top.mean(0)
        sd = np.maximum([1, 4, 0.12, 2, 9, 1, 4, 1, 2], top.std(0) * 1.15)
        if elite[0][0][0] < 13 and any(ok for (_, ok), _ in elite[:keep]):
            break

    def refine(row):
        steps = build(previous, row, goal is None)
        f = forces(steps, history)
        scores = []
        for model in models:
            sim = trace(model.fork(), f)
            loss, allowed = evaluate(sim, HZ, model)
            if program is None and not allowed:
                return np.inf
            scores.append(loss)
        return float(0.7 * scores[0] + 0.3 * max(scores))

    finalists = [row for (score, ok), row in elite
                 if ok or (program is not None and np.isfinite(score))][:keep]
    ranked = sorted(
        zip(pool.map(refine, finalists), finalists), key=lambda pair: pair[0]
    )
    if not ranked or not np.isfinite(ranked[0][0]):
        return None, None, dict(candidates=len(elite), cost=np.inf)
    score, best = ranked[0]
    steps = build(previous, best, goal is None)
    return steps, best, dict(candidates=len(elite), cost=score)


def plan(target, goals, pool, seed=8, program=None):
    if not goals:
        raise ValueError("At least one grasp goal is required")
    # Prediction ensemble. No access to execution perturbations or future measurements.
    models = [
        Arm(replace(target, friction=target.friction * scale))
        for scale in (1.0, 0.99, 1.01)
    ]
    grab = GRAB if program is None else program.grab
    timeline = WARM
    for model in models:
        if program is None:
            model.advance(inputs(WARM, MOTOR, HZ))
        else:
            program.initialize(model)
    previous, trials = None, []
    for i, goal in enumerate([*goals, None]):
        options, count = [], 0
        for retry in range(3):
            step, row, info = search(
                pool,
                models,
                timeline,
                previous,
                goal,
                seed + i + retry,
                rounds=8 if retry else 5,
                program=program,
            )
            count += info["candidates"]
            if step is None:
                continue
            f = forces(step, timeline)
            matched = not goal or all(
                measure(m.target, trace(m.fork(), f), goal, HZ)["matched"]
                for m in models
            )
            options.append((matched, info["cost"], step, row))
            if matched or (program is not None and program.stretch >= 3):
                break
        if not options:
            raise RuntimeError("Search produced no finite motion candidate")
        # Retain a feasible attempt if none meets every posture tolerance.
        _, score, step, row = min(options, key=lambda o: (not o[0], o[1]))
        search_info = dict(candidates=count, cost=score)
        f = forces(step, timeline)
        for model in models:
            model.advance(f)
        timeline = np.vstack((timeline, step))
        boundary = len(timeline) - (grab if goal else 0)
        if previous is not None:
            trials[-1].update(stop=boundary, counterbend=row[:3].tolist())
        if goal:
            vectors = row[3:].reshape(3, 2)
            trials.append(
                dict(
                    start=boundary,
                    hold=boundary + grab - HOLD,
                    release=boundary + grab,
                    vectors=vectors.tolist(),
                    **search_info,
                )
            )
            previous = vectors[-1]
            print(
                f"Planned grasp {i + 1} of {len(goals)} with {search_info['candidates']} candidates",
                flush=True,
            )
    return timeline, trials
