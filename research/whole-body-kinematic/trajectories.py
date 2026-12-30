"""Motor-order free-motion profiles. Shared by the workstation and the Pi."""

from collections import Counter
from pathlib import Path
import sys
from uuid import uuid4

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.with_name("grab-cylinder")))
import rig  # noqa: E402

DATA = rig.ROOT / "data/whole-body-kinematic"
SCHEMA = "spirob.whole-body-kinematic.v1"
RATE = rig.RATE
PEAK = rig.POINT_TARGET
PAIR_LIMIT = 4.0
MAX_SLEW = 1.6  # Includes the faster edited R20 ramps. Recovery uses POINT_SLEW.
MAX_SECONDS = 600
MAX_KNOTS = 256
MAPPING = rig.motor_order()
PAIRS = list(zip(MAPPING[:3], MAPPING[3:]))
REST = np.full(6, rig.PRELOAD)


def limits():
    return dict(rate=RATE, pairs=PAIRS, pairLimit=PAIR_LIMIT, peak=PEAK,
                preload=rig.PRELOAD, slew=MAX_SLEW, seconds=MAX_SECONDS, knots=MAX_KNOTS)


def table(profile):
    """Linear interpolation preserves all the convex knot constraints."""
    ticks = np.asarray(profile["ticks"], float)
    values = np.asarray(profile["values"], float)
    if ticks.size > MAX_KNOTS or (ticks.size and ticks.max() > RATE * MAX_SECONDS):
        raise ValueError(f"Shorten the sequence to {MAX_SECONDS} s and {MAX_KNOTS} points or fewer.")
    if (ticks.ndim != 1 or len(ticks) < 3
            or values.shape != (len(ticks), 6)
            or not np.isfinite(values).all() or not np.isfinite(ticks).all()
            or ticks[0] != 0
            or (np.diff(ticks) < 1).any() or (ticks != np.rint(ticks)).any()):
        raise ValueError("Use ordered whole ticks and six motor targets at each point.")
    if (values[[0, -1]] != REST).any():
        raise ValueError("Start and end at preload.")
    if values.min() < 0 or values.max() > PEAK:
        raise ValueError(f"Each motor must stay between 0 and {PEAK} kgf.")
    for i, j in PAIRS:
        if (values[:, i] + values[:, j] > PAIR_LIMIT + 1e-10).any():
            raise ValueError(f"M{i+1} + M{j+1} exceeds {PAIR_LIMIT:g} kgf.")
    slopes = abs(np.diff(values, axis=0)) * RATE / np.diff(ticks)[:, None]
    if slopes.max() > MAX_SLEW + 1e-9:
        raise ValueError(f"Lengthen the ramp to stay within {MAX_SLEW} kgf/s.")
    clock = np.arange(int(ticks[-1]) + 1)
    return np.column_stack([np.interp(clock, ticks, v) for v in values.T])


def config():
    return dict(trip_kgf=rig.pins()["max_force_kgf"], trim_preload=True,
                target_limit_kgf=PEAK, slew_kgf_s=rig.POINT_SLEW)


def make_job(profile, **metadata):
    targets = table(profile)
    # The shared player calls the final return to preload "release". No grasp hold.
    release = profile["ticks"][-2]
    session = str(uuid4())
    return dict(schema=SCHEMA, session=session, rate=RATE, units="kgf_motor_order",
                mapping=MAPPING, config=config(), profile=profile, targets=targets.tolist(),
                trials=[dict(uuid=session, start=0, hold=release, release=release,
                             stop=len(targets))], **metadata)


def validate_job(job):
    """Reconstruct the exact reviewed table and rig settings before opening hardware."""
    rig.identity(job["session"])
    if job.get("schema") != SCHEMA or job.get("feedback") is not None:
        raise ValueError("Expected a whole-body feedforward job.")
    canonical = make_job(job["profile"])
    canonical["trials"][0]["uuid"] = job["session"]
    for key in ("rate", "units", "mapping", "config", "trials"):
        if job.get(key) != canonical[key]:
            raise ValueError(f"Workstation and Pi disagree on {key}.")
    # NumPy interpolation can differ by a last bit across processor builds.
    # Execute the actual reviewed array, after checking every entry.
    received = np.asarray(job.get("targets"), float)
    if (received.shape != np.shape(canonical["targets"]) or
            not np.allclose(received, canonical["targets"], rtol=0, atol=1e-12)):
        raise ValueError("Workstation and Pi disagree on targets.")
    return received


def features(targets):
    """Cells visited per run, independent of hold length and mocap availability."""
    loads = np.asarray(targets, float)
    if (loads.ndim != 2 or loads.shape[1] != 6 or not np.isfinite(loads).all()
            or (loads < 0).any() or (loads > PEAK + 1e-6).any()):
        raise ValueError("Invalid recorded targets.")
    # Sample at 10 Hz. Joint load bins reward new combinations. Lower-dimensional
    # projections still distinguish common pulls when most 6D bins are empty.
    rows = loads[::max(1, RATE // 10)]
    bins = np.rint(rows / 0.5).astype(int)
    direction = np.sign(np.diff(rows, axis=0, prepend=rows[:1]).round(2)).astype(int)
    joint = set(map(tuple, bins.tolist()))
    pairs = {(i, a, b) for i, j in PAIRS for a, b in bins[:, [i, j]].tolist()}
    ramps = {(i, a, b) for i in range(6)
             for a, b in zip(bins[:, i].tolist(), direction[:, i].tolist()) if b}
    return joint, pairs, ramps


class Coverage:
    def __init__(self):
        self.counts = [Counter(), Counter(), Counter()]

    def add(self, cells):
        for counts, keys in zip(self.counts, cells):
            counts.update(keys)

    def score(self, cells):
        return sum(weight * sum(1 / (1 + counts[key]) for key in keys) / max(1, len(keys))
                   for weight, counts, keys in zip((.45, .3, .25), self.counts, cells))


def draw(rng, max_tendon):
    """Sweep, reverse and occasionally co-contract in angular guide order."""
    # Scale the full distribution about preload so low caps retain varied peaks.
    scale = (max_tendon - rig.PRELOAD) / (PEAK - rig.PRELOAD)
    values = [REST]
    ticks = [0]
    heading = rng.uniform(0, 6)
    turn = rng.choice([-1, 1])
    for k in range(rng.integers(5, 10)):
        if k:
            if rng.random() < .35:
                turn *= -1
            heading += turn * (rng.uniform(2.5, 3.5) if rng.random() < .22
                               else rng.uniform(.25, 1.6))
        magnitude = rng.uniform(2.5, PEAK) if rng.random() < .7 else rng.uniform(.35, 2.5)
        weights = np.maximum(0, np.cos((np.arange(6) - heading) * np.pi / 3))
        guides = rig.PRELOAD + scale * (magnitude - rig.PRELOAD) * (weights / weights.max()) ** rng.uniform(.8, 3)
        if rng.random() < .35:
            i = int(guides.argmax())
            guides[(i + 3) % 6] = rng.uniform(.2, min(max_tendon, 2.5, PAIR_LIMIT - guides[i]))
        row = np.empty(6)
        row[MAPPING] = guides.round(2)
        values.append(row)
    values.append(REST)
    for delta in abs(np.diff(values, axis=0)).max(axis=1):
        speed = rng.uniform(.72, rig.POINT_SLEW) if rng.random() < .7 else rng.uniform(1, 1.56)
        ticks.append(ticks[-1] + max(30, int(np.ceil(RATE * delta / speed))))
    return dict(ticks=ticks, values=np.asarray(values).tolist(), shuffle_max_kgf=max_tendon)


def shuffle(history, seed, max_tendon=PEAK):
    """Greedy novelty within each set, without counting previews as recordings."""
    if type(max_tendon) not in (int, float) or not .5 <= max_tendon <= PEAK or max_tendon % .5:
        raise ValueError(f"Choose a maximum tendon target from 0.5 to {PEAK} kgf in 0.5 kgf steps.")
    rng = np.random.default_rng(seed)
    batch = Coverage()
    options = []
    for _ in range(128):
        profile = draw(rng, max_tendon)
        cells = features(table(profile))
        options.append((profile, cells, history.score(cells)))
    result = []
    for _ in range(8):
        best = max(range(len(options)), key=lambda i:
                   .72 * options[i][2] + .28 * batch.score(options[i][1]))
        profile, cells, score = options.pop(best)
        batch.add(cells)
        result.append(dict(profile=profile, novelty=round(score * 100)))
    return result
