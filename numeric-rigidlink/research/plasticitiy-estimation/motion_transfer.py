"""Frozen one-circle training, unseen two-lap paths. Simulation only."""

import argparse
import hashlib
from pathlib import Path
import time

import jax
import numpy as np

import twin_scan as tw
from twin_scan import a, t, q, k, HZ, LEAD, LAPS

# Name, azimuth, local center, horizontal / vertical amplitudes, harmonic.
TASKS = [
    ("circle", 0, 20, 0, 12, 12, 1),
    ("eight", 0, 20, 0, 10, 4, 2),
    ("near", 0, 12, 0, 12, 12, 1),
    ("far", 0, 28, 0, 12, 12, 1),
    ("side", 0, 20, 10, 12, 12, 1),
    ("rotate", 60, 20, 0, 12, 12, 1),
]
POLICIES = ("plastic", "task", "pose", "oracle")
SEED = 81341


def rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def path(task, sec):
    _, deg, x, y, rx, ry, harmonic = task
    phase = np.maximum(sec, 0) * np.pi / 10
    gain = np.clip((sec + LEAD) / 5, 0, 1)
    spread = 0.5 - 0.5 * np.cos(np.pi * np.clip((sec + 6) / 6, 0, 1))
    point = np.c_[
        x * gain + rx * spread * np.cos(phase),
        y * gain + ry * spread * np.sin(harmonic * phase),
    ]
    return point @ rotation(np.radians(deg)).T


def paths():
    demand = np.arange((LEAD + LAPS) * HZ + 1) / HZ - LEAD + 0.13
    scored = (np.arange(LAPS * q.OUT) + 1) / q.OUT
    return (
        np.stack([path(task, demand) for task in TASKS]),
        np.stack([path(task, scored) for task in TASKS]),
    )


def source(folder):
    # Reject every other reference before fitting any observation or task map.
    d = tw.training(folder)
    idx = d["side"] == 1.0
    assert idx.sum() == 1015
    return {key: v[idx] for key, v in d.items()}


def fit(folder):
    d = source(folder)
    return {name: tw.models(d, name) for name in POLICIES}


def weight_hash(bank):
    h = hashlib.sha256()
    for mode in POLICIES:
        for stage in bank[mode]:
            for m in stage:
                if m is not None:
                    h.update(np.ascontiguousarray(m).tobytes())
    return h.hexdigest()


def local(y, angle):
    z = y.copy()
    z[..., :2] = y[..., :2] @ rotation(angle)
    if y.shape[-1] == 6:
        z[..., 3:5] = y[..., 3:5] @ rotation(angle)
    return z


def encode(mode, y, weights, angle, truth):
    return tw.observation(
        mode,
        local(y, angle),
        np.ones(len(y)),
        weights,
        local(truth, angle) if mode == "oracle" else None,
    )


def shifts(demands, hz):
    # No target data: two reference simulations from a nominal blank arm
    # approximate the incremental tilt induced by changing the reference.
    n = len(demands)
    state = jax.tree.map(lambda v: np.repeat(v[None], n, axis=0), t.s.blank())
    ans = q.task(
        state,
        np.ones((n, 5)),
        np.ones(n),
        np.zeros((n, (LEAD + LAPS) * HZ, 6)),
        hz,
        servo=t.servo(n),
        targets=demands,
    )
    axes = np.degrees(ans["axis"][:, ::25, :2])
    return (axes - axes[0]).reshape(n, -1)


def offset(coef, delta):
    # Every candidate gets the same additive trajectory correction.
    changed = coef.copy()
    changed[0] += delta
    return changed


def schedule():
    # Branch = mode, angle in degrees, task for nominal offset (-1 = no change).
    branches = [(m, deg, -1) for deg in [0, 60] for m in POLICIES]
    cases = [
        (i, branches.index((m, task[1], -1)))
        for i, task in enumerate(TASKS)
        for m in POLICIES
    ]
    for i in (2, 3, 4):
        for m in POLICIES[:2]:
            cases.append((i, len(branches)))
            branches.append((m, 0, i))
    return branches, cases


def simulate(src, out, shard, n, hz):
    start = time.time()
    seed = SEED + shard
    bank = fit(src)
    fingerprint = weight_hash(bank)
    print("source", fingerprint, flush=True)
    x, z = tw.twin_inputs(n, seed, hz, bool(shard))
    z.pop("side")  # Every matched pair receives all six trajectories.
    demands, goals = paths()
    delta = shifts(demands, hz)
    branches, cases = schedule()
    howmany = len(branches)
    count = 2 * n
    ones = np.ones(count)
    print("inputs", time.time() - start, flush=True)
    first = []
    features = []
    for mode, deg, correction in branches:
        M, C = bank[mode][0]
        obs = encode(
            mode,
            z["sensed"],
            M,
            np.radians(deg),
            z["rest"] if mode == "oracle" else None,
        )
        features.append(obs)
        model = offset(C, delta[correction]) if correction >= 0 else C
        first.append(a.plan(ones, obs, model, 75, 0.003))
    first = np.array(first)
    alpha = np.radians([v[1] for v in branches])[:, None]
    bearing = (first[:, :, 1] - alpha).ravel()
    uw, _ = q.commands(np.ones(len(bearing)), bearing, np.zeros_like(bearing))
    f = np.tile(z["f"], (howmany, 1))

    def rep(v):
        return np.concatenate([v] * howmany)

    print("plan", time.time() - start, flush=True)
    mid, y, rw = q.pulses(
        jax.tree.map(rep, x),
        f,
        uw,
        first[:, :, 0].astype(int).ravel(),
        np.ones(len(f)),
        hz,
        q.MID,
    )
    sensed = (y + rep(z["second_noise"])).reshape(howmany, count, *y.shape[1:])
    truth = np.asarray(k.log(mid[1])).reshape(howmany, count, 19, 3)
    post = []
    for i, (mode, deg, correction) in enumerate(branches):
        M, C = bank[mode][1]
        obs = encode(
            mode, sensed[i], M, np.radians(deg), truth[i] if mode == "oracle" else None
        )
        model = offset(C, delta[correction]) if correction >= 0 else C
        post.append(a.correct(ones, features[i], first[i], obs, model))
    post = np.asarray(post)
    _, ub = q.commands(np.ones(len(bearing)), bearing, post[:, :, 3].ravel())
    end, _, rb = q.pulses(
        mid, f, ub, post[:, :, 2].astype(int).ravel(), np.ones(len(f)), hz, 0
    )
    print("brake", time.time() - start, flush=True)
    collect = []
    # All tasks branch from the identical post-brake state for a given
    # program. Equal batch sizes let the GPU run bounded working sets.
    for j in range(0, len(cases), 10):
        group = cases[j : j + 10]
        ids = np.concatenate([i * count + np.arange(count) for _, i in group])
        inputs = np.repeat(demands[[u for u, _ in group]], count, axis=0)
        goals_now = np.repeat(goals[[u for u, _ in group]], count, axis=0)
        noise = np.concatenate([z["track_noise"]] * len(group))
        ans = q.task(
            jax.tree.map(lambda v: v[ids], end),
            f[ids],
            np.ones(len(ids)),
            noise,
            hz,
            servo=t.servo(len(ids)),
            targets=inputs,
        )
        err = np.linalg.norm(ans["pos"][:, :, :2] - goals_now, axis=2)
        tilt = np.degrees(
            np.arctan2(
                np.linalg.norm(ans["axis"][:, :, :2], axis=2), -ans["axis"][:, :, 2]
            )
        )
        ok = (err <= 2) & (tilt <= 15)
        results = dict(
            lateral=err.astype(np.float32),
            angle=tilt.astype(np.float32),
            ok=ok.all(1),
            frames=ok.mean(1),
            peak_e=err.max(1),
            peak_t=tilt.max(1),
            approach=ans["approach"],
            force=ans["peak"],
            flow=ans["travel"],
            positions=ans["pos"][:, ::25].astype(np.float32),
        )
        collect.append(
            {
                key: v.reshape(len(group), count, *v.shape[1:])
                for key, v in results.items()
            }
        )
        for i, (ti, bi) in enumerate(group):
            print(
                TASKS[ti][0],
                *branches[bi],
                collect[-1]["ok"][i].sum(),
                "pos fail",
                sum(collect[-1]["peak_e"][i] > 2),
                "tilt fail",
                sum(collect[-1]["peak_t"][i] > 15),
            )
    res = {key: np.concatenate([p[key] for p in collect]) for key in collect[0]}
    assert fingerprint == weight_hash(bank)
    q.save(
        out / f"scan{shard}-{hz}.npz",
        **z,
        **res,
        branch=np.asarray(branches),
        cases=np.asarray(cases),
        names=[v[0] for v in TASKS],
        seed=seed,
        hz=hz,
        recent=bool(shard),
        digest=fingerprint,
        first=first,
        post=post,
        second=sensed,
        midrest=truth,
        delta=delta,
        goals=goals,
        demands=demands,
        rw=rw,
        rb=rb,
        uw=uw,
        ub=ub,
    )
    print("elapsed", time.time() - start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("shard", type=int, choices=[0, 1])
    parser.add_argument("--n", type=int, default=96)
    parser.add_argument("--hz", type=int, default=240)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    simulate(args.src, args.out, args.shard, args.n, args.hz)
