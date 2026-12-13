"""Matched-state comparison of task, pose and rest features. No robot interface."""

from pathlib import Path
import argparse
import time

import jax
import numpy as np

import active_scan as a
import twin_data as t
from twin_data import q, k, HZ, LEAD, LAPS, SIGMA, MID

MAIN = ["fixed", "late", "pose", "forecast", "task", "plastic", "oracle", "swap", "off"]
TRANSFER = ["old_pose", "old_plastic", "pose", "forecast", "task", "plastic", "oracle"]


def training(folder):
    parts = [dict(np.load(folder / f"bank{i}.npz")) for i in range(2)]
    return {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}


def twin_inputs(n, seed, hz, recent, read=6):
    # Adjacent rows are counterfactual copies. Independent of the bend sign,
    # one of two mirrored tasks is assigned to BOTH members of each pair.
    assert n % 2 == 0
    f, spec = t.draw(seed, n)
    rng = np.random.default_rng(seed + 1000)
    side = np.repeat(rng.permutation(np.tile([-1.0, 1.0], n // 2)), 2)
    spec = np.repeat(spec, 2, axis=0)
    f = np.repeat(f, 2, axis=0)
    sign = np.tile([1.0, -1.0], n)
    x, z = t.starts(f, spec, hz, sign, np.full(len(f), float(recent)), read=read)
    z.update(f=f, spec=spec, sign=sign, side=side)
    for key in ("initial", "at_zero", "soft", "f", "spec", "side"):
        np.testing.assert_array_equal(z[key][::2], z[key][1::2])
    np.testing.assert_allclose(z["p0"][::2, :, :2], -z["p0"][1::2, :, :2], atol=1e-10)
    np.testing.assert_allclose(z["strain"], -z["p0"], atol=1e-10)
    if not recent:
        assert np.max(abs(z["z0"])) < 1e-12

    def matched(shape):
        return np.repeat(rng.normal(size=(n, *shape)) * SIGMA, 2, axis=0)

    z["sensed"] = z["clean"] + matched((6 * HZ, 3, 6))[:, : read * HZ]
    z["second_noise"] = matched((MID * HZ, 3, 6))
    z["track_noise"] = matched(((LEAD + LAPS) * HZ, 6))
    return x, z


# Compare first reads at a common decision time. Use the task projection
# after the pulse for all four sensor ablations.
SENSORS = ("scaled", "rotation", "difference", "last", "tip")
CHECK = ["pose", *SENSORS, "task", "plastic", "oracle", "swap", "off"]


def mask(y, mode):
    if mode == "last":
        return y[:, -HZ:]
    if mode == "tip":
        out = np.zeros_like(y)
        out[:, :, -1, 3:5] = y[:, :, -1, 3:5]
        return out
    return y


def observation(mode, y, side, mat, rest=None):
    if mode == "pose":
        return a.poses(y, side)
    if mode == "plastic":
        return a.read(y, mat, side)
    if mode == "oracle":
        value = q.product(rest)
    elif mode == "scaled":
        value = 12 * y[:, -HZ:, -1, :2].mean(1)
    elif mode in ("rotation", "difference"):
        v = y[:, -HZ:, -1, 3:5].mean(1)
        if mode == "difference":
            v = v - y[:, :HZ, -1, 3:5].mean(1)
        value = 4 * np.degrees(v[:, ::-1]) * [-1.0, 1.0]
    else:
        value = np.c_[q.features(mask(y, mode)), np.ones(len(y))] @ mat
    value = value * np.c_[side, np.ones(len(side))]
    measured = a.poses(y, side)
    return np.c_[value, measured[:, :2] + measured[:, 2:] - value]


def task_label(d):
    # Regress out pulse and target effects, then predict a 2D signed mean
    # task response from the entire release. No plastic strain labels.
    h = d["side"]
    neutral = np.c_[h, np.zeros((len(h), 4)), d["write"], d["a"], d["brake"], d["beta"]]
    x = a.features(neutral)
    y = np.degrees(d["trajectory"][:, :, :2].mean(1))
    return y - x @ np.linalg.solve(x.T @ x + 2 * np.eye(x.shape[1]), x.T @ y)


def models(d, mode):
    rng = np.random.default_rng(7371)
    h = d["side"]
    y = np.degrees(d["trajectory"][:, :, :2]) * np.c_[h, np.ones(len(h))][:, None, :]
    y = y.reshape(len(h), -1)
    response = task_label(d) if mode in ("task", *SENSORS) else None
    out = []
    for stage, (key, label, end) in enumerate(
        [("clean", "rest", "future"), ("mid", "rest2", "future2")]
    ):
        clean = d[key]
        sensed = clean + rng.normal(size=clean.shape) * SIGMA
        if stage and mode in SENSORS:
            mode = "task"
        if mode in ("pose", "oracle", "scaled", "rotation", "difference"):
            mat = None
        elif mode == "plastic":
            mat = q.fit(clean, d[label])
        else:
            target = (
                response
                if mode in ("task", "last", "tip")
                else np.degrees(d[end][:, [4, 3]]) * [-1, 1]
            )
            target = target * (10.0 / np.std(target, axis=0))
            mat = q.fit(mask(clean, mode), target)
        obs = observation(mode, sensed, h, mat, d[label] if mode == "oracle" else None)
        if stage == 0:
            z = np.c_[h, obs, d["write"], d["a"], d["brake"], d["beta"]]
        else:
            z = np.c_[z, obs]
        x = a.features(z)
        coef = np.linalg.solve(x.T @ x + np.eye(x.shape[1]) * 2, x.T @ y)
        out.append((mat, coef))
    return out


CALIBRATE = [
    "old_pose",
    "old_plastic",
    "old_task",
    "set32",
    "set2048",
    "tip32",
    "tip2048",
    "known",
]


def calibrate_first(bank, d):
    # Frozen downstream controller. Only release data enter the new fits.
    (_, coef), second = bank["old_plastic"]
    for n in (32, 2048):
        y = d["clean"][:n]
        ref = q.fit(y, d["rest"][:n])
        tip = q.fit(y, np.degrees(d["future"][:n][:, [4, 3]]) * [-1, 1])
        bank[f"set{n}"] = [(ref, coef), second]
        bank[f"tip{n}"] = [(tip, coef), second]
    bank["known"] = [(None, coef), second]


def run(
    folder, n, seed, hz, recent, old, tag, read, cap, sensors=False, transfer=False
):
    start = time.time()
    policies = (
        CALIBRATE if transfer else CHECK if sensors else TRANSFER if old else MAIN
    )
    assert not transfer or (old and not sensors)
    assert not sensors or (old is None and read == 6)
    assert not old or read == 6
    x, z = twin_inputs(n, seed, hz, recent, read)
    d = training(folder)
    d["clean"] = d["clean"][:, : read * HZ]
    side = z["side"]
    bank = {
        m: models(d, m)
        for m in policies
        if m in ("pose", "forecast", "task", "plastic", "oracle", *SENSORS)
    }
    if old:
        olddata = a.training(old)
        bank.update(old_pose=a.train(olddata, True), old_plastic=a.train(olddata))
    if transfer:
        bank["old_task"] = models(olddata, "task")
        calibrate_first(bank, d)
    mat = bank["set2048" if transfer else "plastic"][0][0]
    estimate = q.infer(z["sensed"], mat)
    print(
        "marker RMS",
        np.degrees(np.mean(np.sum((estimate - z["rest"]) ** 2, axis=2)) ** 0.5),
        "s",
        time.time() - start,
    )
    print(
        "largest difference in z across signs",
        np.max(abs(z["z0"][::2] - z["z0"][1::2])),
    )
    size = len(side)
    swap = np.arange(size) ^ 1
    obs = {}
    plans = {}
    for name, ((M, C), _) in bank.items():
        feature = name.removeprefix("old_")
        if name.startswith("set"):
            feature = "plastic"
        elif name.startswith("tip"):
            feature = "forecast"
        elif name == "known":
            feature = "oracle"
        obs[name] = observation(
            feature,
            z["sensed"],
            side,
            M,
            z["rest"] if feature == "oracle" else None,
        )
        plans[name] = a.plan(side, obs[name], C, cap, 0.003)
    if sensors:
        plans.update(swap=plans["plastic"][swap], off=plans["plastic"])
    elif not old:
        # The predictor at the symmetric mean gives one common plan per side.
        obs["late"] = np.zeros((size, 4))
        plans["late"] = a.plan(side, obs["late"], bank["plastic"][0][1], cap, 0.003)
        plans.update(
            fixed=plans["late"], swap=plans["plastic"][swap], off=plans["plastic"]
        )
    first = np.concatenate([plans[name] for name in policies])

    def rep(x):
        return np.concatenate([x] * len(policies))

    def sel(name):
        i = policies.index(name)
        return slice(size * i, size * (i + 1))

    flow = np.repeat([float(name != "off") for name in policies], size)
    h = rep(side)
    f = rep(z["f"])
    print("plans", time.time() - start)
    force, _ = q.commands(h, first[:, 1], first[:, 3])
    mid, y, rw = q.pulses(
        jax.tree.map(rep, x), f, force, first[:, 0].astype(int), flow, hz, MID
    )
    sensed = y + rep(z["second_noise"])
    midrest = np.asarray(k.log(mid[1]))
    post = first.copy()
    for name in obs:
        method = "plastic" if name == "late" else name
        if transfer and name in CALIBRATE[3:]:
            method = "old_plastic"
        M, C = bank[method][1]
        idx = sel(name)
        value = observation(
            "task" if method in SENSORS else method.removeprefix("old_"),
            sensed[idx],
            side,
            M,
            midrest[idx] if method == "oracle" else None,
        )
        post[idx] = a.correct(side, obs[name], first[idx], value, C)
    if not old:
        post[sel("swap")] = post[sel("plastic")][swap]
        post[sel("off")] = post[sel("plastic")]
    print("updated", time.time() - start)
    _, brake = q.commands(h, post[:, 1], post[:, 3])
    ready, _, rb = q.pulses(mid, f, brake, post[:, 2].astype(int), flow, hz, 0)
    ans = q.task(ready, f, h, rep(z["track_noise"]), hz, servo=t.servo(len(h)))
    scores = q.metrics(ans, h)
    elapsed = post[:, 0] + post[:, 2] + read + MID + LEAD
    for p in policies:
        ix = sel(p)
        ok = scores["ok"][ix]
        print(
            p,
            ok.sum(),
            ok.reshape(-1, 2).all(1).sum(),
            np.round(np.percentile(scores["tilt"][ix], [50, 95]), 2),
            "frames",
            round(scores["fraction"][ix].mean(), 4),
            "median start",
            np.median(elapsed[ix]),
        )
    # Keep all scores and 20 Hz error traces as well as both marker inputs.
    theta = np.arange(1, 801) * np.pi / 200
    pos = ans["pos"]
    err = np.hypot(
        pos[:, :, 0] - h[:, None] * (20 + 12 * np.cos(theta)),
        pos[:, :, 1] - 12 * np.sin(theta),
    )
    ax = ans["axis"]
    tilt = np.degrees(np.arctan2(np.linalg.norm(ax[:, :, :2], axis=2), -ax[:, :, 2]))
    q.save(
        folder / f"{tag}.npz",
        **z,
        **scores,
        policies=policies,
        seed=seed,
        rate=hz,
        cap=cap,
        recent=recent,
        read=read,
        elapsed=elapsed,
        estimate=estimate,
        first=first,
        post=post,
        midrest=midrest,
        ready=np.asarray(k.log(ready[1])),
        reread=sensed,
        travel=ans["travel"],
        rw=rw,
        rb=rb,
        approach=ans["approach"],
        lateral=err.astype(np.float32),
        angle=tilt.astype(np.float32),
    )
    print("elapsed", time.time() - start)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("tag")
    ap.add_argument("--hz", type=int, default=240)
    ap.add_argument("--recent", action="store_true")
    ap.add_argument("--sensors", action="store_true")
    ap.add_argument("--old", type=Path)
    ap.add_argument("--transfer", action="store_true")
    ap.add_argument("--seed", type=int, default=t.TEST)
    ap.add_argument("--read", type=int, choices=[1, 2, 6], default=6)
    ap.add_argument("--cap", type=int, default=75)
    ap.add_argument("--n", type=int, default=96)
    args = ap.parse_args()
    run(
        args.folder,
        args.n,
        args.seed,
        args.hz,
        args.recent,
        args.old,
        args.tag,
        args.read,
        args.cap,
        args.sensors,
        args.transfer,
    )
