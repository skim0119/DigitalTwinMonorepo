"""Two release observations for a timed offset scan. All experiments are simulated."""

import argparse
from pathlib import Path
import time
import jax
import numpy as np
import quick_scan as q
from quick_scan import HZ, SIGMA, LEAD, LAPS, MID, m, s, k


def training(out):
    parts = [dict(np.load(out / f"train{i}.npz")) for i in range(2)]
    return {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}


def read(y, weights, side):
    p = q.product(q.infer(y, weights)) * np.stack([side, np.ones(len(side))], 1)
    # The measured orientation in excess of the estimated rest bend captures
    # some of the reversible component left by the hidden loading history.
    r = np.degrees(y[:, -5:, 1, 3:5].mean(1)[:, ::-1]) * np.stack(
        [-side, np.ones(len(side))], 1
    )
    return np.c_[p, r - p]


def features(z):
    side, px, py, rx, ry, w, a, b, beta = z[:, :9].T
    uw, _ = q.commands(side, a, beta)
    mag = np.linalg.norm((uw * s.C["tendon_gains"]) @ m.D, axis=1)
    t = np.c_[
        side,
        px / 15,
        py / 15,
        rx / 25,
        ry / 25,
        (w - 60) / 40,
        np.sin(a),
        np.cos(a) - 1,
        (mag - 24) / 4,
        (b - 19) / 7,
        beta * 5,
    ]
    if z.shape[1] > 9:
        t = np.c_[
            t, (z[:, 9] + 18) / 12, z[:, 10] / 10, (z[:, 11] + 38) / 20, z[:, 12] / 20
        ]
    i, h = np.triu_indices(t.shape[1])
    return np.c_[
        np.ones(len(z)), t, t[:, i] * t[:, h], np.square(np.maximum(0, 50 - w) / 25)
    ]


def poses(y, side):
    # Paired pose-only comparator. Same four features and model order as read().
    sgn = np.stack([side, np.ones(len(side))], 1)
    tip = 0.15 * y[:, -5:, -1, :2].mean(1) * sgn
    r = np.degrees(y[:, -5:, 1, 3:5].mean(1)[:, ::-1]) * np.stack(
        [-side, np.ones(len(side))], 1
    )
    return np.c_[tip, r - tip]


def train(d, pose_only=False):
    rng = np.random.default_rng(7371)
    side = d["side"]
    models = []
    obs = []
    for name, label in [("clean", "rest"), ("mid", "rest2")]:
        weights = q.fit(d[name], d[label])
        noisy = d[name] + rng.normal(size=d[name].shape) * SIGMA
        obs.append(poses(noisy, side) if pose_only else read(noisy, weights, side))
        z = np.c_[side, obs[0], d["write"], d["a"], d["brake"], d["beta"]]
        if len(obs) == 2:
            z = np.c_[z, obs[1]]
        x = features(z)
        # Learn the 32 two-dimensional tilt vectors, in degrees (small angle).
        y = (
            np.degrees(d["trajectory"][:, :, :2])
            * np.stack([side, np.ones_like(side)], 1)[:, None, :]
        )
        y = y.reshape(len(y), -1)
        coef = np.linalg.solve(x.T @ x + np.eye(x.shape[1]) * 2, x.T @ y)
        models.append((weights, coef))
    return models


def predict(z, coef):
    return np.linalg.norm((features(z) @ coef).reshape(len(z), -1, 2), axis=2).max(1)


def plan(side, obs, coef, cap, price, threshold=0.0):
    # Search write directions and durations, initially assuming a collinear brake.
    a, w, b = np.meshgrid(
        np.linspace(-0.50, 0.50, 21), np.arange(10, cap + 1, 5), np.arange(6, 31, 2)
    )
    a, w, b = a.ravel(), w.ravel(), b.ravel()
    actions = []
    for h, y in zip(side, obs):
        z = np.c_[np.tile(np.r_[h, y], (len(w), 1)), w, a, b, b * 0.0]
        peak = predict(z, coef)
        obj = np.maximum(peak, threshold) + price * (w + b) + 0.5 * a * a
        i = np.argmin(obj)
        actions.append([w[i], a[i], b[i], 0.0])
    return np.array(actions)


def correct(side, obs, cmd, obs2, coef):
    delta, b = np.meshgrid(np.linspace(-0.18, 0.18, 19), np.arange(5, 33))
    b, delta = b.ravel(), delta.ravel()
    out = cmd.copy()
    for i, (h, y, u, y2) in enumerate(zip(side, obs, cmd, obs2)):
        z = np.c_[
            np.tile(np.r_[h, y, u[:2]], (len(b), 1)), b, delta, np.tile(y2, (len(b), 1))
        ]
        obj = predict(z, coef) + 8 * delta**2 + 0.02 * np.abs(b - u[2])
        out[i, 2:] = [b[obj.argmin()], delta[obj.argmin()]]
    return out


def experiment(out, mode, n, hz, seed):
    repeat = ["b65", "b75", "b95", "early75", "pose", "open", "disabled"]
    policies = {
        "rep1": repeat,
        "rep2": repeat,
        "test": [
            "b30",
            "b45",
            "b55",
            "b65",
            "b75",
            "b95",
            "fixed75",
            "open",
            "pose",
            "disabled",
            "shuffled",
            "immediate",
            "standard",
        ],
        "servo": ["late", "s2", "s3", "s4", "s5", "s6", "s7", "s8"],
        "budget": ["b45", "b55", "b65", "b75", "b85", "b95", "b105", "b115"],
        "dev": ["fast", "mid", "slow", "blind", "open", "fixed", "disabled", "same"],
        "cap": [
            "short",
            "early",
            "late",
            "offset",
            "raw",
            "slower",
            "p_only",
            "nominal",
        ],
    }[mode]
    start = time.time()
    d = training(out)
    (W1, C1), (W2, C2) = train(d)
    x, z = q.histories(seed, n, hz)
    print("histories", time.time() - start, flush=True)
    rng = np.random.default_rng(seed + 2000)
    y = z["clean"] + rng.normal(size=z["clean"].shape) * SIGMA
    side = np.tile([1.0, -1.0], n)

    def duplicate(a):
        return np.repeat(a, 2, axis=0)

    obs = read(duplicate(y), W1, side)
    obs0 = np.zeros_like(obs)
    prep = {}
    for pol, cap, price in [
        ("fast", 45, 0.12),
        ("mid", 80, 0.05),
        ("slow", 110, 0.005),
        ("short", 30, 0.10),
        ("early", 55, 0.025),
        ("late", 70, 0.01),
        ("slower", 125, 0.0),
    ]:
        if pol in policies:
            prep[pol] = plan(side, obs, C1, cap, price)
    if mode == "budget":
        for pol in policies:
            prep[pol] = plan(side, obs, C1, int(pol[1:]), 0.003)
    if mode in ("test", "rep1", "rep2"):
        if mode != "test":
            prep["early75"] = plan(side, obs, C1, 75, 0.018, threshold=10.0)
        for pol in [p for p in policies if p.startswith("b")]:
            prep[pol] = plan(side, obs, C1, int(pol[1:]), 0.003)
        (_, C1raw), (_, C2raw) = train(d, pose_only=True)
        raw = poses(duplicate(y), side)
        prep["pose"] = plan(side, raw, C1raw, 75, 0.003)
        # Reassign by one whole history. The two task directions never mix.
        prep["shuffled"] = np.roll(prep["b75"], 2, axis=0)
    basic = prep.get("b75", prep.get("mid", prep.get("late")))
    if "blind" in policies:
        prep["blind"] = plan(side, obs0, C1, 80, 0.05)
    if "p_only" in policies:
        masked = obs.copy()
        masked[:, 2:] = 0
        prep["p_only"] = plan(side, masked, C1, 80, 0.05)

    def fixed(w, b):
        return np.tile([w, 0.0, b, 0.0], (2 * n, 1))

    prep.update(
        fixed75=fixed(75, 22),
        immediate=fixed(0, 0),
        fixed=fixed(65, 21),
        same=fixed(80, 22),
        nominal=fixed(60, 20),
        offset=fixed(80, 20),
    )
    commands = np.concatenate([prep.get(p, basic) for p in policies])
    print("planning", time.time() - start, flush=True)
    count = len(policies)

    def rep(v):
        return np.concatenate([v] * count)

    x = jax.tree.map(lambda a: rep(duplicate(a)), x)
    f = rep(duplicate(z["f"]))
    h = rep(side)
    flow = np.concatenate(
        [np.full(2 * n, float(pol != "disabled")) for pol in policies]
    )
    u, _ = q.commands(h, commands[:, 1], commands[:, 3])
    mid, obs2, rw = q.pulses(x, f, u, commands[:, 0].astype(int), flow, hz, MID)
    obs2 = obs2 + rep(rng.normal(size=obs2[: 2 * n].shape) * SIGMA)
    second = read(obs2, W2, h)
    post = correct(h, rep(obs), commands, second, C2)
    print("brake", time.time() - start, flush=True)

    def sl(i):
        return slice(i * 2 * n, (i + 1) * 2 * n)

    for i, pol in enumerate(policies):
        if pol in (
            "open",
            "blind",
            "fixed",
            "same",
            "p_only",
            "nominal",
            "raw",
            "fixed75",
            "immediate",
        ):
            post[sl(i)] = commands[sl(i)]
        elif pol == "pose":
            post[sl(i)] = correct(
                side, raw, commands[sl(i)], poses(obs2[sl(i)], side), C2raw
            )
        elif pol == "shuffled":
            post[sl(i)] = np.roll(post[sl(policies.index("b75"))], 2, axis=0)
        elif pol == "disabled":
            post[sl(i)] = post[
                sl(policies.index("b75" if "b75" in policies else "mid"))
            ]
    _, v = q.commands(h, post[:, 1], post[:, 3])
    end, _, rb = q.pulses(mid, f, v, post[:, 2].astype(int), flow, hz, 0)
    noise = rep(rng.normal(size=(2 * n, (LEAD + LAPS) * HZ, 6)) * SIGMA)
    servo = None
    if mode == "servo":
        servo = np.repeat(
            [
                [0.16, 0.60, 0],
                [0.16, 0.45, 0.35],
                [0.16, 0.32, 0.35],
                [0.12, 0.25, 0.35],
                [0.20, 0.40, 0.45],
                [0.13, 0.38, 0],
                [0.10, 0.55, 0.3],
                [0.0, 0.6, 0],
            ],
            2 * n,
            axis=0,
        )
    elif mode == "budget":
        servo = np.tile([0.16, 0.36, 0.35], (len(h), 1))
    elif mode in ("test", "rep1", "rep2"):
        servo = np.tile([0.13, 0.38, 0.0], (len(h), 1))
    if mode == "test":
        servo[sl(policies.index("standard"))] = [0.0, 0.6, 0.0]
        assert np.array_equal(
            post[sl(policies.index("standard"))], post[sl(policies.index("b75"))]
        )
    result = q.task(end, f, h, noise, hz, preview=0.16, servo=servo)
    score = q.metrics(result, h)
    elapsed = q.READ + MID + LEAD + post[:, 0] + post[:, 2]
    for i, p in enumerate(policies):
        jx = sl(i)
        print(
            p,
            np.round(np.percentile(elapsed[jx], [0, 50, 100]), 1),
            "ok",
            sum(score["ok"][jx]),
            "tilt",
            np.round(np.percentile(score["tilt"][jx], [50, 90, 100]), 1),
            "err",
            round(np.max(score["error"][jx]), 2),
            "position failures",
            sum(score["error"][jx] > 2),
            "frames",
            round(score["fraction"][jx].mean(), 4),
        )
    if mode in ("dev", "cap", "budget", "servo"):
        for key in ("pos", "axis"):
            result[key] = result[key][:, ::25]
    # The independent replications retain both complete error time series.
    if mode in ("rep1", "rep2"):
        t = np.arange(1, 801) * 2 * np.pi / 400
        p = result.pop("pos")
        axis = result.pop("axis")
        result["lateral"] = np.hypot(
            p[:, :, 0] - h[:, None] * (20 + 12 * np.cos(t)), p[:, :, 1] - 12 * np.sin(t)
        ).astype(np.float32)
        result["angle"] = np.degrees(
            np.arctan2(np.linalg.norm(axis[:, :, :2], axis=-1), -axis[:, :, 2])
        ).astype(np.float32)
    q.save(
        out / f"{mode}{hz}.npz",
        **z,
        **result,
        **score,
        policies=policies,
        side=side,
        readout=obs,
        estimate=q.infer(y, W1),
        after=second,
        midrest=np.asarray(k.log(mid[1])),
        ready=np.asarray(k.log(end[1])),
        rw=rw,
        rb=rb,
        commands=commands,
        post=post,
        elapsed=elapsed,
        sensed=y,
        reread=obs2,
        seed=seed,
        hz=hz,
    )
    print(time.time() - start)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--mode", default="dev")
    ap.add_argument("--hz", type=int, default=240)
    ap.add_argument("--n", type=int, default=48)
    args = ap.parse_args()
    experiment(
        args.out,
        args.mode,
        args.n,
        args.hz,
        q.DEV
        if args.mode in ("dev", "cap", "budget", "servo")
        else {"test": q.TEST, "rep1": 96291, "rep2": 96292}[args.mode],
    )
