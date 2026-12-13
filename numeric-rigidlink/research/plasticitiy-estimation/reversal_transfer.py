"""One source reversal. Predict complete 3D tip rotations on held-out loads.

Counterfactual copies of the measured release are shared by all methods.
There is no feedback after the 6 s read in this prediction experiment.
"""

import argparse
import hashlib
from pathlib import Path
import time
import jax
import jax.numpy as j
import numpy as np

from motion_transfer import source, tw, q, t, k, HZ

# One training input, followed by five unseen motions. Each entry describes
# both pull peaks and the orientation (in tendon-order steps) of the first.
COMMANDS = [
    (12.0, 12.0, 0),
    (6.0, 6.0, 0),
    (12.0, 12.0, 3),
    (21.0, 21.0, 0),
    (26.0, 26.0, 0),
    (26.0, 12.0, 0),
]
LABELS = ["train12", "weak6", "reverse12", "strong21", "strong26", "asymmetric"]
MODES = [
    "nominal",
    "direct_body",
    "direct_world",
    "plastic",
    "branches",
    "product_z",
    "plastic_z",
]
SEED = 81471
STEPS = 100 * HZ
MOTION = 40 * HZ


def integrate(states, f, commands, hz, plastic=None):
    if plastic is None:
        plastic = np.ones(len(f))
    stride = hz // HZ

    @jax.jit
    @jax.vmap
    def run(st, f, cmd, plastic):
        c = q.l.model(f)
        c = dict(c, rate=c["rate"] * plastic)
        ua, ub = cmd

        def frame(carry, i):
            def step(a, carry):
                x, travel = carry
                sec = (i * stride + a + 1) / hz
                u = ua * q.envelope(sec, 20) + ub * q.envelope(sec - 20, 20)
                x, dp = k.advance(x, u, 1 / hz, c)
                return x, travel + j.sum(j.linalg.norm(dp, axis=1))

            x, travel = jax.lax.fori_loop(0, stride, step, carry)
            o, _, centers = k.kinematics(x[0], c)
            return (x, travel), (o[-1], q.m.spacing(centers))

        (_, flow), (rot, ratio) = jax.lax.scan(
            frame, (st, j.array(0.0)), j.arange(STEPS)
        )
        return rot, flow, ratio.min()

    return jax.tree.map(np.asarray, run(states, f, commands, plastic))


def inputs():
    return np.stack(
        [[a * q.l.SINGLE[r], b * q.l.SINGLE[(r + 3) % 6]] for a, b, r in COMMANDS]
    )


def restored(p, z, hz):
    # Nominal known straight fixture, inferred references and branch strains.
    # Unobserved softening and contact histories start at zero.
    @jax.jit
    @jax.vmap
    def one(p, z):
        init = t.s.blank()
        x = (init[0], k.exp(p), -p, z, *init[4:])
        return jax.lax.fori_loop(
            0, q.READ * hz, lambda i, x: k.advance(x, j.zeros(6), 1 / hz, t.s.C)[0], x
        )

    return one(p, z)


def residual(rot, nom, world):
    inv = k.inverse(j.asarray(nom))
    return np.asarray(k.log(k.product(rot, inv) if world else k.product(inv, rot)))


def compose(rv, nom, world):
    dq = k.exp(j.asarray(rv))
    return np.asarray(k.product(dq, nom) if world else k.product(nom, dq))


def training(d, hz=240, command=0):
    n = len(d["f"])
    states, z = t.starts(d["f"], d["spec"], hz, np.ones(n), d["recent"])
    for key in ("clean", "rest", "z0"):
        np.testing.assert_allclose(z[key], d[key], atol=1e-9)
    # Only the chosen motion is executed to generate supervised response labels.
    cmd = np.tile(inputs()[command], (n + 1, 1, 1))
    stack = jax.tree.map(lambda v, b: j.concatenate([b[None], v]), states, t.s.blank())
    rot, flow, ratio = integrate(stack, np.vstack([np.ones(5), d["f"]]), cmd, hz)
    print("training", n, "flow", sum(flow[1:] > 1e-12), "spacing", ratio.min())
    return rot[1:], rot[0]


def fit(d, rot, nom):
    clean = d["clean"]
    weights = {key: q.fit(clean, d[key]) for key in ("rest", "z0")}
    for name in ("direct_body", "direct_world"):
        weights[name] = q.fit(clean, residual(rot, nom, name == "direct_world"))
    # Best affine distribution of the aggregate rest bend under the source prior.
    h = np.c_[q.product(d["rest"]), np.ones(len(clean))]
    weights["lift"] = np.linalg.lstsq(h, d["rest"].reshape(len(h), -1), rcond=None)[0]
    return weights


def infer(w, y):
    X = np.c_[q.features(y), np.ones(len(y))]
    p = (X @ w["rest"]).reshape(-1, 19, 3)
    z = (X @ w["z0"]).reshape(-1, 2, 19, 3)
    agg = (np.c_[q.product(p), np.ones(len(p))] @ w["lift"]).reshape(-1, 19, 3)
    residuals = {
        m: (X @ w[m]).reshape(-1, STEPS, 3) for m in ("direct_body", "direct_world")
    }
    return p, z, agg, residuals


def simulate(src, out, shard, n, hz):
    start = time.time()
    d = source(src)
    rot, nom = training(d)
    w = fit(d, rot, nom)
    digest = hashlib.sha256(b"".join(m.tobytes() for m in w.values())).hexdigest()
    print("frozen", digest, "elapsed", time.time() - start)
    x, v = tw.twin_inputs(n, SEED + shard, hz, bool(shard))
    y = v["sensed"]
    p, z, agg, res = infer(w, y)
    nn = 2 * n
    # Keep the same filtered branch estimate for both spatial variants.
    hypotheses = restored(
        np.concatenate([p, 0 * p, agg, p]), np.concatenate([0 * z, z, z, z]), hz
    )
    batch = jax.tree.map(
        lambda a, b, c: j.concatenate([a, b, c[None]]), x, hypotheses, t.s.blank()
    )
    f = np.vstack([v["f"], np.ones((4 * nn + 1, 5))])
    print("prediction states", time.time() - start)
    # Run two loads per batch; nominal copies receive the same known input.
    seq = inputs()
    raw = []
    flow = []
    spacing = []
    for i in range(0, len(seq), 2):
        b = jax.tree.map(lambda a: j.concatenate([a, a]), batch)
        ans, dp, sep = integrate(
            b, np.tile(f, (2, 1)), np.repeat(seq[i : i + 2], len(f), axis=0), hz
        )
        raw.extend(np.split(ans, 2))
        flow.extend(np.split(dp, 2))
        spacing.extend(np.split(sep, 2))
        print("motions", i, i + 1, time.time() - start)
    raw = np.asarray(raw)
    base = raw[:, -1:]
    actual = raw[:, :nn]
    estimates = [np.broadcast_to(base, actual.shape)]
    for mode in ("direct_body", "direct_world"):
        estimates.append(compose(res[mode][None], base, mode == "direct_world"))
    estimates.extend(np.split(raw[:, nn:-1], 4, axis=1))

    def error(b):
        dots = np.abs((actual * b).sum(-1))
        return np.degrees(2 * np.arccos(np.clip(dots, 0, 1)))

    errors = np.stack([error(b) for b in estimates])
    for mode, e in zip(MODES, errors):
        print(
            mode,
            "loading",
            np.sqrt(np.mean(e[:, :, :MOTION] ** 2, axis=(1, 2))).round(3),
            "released",
            np.sqrt(np.mean(e[:, :, -1] ** 2, axis=1)).round(3),
        )
    print(
        "flow",
        np.sum(np.asarray(flow)[:, :nn] > 1e-12, axis=1),
        "spacing",
        np.min(np.asarray(spacing)[:, :nn], axis=1),
    )
    q.save(
        out / f"reversal{shard}-{hz}.npz",
        seed=SEED + shard,
        hz=hz,
        digest=digest,
        modes=MODES,
        targets=LABELS,
        commands=seq,
        errors=errors.astype(np.float32),
        actual=actual[:, :, ::5].astype(np.float32),
        nominal=base,
        flow=np.asarray(flow),
        spacing=np.asarray(spacing),
        estimate=p,
        zestimate=z,
        aggregate=agg,
        rest=v["rest"],
        sensed=y,
        z0=v["z0"],
        f=v["f"],
        spec=v["spec"],
        sign=v["sign"],
        train_size=len(d["f"]),
    )
    print("elapsed", time.time() - start)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("shard", type=int, choices=[0, 1])
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--hz", type=int, default=240)
    args = ap.parse_args()
    simulate(args.src, args.out, args.shard, args.n, args.hz)
