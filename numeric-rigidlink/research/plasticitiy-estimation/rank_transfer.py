"""Choose from identical pulse pairs for new task centers. Simulation only."""

import argparse
from pathlib import Path
import time
import numpy as np
import jax
import jax.numpy as jnp
from motion_transfer import (
    source,
    fit,
    weight_hash,
    paths,
    TASKS,
    q,
    tw,
    t,
    a,
    encode,
    HZ,
    LEAD,
    LAPS,
)
from reversal_transfer import restored

SEED = 81511
PATHS = [0, 2, 3, 4]
ACTIONS = np.array([[75, a, b, 0.0] for a in [-0.45, 0, 0.45] for b in [14, 21, 28]])
MODELS = ["direct", "set_readout", "nominal", "compact", "distributed", "hybrid"]


def preparation(x, f, hz):
    count = len(ACTIONS)
    rows = np.tile(ACTIONS, (len(f), 1))

    # All candidates are fixed before the read. The second window costs
    # two seconds as before, but its observations do not enter selection.
    def repeat(v):
        return np.repeat(v, count, axis=0)

    uw, ub = q.commands(np.ones(len(rows)), rows[:, 1], rows[:, 3])
    f = repeat(f)
    mid, _, rw = q.pulses(
        jax.tree.map(repeat, x),
        f,
        uw,
        rows[:, 0].astype(int),
        np.ones(len(f)),
        hz,
        q.MID,
    )
    ready, _, rb = q.pulses(mid, f, ub, rows[:, 2].astype(int), np.ones(len(f)), hz, 0)
    return ready, f, np.minimum(rw, rb)


def underlying(d, y, hz):
    # Inference receives only the release observations.
    p = q.infer(y, q.fit(d["clean"], d["rest"]))
    design = np.c_[q.product(d["rest"]), np.ones(len(d["rest"]))]
    lift = np.linalg.lstsq(design, d["rest"].reshape(len(design), -1), rcond=None)[0]
    compact = (np.c_[q.product(p), np.ones(len(y))] @ lift).reshape(p.shape)
    all_p = np.concatenate([compact, p])
    # Identical relaxed-branch hypothesis for both. Do not estimate f.
    hyp = restored(all_p, np.zeros((len(all_p), 2, 19, 3)), hz)
    return hyp, p, compact


def predict_bank(est, y):
    M, C = est[0]
    obs = encode("plastic" if M.shape[-1] == 57 else "task", y, M, 0.0, None)
    z = np.c_[
        np.ones(len(y) * len(ACTIONS)),
        np.repeat(obs, len(ACTIONS), axis=0),
        np.tile(ACTIONS, (len(y), 1)),
    ]
    return (a.features(z) @ C).reshape(len(y), len(ACTIONS), 32, 2)


def rank(axis):
    # Shared objective on exactly the 32 samples available in training.
    return (
        np.linalg.norm(axis, axis=-1).max(-1)
        + 0.003 * (ACTIONS[:, 0] + ACTIONS[:, 2])
        + 0.5 * ACTIONS[:, 1] ** 2
    )


def run(src, out, shard, n, hz):
    start = time.time()
    d = source(src)
    bank = fit(src)
    signature = weight_hash(bank)
    print(signature)
    x, z = tw.twin_inputs(n, SEED + shard, hz, bool(shard))
    z.pop("side")
    y = z["sensed"]
    N = len(y)
    pred = predict_bank(bank["task"], y)
    pred_p = predict_bank(bank["plastic"], y)
    hyp, p, compact = underlying(d, y, hz)
    allstates = jax.tree.map(
        lambda real, model, b: jnp.concatenate([real, model, b[None]]),
        x,
        hyp,
        t.s.blank(),
    )
    f = np.vstack([z["f"], np.ones((2 * N + 1, 5))])
    ready, params, spacing = preparation(allstates, f, hz)
    print("prepared", time.time() - start, spacing.min())
    demands, goals = paths()
    # Real and counterfactual trajectories are batched for efficiency. Only
    # the nominal plant trajectories are available inside the ranking rule.
    controls = np.concatenate(
        [z["track_noise"], np.zeros((2 * N + 1, (LEAD + LAPS) * HZ, 6))]
    )
    noise = np.repeat(controls, len(ACTIONS), axis=0)
    L = len(params)
    r = []
    for task in PATHS:
        ans = q.task(
            ready,
            params,
            np.ones(L),
            noise,
            hz,
            servo=t.servo(L),
            targets=np.broadcast_to(demands[task], (L, *demands[task].shape)),
        )
        axis = np.degrees(ans["axis"][:, ::25, :2]).reshape(
            3 * N + 1, len(ACTIONS), 32, 2
        )
        compact_axis, full_axis, zero = axis[N : 2 * N], axis[2 * N : 3 * N], axis[-1:]
        if task == 0:
            base = zero
            full_base = full_axis
        scores = np.stack(
            [
                rank(pred + zero - base),
                rank(pred_p + zero - base),
                np.repeat(rank(zero), N, axis=0),
                rank(compact_axis),
                rank(full_axis),
                rank(pred + full_axis - full_base),
            ]
        )
        chosen = scores.argmin(-1)
        assert signature == weight_hash(bank)
        # Ground truth is used only below this line to score the policies.
        nr = N * len(ACTIONS)
        e = np.linalg.norm(ans["pos"][:nr, :, :2] - goals[task], axis=-1).reshape(
            N, len(ACTIONS), -1
        )
        tilt = np.degrees(np.arccos(np.clip(-ans["axis"][:nr, :, 2], -1, 1))).reshape(
            e.shape
        )
        valid = (e <= 2) & (tilt <= 15)
        ok = valid.all(-1)
        print(
            TASKS[task][0],
            ok[np.arange(N), chosen].sum(1),
            "achievable",
            ok.any(1).sum(),
            time.time() - start,
        )
        r.append(
            dict(
                cost=scores,
                choice=chosen,
                ok=ok,
                fraction=valid.mean(-1),
                peak_e=e.max(-1),
                peak_t=tilt.max(-1),
                lateral=e.astype(np.float32),
                angle=tilt.astype(np.float32),
                approach=ans["approach"].min(),
                force=ans["peak"].max(),
                flow=ans["travel"][:nr].max(),
                sim_axis=axis.astype(np.float32),
            )
        )
    arrays = {k: np.stack([m[k] for m in r]) for k in r[0]}
    q.save(
        out / f"rank{shard}-{hz}.npz",
        **z,
        **arrays,
        seed=SEED + shard,
        hz=hz,
        digest=signature,
        policies=MODELS,
        actions=ACTIONS,
        targets=[TASKS[i][0] for i in PATHS],
        est=p,
        compact=compact,
        spacing=spacing,
        source_direct=pred,
        source_plastic=pred_p,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("shard", type=int, choices=[0, 1])
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--hz", type=int, default=240)
    args = ap.parse_args()
    run(args.src, args.out, args.shard, args.n, args.hz)
