"""Cycle-by-cycle joint state and model adaptation from three measured poses."""

import sys
import time
from pathlib import Path
import jax
import numpy as np
import kernel as k
import loop as l
import control as ctrl

WIDTH = np.array([0.05, 0.10, 0.04, 0.15, 0.10])
M = 20


def report_state(state):
    return np.hstack([l.vec(k.log(state[0])), l.vec(k.log(state[1])), l.vec(state[3])])


def decode(x):
    return ctrl.recover(
        x[:, :57].reshape(-1, 19, 3),
        x[:, 57:114].reshape(-1, 19, 3),
        x[:, 114:228].reshape(-1, 2, 19, 3),
    )


def directions(root):
    x = []
    t = []
    for idx in range(4):
        with np.load(root / f"tc-train{idx}.npz") as d:
            x.append(ctrl.features(d["poses"]))
            t.append(np.hstack([l.vec(d[z]) for z in ["q", "rest", "z"]]))
    x = np.vstack(x)
    t = np.vstack(t)
    x -= x.mean(0)
    t -= t.mean(0)
    b = np.linalg.solve(x.T @ x + (len(x) - 1) * np.eye(x.shape[1]), x.T @ t)
    res = t - x @ b
    cov = res.T @ res / (len(x) - 1) + b.T @ b
    lam, vec = np.linalg.eigh(cov)
    mat = np.zeros((10, 233))
    mat[:5, :228] = (vec[:, -5:] * np.sqrt(np.maximum(lam[-5:], 0))).T
    mat[5:, 228:] = np.diag(WIDTH / np.sqrt(3))
    return np.vstack([mat, -mat]) * np.sqrt((M - 1) / 2)


def analysis(samples, forecasts, obs):
    """Symmetric deterministic ensemble transform, with noise SD doubled."""
    mean = samples.mean(1, keepdims=True)
    predicted = forecasts.mean(1, keepdims=True)
    A = samples - mean
    Y = (forecasts - predicted) / 2
    e = (obs[:, None] - predicted) / 2
    G = Y @ Y.transpose(0, 2, 1) / (M - 1) + np.eye(M)
    val, vec = np.linalg.eigh(G)
    transform = (vec * (val**-0.5)[:, None, :]) @ vec.transpose(0, 2, 1)
    update = e @ Y.transpose(0, 2, 1) @ np.linalg.solve(G, A) / (M - 1)
    new = mean + update + transform @ A
    new[:, :, 228:] = np.clip(new[:, :, 228:], 1 - 2 * WIDTH, 1 + 2 * WIDTH)
    return new


def run(root, task):
    infer = ctrl.fit(root)
    n = l.N
    spec, u, f = l.initial()
    state, row = l.start(spec, f, u, np.zeros(n, bool))
    rng = np.random.default_rng(442)

    def measure(r):
        y = np.asarray(r["poses"])
        return y + rng.normal(size=y.shape) * l.SIGMA

    initial = infer(measure(row))
    mean = np.hstack([report_state(initial), ctrl.NOM])
    points = mean[:, None] + directions(root)[None]
    d = []
    with np.load(root / f"tc-{task}.npz") as ref:
        goal = ref["goal"]
        init_ids = ref["ids"][0, n : 2 * n]
    for step in range(l.H):
        tic = time.time()
        plan = decode(mean)
        cost = np.array(l.choices(plan, mean[:, 228:], goal))
        ids = cost.argmin(1)
        if step == 0:
            np.testing.assert_array_equal(ids, init_ids)
        pred = mean[:, 57:114].reshape(n, 19, 3)
        d.append(
            dict(
                **jax.device_get(row),
                ids=ids,
                cost=cost,
                pred=pred,
                theta=mean[:, 228:],
            )
        )
        if step < l.H - 1:
            flat = points.reshape(n * M, -1)
            batch = ctrl.join(state, decode(flat))
            forces = l.ACT[np.r_[ids, np.repeat(ids, M)]]
            out, result = l.play(batch, np.vstack([f, flat[:, 228:]]), forces)
            state, row = jax.tree.map(lambda x: x[:n], (out, result))
            ensemble = jax.tree.map(lambda x: x[n:], out)
            forecasts = ctrl.features(np.asarray(result["poses"][n:])).reshape(n, M, -1)
            predicted = np.hstack([report_state(ensemble), flat[:, 228:]]).reshape(
                n, M, -1
            )
            points = analysis(predicted, forecasts, ctrl.features(measure(row)))
            mean = points.mean(1)
        else:
            state, row = l.play(state, f, l.ACT[ids])
        print(
            task,
            step,
            "actual",
            l.rms(row["rest"] - goal),
            "state error",
            l.rms(pred - d[-1]["rest"]),
            "seconds",
            round(time.time() - tic, 1),
            flush=True,
        )
    last = jax.device_get(l.relax(state, f))
    l.save(root / f"tc-{task}-adaptive.npz", d, row, last, goal=goal, f=f, u=u)


if __name__ == "__main__":
    run(Path(sys.argv[2]), sys.argv[1])
