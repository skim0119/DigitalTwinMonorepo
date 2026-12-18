"""Step-refinement analysis for the common reversal, with saved starting conditions."""

import argparse
from pathlib import Path
import time

import jax
import jax.numpy as j
import numpy as np
import task_metric as tm
import task_trials as tt
import strong_probe as sp
import simulate as s
import kernel as k
import loop as l
import counterfactual as cf


def commands(hz):
    t = (np.arange(100 * hz) + 1) / hz

    def ramp(v):
        return np.clip(np.minimum(v, 20 - v), 0, 1)

    return 33 * (
        l.SINGLE[:, None] * ramp(t)[None, :, None]
        + np.roll(l.SINGLE, 3, axis=0)[:, None] * ramp(t - 20)[None, :, None]
    )


def simulate(st, u, hz, f=None):
    c = s.C if f is None else l.model(f)

    def frame(x, block):
        def tick(i, z):
            return k.advance(z, block[i], 1 / hz, c)[0]

        x = jax.lax.fori_loop(0, hz // 5, tick, x)
        orient, _, centers = k.kinematics(x[0], c)
        ratio = j.linalg.norm(centers[cf.LEFT] - centers[cf.RIGHT], axis=-1) / cf.MIN
        return x, (orient[-1], ratio.min())

    return jax.lax.scan(frame, st, u.reshape(500, hz // 5, 6))[1]


def finer_metric(folder, hz):
    start = time.perf_counter()
    state, goal, _ = tm.nominal()
    cmd = j.asarray(commands(hz))

    def one(x, p, u):
        def fun(b):
            return simulate(tm.lift(x, b), u, hz)[0]

        def column(v):
            q, dq = jax.jvp(fun, (p,), (v,))
            return q, tm.body(q, dq)

        a, b = jax.vmap(column)(j.eye(57))
        return a[0], b.transpose(1, 2, 0)

    fn = jax.jit(one)
    q, jac = [], []
    for i in range(12):
        idx = i // 6
        a, b = fn(
            jax.tree.map(lambda x: x[idx], state), goal[idx].reshape(57), cmd[i % 6]
        )
        q.append(np.asarray(a))
        jac.append(np.asarray(b))
        print(
            round(time.perf_counter() - start, 2),
            hz,
            i,
            np.linalg.svd(jac[-1], compute_uv=False).max(),
            flush=True,
        )
    jac = np.array(jac).reshape(2, 6, 500, 3, 57)
    during, after, metric = tm.metrics(jac)
    tt.save(
        folder / f"fine-{hz}.npz",
        jac=jac,
        target_q=np.array(q),
        metric=metric,
        during=during,
        after=after,
        hz=hz,
    )


# Preserve the original fitted plant for programming, including the four
# decisions, and vary only the metric and integration of the subsequent test.
KEEP = [
    "uniform",
    "task",
    "chain",
    "raw",
    "direct_tip",
    "direct_rest",
    "map_task",
    "shared_tip",
    "shared_task",
    "shared_rest",
]
NEW = ["fine", "fine_map", "fine_shared"]


def replan(root, labels, folder, seed, log):
    base = folder / f"control-{seed}.npz"
    with np.load(base) as z:
        goal, f, u = z["goal"], z["f"], z["u"]
        common_obs = z["observations"][0, : tt.N]
        initial = z["initial"]
        first = z["predictions"][0, : tt.N]
    which = np.arange(tt.N) % 2
    with np.load(folder / "fine-480.npz") as z:
        w = z["metric"][which]
        assert z["hz"] == 480
    maps = [tt.pt.regression(root, labels), tt.pooled(root, labels)]
    spec, _, _ = l.initial(seed=seed)
    st, r = l.start(spec, f, u, np.zeros(tt.N, bool))
    noise = np.random.default_rng(seed + 1).normal(size=(4, tt.N, 60, 3, 6)) * l.SIGMA
    obs = np.asarray(r["poses"]) + noise[0]
    np.testing.assert_allclose(common_obs, obs, atol=1e-9)
    np.testing.assert_allclose(initial, r["rest"], atol=1e-9)
    points = tt.pt.initialize(root, obs)
    plant = tt.ctrl.join(st, st, st)
    obs = tt.ctrl.repeat(obs, 3)
    ids, proposals, records = [], [], []
    for i in range(4):
        mu = points.mean(1)
        pred = (
            first if not i else np.asarray(tt.candidates(tt.ad.decode(mu), mu[:, 228:]))
        )
        estimates = [pred]
        for y, b in zip(np.split(obs[tt.N :], 2), maps):
            query = np.c_[tt.ctrl.features(y), np.ones(tt.N)]
            estimates.append((query @ b).reshape(tt.N, len(tt.A), 60)[:, :, :57])
        records.append(obs)
        proposals.append(np.vstack(estimates))
        scores = np.vstack([tt.scores(z - goal[:, None], w) for z in estimates])
        act = tt.A[scores.argmin(1)]
        ids.append(act)
        log("selected", i + 1)
        flat = points.reshape(-1, tt.pt.WIDTH)
        states = tt.ctrl.join(plant, tt.ad.decode(flat))
        factors = np.vstack((tt.ctrl.repeat(f, 3), flat[:, 228:]))
        forces = l.ACT[np.r_[act, np.repeat(act[: tt.N], tt.ad.M)]]
        nxt, row = l.play(states, factors, forces)
        plant = jax.tree.map(lambda x: x[: 3 * tt.N], nxt)
        if i < 3:
            obs = np.asarray(row["poses"][: 3 * tt.N]) + tt.ctrl.repeat(noise[i + 1], 3)
            ens = jax.tree.map(lambda x: x[3 * tt.N :], nxt)
            x = np.hstack([tt.ad.report_state(ens), flat[:, 228:]]).reshape(
                points.shape
            )
            y = tt.ctrl.features(np.asarray(row["poses"][3 * tt.N :])).reshape(
                tt.N, tt.ad.M, -1
            )
            points = tt.ad.analysis(x, y, tt.ctrl.features(obs[: tt.N]))
    ready, ref, pose = jax.device_get(tt.diag.settle(plant, tt.ctrl.repeat(f, 3)))
    tt.save(
        folder / f"refit-{seed}.npz",
        seed=seed,
        policies=NEW,
        ids=np.stack(ids),
        pred=np.stack(proposals),
        observations=np.stack(records),
        ref=ref,
        pose=pose,
        base=tt.digest(base),
        metric=tt.digest(folder / "fine-480.npz"),
        **{f"state{i}": z for i, z in enumerate(ready)},
    )
    log("saved", f"refit-{seed}.npz")


def reevaluate(folder, seed, hz, log):
    old = folder / f"control-{seed}.npz"
    new = folder / f"refit-{seed}.npz"
    with np.load(old) as a, np.load(new) as b:
        cut = np.concatenate(
            [np.arange(tt.N) + list(a["policies"]).index(name) * tt.N for name in KEEP]
        )
        assert list(b["policies"]) == NEW and b["base"].item() == tt.digest(old)
        state = tuple(
            np.concatenate((a[key][cut], b[key], a[key][-2:]))
            for key in ["state" + str(i) for i in range(8)]
        )
        f = np.vstack([tt.ctrl.repeat(a["f"], len(KEEP) + len(NEW)), np.ones((2, 5))])
    n = len(f) - 2
    indices = np.tile(np.arange(n + 2), 6)
    routes = np.repeat(np.arange(6), n + 2)
    data = commands(hz)

    # Slice route inputs within the loop to avoid replicating long command arrays.
    def rollout(x, factor, route, commands):
        c = l.model(factor)

        def frame(st, t):
            def tick(i, z):
                return k.advance(z, commands[route, t * (hz // 5) + i], 1 / hz, c)[0]

            st = jax.lax.fori_loop(0, hz // 5, tick, st)
            orient, _, centers = k.kinematics(st[0], c)
            ratio = (
                j.linalg.norm(centers[cf.LEFT] - centers[cf.RIGHT], axis=-1) / cf.MIN
            )
            return st, (orient[-1], ratio.min())

        _, (q, ratio) = jax.lax.scan(frame, x, j.arange(500))
        return q, ratio.min()

    batch = jax.jit(jax.vmap(rollout, in_axes=(0, 0, 0, None)))
    q, clear = jax.device_get(
        batch(tuple(x[indices] for x in state), f[indices], routes, data)
    )
    q = q.reshape(6, n + 2, 500, 4)
    loss = sp.angle2(q[:, :n], q[:, n + np.arange(n) % 2])
    angle = np.stack(
        (loss[:, :, :200].mean(-1), loss[:, :, 200:].mean(-1), loss[:, :, -1]), axis=-1
    )
    file = folder / f"recheck-{seed}-{hz}.npz"
    tt.save(
        file,
        angle=angle,
        clearance=clear.reshape(6, n + 2),
        targets=q[:, -2:],
        example=q[:, 0 : n : tt.N],
        seed=seed,
        hz=hz,
        policies=KEEP + NEW,
        base=tt.digest(old),
        extra=tt.digest(new),
    )
    log(
        "saved", file.name, np.sqrt(angle.reshape(6, -1, tt.N, 3).mean((0, 2))).round(5)
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("hz", type=int)
    ap.add_argument("--root", type=Path)
    ap.add_argument("--labels", type=Path)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--test-only", action="store_true")
    args = ap.parse_args()
    if args.seed is None:
        finer_metric(args.folder, args.hz)
    else:
        start = time.perf_counter()

        def log(*msg):
            print(round(time.perf_counter() - start, 2), *msg, flush=True)

        if not args.test_only:
            replan(args.root, args.labels, args.folder, args.seed, log)
        reevaluate(args.folder, args.seed, args.hz, log)
        log("done")
