"""Matched closed-loop programming tests on independent histories. Simulation only.

Usage: task_trials.py TRAINING_DIR LABEL_DIR OUTPUT_DIR SEED. The metric file
in OUTPUT_DIR depends only on the nominal targets and the future test motion.
"""

import argparse
import hashlib
from pathlib import Path
import time

import jax
import jax.numpy as j
import numpy as np

import adaptive as ad
import control as ctrl
import diagnostic as diag
import kernel as k
import loop as l
import panel_trials as pt
import simulate as s
import strong_probe as sp
from tendon import pulse

# The first four change only the state-feedback objective. The next two
# reset the state from the current release instead of propagating an ensemble.
PLANNERS = ["uniform", "task", "chain", "raw", "reset_uniform", "reset_task"]
MAPS = [
    "direct_tip",
    "direct_rest",
    "map_task",
    "map_chain",
    "shared_tip",
    "shared_rest",
    "shared_task",
    "shared_chain",
]
POLICIES = PLANNERS + MAPS
N = pt.N
A = pt.ALLOWED
E = 4


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def pooled(root, labels):
    """Shared slopes after centering within action, plus local ridge residuals.

    Both regression stages process all 60 labels columnwise. There is no
    information transfer between the tip and rest labels.
    """
    x, u, y = [], [], []
    for i in range(4):
        with np.load(root / f"tc-train{i}.npz") as z:
            if i < 3:
                x.append(ctrl.features(z["poses"]))
            if i:
                u.append(z["u"])
                y.append(l.vec(z["rest"]))
    x, u = np.vstack(x), np.vstack(u)
    with np.load(labels / "labels.npz") as z:
        y = np.hstack([np.vstack(y), z["poses"][:, :, -1, 3:].reshape(-1, 3)])
    groups = []
    for command in l.ACT[A]:
        ix = np.all(command == u, axis=1)
        a, b = x[ix], y[ix]
        groups.append((a.mean(0), b.mean(0), a - a.mean(0), b - b.mean(0)))
    xc, yc = [np.vstack([g[i] for g in groups]) for i in (2, 3)]
    w = np.linalg.solve(
        xc.T @ xc + (len(xc) - len(groups)) * np.eye(xc.shape[1]), xc.T @ yc
    )
    out = []
    for mu, v, a, b in groups:
        b1 = w + a.T @ np.linalg.solve(
            a @ a.T + (len(a) - 1) * np.eye(len(a)), b - a @ w
        )
        out.append(np.vstack((b1, v - mu @ b1)))
    return np.hstack(out)


def bounded(jac):
    """Nearest matrix in Frobenius norm with gain at most sqrt(19) per frame."""
    # For the ordered product, the 19 three-axis blocks have norm <= 1.
    # This is a regularizer, not a bound on sensitivities of a dynamic plant.
    from task_metric import metrics

    x = np.concatenate((jac[:, :, : sp.T], jac[:, :, -1:]), axis=2)
    u, sig, vt = np.linalg.svd(x, full_matrices=False)
    return metrics((u * np.minimum(sig, np.sqrt(19))[..., None, :]) @ vt)[-1]


def scores(errors, metric):
    """Inputs: samples x actions x coordinates and one PSD matrix per sample."""
    return ((errors @ metric) * errors).sum(2)


def map_scores(obs, maps, goal, tip, weight, chain):
    query = np.c_[ctrl.features(obs), np.ones(len(obs))]
    groups = np.split(query, len(MAPS))
    rows = []
    for i, h in enumerate(groups):
        out = (h @ maps[i // 4]).reshape(N, len(A), 60)
        e = out[:, :, :57] - goal[:, None]
        if i % 4 == 0:
            cost = ((out[:, :, 57:] - tip[:, None]) ** 2).sum(2)
        elif i % 4 == 1:
            cost = (e**2).sum(2)
        else:
            cost = scores(e, weight if i % 4 == 2 else chain)
        rows.append(cost)
    return np.vstack(rows)


@jax.jit
@jax.vmap
def candidates(st, f):
    c = l.model(f)

    def one(u):
        result, _, _ = pulse(st, c, u, l.WRITE, 5)
        return k.log(result[1]).reshape(57)

    return jax.vmap(one)(j.asarray(l.ACT[A]))


def plan(points, reset, goal, weight, chain, raw, first=False):
    mu = points.mean(1)
    st = ctrl.join(ad.decode(mu), reset)
    f = np.vstack([mu[:, 228:], np.ones((len(reset[0]), 5))])
    assert f.shape == (len(PLANNERS) * N, 5) and len(st[0]) == len(f)
    if first:
        for z in (*st, f):
            np.testing.assert_allclose(z, ctrl.repeat(z[:N], len(PLANNERS)), atol=1e-10)
        pred = ctrl.repeat(
            np.asarray(candidates(jax.tree.map(lambda z: z[:N], st), f[:N])),
            len(PLANNERS),
        )
    else:
        pred = np.asarray(candidates(st, f))
    rows = []
    for i, v in enumerate(np.split(pred, len(PLANNERS))):
        err = v - goal[:, None]
        rows.append(
            (err**2).sum(2)
            if i in [0, E]
            else scores(err, {2: chain, 3: raw}.get(i, weight))
        )
    return np.vstack(rows), pred


def save(file, **fields):
    for key, x in fields.items():
        if np.asarray(x).dtype.kind in "fd":
            assert np.isfinite(x).all(), key
    np.savez_compressed(file, **fields)


def run(root, labels, output, seed):
    start = time.perf_counter()

    def log(*msg):
        print(round(time.perf_counter() - start, 2), *msg, flush=True)

    log("devices", jax.devices(), "seed", seed)
    metric = output / "metric.npz"
    which = np.arange(N) % 2
    with np.load(metric) as z:
        assert digest(s.CONFIG) == z["fit_sha256"].item()
        raw = z["metric"][which]
        W = bounded(z["jac"])[which]
        C = z["chain"][which]
        C = C.transpose(0, 2, 1) @ C
        target_pose = z["pose"][which, -1]
        goal = l.vec(z["goal"][which])
    spec, u, f = l.initial(seed=seed)
    total = u.sum(1, keepdims=True)
    u *= (24 + (total - 24) * 9 / 16) / total
    state, row = l.start(spec, f, u, np.zeros(N, bool))
    noise = np.random.default_rng(seed + 1).normal(size=(4, N, 60, 3, 6)) * l.SIGMA
    obs = np.asarray(row["poses"]) + noise[0]
    pc, count = len(PLANNERS), len(POLICIES)
    initial = np.asarray(row["rest"])
    infer = ctrl.fit(root)
    points = ctrl.repeat(pt.initialize(root, obs), E)
    plant = ctrl.join(*([state] * count))
    obs = ctrl.repeat(obs, count)
    maps = (pt.regression(root, labels), pooled(root, labels))
    records = dict(
        ids=[], cost=[], rest=[], predictions=[], estimated=[], observations=[]
    )
    log("initialized", POLICIES)
    for slot in range(4):
        reset = infer(obs[E * N : pc * N])
        values, predictions = plan(points, reset, goal, W, C, raw, first=not slot)
        map_value = map_scores(obs[pc * N :], maps, goal, target_pose[:, 3:], W, C)
        value = np.vstack([values, map_value])
        ids = A[np.argmin(value, 1)]
        assert np.all(np.isin(ids, A)) and np.isfinite(value).all()
        if not slot:
            direct = pt.direct(
                ctrl.repeat(obs[:N], 2), maps[0], goal, target_pose[:, 3:]
            )
            np.testing.assert_array_equal(
                ids[pc * N : (pc + 2) * N], np.roll(direct, N)
            )
            for i in range(1, pc):
                np.testing.assert_allclose(
                    predictions[i * N : (i + 1) * N], predictions[:N], atol=1e-10
                )
        records["ids"].append(ids)
        records["cost"].append(value)
        records["predictions"].append(predictions)
        records["estimated"].append(points.mean(1))
        records["observations"].append(obs)
        log("slot", slot + 1, "selected", np.bincount(ids, minlength=49).sum())
        # Single batched solver for true plants and forecast ensemble members.
        flat = points.reshape(-1, pt.WIDTH)
        st = ctrl.join(plant, ad.decode(flat))
        forces = l.ACT[np.r_[ids, np.repeat(ids[: E * N], ad.M)]]
        state_all, r = l.play(
            st, np.vstack((ctrl.repeat(f, count), flat[:, 228:])), forces
        )
        plant = jax.tree.map(lambda t: t[: count * N], state_all)
        p = np.asarray(r["rest"][: count * N])
        records["rest"].append(p)
        log(
            "slot",
            slot + 1,
            "rest",
            np.round(
                [l.rms(q - goal.reshape(N, 19, 3)) for q in np.split(p, count)], 4
            ),
        )
        if slot < 3:
            obs = np.asarray(r["poses"][: count * N]) + ctrl.repeat(
                noise[slot + 1], count
            )
            forecast = jax.tree.map(lambda t: t[count * N :], state_all)
            x = np.hstack([ad.report_state(forecast), flat[:, 228:]]).reshape(
                points.shape
            )
            y = ctrl.features(np.asarray(r["poses"][count * N :])).reshape(
                E * N, ad.M, -1
            )
            points = ad.analysis(x, y, ctrl.features(obs[: E * N]))
    target, _ = l.play(
        jax.vmap(lambda _: s.blank())(j.arange(2)), np.ones((2, 5)), l.ACT[[20, 23]]
    )
    f_all = np.vstack((ctrl.repeat(f, count), np.ones((2, 5))))
    ready, ref, pose = jax.device_get(diag.settle(ctrl.join(plant, target), f_all))
    np.testing.assert_allclose(ref[-2:][which].reshape(N, 57), goal, atol=1e-10)
    np.testing.assert_allclose(pose[-2:][which, -1], target_pose, atol=1e-8)
    fields = dict(
        policies=POLICIES,
        goal=goal,
        target_pose=target_pose,
        f=f,
        u=u,
        initial=initial,
        seed=seed,
        allowed=A,
        metric_sha256=digest(metric),
        fit_sha256=digest(s.CONFIG),
        final_rest=ref,
        final_pose=pose,
        **{f"state{i}": v for i, v in enumerate(ready)},
        **{key: np.stack(v) for key, v in records.items()},
    )
    file = output / f"control-{seed}.npz"
    save(file, **fields)
    log("saved", file.name)
    evaluate(file, output, log)


def evaluate(file, output, log):
    with np.load(file) as z:
        seed = int(z["seed"])
        assert list(z["policies"]) == POLICIES
        state = tuple(z[f"state{i}"] for i in range(8))
        n = len(POLICIES) * N
        f = np.vstack([ctrl.repeat(z["f"], len(POLICIES)), np.ones((2, 5))])
    route = np.repeat(np.arange(6), n + 2)
    ids = np.tile(np.arange(n + 2), 6)
    goals = n + np.arange(n) % 2
    for amp in (33, 21):
        out = jax.device_get(
            sp.batch(
                jax.tree.map(lambda x: x[ids], state),
                f[ids],
                np.zeros(len(ids)),
                route,
                sp.command(amp),
            )
        )
        raw = {k: v.reshape(6, n + 2, *v.shape[1:]) for k, v in out.items()}
        q = raw["q"]
        relative = sp.relative(raw["initial"][:, :, None], q)
        fields = {}
        for name, rotation in [("angle", q), ("relative", relative)]:
            diff = sp.angle2(rotation[:, :n], rotation[:, goals])
            fields[name] = np.stack(
                [diff[:, :, :200].mean(2), diff[:, :, 200:].mean(2), diff[:, :, -1]],
                axis=2,
            )
            fields[name + "_curve"] = diff.reshape(6, len(POLICIES), N, -1).mean((0, 2))
        fields["initial"] = sp.angle2(raw["initial"][:, :n], raw["initial"][:, goals])
        fields["rest"] = np.sum(
            np.degrees(raw["final"][:, :n] - raw["final"][:, goals]) ** 2, axis=-1
        ).mean(-1)
        fields["example"] = q[:, np.r_[np.arange(len(POLICIES)) * N, n, n + 1]]
        dest = output / f"test-{seed}-{amp}.npz"
        save(
            dest,
            **fields,
            seed=seed,
            peak_n=amp,
            policies=POLICIES,
            source_sha256=digest(file),
            peak=raw["peak"],
            travel=raw["bend"],
            clearance=raw["clearance"],
            goals=goals,
        )
        log(
            "saved",
            dest.name,
            np.sqrt(fields["angle"].reshape(6, len(POLICIES), N, 3).mean((0, 2))).round(
                5
            ),
        )
    log("done")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["root", "labels", "out"]:
        parser.add_argument(key, type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("--evaluate", action="store_true")
    a = parser.parse_args()
    if a.evaluate:
        evaluate(a.out / f"control-{a.seed}.npz", a.out, print)
    else:
        run(a.root, a.labels, a.out, a.seed)
