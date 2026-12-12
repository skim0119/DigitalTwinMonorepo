"""Paired four-decision controls and a subyield negative control. Simulation only.

Run on the fixed 19-joint fit after loop.py train and control.py targets.
Every state sent to the planner is estimated. The true simulated cost is for
evaluation only. All policies receive the same noise draw at each observation.
"""

import argparse
import hashlib
from pathlib import Path
import time

import jax
import numpy as np

import adaptive as ad
import control as ctrl
import loop as l
import simulate as s

N = 48
ALLOWED = np.flatnonzero(l.ACT.sum(1) <= 33)
WIDTH = 233
SEED = 52361
TAU = np.array([1.0, 1.5, 2.0, 4.0, 8.0])


def tick(label, *args):
    print(round(time.perf_counter() - START, 2), label, *args, flush=True)


def store(path, **values):
    assert all(
        np.isfinite(x).all()
        for x in values.values()
        if np.asarray(x).dtype.kind in "df"
    )
    np.savez_compressed(
        path,
        **values,
        allowed=ALLOWED,
        fit_sha256=hashlib.sha256(s.CONFIG.read_bytes()).hexdigest(),
    )
    tick("saved", path.name)


def labels(root, out):
    """Replay exactly the archived training inputs and let a copy settle."""
    labels = []
    spec = s.experiments(777)[0][:768]
    for i in range(4):
        with np.load(root / f"tc-train{i}.npz") as z:
            f, u = z["f"], z["u"]
            if not i:
                st, r = l.start(spec, f, u, z["fixture"])
            else:
                st, r = l.play(st, f, u)
            for k in ("q", "rest", "poses", "z"):
                np.testing.assert_allclose(np.asarray(r[k]), z[k], atol=1.0e-9)
            if i:
                # This call leaves the state on the main training path intact.
                y = np.asarray(l.relax(st, f)["poses"][:, -1])
                labels.append(y)
            tick("training replay", i)
    store(out / "labels.npz", poses=np.stack(labels))


def regression(root, out):
    """Per-command affine predictor. Use only the 768 training preparations."""
    xs, us, ps = [], [], []
    for i in range(4):
        with np.load(root / f"tc-train{i}.npz") as z:
            xs.append(ctrl.features(z["poses"]))
            if i:
                us.append(z["u"])
                ps.append(l.vec(z["rest"]))
    x, u = np.vstack(xs[:-1]), np.vstack(us)
    with np.load(out / "labels.npz") as z:
        # Rotation of the last marker after a total of 240 s unloaded.
        t = np.hstack((np.vstack(ps), z["poses"][:, :, -1, 3:].reshape(-1, 3)))
    maps = []
    for action in l.ACT[ALLOWED]:
        mask = np.all(u == action, axis=1)
        a, b = x[mask], t[mask]
        assert len(a) >= 2
        mu = a.mean(0)
        v = a - mu
        w = v.T @ np.linalg.solve(
            v @ v.T + (len(v) - 1) * np.eye(len(v)), b - b.mean(0)
        )
        maps.append(np.vstack((w, b.mean(0) - mu @ w)))
    return np.hstack(maps)


def direct(y, maps, goal, tip):
    query = np.c_[ctrl.features(y), np.ones(len(y))]
    pred = (query @ maps).reshape(len(y), len(ALLOWED), 60)
    rest, angle = np.split(pred, [57], axis=-1)
    n = len(goal)
    a = ((rest[:n] - l.vec(goal)[:, None]) ** 2).sum(2)
    b = ((angle[n:] - tip[:, None]) ** 2).sum(2)
    return ALLOWED[np.vstack((a, b)).argmin(1)]


def initialize(root, observation):
    mean = np.hstack(
        (ad.report_state(ctrl.fit(root)(observation)), np.ones((len(observation), 5)))
    )
    return mean[:, None] + ad.directions(root)[None]


def forecast(points, ids):
    flat = points.reshape(-1, WIDTH)
    result, row = l.play(ad.decode(flat), flat[:, 228:], l.ACT[np.repeat(ids, ad.M)])
    x = np.hstack((ad.report_state(result), flat[:, 228:])).reshape(points.shape)
    y = ctrl.features(np.asarray(row["poses"])).reshape(len(ids), ad.M, -1)
    return x, y


def assimilate(points, ids, measurement, mode):
    x, y = forecast(points, ids)
    post = ad.analysis(x, y, ctrl.features(measurement))
    # Freeze only the coefficients in the state-only arm. Its physical state
    # is still corrected. Each arm keeps its own forecast and plant trajectory.
    if mode == "matched":
        n = len(ids) // 3
        post[n : 2 * n] = x[n : 2 * n]
        post[2 * n :, :, 228:] = x[2 * n :, :, 228:]
    return post


def plan(points, goal, deterministic=None):
    mu = points.mean(1)
    batch = ad.decode(mu)
    f = mu[:, 228:]
    if deterministic is not None:
        batch = ctrl.join(batch, deterministic)
        f = np.vstack((f, np.ones((len(goal), 5))))
    costs = np.asarray(l.choices(batch, f, ctrl.repeat(goal, len(f) // len(goal))))
    cost = np.degrees(np.sqrt(costs[:, ALLOWED] / 19))
    return ALLOWED[cost.argmin(1)], cost[:, 0] - cost.min(1)


def run_task(root, out, task, family):
    n = N
    spec, u, f = l.initial(seed=SEED)
    total = u.sum(1, keepdims=True)
    u *= (24 + (total - 24) * 9 / 16) / total
    st, row = l.start(spec, f, u, np.zeros(n, bool))
    u2 = np.zeros_like(u)
    if family == "cross":
        # Rotate by two route spacings. Retain the first pulse's material state.
        u2[:, l.ORDER] = np.roll(u[:, l.ORDER], 2, axis=1)
        st, row = l.play(st, f, u2)
    rng = np.random.default_rng(SEED + 1)
    maps = regression(root, out)
    which = np.zeros(n, int) if task == "home" else 1 + np.arange(n) % 2
    with np.load(root / "tc-targets.npz") as z:
        goal, target = z["rest"][which], z["poses"][which, -1, -1]
    policies = [
        "feedback",
        "forecast",
        "state_only",
        "propagate",
        "direct_rest",
        "direct_tip",
        "wait_replay",
    ]
    count = len(policies)
    plant = ctrl.join(*([st] * count))
    noise = rng.normal(size=(4, n, 60, 3, 6)) * l.SIGMA
    obs = np.asarray(row["poses"]) + noise[0]
    twin = ctrl.fit(root)(obs)
    points = ctrl.repeat(initialize(root, obs), 3)
    direct_obs = ctrl.repeat(obs, 2)
    records = dict(
        ids=[],
        gains=[],
        theta=[],
        pred=[],
        rotations=[],
        travel=[],
        rest=[ctrl.repeat(np.asarray(row["rest"]), count)],
    )
    tick(task, family, "initial", l.rms(row["rest"] - goal))
    for i in range(4):
        ids, gains = plan(points, goal, twin)
        if not i:
            np.testing.assert_array_equal(ids, ctrl.repeat(ids[:n], 4))
        replay = (
            20 + 3 * (np.arange(n) % 2)
            if task == "program" and i == 3
            else np.zeros(n, int)
        )
        act = np.r_[ids, direct(direct_obs, maps, goal, target[:, 3:]), replay]
        assert np.isin(act, ALLOWED).all()
        records["ids"].append(act)
        records["gains"].append(gains)
        records["theta"].append(points.mean(1)[:, 228:])
        records["pred"].append(points.mean(1)[:, 57:114])
        plant, r = l.play(plant, ctrl.repeat(f, count), l.ACT[act])
        records["rest"].append(np.asarray(r["rest"]))
        records["rotations"].append(np.asarray(r["poses"])[:, -1, -1])
        records["travel"].append(np.asarray(r["travel"]))
        tick(
            task,
            family,
            i + 1,
            [
                round(float(l.rms(v - goal)), 4)
                for v in np.split(records["rest"][-1], count)
            ],
        )
        if i < 3:
            measured = np.asarray(r["poses"]) + ctrl.repeat(noise[i + 1], count)
            direct_obs = measured[4 * n : 6 * n]
            points = assimilate(points, act[: 3 * n], measured[: 3 * n], "matched")
            twin, _ = l.play(twin, np.ones_like(f), l.ACT[ids[3 * n :]])
    end = jax.device_get(l.relax(plant, ctrl.repeat(f, count)))
    store(
        out / f"{family}-{task}.npz",
        policies=policies,
        goal=goal,
        tip_target=target,
        f=f,
        u=u,
        u2=u2,
        seed=SEED,
        final_rest=end["rest"],
        final_pose=end["poses"][:, -1],
        final_travel=end["travel"],
        **{k: np.stack(v) for k, v in records.items()},
    )


def stress(root, out, seed, delay):
    """Clean-start negative controls. Full constitutive law at every step."""
    n = N * len(TAU)
    spec = s.experiments(seed)[0][:N].copy()
    # All imposed amplitudes are below the smallest first bending threshold.
    spec[:, 1] = np.linspace(17, 22, N)
    f = np.ones((n, 5))
    f[:, 4] = np.repeat(TAU, N)
    st, row = l.start(
        ctrl.repeat(spec, len(TAU)), f, np.zeros((n, 6)), np.ones(n, bool)
    )
    # Check every trial rather than selecting a zero-set subset after the fact.
    assert np.max(np.abs(row["rest"])) < 1e-10
    assert np.max(np.abs(row["travel"])) < 1e-10
    if delay:
        for _ in range(delay):
            st, row = l.play(st, f, np.zeros((n, 6)))
            assert np.max(np.abs(row["travel"])) < 1e-10
            assert np.max(np.abs(row["rest"])) < 1e-10
    rng = np.random.default_rng(seed + 1)
    noise = ctrl.repeat(rng.normal(size=(N, 60, 3, 6)) * l.SIGMA, len(TAU))
    y0 = np.asarray(row["poses"])
    points = initialize(root, y0 + noise)
    plant = ctrl.join(st, st, st)
    active = np.ones(n, bool)
    records = dict(
        ids=[],
        gains=[],
        pred=[],
        tip=[],
        travel=[],
        rest=[ctrl.repeat(np.asarray(row["rest"]), 3)],
    )
    tick(
        "clean home",
        delay,
        "verified",
        n,
        "initial residual",
        np.max(np.abs(row["rest"])),
    )
    for i in range(4):
        ids, gain = plan(points, np.zeros((n, 19, 3)))
        active &= gain > 0.02
        act = np.r_[ids, ids * active, np.zeros(n, int)]
        records["ids"].append(act)
        records["gains"].append(gain)
        records["pred"].append(points.mean(1)[:, 57:114].reshape(n, 19, 3))
        plant, r = l.play(plant, ctrl.repeat(f, 3), l.ACT[act])
        records["rest"].append(np.asarray(r["rest"]))
        records["tip"].append(np.asarray(r["poses"])[:, -1, -1])
        records["travel"].append(np.asarray(r["travel"]))
        tick(
            "stress",
            i + 1,
            "active",
            active.reshape(-1, N).sum(1),
            "rest",
            [
                round(float(l.rms(v)), 5)
                for v in np.split(records["rest"][-1][:n], len(TAU))
            ],
        )
        if i < 3:
            noise = ctrl.repeat(rng.normal(size=(N, 60, 3, 6)) * l.SIGMA, len(TAU))
            # Only the unconstrained feedback branch needs propagation.
            # The gated branch always matches it up to permanent stopping.
            points = assimilate(points, ids, np.asarray(r["poses"])[:n] + noise, "full")
    end = jax.device_get(l.relax(plant, ctrl.repeat(f, 3)))
    assert np.max(np.abs(end["rest"][2 * n :])) < 1.0e-10
    store(
        out / f"clean-{seed}-{delay}.npz",
        spec=spec,
        seed=seed,
        delay=delay,
        policies=["feedback", "gate", "wait"],
        tau=TAU,
        initial_pose=y0,
        final_rest=end["rest"],
        final_pose=end["poses"][:, -1],
        final_travel=end["travel"],
        **{k: np.stack(v) for k, v in records.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "jobs", nargs="+", choices=["labels", "home", "program", "clean"]
    )
    parser.add_argument("--family", choices=["single", "cross"], default="single")
    parser.add_argument("--seed", type=int, default=52401)
    parser.add_argument("--delay", type=int, default=0)
    args = parser.parse_args()
    START = time.perf_counter()
    args.out.mkdir(exist_ok=True, parents=True)
    tick("devices", jax.devices())
    for job in args.jobs:
        if job == "labels":
            labels(args.root, args.out)
        elif job == "clean":
            stress(args.root, args.out, args.seed, args.delay)
        else:
            run_task(args.root, args.out, job, args.family)
