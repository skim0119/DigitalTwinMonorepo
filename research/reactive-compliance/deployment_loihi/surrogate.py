"""Closed-loop hard-forward, surrogate-gradient tuning and paired evaluation."""

import numpy as np
from local_study import setup, paths, field, trial, save, empty, root

initial = np.array([6.0, 0.22, 0.1, 1.1, 0.16])
scale = np.array([2, 0.09, 0.3, 0.2, 0.05])
lower = np.array([0.5, 0.035, 0, 0.6, 0.09])
upper = np.array([10, 0.48, 1, 1.65, 0.32])
names = ["gain", "tau", "lateral", "excitation", "threshold"]
local = (6, 0.22, 0.1, 0)


def measure(run, free):
    r, n, _, f, h, _, cmd = run
    delta = np.linalg.norm(n[:, -1, :3] - free[:, -1, :3], axis=1)
    travel = abs(np.diff(cmd, axis=0)).sum()
    extra = abs(np.diff(h[:, 18:], axis=0)).sum()
    rms = np.sqrt(np.mean(delta**2))
    peak = r[:, 17].max()
    impulse = f.sum() / 400
    # Fixed engineering scales shared by both paths. No test normalization.
    cost = (
        0.25 * peak
        + 0.25 * impulse
        + 0.2 * rms / 15
        + 0.1 * delta[-1] / 5
        + 0.10 * travel / 350
        + 0.10 * extra / 80
    )
    return dict(
        loss=cost,
        peak_N=peak,
        impulse_Ns=impulse,
        rms_mm=rms,
        travel_mm=travel,
        correction_mm=extra,
        end_mm=delta[-1],
        max_mm=delta.max(),
        final_N=r[-1, 17],
        max_release_mm=abs(h[:, 18:]).max(),
        sensory=h[:, :6].sum(),
    )


def execute(scene, seed, par, anchor=None):
    w, ref, free, _ = scene
    res = trial(w, field, ref, seed, training=par, probe=anchor, extended=True)
    return measure(res, free)["loss"], res[5]


def gradient(scene, seed, p, step=1e-5):
    loss, anchor = execute(scene, seed, p)
    # Central directional derivatives of the anchored surrogate rollout
    # include membrane recurrence, the 20 ms delay, and contact dynamics.
    grad = []
    for direction in np.diag(scale):
        a, b = [
            execute(scene, seed, p + sign * step * direction, anchor)[0]
            for sign in (1, -1)
        ]
        grad.append((a - b) / (2 * step))
    return loss, np.array(grad)


def optimize(args):
    scenes, start, p = args
    m = v = 0
    history = []
    for epoch in range(61):
        seed = 2000 + epoch % 16
        batch = [gradient(scene, seed, p) for scene in scenes.values()]
        g = np.mean([r[1] for r in batch], axis=0)
        assert np.isfinite(g).all()
        validation = np.mean(
            [
                execute(scene, s, p)[0]
                for scene in scenes.values()
                for s in range(3000, 3004)
            ]
        )
        history.append(
            dict(
                start=start,
                epoch=epoch,
                train=np.mean([r[0] for r in batch]),
                validation=validation,
                **dict(zip(names, p)),
                **dict(zip(["grad_" + n for n in names], g)),
            )
        )
        if epoch % 10 == 0:
            print(epoch, round(validation, 5), p, flush=True)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        update = (m / (1 - 0.9 ** (epoch + 1))) / (
            np.sqrt(v / (1 - 0.999 ** (epoch + 1))) + 1e-8
        )
        p = np.clip(p - 0.09 * scale * update, lower, upper)
    return history


def train(scenes):
    from multiprocessing import get_context

    starts = [
        initial,
        np.array([2.0, 0.13, 0.3, 1.05, 0.18]),
        np.array([4.0, 0.32, 0.4, 1.18, 0.20]),
    ]
    with get_context("spawn").Pool(3) as pool:
        groups = pool.map(optimize, [(scenes, i, p) for i, p in enumerate(starts)])
    history = sum(groups, [])
    save("sg_training.csv", history)
    best = min(history, key=lambda r: r["validation"])
    print("selected", best, flush=True)
    return np.array([best[n] for n in names])


def movie(key, free, runs):
    rows, nodes, events, loads, h, _, _ = map(np.stack, zip(*runs))
    assert (events == events[0]).all()
    np.savez_compressed(
        root / "build" / f"sg_{key}.npz",
        shapes=nodes,
        center=field[:, :3],
        radii=field[:, 3],
        reference=free[:, -1, :3],
        force=rows[:, :, 17],
        loads=loads.reshape(4, 600, 4, 6).max(2),
        payout=abs(h[:, :, 18:]).max(2),
        spikes=h[:, :, :6],
        movement=events[0],
        tendons=h[:, :, 18:],
        ei=h[:, :, 6:18],
        commands=np.stack([run[6] for run in runs]),
    )


def evaluate(scenes, p):
    variants = {
        "shared": {},
        "local": dict(local=local),
        "six": dict(training=initial, direct=True),
        "trained": dict(training=p),
        "trained_direct": dict(training=p, direct=True),
        "trained_no_inhibition": dict(training=p * [1, 1, 0, 1, 1]),
    }
    rows = []
    for key, (w, ref, free, _) in scenes.items():
        for seed in range(4000, 4032):
            batch = []
            for mode, options in variants.items():
                run = trial(w, field, ref, seed, extended=True, **options)
                assert np.isin(run[4][:, :18], [0, 1]).all()
                batch.append(run)
                rows.append(dict(path=key, mode=mode, seed=seed, **measure(run, free)))
                clear = trial(w, empty, ref, seed, extended=True, **options)
                rows.append(
                    dict(
                        path=key,
                        mode="clear_" + mode,
                        seed=seed,
                        **measure(clear, free),
                    )
                )
            np.testing.assert_array_equal(batch[1][6], batch[2][6])
            if seed == 4000:
                hard = trial(w, field, ref, seed, training=initial, extended=True)
                np.testing.assert_array_equal(hard[6], batch[1][6])
                movie(key, free, batch[:4])
        for mode in variants:
            subset = [r for r in rows if r["path"] == key and r["mode"] == mode]
            print(
                key,
                mode,
                np.round(
                    [np.median([r[k] for r in subset]) for k in list(subset[0])[3:]], 4
                ),
            )
    save("sg_results.csv", rows)


if __name__ == "__main__":
    scenes = {k: setup(p) for k, p in paths.items()}
    evaluate(scenes, train(scenes))
