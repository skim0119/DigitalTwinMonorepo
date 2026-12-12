"""Prospective test of small-benefit stopping, with equal-time fixed horizons."""

from pathlib import Path
import sys
import jax
import numpy as np
import loop as l
import control as ctrl
import adaptive as ad


def run(root, task):
    spec, u, f = l.initial(seed=52233)
    total = u.sum(1, keepdims=True)
    u *= (24 + (total - 24) * 9 / 16) / total
    n = l.N
    allowed = np.flatnonzero(l.ACT.sum(1) <= 33)
    margin = 0.02 if task == "home" else 0.01
    rng = np.random.default_rng(52234)
    state, row = l.start(spec, f, u, np.zeros(n, bool))

    def measure(r):
        y = np.asarray(r["poses"][:n])
        return y + rng.normal(size=y.shape) * l.SIGMA

    initial = ctrl.fit(root)(measure(row))
    mean = np.hstack([ad.report_state(initial), ctrl.NOM])
    points = mean[:, None] + ad.directions(root)[None]
    with np.load(root / "tc-targets.npz") as ref:
        goal = (
            ref["rest"][1 + np.arange(n) % 2]
            if task == "program"
            else np.zeros((n, 19, 3))
        )
    active = np.ones(n, bool)
    state, row = ctrl.join(*([state] * 4)), ctrl.join(*([row] * 4))
    data = []
    for i in range(l.H):
        # The policies coincide up to the first skipped action. After stopping,
        # all following commands for that policy are zero, regardless of observations.
        costs = np.asarray(l.choices(ad.decode(mean), mean[:, 228:], goal))
        scores = np.degrees(np.sqrt(costs[:, allowed] / 19))
        ids = allowed[scores.argmin(1)]
        gains = scores[:, 0] - scores.min(1)
        active = active & (gains > margin)
        acts = np.r_[ids, ids * active, ids * (i < 2), ids * (i < 3)]
        data.append(dict(**jax.device_get(row), ids=acts, gains=gains, cost=costs))
        if i < l.H - 1:
            flat = points.reshape(n * ad.M, -1)
            batch = ctrl.join(state, ad.decode(flat))
            forces = l.ACT[np.r_[acts, np.repeat(ids, ad.M)]]
            out, res = l.play(
                batch, np.vstack([ctrl.repeat(f, 4), flat[:, 228:]]), forces
            )
            state, row = jax.tree.map(lambda x: x[: 4 * n], (out, res))
            ens = jax.tree.map(lambda x: x[4 * n :], out)
            forecasts = ctrl.features(np.asarray(res["poses"][4 * n :])).reshape(
                n, ad.M, -1
            )
            predicted = np.hstack([ad.report_state(ens), flat[:, 228:]]).reshape(
                n, ad.M, -1
            )
            points = ad.analysis(predicted, forecasts, ctrl.features(measure(row)))
            mean = points.mean(1)
        else:
            state, row = l.play(state, ctrl.repeat(f, 4), l.ACT[acts])
        print(
            task,
            i,
            active.sum(),
            [float(l.rms(ctrl.part(row, t)["rest"] - goal)) for t in range(4)],
            flush=True,
        )
    end = jax.device_get(l.relax(state, ctrl.repeat(f, 4)))
    l.save(
        root / f"tc-{task}-stop.npz", data, row, end, goal=goal, u=u, f=f, margin=margin
    )


if __name__ == "__main__":
    run(Path(sys.argv[2]), sys.argv[1])
