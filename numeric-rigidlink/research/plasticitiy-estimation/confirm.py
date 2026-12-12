"""Fresh paired controller evaluation. State update choices frozen before this draw."""

from pathlib import Path
import sys
import time
import jax
import numpy as np
import loop as l
import control as ctrl
import adaptive as ad


def run(root, task):
    spec, u, f = l.initial(seed=52097)
    n = l.N
    rng = np.random.default_rng(52098)
    state, row = l.start(spec, f, u, np.zeros(n, bool))

    def measure(out):
        y = np.asarray(out["poses"][:n])
        return y + rng.normal(size=y.shape) * l.SIGMA

    twin = ctrl.fit(root)(measure(row))
    mean = np.hstack((ad.report_state(twin), ctrl.NOM))
    points = mean[:, None] + ad.directions(root)[None]
    with np.load(root / "tc-targets.npz") as ref:
        goal = (
            ref["rest"][1 + np.arange(n) % 2]
            if task == "program"
            else np.zeros((n, 19, 3))
        )
    # Four physical replicas per history: ensemble, propagation only,
    # single initial decision, and passive release or a virgin target pulse.
    state, row = ctrl.join(*([state] * 4)), ctrl.join(*([row] * 4))
    data = []
    for i in range(l.H):
        tic = time.time()
        plans = ctrl.join(ad.decode(mean), twin)
        cost = np.array(
            l.choices(plans, np.vstack([mean[:, 228:], ctrl.NOM]), ctrl.repeat(goal, 2))
        )
        ids = cost.argmin(1)
        if i == 0:
            np.testing.assert_array_equal(ids[:n], ids[n:])
        once = ids[:n] if i == 0 else np.zeros(n, int)
        direct = (
            20 + 3 * (np.arange(n) % 2)
            if task == "program" and i == l.H - 1
            else np.zeros(n, int)
        )
        acts = np.r_[ids, once, direct]
        data.append(
            dict(
                **jax.device_get(row),
                ids=acts,
                theta=mean[:, 228:],
                cost=cost,
                pred=ad.report_state(plans)[:, 57:114].reshape(-1, 19, 3),
            )
        )
        if i < l.H - 1:
            flat = points.reshape(n * ad.M, -1)
            batch = ctrl.join(state, twin, ad.decode(flat))
            forces = l.ACT[np.r_[acts, ids[n:], np.repeat(ids[:n], ad.M)]]
            out, res = l.play(
                batch, np.vstack([ctrl.repeat(f, 4), ctrl.NOM, flat[:, 228:]]), forces
            )
            state, row = jax.tree.map(lambda x: x[: 4 * n], (out, res))
            twin = ctrl.part(out, 4)
            ens = jax.tree.map(lambda x: x[5 * n :], out)
            forecasts = ctrl.features(np.asarray(res["poses"][5 * n :])).reshape(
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
            [float(l.rms(ctrl.part(row, t)["rest"] - goal)) for t in range(4)],
            round(time.time() - tic, 1),
            flush=True,
        )
    end = jax.device_get(l.relax(state, ctrl.repeat(f, 4)))
    l.save(root / f"tc-{task}-confirm.npz", data, row, end, goal=goal, f=f, u=u)


if __name__ == "__main__":
    run(Path(sys.argv[2]), sys.argv[1])
