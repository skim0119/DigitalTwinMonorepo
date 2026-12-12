"""Diagnose the cost of distal activation, and test refined marker feedback."""

from pathlib import Path
import sys

import numpy as np
import jax
import authority as ar
import adaptive as ad
import control as ctrl
import kernel as k
import loop as l
import simulate as s


def select(st, f):
    opts = np.tile(ar.BASIC, (len(f), 1, 1))
    cost = np.asarray(ar.candidates(st, f, opts)[0])
    more = ar.neighborhood(cost)
    morecost = np.asarray(ar.candidates(st, f, more)[0])
    ids = np.c_[cost, morecost].argmin(1)
    return np.concatenate([opts, more], axis=1)[np.arange(len(f)), ids]


@jax.jit
@jax.vmap
def first(st, force):
    nxt, _, _ = l.pulse(st, s.C, force, 60, 60)
    return nxt


def rescue(root):
    st, f, init = ar.cohort(root, "fixture")
    with np.load(root / "tc-limit-hold.npz") as d:
        ids = np.flatnonzero(d["travel"][:, 1, -1] > 1.0e-14)
        forces = d["forces"][ids]
        target = d["rest"][ids, 1]
        ratio = d["ratio"][ids, 1]
    n = len(ids)
    # Two copies: long pull or matched idle, then identical controller budgets.
    rows = np.tile(ids // 6, 2)
    state = first(
        jax.tree.map(lambda x: x[rows], st), np.vstack([forces, np.zeros_like(forces)])
    )
    start = np.asarray(k.log(state[1]))
    np.testing.assert_allclose(start[:n], target, atol=1.0e-9)
    plans = []
    trace = []
    for i in range(8):
        u = select(state, f[rows])
        state, out = ar.execute(state, f[rows], u)
        trace.append(jax.device_get(out))
        plans.append(u)
        print(
            "rescue",
            i + 1,
            [float(l.rms(z)) for z in np.split(trace[-1]["rest"], 2)],
            flush=True,
        )
    end = jax.device_get(l.relax(state, f[rows]))
    np.savez_compressed(
        root / "tc-limit-rescue.npz",
        idx=ids,
        forces=forces,
        ratio0=ratio,
        init=init[rows],
        start=start,
        plans=plans,
        **{key: np.stack([r[key] for r in trace]) for key in trace[0]},
        **{"end_" + key: v for key, v in end.items()},
    )


def feedback(root):
    spec, u, f = l.initial(seed=52103)
    total = u.sum(1, keepdims=True)
    u *= (24 + (total - 24) * 9 / 16) / total
    n = l.N
    state, row = l.start(spec, f, u, np.zeros(n, bool))
    rng = np.random.default_rng(52104)

    def obs(r):
        q = np.asarray(r["poses"])
        return q + rng.normal(size=q.shape) * l.SIGMA

    mean = np.hstack([ad.report_state(ctrl.fit(root)(obs(row))), ctrl.NOM])
    points = mean[:, None] + ad.directions(root)[None]
    with np.load(root / "tc-home-capped.npz") as ref:
        np.testing.assert_allclose(
            ref["pred"][0, :n], mean[:, 57:114].reshape(n, 19, 3), atol=1e-10
        )
    records = []
    for step in range(4):
        planned = select(ad.decode(mean), mean[:, 228:])
        records.append(
            dict(
                **jax.device_get(row),
                forces=planned,
                pred=mean[:, 57:114].reshape(n, 19, 3),
            )
        )
        if step < 3:
            flat = points.reshape(n * ad.M, -1)
            batch = ctrl.join(state, ad.decode(flat))
            out, res = l.play(
                batch,
                np.vstack([f, flat[:, 228:]]),
                np.vstack([planned, np.repeat(planned, ad.M, axis=0)]),
            )
            state, row = jax.tree.map(lambda v: v[:n], (out, res))
            ens = jax.tree.map(lambda v: v[n:], out)
            forecasts = ctrl.features(np.asarray(res["poses"][n:])).reshape(n, ad.M, -1)
            pred = np.hstack([ad.report_state(ens), flat[:, 228:]]).reshape(n, ad.M, -1)
            points = ad.analysis(pred, forecasts, ctrl.features(obs(row)))
            mean = points.mean(1)
        else:
            state, row = l.play(state, f, planned)
        print("feedback", step + 1, float(l.rms(row["rest"])), flush=True)
    last = jax.device_get(l.relax(state, f))
    l.save(root / "tc-limit-feedback.npz", records, row, last, u=u, f=f)


if __name__ == "__main__":
    {"feedback": feedback, "rescue": rescue}[sys.argv[1]](Path(sys.argv[2]))
