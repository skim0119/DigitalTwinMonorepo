"""At which deadlines does changing the plastic reference help in the early policy?"""

from pathlib import Path
import argparse
import jax
import numpy as np
import quick_scan as q


def replay(folder, shard):
    z = dict(np.load(folder / f"rep{shard}240.npz"))
    n = len(z["f"])
    seed = int(z["seed"])
    x, info = q.histories(seed, n, 240)
    for key in ("f", "rest", "clean"):
        np.testing.assert_allclose(info[key], z[key], rtol=1e-9, atol=1e-9)
    side = z["side"]
    idx = np.repeat(z["policies"] == "early75", len(side))
    plan = z["post"][idx]
    rng = np.random.default_rng(seed + 2000)
    rng.normal(size=z["clean"].shape)
    rng.normal(size=z["reread"][: 2 * n].shape)
    noise = rng.normal(size=(2 * n, (q.LEAD + q.LAPS) * q.HZ, 6)) * q.SIGMA

    # Same plan and history. A positive control, no new plastic flow,
    # then no commanded reverse force but preserve its elapsed time.
    def copies(a):
        return np.concatenate([a] * 3)

    def expand(a):
        return copies(np.repeat(a, 2, axis=0))

    x = jax.tree.map(expand, x)
    f = expand(z["f"])
    flow = np.repeat([1.0, 0.0, 1.0], 2 * n)
    cmd = copies(plan)
    w, b = q.commands(copies(side), cmd[:, 1], cmd[:, 3])
    b[4 * n :] = 0
    mid, _, rw = q.pulses(x, f, w, cmd[:, 0].astype(int), flow, 240, q.MID)
    end, _, rb = q.pulses(mid, f, b, cmd[:, 2].astype(int), flow, 240, 0)
    result = q.task(
        end,
        f,
        copies(side),
        copies(noise),
        240,
        servo=np.tile([0.13, 0.38, 0.0], (len(f), 1)),
    )
    metrics = q.metrics(result, copies(side))
    for key in metrics:
        np.testing.assert_allclose(
            metrics[key][: 2 * n], z[key][idx], atol=1e-7, rtol=1e-7
        )
    assert min(rw.min(), rb.min(), result["approach"].min()) > 1
    print("replay / no flow / no brake", metrics["ok"].reshape(3, -1).sum(1))
    q.save(
        folder / f"replay{shard}.npz",
        **metrics,
        plan=plan,
        ready=np.asarray(q.k.log(end[1])),
        elapsed=z["elapsed"][idx],
        seed=seed,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("shard", type=int)
    args = ap.parse_args()
    replay(args.folder, args.shard)
