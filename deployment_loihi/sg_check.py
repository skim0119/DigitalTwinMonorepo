"""Additional validation constraint and fresh paired replication."""

import csv
import numpy as np
from surrogate import (
    trial,
    setup,
    paths,
    root,
    field,
    measure,
    names,
    initial,
    local,
    empty,
    save,
    gradient,
    execute,
)


def validation(scene, p):
    w, ref, free, _ = scene
    rows = [
        measure(trial(w, field, ref, i, training=p, extended=True), free)
        for i in range(3000, 3004)
    ]
    return np.mean(
        [[r[k] for k in ("travel_mm", "rms_mm", "loss")] for r in rows], axis=0
    )


def main():
    scenes = {k: setup(p) for k, p in paths.items()}
    with (root / "sg_training.csv").open() as f:
        history = sorted(csv.DictReader(f), key=lambda r: float(r["validation"]))
    baseline = np.stack([validation(s, initial) for s in scenes.values()])

    def params(row):
        return np.array([float(row[n]) for n in names])

    best = params(history[0])
    for row in history:
        p = params(row)
        val = np.stack([validation(s, p) for s in scenes.values()])
        np.testing.assert_allclose(
            val[:, 2].mean(), float(row["validation"]), atol=1e-8
        )
        if np.all(val[:, :2] < baseline[:, :2]):
            print("constrained", row, baseline, val, flush=True)
            break
    else:
        raise RuntimeError("No qualifying checkpoint")
    rows = []
    for key, scene in scenes.items():
        w, ref, free, _ = scene
        hard, anchor = execute(scene, 2000, initial)
        np.testing.assert_allclose(
            hard, execute(scene, 2000, initial, anchor)[0], atol=1e-10
        )
        g = gradient(scene, 2000, initial)[1]
        print(key, "gradient step check", g, gradient(scene, 2000, initial, 5e-6)[1])
        variants = dict(
            shared={},
            local=dict(local=local),
            six=dict(training=initial, direct=True),
            trained=dict(training=best),
            constrained=dict(training=p),
            constrained_direct=dict(training=p, direct=True),
        )
        for seed in range(5000, 5032):
            for mode, opt in variants.items():
                run = trial(w, field, ref, seed, extended=True, **opt)
                clear = trial(w, empty, ref, seed, extended=True, **opt)
                rows.append(
                    dict(
                        path=key,
                        mode=mode,
                        seed=seed,
                        clear_mm=abs(clear[4][:, 18:]).max(),
                        **measure(run, free),
                    )
                )
        for mode in variants:
            chunk = [r for r in rows if r["path"] == key and r["mode"] == mode]
            print(
                key,
                mode,
                np.round(
                    [np.median([r[k] for r in chunk]) for k in list(chunk[0])[4:11]], 4
                ),
            )
    save("sg_replication.csv", rows)


if __name__ == "__main__":
    main()
