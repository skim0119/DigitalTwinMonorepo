"""Tune on disjoint noise seeds. Evaluate hard spikes on both fixed scenes."""

import csv
from itertools import product
import numpy as np
from field import field
from paths import empty, paths, root, trial, weights


def metrics(result, free):
    r, n, events, loads, trace = result
    d = np.linalg.norm(n[:, -1, :3] - free[:, -1, :3], axis=1)
    p = trace[:, 18:]
    np.testing.assert_allclose(r[:, 17], loads.sum(1).reshape(600, 4).max(1), atol=1e-9)
    return dict(
        peak_N=r[:, 17].max(),
        impulse_Ns=loads.sum() / 400,
        max_tip_mm=d.max(),
        end_tip_mm=d[-1],
        peak_payout_mm=np.max(abs(p)),
        end_payout_mm=np.max(abs(p[-1])),
        travel_mm=abs(np.diff(p, axis=0)).sum(),
        sensory=int(trace[:, :6].sum()),
        simultaneous_s=((loads > 1e-8).sum(1) >= 2).sum() / 400,
        final_N=r[-1, 17],
        **{f"peak_{k}_N": v for k, v in zip("ABCDEF", loads.max(0))},
    )


def save(name, rows):
    with (root / name).open("w") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def setup(path):
    w = weights(path)
    ref, free, _ = trial(w, empty)
    off = trial(w, field, record=True)
    return w, ref, free, off


def tune(scenes):
    scores = []
    for gain, tau, lat in product(
        [2, 4, 6, 8, 10, 12],
        [0.035, 0.06, 0.09, 0.14, 0.22, 0.30, 0.38, 0.50],
        [0, 0.1, 0.2, 0.35, 0.5, 0.8],
    ):
        losses = []
        for w, ref, free, off in scenes.values():
            base = metrics(off, free)
            for seed in range(1000, 1004):
                m = metrics(
                    trial(w, field, ref, seed, local=(gain, tau, lat, 0), record=True),
                    free,
                )
                losses.append(
                    0.45 * m["peak_N"] / base["peak_N"]
                    + 0.35 * m["impulse_Ns"] / base["impulse_Ns"]
                    + 0.20 * m["max_tip_mm"] / base["max_tip_mm"]
                    + 0.01 * m["end_tip_mm"]
                    + 0.001 * m["travel_mm"]
                    + 0.05 * max(0, m["peak_payout_mm"] - 5)
                )
        scores.append(dict(gain=gain, tau=tau, lateral=lat, loss=np.mean(losses)))
    save("local_tuning.csv", scores)

    def best(enabled):
        x = min(
            (r for r in scores if bool(r["lateral"]) == enabled),
            key=lambda r: r["loss"],
        )
        return (x["gain"], x["tau"], x["lateral"], 0)

    return best(True), best(False)


def movie(key, free, results):
    rows, nodes, events, loads, trace = map(np.stack, zip(*results))
    np.testing.assert_array_equal(events[0], events[1])
    np.testing.assert_array_equal(events[1], events[2])
    np.savez_compressed(
        root / "build" / f"local_{key}.npz",
        shapes=nodes,
        center=field[:, :3],
        radii=field[:, 3],
        reference=free[:, -1, :3],
        force=rows[:, :, 17],
        loads=loads.reshape(3, 600, 4, 6).max(2),
        payout=abs(trace[:, :, 18:]).max(2),
        spikes=trace[1:, :, :6],
        movement=events[0],
        tendons=trace[:, :, 18:],
        ei=trace[2, :, 6:18],
    )


def main():
    scenes = {k: setup(p) for k, p in paths.items()}
    local, independent = tune(scenes)
    print("selected", local, independent, flush=True)
    variants = {
        "shared": None,
        "local": local,
        "no_lateral": (*local[:2], 0, 0),
        "retuned_independent": independent,
        "strong_inhibition": (*local[:2], 0.8, 0),
        "unsigned": (*local[:3], 1),
    }
    rows = []
    for key, (w, ref, free, off) in scenes.items():
        rows.append(dict(path=key, mode="off", seed=-1, **metrics(off, free)))
        for seed in range(32):
            results = {}
            for name, par in variants.items():
                result = trial(w, field, ref, seed, local=par, record=True)
                results[name] = result
                rows.append(
                    dict(path=key, mode=name, seed=seed, **metrics(result, free))
                )
            for name in ["shared", "local"]:
                result = trial(w, empty, ref, seed, local=variants[name], record=True)
                rows.append(
                    dict(
                        path=key,
                        mode="clear_" + name,
                        seed=seed,
                        **metrics(result, free),
                    )
                )
            if seed == 0:
                movie(key, free, [off, results["shared"], results["local"]])
        for name in ("off", *variants, "clear_shared", "clear_local"):
            batch = [r for r in rows if r["path"] == key and r["mode"] == name]
            print(
                key,
                name,
                np.round(
                    [np.median([r[c] for r in batch]) for c in list(rows[0])[3:12]], 4
                ),
            )
    save("local_results.csv", rows)


if __name__ == "__main__":
    main()
