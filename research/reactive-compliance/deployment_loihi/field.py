"""Six-sphere extension of the simulated LIF path trials."""

import csv
import numpy as np
from paths import paths, weights, trial, empty, root

# Mount coordinates and radius (mm). A and B are unchanged.
field = np.array(
    [
        [-50, -40, 220, 14],
        [55, 40, 220, 14],
        [-35, 37, 205, 12],
        [25, -27, 176, 11],
        [31, 24, 190, 16],
        [-14, -29, 165, 9],
    ],
    float,
)


def study(key, path):
    w = weights(path)
    a, b, e = trial(w, empty)
    passive, off, _, loads = trial(w, field, full=True)
    reverse = trial(w, field[::-1], full=True)[3]
    np.testing.assert_allclose(loads, reverse[:, ::-1], atol=1e-8)

    def metrics(mode, seed, r, n, forces):
        delta = np.linalg.norm(n[:, -1, :3] - b[:, -1, :3], axis=1)
        total = forces.sum(axis=1)
        np.testing.assert_allclose(
            total.reshape(600, 4).max(axis=1), r[:, 17], atol=1e-9
        )
        return dict(
            path=key,
            mode=mode,
            seed=seed,
            peak_N=total.max(),
            impulse_Ns=total.sum() / 400,
            simultaneous_s=((forces > 1e-8).sum(axis=1) >= 2).sum() / 400,
            end_mm=delta[-1],
            max_mm=delta.max(),
            final_load_N=r[-1, 17],
            **{
                f"peak_{letter}_N": value
                for letter, value in zip("ABCDEF", forces.max(axis=0))
            },
        )

    yield metrics("off", -1, passive, off, loads)
    for seed in range(32):
        active, on, events, forces = trial(w, field, a, seed, full=True)
        np.testing.assert_array_equal(e, events)
        yield metrics("on", seed, active, on, forces)
        if seed == 0:
            rows = np.stack([a, passive, active])
            np.savez_compressed(
                root / "build" / f"field_{key}.npz",
                shapes=np.stack([b, off, on]),
                center=field[:, :3],
                radii=field[:, 3],
                reference=b[:, -1, :3],
                force=rows[:, :, 17],
                loads=np.stack([np.zeros_like(forces), loads, forces])
                .reshape(3, 600, 4, 6)
                .max(2),
                payout=rows[:, :, 8],
                spikes=rows[1:, :, 9:15],
                movement=e,
            )


if __name__ == "__main__":
    for i, ball in enumerate(field):
        assert np.all(
            np.linalg.norm(field[:i, :3] - ball[:3], axis=1) > field[:i, 3] + ball[3]
        )
    results = [row for key, path in paths.items() for row in study(key, path)]
    with (root / "field_results.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    for key in paths:
        off, *active = [r for r in results if r["path"] == key]
        print(key, "passive, min/median/max active")
        for col in list(off)[3:]:
            print(
                col,
                round(off[col], 4),
                np.round(np.percentile([r[col] for r in active], [0, 50, 100]), 4),
            )
