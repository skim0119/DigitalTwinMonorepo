"""Recreate four illustrative runs and verify against the scored trials."""

import numpy as np
from work_speed import P, lib, weights, paths, resample
from random_field import generate, setup, models, run, seed, file, metrics, root

lib.period_record.argtypes = [P, P, P]
lib.period_record.restype = None

if __name__ == "__main__":
    layouts = generate() + generate(True)
    for i, key, t in [
        (20, "eight", 3),
        (8, "loop", 6),
        (19, "loop", 6),
        (45, "loop", 6),
    ]:
        xy, ref, target = setup(key, t)
        events = np.zeros((2400, 120), np.uint8)
        raw = np.empty((2400, 2))
        w = weights(paths[key])
        lib.period_record(w.ctypes.data, raw.ctypes.data, events.ctypes.data)
        np.testing.assert_array_equal(xy, resample(raw, len(xy)))
        balls = layouts[i]
        runs = []
        for name, row in zip(models, [0, 1, 17, 33, 49]):
            d, p, loads, s = run(xy, balls, name, ref, seed(i, 0), record=True)
            np.testing.assert_allclose(
                list(metrics(d, target).values()),
                np.load(file(i, key, t))[row],
                atol=1e-10,
            )
            np.testing.assert_allclose(p[1:, -1, :3], d[:, 6:9], atol=1e-10)
            runs.append((d, p[1:], loads, s))
        data, pose, loads, spikes = map(np.stack, zip(*runs))
        print(i, pose.min((0, 1, 2)), pose.max((0, 1, 2)), spikes.sum((1, 2)))
        np.savez(
            root / f"build/clip{i}.npz",
            events=events,
            balls=balls,
            target=target,
            pose=pose,
            loads=loads,
            spikes=spikes,
            force=data[:, :, 9],
            work=data[:, :, 11].cumsum(1),
        )
