"""Cross-check slack integration, timestep dependence and clear trials."""

import numpy as np
from work_speed import (
    lib,
    paths,
    params,
    run,
    command,
    metrics,
    resample,
    field,
    seeds,
    save,
)


def check(key):
    name, t = key
    xy = command(name, round(100 * t))
    rows = []
    for sub in (4, 8):
        free = run(xy, sub=sub)
        target = resample(run(command(name, 600), sub=sub)[600:, 6:9], len(xy))
        for mode in params:
            for seed in [-1] if mode == "passive" else seeds:
                d = run(xy, field, mode, free, seed, sub)
                z = metrics(d, target)
                if sub == 4:
                    clear = run(xy, mode=mode, reference=free, seed=seed)
                    z["false_release_mm"] = abs(clear[:, 18:] - free[:, 18:]).max()
                else:
                    z["false_release_mm"] = ""
                rows.append(
                    dict(
                        path=name,
                        seconds=t,
                        controller=mode,
                        seed=seed,
                        substeps=sub,
                        **z,
                    )
                )
    return rows


if __name__ == "__main__":
    from multiprocessing import get_context

    for a, b, m in [(-2, -1, 0), (1, 2, 3), (-1, 2, 4 / 3), (2, -1, 4 / 3), (0, 0, 0)]:
        assert np.isclose(lib.mean_load(a, b), m)
        assert np.isclose(
            lib.mean_load(a, b) * (b - a), max(0, b) ** 2 - max(0, a) ** 2
        )
    with get_context("spawn").Pool(3) as pool:
        groups = pool.map(
            check, [(p, t) for p in paths for t in (2.5, 3, 6, 6.5, 7, 8)], chunksize=1
        )
    save("work_checks.csv", sum(groups, []))
    # Resolve the near-threshold passive case independently of noisy feedback.
    for t in (6, 6.5, 7):
        xy = command("eight", round(t * 100))
        print(t, [(n, run(xy, field, sub=n)[:, 9].max()) for n in (4, 8, 16, 32)])
