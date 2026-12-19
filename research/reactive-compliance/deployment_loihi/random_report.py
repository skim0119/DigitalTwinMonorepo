"""Aggregate the paired field benchmark. Array order is layout, path, period, trial, metric."""

import numpy as np
from random_field import models, N, paths, periods, root, file, save, setup, metrics

CAP = 0.8
slices = [slice(0, 1)] + [slice(i, i + 16) for i in range(1, 65, 16)]


def envelope(a, rate=50):
    ok = (
        (a[..., 7] <= rate)
        & (a[..., 9] <= 20)
        & (a[..., 10] <= 15)
        & (a[..., 11] <= 40)
        & (a[..., 12] < 1e-8)
    )
    return np.where(ok, a[..., 0], np.inf)


def fastest(required, cap=CAP):
    return np.max((required <= cap) * (60 / np.array(periods))[:, None], axis=-2)


def main(grazing=False):
    prefix = "grazing" if grazing else "random"
    start, n = (N, 12) if grazing else (0, N)
    print(prefix)
    fields = list(metrics(*setup("loop", 6)[1:]))
    counts = np.bincount(
        np.loadtxt(
            root / f"{prefix}_layouts.csv",
            delimiter=",",
            skiprows=1,
            usecols=0,
            dtype=int,
        )
    )[start:]
    assert np.array_equal(np.sort(counts), np.repeat(np.arange(1, 13), n // 12))
    a = np.array(
        [
            [[np.load(file(i + start, key, t)) for t in periods] for key in paths]
            for i in range(n)
        ]
    )
    assert a.shape == (n, 2, 24, 65, 15) and np.isfinite(a).all()
    np.testing.assert_allclose(a[..., 2] - a[..., 3], a[..., 4], atol=1e-9)
    np.savez_compressed(
        root / f"{prefix}_trials.npz",
        layouts=np.arange(start, start + n),
        trials=a,
        metrics=fields,
        paths=list(paths),
        periods=periods,
        models=np.repeat(models, [1, 16, 16, 16, 16]),
        counts=counts,
    )

    def need(rate):
        limits = envelope(a, rate)
        return np.stack(
            [
                np.sort(limits[..., s])[..., 0 if j == 0 else 14]
                for j, s in enumerate(slices)
            ],
            axis=-1,
        )

    required = need(50)
    passes = np.stack(
        [(envelope(a[..., s, :]) <= CAP).sum(-1) for s in slices], axis=-1
    )
    assert np.array_equal(passes >= [1, 15, 15, 15, 15], required <= CAP)
    med = np.stack([np.median(a[..., s, :], axis=-2) for s in slices], axis=-2)
    rows = []
    cells = []
    speed = fastest(required)
    k = periods.index(6)
    work = med[:, :, k, :, 2]
    ok = required[:, :, k] <= CAP
    for i, p, j in np.ndindex(n, 2, 5):
        meta = dict(
            layout=i + start, count=counts[i], path=list(paths)[p], controller=models[j]
        )
        for t, sec in enumerate(periods):
            rows.append(
                dict(
                    **meta,
                    seconds=sec,
                    passed=passes[i, p, t, j],
                    tested=1 if j == 0 else 16,
                    required_N=required[i, p, t, j],
                    **dict(zip(fields, med[i, p, t, j])),
                )
            )
        cells.append(
            dict(
                **meta,
                sweeps_min=speed[i, p, j],
                pass_6s=int(ok[i, p, j]),
                work_6s_mJ=work[i, p, j],
                peak_6s_N=med[i, p, k, j, 0],
            )
        )
    save(prefix + "_summary.csv", rows)
    save(prefix + "_limits.csv", cells)
    caps = np.round(np.arange(0.2, 2.01, 0.1), 2)
    bycap = np.array([fastest(required, c).mean(0) for c in caps])
    np.savez(
        root / f"build/plot_{prefix}.npz",
        counts=counts,
        speed=speed,
        work=work,
        ok=ok,
        bycap=bycap,
        caps=caps,
        periods=periods,
        passes=passes,
        qualified=required <= CAP,
    )
    print(
        "path, model, work+, work-, net, RMS, pass6, feasible, mean speed, mean when feasible"
    )
    for p in [0, 1, slice(None)]:
        for j, m in enumerate(models):
            tab = med[:, p, k, j].reshape(-1, len(fields))
            v = speed[:, p, j].ravel()
            print(
                p,
                m,
                *np.round(tab[:, [2, 3, 4, 9]].mean(0), 2),
                ok[:, p, j].sum(),
                (v > 0).sum(),
                round(v.mean(), 3),
                round(v[v > 0].mean(), 3),
            )
    print("no contact", (med[:, :, k, 0, 0] < 1e-8).sum())
    print("paired 6s all qualify", ok.all(-1).sum(), work[ok.all(-1)].mean(0))
    print("all feasible", (speed > 0).all(-1).sum(), speed[(speed > 0).all(-1)].mean(0))
    print("no controller feasible", (~speed.any(-1)).sum())
    for j in range(1, 5):
        d = speed[:, :, j] - speed[:, :, 0]
        both = (speed[:, :, j] > 0) & (speed[:, :, 0] > 0)
        print(
            models[j],
            "wins ties losses",
            (d > 0).sum(),
            (d == 0).sum(),
            (d < 0).sum(),
            "both",
            both.sum(),
            speed[both][:, [0, j]].mean(0),
            "new",
            ((d > 0) & ~both).sum(),
            "lost",
            ((d < 0) & ~both).sum(),
        )
    for low in [1, 5, 9]:
        idx = (counts >= low) & (counts < low + 4)
        print(
            low,
            "speed",
            speed[idx].mean((0, 1)),
            "n",
            (speed[idx] > 0).sum((0, 1)),
            "work",
            work[idx].mean((0, 1)),
        )
    for cap in [0.6, 0.8, 1.0, 1.5, 2.0]:
        print(cap, fastest(required, cap).mean((0, 1)))
    print("unlimited rate", fastest(need(np.inf)).mean((0, 1)))
    print("fixed rate at 6", 10 * ok.mean((0, 1)))
    paired = ok[:, :, 0] & ok[:, :, 1]
    print("paired passive-shared at 6", paired.sum(), work[paired].mean(0))
    print("paired RMS and peak", med[:, :, k][paired].mean(0)[:, [9, 0]])
    print(
        "at 6s force-only",
        [((a[:, :, k, s, 0] <= CAP).mean(-1) >= 0.90).sum() for s in slices],
    )
    print("any speed ignoring force", np.isfinite(required).any(2).sum((0, 1)))
    if grazing:
        return
    # Paired stratified bootstrap. Keep all paths and controller comparisons together.
    idx = np.random.default_rng(713).choice(3, (10000, 12, 3))
    draws = np.argsort(counts)[(idx + 3 * np.arange(12)[:, None]).reshape(-1, N)]
    for name, x in [("work", work), ("speed", speed)]:
        avg = x.mean(1)
        diff = avg - avg[:, :1]
        print(
            name,
            "difference from passive",
            diff.mean(0),
            "95% interval",
            np.percentile(diff[draws].mean(1), [2.5, 97.5], axis=0),
        )
    print(
        "max per fixed period",
        ((required <= CAP).mean((0, 1)) * (60 / np.array(periods))[:, None]).max(0),
    )


if __name__ == "__main__":
    import sys

    main("--grazing" in sys.argv)
