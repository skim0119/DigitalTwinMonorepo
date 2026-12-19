"""Paired summaries. Bootstrap whole placements to retain within-site pairing."""

import numpy as np

data = np.genfromtxt(
    "trials.csv", delimiter=",", names=True, dtype=None, encoding="utf8"
)


def col(mode, key="impulse"):
    a = data[data["mode"] == mode]
    assert len(a) == 128 * 8
    return a[key].reshape(128, 8)


def stats():
    indices = np.random.default_rng(81).integers(0, 128, (10000, 128))
    y = col("learn")
    print("Learning means", y.mean(0))
    print(
        "strict",
        (np.diff(y, axis=1) < 0).all(1).sum(),
        "improved",
        sum(y[:, -1] < y[:, 0]),
    )
    print("transitions improving", (np.diff(y, axis=1) < 0).sum(0))
    for m in dict.fromkeys(data["mode"]):
        x = col(m)
        last = x[:, -1]
        print(
            m,
            *[
                round(v, 4)
                for v in [x[:, 0].mean(), last.mean(), np.median(last)]
                + [
                    col(m, k)[:, -1].mean()
                    for k in [
                        "peak",
                        "rmse_xy",
                        "mean_radius",
                        "turns",
                        "speed_variation",
                        "peak_tension",
                    ]
                ]
            ],
            "vs learn",
            sum(last > y[:, -1]),
        )
        if last.mean() > 0:
            ratio = 1 - y[:, -1][indices].mean(1) / last[indices].mean(1)
            print(
                "reduction %",
                round(100 * (1 - y[:, -1].mean() / last.mean()), 2),
                np.percentile(ratio, [2.5, 97.5]) * 100,
            )
    print(
        "min turns",
        col("learn", "turns").min(),
        "clear mod",
        col("clear", "max_modulation").max(),
    )
    print(
        "larger peak", sum(col("learn", "peak")[:, -1] > col("passive", "peak")[:, -1])
    )
    for mode in ["passive", "learn"]:
        print(mode, "example", col(mode)[0])


if __name__ == "__main__":
    stats()
