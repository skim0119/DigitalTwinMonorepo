"""Matched population and synapse ablations on fresh noisy placements."""

import numpy as np
from experiments import episode, placements, write, POPULATIONS
from study import metrics
from analysis import read, select, lower, bootstrap

variants = list(POPULATIONS)


def run(c):
    trace = np.zeros((600, 64))
    rows = []
    for m, z, ref, _ in episode(
        c, methods=["passive", "guard", *variants], trace=trace
    ):
        if m in variants:
            np.testing.assert_allclose(
                z[:, 77],
                (trace[:, :12].sum(1) - trace[:, 12:24].sum(1)) / 12,
                atol=1e-12,
            )
        rows.append(
            dict(
                c,
                method=m,
                stress="nominal",
                **metrics(z, ref),
                E=trace[:, :24].sum(),
                I=trace[:, 24:32].sum(),
            )
        )
    return rows


def summary():
    p = read("neural")
    b = select(p, "passive")
    a = select(p, "guard")
    for m in ["guard", *variants]:
        z = select(p, m)
        assert np.array_equal(z.id, b.id)
        h = lower(z.peak, b.peak)
        print(
            m,
            np.round(
                [
                    np.median(h),
                    np.median(lower(z.impulse, b.impulse)),
                    np.median(z.rms - b.rms),
                    np.median(-lower(z.tv, b.tv)),
                    sum(h < -1),
                    sum(z.passed),
                    np.median(z.E),
                    np.median(z.I),
                    np.median(z.active),
                    np.median(z.E + z.I),
                    sum(z.peak != a.peak),
                ],
                3,
            ),
        )
        if m not in ["ei", "guard"]:
            x = select(p, "ei")
            print(
                "vs full",
                sum(z.peak != x.peak),
                sum(z.I > 0),
                sum(abs(z.tv - x.tv) > 0.001),
            )
    print(
        "EI vs single paired difference in relief points",
        bootstrap(100 * (a.peak - select(p, "ei").peak) / b.peak),
    )


if __name__ == "__main__":
    cases = placements(72061, 1024)
    for c in cases:
        c["id"] += 30000
    write("neural", cases, run)
    summary()
