"""Closed-loop checks for the smooth reflex, contact model and saved cohorts."""

import numpy as np
from analysis import read, select, bootstrap, lower
from primary import MAIN, REFERENCE, SHAPES, obstacle, score, compound_cases
from experiments import episode
from study import sim


def replay(c, shape):
    balls = obstacle(c, shape)
    samples = np.empty((2400, 2))
    trace = np.empty((600, 64))

    def call(world):
        return next(
            episode(
                c,
                methods=["ei"],
                spiking=True,
                overrides=REFERENCE,
                balls=world,
                samples=samples,
                trace=trace,
            )
        )[1]

    z = call(None if shape == "sphere" else balls)
    f, y = samples.T.copy()
    np.testing.assert_allclose(z[:, 73], f.reshape(600, 4).max(axis=1))
    np.testing.assert_allclose(z[:, 74], f.reshape(600, 4).sum(axis=1) / 400)
    np.testing.assert_array_equal(z[:, 75], y[3::4])
    assert np.max(abs(np.diff(y))) <= 0.15 + 1e-12
    event = (trace[:, :12].sum(axis=1) - trace[:, 12:24].sum(axis=1)) / 12
    np.testing.assert_allclose(z[:, 77], event, atol=1e-12)
    target = mid = release = 0.0
    alpha = 1 - np.exp(-0.0025 / 0.05)
    predicted = []
    for e in event:
        target = np.clip(np.exp(-0.01 / 0.38) * target + 1.8 * e, -12, 12)
        for _ in range(4):
            mid += alpha * (target - mid)
            release += np.clip(alpha * (mid - release), -0.15, 0.15)
            predicted.append(release)
    np.testing.assert_allclose(y, predicted, atol=1e-11, rtol=0)
    # Tied closest links can differ. Compare physical loads and motion.
    alt = call(balls[::-1])
    np.testing.assert_allclose(alt[:, 6:69], z[:, 6:69], atol=1e-7, rtol=0)
    np.testing.assert_allclose(f, samples[:, 0], atol=1e-7, rtol=0)
    print(shape, "maximum load discrepancy (N)", max(abs(f - samples[:, 0])))


def verify():
    for shape in ("sphere", *SHAPES):
        replay(dict(id=0, s=0.78, R=15.0, phase=0.0, f=0.0), shape)
    for kw in [
        dict(samples=np.empty((600, 2))),
        dict(motor_tau=-1.0),
        dict(R=1, balls=[[0, 0, 0, -1]]),
        dict(R=1, balls=[[0, 0, 0, 1]], mu=0.4),
    ]:
        try:
            sim(**kw)
        except ValueError:
            continue
        raise AssertionError(kw)
    for name, n in [
        ("motor_fit", 128 * 92),
        ("motor_dev", 128 * 11),
        ("motor_test", 1024 * 11),
        ("motor_ablation", 1024 * 14),
        ("motor_noise", 256 * 11 * 8),
        ("motor_stress", 128 * 7 * 3),
        ("motor_holdout", 256 * 2 * 7),
        ("shapes", 128 * 4 * 7),
        ("motor_grid", 1186 * 2),
    ]:
        d = read(name)
        assert len(d) == n, name
        if name == "motor_fit":
            continue
        for key in np.unique(d.stress):
            b = select(d, "passive", key)
            for m in np.unique(d.method):
                a = select(d, m, key)
                for field in ("id", "s", "R", "f", "phase", "contact", "passive_peak"):
                    np.testing.assert_array_equal(a[field], b[field])
                assert all(
                    np.isfinite(a[field]).all()
                    for field in ("peak", "impulse", "variation", "rms", "work")
                )
        if name in ("motor_test", "motor_holdout"):
            for key in np.unique(d.stress):
                a = select(d, "ei", key)
                b = select(d, "passive", key)
                old = select(d, "original", key)
                print(
                    key,
                    "peak relief, Q reduction, binned reduction, tracking cost",
                    bootstrap(lower(a.peak, b.peak)),
                    bootstrap(lower(a.variation, old.variation)),
                    bootstrap(lower(a.binvar, old.binvar)),
                    bootstrap(a.rms - old.rms),
                )
        if name == "shapes":
            cases = compound_cases()
            for shape in ("sphere", *SHAPES):
                a = select(d, "ei", shape)
                np.testing.assert_array_equal(a.id, [c["id"] for c in cases])
                for i in [0, 64, 127]:
                    row = score(cases[i], {"ei": MAIN}, shape=shape)[1]
                    np.testing.assert_allclose(
                        [row[k] for k in ("peak", "variation", "passed")],
                        [a.peak[i], a.variation[i], a.passed[i]],
                        rtol=1e-8,
                    )
    print("Primary checks passed")


if __name__ == "__main__":
    verify()
