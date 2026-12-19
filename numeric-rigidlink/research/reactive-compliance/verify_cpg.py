"""Compare the autonomous rate network against the analytic clock."""

import numpy as np
from experiments import episode
from compare import cases
from study import sim


def check():
    worst = np.zeros(3)
    for period, sub in [(4, 4), (6, 4), (8, 4), (6, 16)]:
        for phase in [0.0, 0.91, 3.19]:
            args = dict(period=period, sub=sub, phase=phase)
            rates = np.empty((int(100 * period), 8))
            free = sim(**args, rhythm=rates)
            clock = sim(**args, recurrent=False)
            np.testing.assert_allclose(free[:, :69], clock[:, :69], atol=1e-8, rtol=0)
            phi = phase + 2 * np.pi * (
                (np.arange(len(rates)) + 1 - 1 / sub) / len(rates) - 0.5
            )
            np.testing.assert_allclose(
                rates[:, 2:],
                np.cos(phi[:, None] - np.arange(6) * np.pi / 3),
                atol=1e-11,
                rtol=0,
            )
            np.testing.assert_allclose(
                np.linalg.norm(rates[:, :2], axis=1), 1, atol=1e-11, rtol=0
            )
    for case in cases():
        results = []
        for use in [False, True]:
            signals = np.empty((600, 8))
            trace = np.empty((600, 64))
            _, z, ref, _ = next(
                episode(
                    case,
                    methods=["ei"],
                    trace=trace,
                    rhythm=signals,
                    disturbance=dict(recurrent=use),
                )
            )
            results.append((z, trace, signals))
        (a, x, u), (b, y, v) = results
        np.testing.assert_array_equal(x[:, :32], y[:, :32])
        worst = np.maximum(
            worst,
            [
                abs(u - v).max(),
                np.linalg.norm(a[:, 66:69] - b[:, 66:69], axis=1).max(),
                abs(a[:, 73].max() - b[:, 73].max()),
            ],
        )
    print("1024 paired E-I trials, max rate, tip (mm), peak (N) errors", worst)
    assert np.all(worst < [1e-11, 1e-6, 1e-7])


if __name__ == "__main__":
    check()
