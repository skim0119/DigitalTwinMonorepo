"""Cross-check fixed point, work accounting, signal pairing and paper estimates."""

import numpy as np
from compare import read, select, lower, bootstrap, match, cases, describe, noise_report
from experiments import episode
from coupling import B, coordinates
from study import sim


def work():
    # One substep exposes *every* pre-advance posture. A longer damping
    # time keeps this diagnostic stable even at the larger integration step.
    options = dict(sub=1, tau=0.4, phase=0.3)
    ref = sim(**options)
    acc = np.empty((600, 4))
    z = sim(ref, mode=10, delay=1, account=acc, center=ref[300, 60:63], R=13, **options)
    theta = 0.3 + 2 * np.pi * (np.arange(-1, 600) / 600 - 0.5)
    direction = np.cos(theta[:, None] - np.arange(6) * np.pi / 3)
    y = np.r_[0, z[:, 75]][:, None]
    cmd = 2 + 13 * direction - (np.abs(y) + direction * y) / 2
    bend = np.array([B @ coordinates(row[6:69].reshape(21, 3)) for row in z])
    a = np.arange(6) * np.pi / 3
    shortening = bend @ np.array([np.cos(a), np.sin(a)])
    new = np.maximum(cmd[1:] - shortening, 0)
    old = np.maximum(cmd[:-1] - shortening, 0)
    np.testing.assert_allclose(z[:, :6], 2 * new, atol=1e-9)
    np.testing.assert_allclose(
        acc[:, 0], np.maximum(new**2 - old**2, 0).sum(1), atol=1e-9
    )
    np.testing.assert_allclose(acc[:, 1], 0.04 * (new**2).sum(1), atol=1e-9)
    np.testing.assert_array_equal(acc[:, 2] == 0, z[:, 73] > 0)
    assert y.max() > 0 and (new == 0).any()
    print("All 600 command jumps reconstructed at the same pose, including slack.")


def integer():
    # Pure Python/Numpy, without sharing a C function or fixed-point helper.
    def nearest(a):
        return np.trunc(a + 0.5 * np.sign(a)).astype(np.int64)

    count = 0
    for idx, case in enumerate(cases(False)[:16]):
        tr = np.zeros((600, 64))
        _, z, ref, _ = next(
            episode(
                case, methods=["fixed"], trace=tr, overrides={"fixed": dict(mode=22)}
            )
        )
        rng = np.random.default_rng(29134 + case["id"])
        err = (
            z[:, :6]
            - ref[:, :6]
            + rng.normal(0, 0.04, (600, 6))
            - rng.normal(0, 0.04, (4, 600, 6)).mean(0)
        )
        error = nearest(np.clip(1000 * err, -32768, 32767))
        phase = case["phase"] + 2 * np.pi * ((np.arange(600) + 0.75) / 600 - 0.5)
        angles = (
            phase[:, None, None]
            + np.array([0, 0.6])[None, :, None]
            - np.pi / 3 * np.arange(6)
        )
        weights = nearest(16384 * np.cos(angles))
        dot = nearest(np.einsum("ij,ikj->ik", error, weights) / 49152)
        r = np.where(dot[:, 0] * dot[:, 1] < 0, dot[:, 0], dot[:, 1])
        v = np.zeros(4, dtype=int)
        target = y = 0
        records = []
        for a in r[:-2]:
            v = np.trunc(v * 218 / 256).astype(int) + a - np.clip(a, -80, 80)
            s = np.where(abs(v) >= np.arange(650, 1311, 220), np.sign(v), 0)
            v[s != 0] = 0
            target = np.clip(int(246 * target / 256) + 178 * s.sum(), -12000, 12000)
            y += np.clip(int(46 * (target - y) / 256), -600, 600)
            records.append([a, *s, *v, y])
        result = np.column_stack(
            (z[2:, 76] * 1000, tr[2:, :4], tr[2:, 32:36] * 1000, z[2:, 75] * 1000)
        )
        np.testing.assert_allclose(records, result, atol=1e-9)
        if idx == 0:
            np.savetxt(
                "build/integer_trace.csv",
                np.column_stack((error[:-2], weights[:-2].reshape(-1, 12), records)),
                fmt="%d",
                delimiter=",",
                comments="",
                header=",".join(
                    [f"error{i}_mN" for i in range(6)]
                    + [
                        f"{name}{i}_q14"
                        for name in ["radial", "lead"]
                        for i in range(6)
                    ]
                    + [
                        "selected_mN",
                        "s0",
                        "s1",
                        "s2",
                        "s3",
                        "v0",
                        "v1",
                        "v2",
                        "v3",
                        "y_um",
                    ]
                ),
            )
        count += len(records)
    print(count, "four-cell decisions matched the independent integer replay.")


def paired():
    p = read("matched")
    b = select(p, "passive")
    f = read("fitted")
    assert len(b) == 1024 and len(select(f, "ei")) == 128 and min(p.passed) == 1
    assert not np.intersect1d(b.id, f.id).size
    assert len(np.unique(b.id)) == len(b)
    assert np.all(b.peak > 0) and np.all(b.contact >= 0)
    for m in np.unique(p.method):
        a = select(p, m)
        np.testing.assert_array_equal(a.id, b.id)
        assert np.all((a.action < 0) | (a.action >= b.contact))
        assert (a.work > 0).all()
    cfg = match()
    for key, pars in cfg.items():
        a = select(f, key)
        baseline = select(f, "passive")
        print(
            key,
            pars["gain"],
            "development median",
            np.median(lower(a.peak, baseline.peak)),
        )
    for case in cases()[:4]:
        trace = np.zeros((600, 64))
        ledger = np.zeros((600, 4))
        for m, z, ref, c in episode(
            case,
            methods=[
                "ei",
                "guard",
                "rc",
                "direct",
                "ladder",
                "relay",
                "four",
                "single",
            ],
            overrides=cfg,
            trace=trace,
            account=ledger,
        ):
            if m == "ei":
                r = z[:, 76]
                t0 = next((i for i, y in enumerate(z[:, 75]) if y != 0), 600)
            else:
                t = next((i for i, y in enumerate(z[:, 75]) if y != 0), 600)
                n = min(600, min(t, t0) + 2)
                np.testing.assert_array_equal(r[:n], z[:n, 76])
            a = select(p, m)
            a = a[a.id == case["id"]][0]
            np.testing.assert_allclose(
                [z[:, 73].max(), ledger[:, 0].sum()], [a.peak, a.work], rtol=1e-8
            )
    for m in ["ei", "rc", "four", "guard"]:
        a = select(p, m)
        print(
            m,
            "peak relief CI, delay at 3 thresholds",
            bootstrap(lower(a.peak, b.peak)),
            [
                np.median((a[k] - b.contact)[a[k] >= b.contact])
                for k in ["small", "action", "large"]
            ],
        )
    a = select(p, "ei")
    np.testing.assert_allclose(np.median(lower(a.peak, b.peak)), 13.2811, atol=0.0001)
    print("Absolute force reduction", bootstrap(b.peak - a.peak))
    print("RC minus EI tracking change", bootstrap(select(p, "rc").rms - a.rms))
    print("Station n / relief / response")
    for mask in [
        a.s < 0.6,
        (a.s >= 0.6) & (a.s < 0.8),
        a.s >= 0.8,
        a.R < 12,
        a.R >= 18,
        a.f < -0.25,
        abs(a.f) <= 0.25,
        a.f > 0.25,
    ]:
        print(
            sum(mask),
            np.median(lower(a.peak, b.peak)[mask]),
            np.median((a.action - a.contact)[mask]),
        )
    tested = read("challenge")
    finer = select(tested, "ei", "finer")
    np.testing.assert_array_equal(finer.id, a.id[:128])
    print(
        "Refinement error",
        np.percentile(abs(lower(a.peak[:128], finer.peak)), [50, 95, 100]),
    )
    follow = read("noise")
    for m in ["guard", "rc", "ei", "four", "fixed", "filtered"]:
        clear = select(follow, m, "clear_noisy")
        assert len(clear) == 256 and not clear.peak.any()
        print(
            m,
            "clear SD .2",
            [(clear[k] >= 0).sum() for k in ["small", "action", "large"]],
            np.median(clear.release),
        )
    for st in ["nominal", "noisy", "colored"]:
        fixed = select(follow, "fixed", st)
        floating = select(follow, "four", st)
        np.testing.assert_array_equal(fixed.id, floating.id)
        print(
            "Fixed deviation",
            st,
            np.percentile(abs(lower(fixed.peak, floating.peak)), [50, 95, 100]),
        )
    assert sum(select(follow, "ei", "clear_noisy").action >= 0) == 5
    assert sum(select(follow, "filtered", "clear_noisy").action >= 0) == 0
    assert sum(select(follow, "rc", "clear_noisy").action >= 0) == 256


if __name__ == "__main__":
    work()
    integer()
    paired()
    describe()
    noise_report()
