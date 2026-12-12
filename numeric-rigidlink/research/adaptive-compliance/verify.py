"""Independent numerical checks of mechanics, event decoding and published endpoints."""

from math import cos, pi, exp, copysign, trunc
import numpy as np
from analysis import read, select, lower
from experiments import gap, episode, softened, placements
from study import lengths, sim, free
from coupling import forward, gradient, B, K, S


def reflex(gauge_error, phase):
    """Standalone host reference. Input is aligned to the gauge sample, before latency."""
    v = 0
    w = y = 0.0
    for errors, phi in zip(gauge_error, phase):

        def harmonic(beta):
            return (
                sum(x * cos(phi + beta - i * pi / 3) for i, x in enumerate(errors)) / 3
            )

        radial, lead = harmonic(0.0), harmonic(0.6)
        r = radial if radial * lead < 0 else lead
        delta = max(abs(r) - 0.08, 0)
        v = trunc(v * 218 / 256) + int(copysign(int(1000 * delta + 0.5), r))
        event = int(v >= 1000) - int(v <= -1000)
        if event:
            v = 0
        w = max(-12, min(12, w * exp(-0.04) + 1.2 * event))
        y += max(-0.6, min(0.6, 0.18 * (w - y)))
        yield r, v, event, y


def mechanics():
    ref = free()
    x = ref[:, 6:69].reshape(-1, 21, 3)
    np.testing.assert_allclose(
        np.linalg.norm(np.diff(x, axis=1), axis=2) - np.diff(lengths), 0, atol=1e-10
    )
    a = softened()
    z = sim(amp=abs(a), phase=np.angle(a), kt=0.5, bias=8.0)
    np.testing.assert_allclose(ref[:, :69], z[:, :69], atol=1e-9)
    assert np.ptp(np.linalg.norm(x[:, -1, :2], axis=1)) < 0.02
    assert np.min(ref[:, :6]) > 0
    np.testing.assert_allclose((B / np.repeat(K, 2)) @ B.T, np.eye(2) * S, atol=1e-12)
    # Numerical directional derivative of the minimum surface distance.
    center = x[300, 15] + [15.0, 12.0, 8.0]
    nodes = x[290]
    g, q = gradient(nodes, center)

    def d(q):
        return gap(forward(q)[0], center, 14.0)

    fd = np.array([(d(q + v) - d(q - v)) / 2e-6 for v in np.eye(38) * 1e-6])
    np.testing.assert_allclose(g, fd, atol=1e-6)
    H = np.diag(np.repeat(K, 2)) + 6 * B.T @ B
    z = -2 * B @ np.linalg.solve(H, g)
    np.testing.assert_allclose(z, -2 * B @ (g / np.repeat(K, 2)) / (1 + 6 * S))
    for y in [-0.1, 0.1]:
        u = np.array([0.8, 0.6])
        a = np.arange(6) * pi / 3
        directions = np.array([np.cos(a), np.sin(a)])
        p = (abs(y) + y * (u @ directions)) / 2
        assert min(p) >= 0
        dq = np.linalg.solve(H, -2 * B.T @ directions @ p)
        np.testing.assert_allclose(g @ dq, 1.5 * (u @ z) * y, atol=1e-11)
    print(
        "Span lengths, matched passive free run, contact gradient and local release identity verified."
    )


def replay():
    data = read("guard")
    archive = select(data, "guard")
    count = 0
    for i, c in enumerate(placements(35011, 1024)[:64]):
        c["id"] += 20000
        _, z, ref, _ = next(episode(c, methods=["guard"]))
        assert c["id"] == archive.id[i]
        np.testing.assert_allclose(max(z[:, 73]), archive.peak[i], atol=1e-8)
        rng = np.random.default_rng(29134 + c["id"])
        err = (
            z[:, :6]
            - ref[:, :6]
            + rng.normal(0, 0.04, (600, 6))
            - rng.normal(0, 0.04, (4, 600, 6)).mean(axis=0)
        )
        phase = c["phase"] + 2 * pi * ((np.arange(600) + 0.75) / 600 - 0.5)
        pred = np.array(list(reflex(err[:-2], phase[:-2])))
        np.testing.assert_allclose(pred, z[2:, [76, 79, 77, 75]], atol=1e-10)
        count += len(pred)
        if i == 0:
            np.savetxt(
                "build/host_trace.csv",
                np.column_stack((phase[:-2], err[:-2], pred)),
                delimiter=",",
                header="phase,err0,err1,err2,err3,err4,err5,projection,charge,event,payout",
                comments="",
                fmt="%.16g",
            )
    print(count, "gauge ticks matched an independent Python decoder.")


def outcomes():
    for name, n in [("paired", 512), ("confirm", 512), ("guard", 1024), ("grid", 1186)]:
        p = read(name)
        b = select(p, "passive")
        assert (
            len(b) == n
            and len(np.unique(b.id)) == n
            and min(p.start) >= 3
            and min(b.peak) > 0
        )
        for method in np.unique(p.method):
            z = select(p, method)
            np.testing.assert_array_equal(z.id, b.id)
            for field in ["peak", "impulse", "rms", "speed", "tv", "gap", "tension"]:
                assert np.isfinite(z[field]).all()
    p = read("guard")
    a, b = select(p, "guard"), select(p, "passive")
    assert min(p.passed) == 1
    h = lower(a.peak, b.peak)
    assert (sum(h > 1), sum(h < 0), sum(h == 0)) == (915, 0, 76)
    np.testing.assert_allclose(
        [
            np.median(h),
            np.median(lower(a.impulse, b.impulse)),
            np.median(a.rms - b.rms),
            np.median(a.active),
            np.median(lower(a.speed, b.speed)),
            np.median(lower(a.tv, b.tv)),
        ],
        [13.3829, 11.3849, 0.4529, 4, 5.1654, -15.2097],
        atol=0.0001,
    )
    for st, n in [("nominal", 0), ("noisy", 0), ("drift", 89), ("recalibrated", 0)]:
        assert sum(select(read("blank"), "guard", st).active > 0) == n
    d = read("diagnostic")
    p = read("paired")
    bad = select(p).peak > select(p, "passive").peak * 1.01
    mismatch = d.first_sign * d.trigger_radial < 0
    assert sum(mismatch) == 88 and sum(bad) == 6 and all(mismatch[bad])
    print(
        "Placement pairing, finite results, nominal pass counts, direction diagnostic, drift and headline estimates verified."
    )


if __name__ == "__main__":
    mechanics()
    replay()
    outcomes()
