"""Check sensory dynamics, timing, zero-gain equivalence and paired records."""

import numpy as np
from analysis import read, select
from experiments import episode
from primary import MAIN, ensemble
from sensory import FAST, trial
from study import sim


def verify_trace(c):
    s = np.zeros((600, 12))
    tr = np.zeros((600, 64))
    cfg = dict(ei=MAIN, off=dict(FAST, strength=0.0), fast=FAST)
    out = {}
    for m, z, ref, _ in episode(
        c, methods=list(cfg), spiking=True, overrides=cfg, trace=tr, sensory=s
    ):
        out[m] = z
        if m == "ei":
            assert not s.any()
    np.testing.assert_array_equal(out["off"], out["ei"])
    assert np.any(s[:, :6]) and not s[:2].any()
    # Reconstruct the sensory update from the already measured arm history.
    rng = np.random.default_rng(29134 + c["id"])
    noise = rng.normal(0, 0.04, (600, 6))
    if c["id"] >= 10000:
        noise -= rng.normal(0, 0.04, (4, 600, 6)).mean(axis=0)
    error = z[:, :6] - ref[:, :6] + noise
    last = np.full(6, -100)
    v = np.zeros(6)
    facilitation = suppression = 0.0
    for t in range(2, 600):
        v = np.where(
            t - last >= 5, 0.6 * v + np.maximum(abs(error[t - 2]) - 0.09, 0), 0.0
        )
        np.testing.assert_allclose(s[t, 6:], v, atol=1e-12)
        fired = v >= 0.16
        np.testing.assert_array_equal(s[t, :6], fired)
        last[fired] = t
        v[fired] = 0
        trigger = fired.any() and sum(t - last <= 2) >= 2
        facilitation = 1.0 if trigger else 0.8 * facilitation
        suppression *= 0.95
        if not tr[:t, :24].any():
            # Prior to the first E spike, the directional input is the only
            # current. Verify the actual causal gain, including sign reversal.
            x = np.sign(z[t, 76]) * max(0.0, abs(z[t, 76]) - 0.04)
            x *= 1 + 3 * facilitation * (1 - suppression)
            np.testing.assert_allclose(
                tr[t, [32, 44]],
                0.85 * tr[t - 1, [32, 44]] + np.maximum([x, -x], 0),
                atol=1e-12,
            )
        if tr[t, :24].any():
            suppression = 1.0
    thresholds = np.r_[
        np.tile(0.65 + 0.06 * np.arange(12), 2), np.tile(0.35 + 0.15 * np.arange(4), 2)
    ]
    np.testing.assert_array_equal(tr[:, :32], tr[:, 32:] >= thresholds)
    np.testing.assert_allclose(
        z[:, 77], (tr[:, :12].sum(1) - tr[:, 12:24].sum(1)) / 12, atol=1e-12
    )


def verify():
    for bad in [
        np.zeros((600, 11)),
        np.zeros((600, 12), np.float32),
        np.zeros((600, 24))[:, ::2],
    ]:
        with np.testing.assert_raises(ValueError):
            sim(sensory=bad)
    verify_trace(dict(id=0, phase=0.0, s=0.60, f=0.0, R=14.0))
    p = read("sensory_new")
    for c in ensemble(91673, 3, 201000):
        verify_trace(c)
        for row in trial(c):
            saved = select(p, row["method"])
            saved = saved[saved.id == c["id"]]
            assert len(saved) == 1
            for k in [
                "sense",
                "excite",
                "action",
                "contact",
                "peak",
                "impulse",
                "rms",
                "travel",
                "variation",
            ]:
                np.testing.assert_allclose(row[k], saved[k][0], rtol=1e-10)
    old, new = read("motor_test"), read("sensory_test")
    for m in ["passive", "ei", "original"]:
        a, b = select(old, m), select(new, m)
        for key in ["id", "contact", "action", "peak", "impulse", "passed"]:
            np.testing.assert_array_equal(a[key], b[key])
    for m in ["ei", "fast", "single_input"]:
        a = select(read("sensory_catch"), m, "clear4")
        assert len(a) == 256 and (a.contact == -1).all() and (a.action == -1).all()
    print(
        "Sensory dynamics, delays, zero-gain equivalence, original cohorts and clear sweeps verified."
    )


if __name__ == "__main__":
    verify()
