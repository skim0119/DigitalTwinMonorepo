"""Cycle-ahead evaluation of a section-wise rest-bend observer."""

import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation
from protocol import PREFIX, CYCLE, REPEATS


def rms(x):
    return np.sqrt(np.mean(x**2))


def norm_rms(x):
    return np.sqrt(np.mean(np.sum(x**2, axis=-1)))


def phase_masks(t):
    return [
        (t > PREFIX + k * CYCLE) & (t <= PREFIX + (k + 1) * CYCLE)
        for k in range(REPEATS)
    ]


def force_response(e, measured, masks, tau):
    """Fit common reversible response on the first two loops after demeaning each."""
    slow = e[0].copy()
    delay = []
    for v in e:
        slow += (-np.expm1(-0.5 / tau)) * (v - slow)
        delay.append(slow - v)
    features = np.concatenate([e, np.array(delay)], axis=2)
    response = np.empty_like(e)
    for j in range(3):
        x = features[:, j]
        X = np.concatenate([x[m] - x[m].mean(0) for m in masks[:2]])
        Y = np.concatenate([measured[m, j] - measured[m, j].mean(0) for m in masks[:2]])
        prior = np.vstack([np.eye(2), np.zeros((2, 2))])
        gain = np.linalg.solve(X.T @ X + np.eye(4), X.T @ Y + prior)
        response[:, j] = x @ gain
    return response


def tip_from_bend(b, lengths):
    rot = Rotation.from_euler("x", np.pi)
    tip = rot.apply([0, 0, lengths[0]])
    for v, lo, hi in zip(b, [0, 2, 10], [2, 10, 19]):
        increment = Rotation.from_rotvec(np.radians([*v, 0.0]))
        for i in range(lo, hi):
            rot = rot * increment
            tip += rot.apply([0, 0, lengths[i + 1]])
    return tip * 1000


def main():
    data = np.load("reconstruction.npz")
    model = np.load("twin.npz")
    t = data["t"]
    measured = data["bends"]
    tip = data["markers"][:, -1]
    np.testing.assert_array_equal(model["t"], t)
    masks = phase_masks(t)
    train = masks[0] | masks[1]
    hold = np.logical_or.reduce(masks[2:])
    e = model["elastic"]
    p = model["rest"]
    fast = force_response(e, measured, masks, 2.0)
    # The fitted twin supplies the plastic increment. Update its additive rest
    # correction using a full revolution pair, so each direction has equal weight.
    residual = measured - fast - p
    independent = np.array([residual[m].mean(axis=0) for m in masks])
    estimate = np.zeros((3, 2))
    adaptive = fast + p
    updated = []
    for m, obs in zip(masks, independent):
        adaptive[m] += estimate
        estimate += 0.7 * (obs - estimate)
        updated.append(estimate.copy())
    updated = np.array(updated)
    fixed = fast + p + updated[1]
    raw = e + p
    # The loading waveform repeats. Learn the phase-dependent discrepancy only
    # on the calibration cycles, enforcing zero mean to preserve the rest proxy.
    template = np.mean([residual[m] - residual[m].mean(0) for m in masks[:2]], axis=0)
    phase_forecast = (fast + p).copy()
    one_step = phase_forecast.copy()
    state = updated[1].copy()
    trace = []
    gain = 1 - 0.3 ** (1 / len(template))
    for m in masks[2:]:
        phase_forecast[m] += template + state
        for i, bias in zip(np.flatnonzero(m), template):
            one_step[i] += bias + state
            state += gain * (measured[i] - one_step[i])
            trace.append(state.copy())
    np.savez_compressed(
        "online-rest.npz",
        t=t[hold],
        rest_correction_deg=trace,
        one_step_prediction_deg=one_step[hold],
        template_deg=template,
    )
    previous = np.concatenate([measured[m] for m in masks[1:-1]])
    lengths = []
    edge = 0
    for mid in data["mids"]:
        length = 2 * (mid - edge)
        lengths.append(length)
        edge += length

    def decode(series):
        return np.array([tip_from_bend(b, lengths) for b in series])

    print(
        "BR2 pose RMS mm",
        np.sqrt((data["position_error"] ** 2).mean(0)),
        "orientation RMS degrees",
        np.sqrt((data["orientation_error"] ** 2).mean(0)),
    )
    print(
        "peak twin rest",
        abs(p).max(),
        "degree per joint; measured peak loads",
        data["load"].max(0),
    )
    offset = (tip[train] - decode(measured[train])).mean(0)
    for name, b in [
        ("raw", raw),
        ("fixed", fixed),
        ("adaptive", adaptive),
        ("phase corrected, cycle-ahead", phase_forecast),
        ("phase corrected, next sample", one_step),
        ("BR2 section decoder", measured),
    ]:
        decoded = decode(b)
        print(
            name,
            "held-out bend RMS degrees",
            rms(b[hold] - measured[hold]),
            "tip RMS mm",
            norm_rms(decoded[hold] + offset - tip[hold]),
        )
    print(
        "previous cycle bend RMS",
        rms(previous - measured[hold]),
        "tip RMS",
        norm_rms(np.concatenate([tip[m] for m in masks[1:-1]]) - tip[hold]),
    )
    endpoints = np.array([tip[np.flatnonzero(m)[-4:]].mean(0) for m in masks])
    deltas = np.array([rms(d) for d in np.diff(independent, axis=0)])
    drift = np.linalg.norm(np.diff(endpoints, axis=0), axis=1)
    print("independent cycle rest proxy", independent.reshape(REPEATS, -1))
    print("successive cycle strain RMS change", deltas, "tip endpoint changes", drift)
    good = (deltas < 0.10) & (drift < 2.0)
    pairs = np.flatnonzero(good[1:] & good[:-1])
    print(
        "first two successive qualifying transitions end, seconds since spiral onset",
        CYCLE * (pairs[0] + 3) if len(pairs) else None,
        "all transitions qualify thereafter",
        bool(len(pairs) and good[pairs[0] :].all()),
    )
    for tau in (1.0, 4.0):
        alternative = force_response(e, measured, masks, tau)
        print(
            "lag sensitivity",
            tau,
            "last-cycle proxy difference",
            rms((alternative - fast)[masks[-1]].mean(0)),
        )
    last = t > PREFIX + CYCLE * REPEATS + 8
    print(
        "late preload residual minus last cycle proxy RMS",
        rms(residual[last].mean(0) - independent[-1]),
    )
    output = np.column_stack(
        [np.arange(1, 7), independent.reshape(6, 6), updated.reshape(6, 6), endpoints]
    )
    np.savetxt(
        "cycle-estimates.csv",
        output,
        delimiter=",",
        fmt="%.6f",
        header="cycle,"
        + ",".join(
            f"{kind}_s{s}_{a}_deg"
            for kind in ("raw", "filtered")
            for s in (1, 2, 3)
            for a in "xy"
        )
        + ",tip_x_mm,tip_y_mm,tip_z_mm",
        comments="",
    )
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    xy = tip[:, :2] - tip[t <= PREFIX, :2].mean(0)
    for i, m in enumerate(masks):
        axes[0].plot(*xy[m].T, label=str(i + 1), alpha=0.8)
    axes[0].axis("equal")
    axes[0].set(
        xlabel="Base x (mm)", ylabel="Base y (mm)", title="Measured tip excursions"
    )
    for j, name in enumerate(["Base–L1", "L1–L3", "L3–tip"]):
        axes[1].plot(
            np.arange(1, 7), np.linalg.norm(independent[:, j], axis=1), "o-", label=name
        )
    axes[1].legend(fontsize=8)
    axes[1].set(
        title="Cycle-mean inferred rest bend",
        xlabel="Cycle",
        ylabel="Degrees per joint",
    )
    axes[2].plot(np.arange(2, 7), deltas, "o-")
    axes[2].axhline(0.1, ls="--", color="gray")
    axes[2].set(
        title="Change from preceding cycle",
        xlabel="Cycle",
        ylabel="RMS change (degrees per joint)",
    )
    fig.tight_layout()
    fig.savefig("spiral-results.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True)
    main()
