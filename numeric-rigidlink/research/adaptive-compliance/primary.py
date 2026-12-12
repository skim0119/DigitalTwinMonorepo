"""Primary spiking study. Run after make build/arm.so from this directory."""

import numpy as np
from compare import cases, match, ANCHOR, GRID, MODES
from experiments import POPULATIONS, episode, placements, setup, gap, write
from study import metrics

# One common output interface for all active comparators except explicit controls.
FOLLOWER = dict(threshold=0.04, hold=0.38, motor_tau=0.05)
MAIN = dict(mode=10, gain=1.8, **FOLLOWER)
REFERENCE = dict(ei=MAIN, original=dict(mode=10), guard=dict(MAIN, mode=8))
SHAPES = ("star", "crescent", "twist")


def obstacle(c, shape):
    """World coordinates in mm. The same rows drive simulation and rendering."""
    _, center, valid = setup(c["s"], c["R"], c["f"], c["phase"])
    if not valid:
        raise ValueError("Invalid placement")
    if shape == "sphere":
        return np.array([[*center, c["R"]]])
    if shape == "star":
        t = np.arange(5) * 2 * np.pi / 5 + np.pi / 2
        x, y = np.cos(t), np.sin(t)
        sites = np.vstack(
            (
                [0, 0, 0, 0.78],
                *[
                    np.column_stack((a * x, a * y, np.zeros(5), np.full(5, r)))
                    for a, r in [(0.91, 0.5), (1.48, 0.32)]
                ],
            )
        )
    elif shape == "crescent":
        t = np.linspace(-2.18, 2.18, 11)
        sites = np.column_stack(
            (
                1.23 * (np.cos(t) - 0.75),
                1.23 * np.sin(t),
                0 * t,
                0.67 - 0.32 * (t / 2.18) ** 2,
            )
        )
    elif shape == "twist":
        t = np.linspace(-1, 1, 11)
        sites = np.column_stack(
            (0.76 * np.sin(np.pi * t), 1.72 * t, 0.6 * t, np.full_like(t, 0.49))
        )
    else:
        raise ValueError(shape)
    phi = c["phase"] + 0.94
    basis = np.array(
        [[np.cos(phi), np.sin(phi), 0], [0, 0, 1], [-np.sin(phi), np.cos(phi), 0]]
    )
    return np.column_stack(
        (center + c["R"] * (sites[:, :3] @ basis), sites[:, 3] * c["R"])
    )


def sweep(case, shape="sphere", methods=("passive", "ei"), **buffers):
    """Spiking reference experiment. The second arm uses smooth E–I by default."""
    balls = None if shape == "sphere" else obstacle(case, shape)
    return episode(
        case, methods=methods, overrides=REFERENCE, spiking=True, balls=balls, **buffers
    )


def ensemble(seed, n, offset):
    draw = placements(seed, n)
    for c in draw:
        c["id"] += offset
    return draw


def compound_cases():
    result = []
    for c in ensemble(54771, 512, 150000):
        nodes = setup(c["s"], c["R"], c["f"], c["phase"], spiking=True)[0][
            0, 6:69
        ].reshape(-1, 3)
        if all(
            gap(nodes, b[:3], b[3]) >= 3
            for shape in ("sphere", *SHAPES)
            for b in obstacle(c, shape)
        ):
            result.append(c)
        if len(result) == 128:
            return result
    raise RuntimeError("Not enough clear placements")


def calibrate(case):
    methods = {
        f"{key}{i}": dict(mode=m, gain=ANCHOR[key] * scale, **FOLLOWER)
        for key, m in MODES.items()
        for i, scale in enumerate(GRID)
    }
    methods["ei"] = MAIN
    rows = []
    for k, z, _, _ in episode(
        case, methods=["passive", *methods], overrides=methods, spiking=True
    ):
        peak = z[:, 73].max()
        if k == "passive":
            base = peak
        else:
            rows.append(
                dict(
                    id=case["id"],
                    method=k.rstrip("0123456789"),
                    gain=methods[k]["gain"],
                    relief=100 * (1 - peak / base),
                )
            )
    return rows


def fitted():
    return {k: dict(v, **FOLLOWER) for k, v in match(dataset="motor_fit").items()}


def score(
    c,
    controls,
    tag="nominal",
    shape="sphere",
    empty=False,
    noise=None,
    spiking=True,
    stress="nominal",
):
    sub = 16 if stress == "finer" else 4
    samples = np.empty((600 * sub, 2))
    trace = np.empty((600, 64))
    ledger = np.empty((600, 4))
    rows = []
    balls = None if shape == "sphere" else obstacle(c, shape)
    for m, z, ref, _ in episode(
        c,
        stress,
        methods=["passive", *controls],
        overrides=controls,
        empty=empty,
        disturbance=noise,
        spiking=spiking,
        trace=trace,
        account=ledger,
        samples=samples,
        balls=balls,
    ):
        v = metrics(z, ref)
        f, y = samples.T
        assert (
            np.isfinite(samples).all()
            and f.max() == v["peak"]
            and abs(f.sum() * 0.01 / sub - v["impulse"]) < 1e-9
        )
        if m == "passive":
            contact = np.flatnonzero(f > 0)
            onset = contact[0] * 10 / sub if contact.size else -1
            peak = f.argmax() * 10 / sub
        if m == "ei":
            full = trace[:, :24].copy()
        changes = int(np.any(trace[:, :24] != full)) if m == "noI" else 0
        hit = np.flatnonzero(abs(y) >= 0.10)
        cells = (
            int(abs(trace[:, :32]).sum())
            if controls.get(m, {}).get("mode") != 8
            else int(v["spikes"])
        )
        rows.append(
            dict(
                c,
                method=m,
                stress=tag,
                **{
                    k: v[k]
                    for k in (
                        "peak",
                        "impulse",
                        "rms",
                        "tv",
                        "passed",
                        "active",
                        "release",
                    )
                },
                cells=cells,
                changed=changes,
                work=ledger[:, 0].sum(),
                contact=onset,
                passive_peak=peak,
                action=hit[0] * 10 / sub if hit.size else -1,
                variation=abs(np.diff(f, 2)).sum() * 100 * sub,
                binvar=abs(np.diff(z[:, 73], 2)).sum() * 100,
                excess=abs(np.diff(f)).sum() - 2 * f.max(),
            )
        )
    return rows


def run():
    write("motor_fit", cases(False), calibrate)
    config = {**REFERENCE, **fitted()}
    write("motor_dev", cases(False), lambda c: score(c, config))
    write("motor_test", cases(), lambda c: score(c, config))
    variants = {
        **REFERENCE,
        **{k: dict(MAIN, mode=m) for k, m in POPULATIONS.items()},
        "held": dict(MAIN, motor_tau=0.0),
        "oldGain": dict(MAIN, gain=1.2),
        "oldHold": dict(MAIN, hold=0.25),
        "oldBand": dict(MAIN, threshold=0.08),
        "motorOnly": dict(mode=10, motor_tau=0.05),
    }
    write("motor_ablation", ensemble(72061, 1024, 30000), lambda c: score(c, variants))
    controls = {
        k: config[k] for k in ["ei", "original", "guard", "four", "rc", "filtered"]
    }

    def shapes(c):
        return [
            r for shape in ("sphere", *SHAPES) for r in score(c, controls, shape, shape)
        ]

    write("shapes", compound_cases(), shapes)

    def noise(c):
        out = []
        for tag, sigma in [
            ("nominal", 0.04),
            ("8", 0.08),
            ("12", 0.12),
            ("16", 0.16),
            ("noisy", 0.2),
            ("24", 0.24),
            ("28", 0.28),
            ("colored", 0.2),
        ]:
            for empty in (
                [True, False] if tag in ["nominal", "noisy", "colored"] else [True]
            ):
                out += score(
                    c,
                    dict(controls, noI=variants["noI"]),
                    ("clear_" if empty else "") + tag,
                    empty=empty,
                    noise=dict(sigma=sigma, corr=0.8 if tag == "colored" else 0.0),
                )
        return out

    write("motor_noise", ensemble(61034, 256, 70000), noise)

    def timing(c):
        return score(c, controls, "lif") + score(c, controls, "rate", spiking=False)

    write("motor_holdout", ensemble(82909, 256, 180000), timing)

    def stress(c):
        return [
            row
            for key in (
                "nominal",
                "finer",
                "rough",
                "delay",
                "slowMotor",
                "drift",
                "recalibrated",
            )
            for row in score(
                c,
                {"ei": MAIN, "original": REFERENCE["original"]},
                key,
                spiking=False,
                stress=key,
                empty=key in ("drift", "recalibrated"),
            )
        ]

    write("motor_stress", cases()[:128], stress)
    grid = [
        dict(id=i, s=s, R=R, f=f, phase=0.0)
        for i, (f, s, R) in enumerate(
            (f, s, R)
            for f in (-0.45, 0, 0.45)
            for s in np.linspace(0.35, 1, 27)
            for R in range(5, 26)
        )
    ]
    write("motor_grid", grid, lambda c: score(c, {"ei": MAIN}))


if __name__ == "__main__":
    run()
