"""Reproduce the geometry ensemble, response maps, controls and stress tests."""

import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from study import free, geom, lengths, metrics, radii, sim, sphere

DATA = Path("results")
METHODS = dict(
    passive={},
    lif=dict(mode=4),
    unsigned=dict(mode=1),
    radial=dict(mode=4, lead=0),
    rate=dict(mode=2),
    comparator=dict(mode=6),
    prop4=dict(mode=3, gain=4),
    prop12=dict(mode=3, gain=12),
    soft={},
    replay=dict(mode=5),
)
POPULATIONS = dict(ei=10, noI=11, noA=12, noE=13, noGate=14, uniform=15)
STRESS = dict(
    nominal={},
    fine=dict(sub=8),
    finer=dict(sub=16),
    softContact=dict(kc=1),
    stiffContact=dict(kc=25),
    friction=dict(drag=0.1, mu=0.3),
    rough=dict(drag=0.1, mu=0.8),
    roughFine=dict(drag=0.1, mu=0.8, sub=8),
    recalibrated=dict(E=1.1),
    delay=dict(delay=6),
    noisy=dict(sigma=0.20),
    drift=dict(E=1.1),
    slow=dict(period=8),
    fast=dict(period=4),
    small=dict(amp=10.0),
    large=dict(amp=16.0),
    lowBias=dict(bias=1.0),
    highBias=dict(bias=4.0),
    slowMotor=dict(speed=15.0),
)


def softened():
    # Complex gain retunes the passive series spring to the same free trajectory.
    r = radii[1:-1]
    inertia = np.pi / 4 * (r**4 - (geom[:-1, 1] / 2) ** 4)
    S = np.sum((0.74 * r) ** 2 * np.diff(lengths)[:-1] / inertia)
    h = 0.0025

    def transfer(k):
        return (
            3 * k * S / (1 + 3 * k * S + np.expm1(2j * np.pi * h / 6) * (0.08 + h) / h)
        )

    return 13 * transfer(2) / transfer(0.5)


def gap(nodes, center, R):
    # Independent vectorized check of insertion clearance.
    d = center - nodes[:-1]
    L = np.diff(lengths)
    u = np.diff(nodes, axis=0) / L[:, None]
    p = (d * u).sum(axis=1)
    k = np.diff(radii) / L
    q = np.clip(
        p + k * np.linalg.norm(d - p[:, None] * u, axis=1) / np.sqrt(1 - k * k), 0, L
    )
    return np.min(np.linalg.norm(d - q[:, None] * u, axis=1) - radii[:-1] - q * k) - R


def setup(s, R, f, phase, **kwargs):
    ref = free(phase=phase, **kwargs)
    offset = f * (R + np.interp(s * lengths[-1], lengths, radii))
    center = sphere(ref, s, offset)
    clear = gap(ref[0, 6:69].reshape(-1, 3), center, R)
    valid = clear >= 3 and np.dot(center[:2], ref[len(ref) // 2, 66:68]) > 0
    return ref, center, valid


def placements(seed=12409, count=512):
    rng = np.random.default_rng(seed)
    cases = []
    for i in range(5000):
        s, R, f, phase = rng.uniform([0.4, 6, -0.75, 0], [1, 24, 0.75, 2 * np.pi])
        if setup(s, R, f, phase)[2]:
            cases.append(dict(id=i, s=s, R=R, f=f, phase=phase))
        if len(cases) == count:
            break
    return cases


def episode(
    case,
    stress="nominal",
    methods=METHODS,
    empty=False,
    trace=None,
    account=None,
    overrides=None,
    disturbance=None,
    rhythm=None,
    spiking=False,
    poles=4,
    events=None,
    samples=None,
    sensory=None,
    balls=None,
):
    opt = STRESS[stress].copy() if disturbance is None else disturbance.copy()
    corr = opt.pop("corr", 0.0)
    sigma = opt.pop("sigma", 0.04)
    delay = opt.pop("delay", 1)
    actual = opt.pop("E", 1.0) if stress != "recalibrated" else opt["E"]
    ref, center, valid = setup(case["s"], case["R"], case["f"], case["phase"], **opt)
    if spiking:
        # Freeze physical placement at the rate reference, recalibrate only gauges.
        opt["spiking"] = True
        opt["poles"] = poles
        ref = free(phase=case["phase"], **opt)
    if not valid and not empty:
        return
    rng = np.random.default_rng(29134 + case["id"])
    noise = rng.normal(0, sigma, (len(ref), 6))
    if case["id"] >= 10000:
        noise -= rng.normal(0, sigma, (4, len(ref), 6)).mean(axis=0)
    if corr:
        # Maintain each channel's marginal variance, including template noise.
        noise[1:] *= np.sqrt(1 - corr**2)
        for j in range(1, len(noise)):
            noise[j] += corr * noise[j - 1]
    train = None
    for m in methods:
        args = dict(
            **{k: v for k, v in opt.items() if k != "E"},
            phase=case["phase"],
            delay=delay,
            E=actual,
            center=center,
            R=0 if empty else case["R"],
        )
        if overrides and m in overrides:
            args.update(overrides[m])
        elif m in POPULATIONS:
            args.update(mode=POPULATIONS[m])
        elif m == "guard":
            args.update(mode=8)
        elif m == "guardSmooth":
            args.update(mode=9, hold=0.15)
        elif m == "smooth":
            args.update(mode=7, alpha=0.1, gain=1.2, hold=0.15)
        else:
            args.update(METHODS[m])
        if m == "soft":
            a = softened()
            args.update(amp=abs(a), kt=0.5, bias=8.0, phase=args["phase"] + np.angle(a))
        if m == "replay":
            # Impose the same event train a quarter cycle later, wrapped.
            if train is None:
                raise ValueError(
                    "Schedule lif before replay to provide the matched event train"
                )
            noise_replay = np.zeros_like(noise)
            noise_replay[: -1 - delay, 0] = np.roll(train[1 + delay :], len(ref) // 4)
        z = sim(
            ref,
            noise_replay if m == "replay" else noise,
            trace=trace,
            account=account,
            rhythm=rhythm,
            events=events,
            samples=samples,
            sensory=sensory,
            balls=None if empty else balls,
            **args,
        )
        if m == "lif":
            train = z[:, 77]
        yield m, z, ref, center


def run(case, stress="nominal", methods=METHODS, empty=False):
    return [
        dict(case, stress=stress, method=m, **metrics(z, ref))
        for m, z, ref, _ in episode(case, stress, methods, empty)
    ]


def stress_cases(case):
    rows = []
    for name in STRESS:
        rows.extend(run(case, name, ["passive", "lif", "prop12", "rate"]))
    return rows


def clear(case):
    return [
        row
        for name in ["nominal", "noisy", "drift", "recalibrated"]
        for row in run(case, name, ["lif", "prop12"], True)
    ]


def maps(case):
    return run(case, methods=["passive", "lif", "guard"])


def write(name, jobs, function):
    with ThreadPoolExecutor(6) as ex, (DATA / (name + ".csv")).open("w") as file:
        writer = None
        for rows in ex.map(function, jobs):
            for row in rows:
                if writer is None:
                    writer = csv.DictWriter(
                        file, fieldnames=list(row), lineterminator="\n"
                    )
                    writer.writeheader()
                writer.writerow(
                    {
                        k: format(x, ".12g") if isinstance(x, float) else x
                        for k, x in row.items()
                    }
                )
    print(name, flush=True)


def confirm():
    cases = placements(24110)
    for c in cases:
        c["id"] += 10000
    write(
        "confirm", cases, lambda c: run(c, methods=["passive", "lif", "rate", "smooth"])
    )


def guard():
    cases = placements(35011, 1024)
    for c in cases:
        c["id"] += 20000
    write(
        "guard",
        cases,
        lambda c: run(
            c,
            methods=[
                "passive",
                "lif",
                "smooth",
                "guard",
                "guardSmooth",
                "radial",
                "rate",
                "soft",
                "prop4",
                "comparator",
            ],
        ),
    )

    def robustness(case):
        return [row for name in STRESS for row in run(case, name, ["passive", "guard"])]

    write("transfer", cases[:128], robustness)

    def blank(case):
        return [
            row
            for name in ["nominal", "noisy", "drift", "recalibrated"]
            for row in run(case, name, ["guard", "rate"], True)
        ]

    write("blank", cases[:128], blank)


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    cases = placements()
    write("paired", cases, run)
    write("clear", cases[:128], clear)
    write("stress", cases[:128], stress_cases)
    grid = [
        dict(id=i, s=s, R=R, f=f, phase=0.0)
        for i, (f, s, R) in enumerate(
            (f, s, R)
            for f in [-0.45, 0.0, 0.45]
            for s in np.linspace(0.35, 1, 27)
            for R in range(5, 26)
        )
    ]
    write("grid", grid, maps)
    confirm()
    guard()
