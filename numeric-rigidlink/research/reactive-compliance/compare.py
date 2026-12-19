"""Matched feature and authority study. No test response enters gain selection."""

import numpy as np
from experiments import placements, write, episode
from analysis import read, select, bootstrap, lower
from study import metrics

MODES = dict(direct=16, rc=17, relay=18, ladder=19, four=20, single=8, filtered=21)
# Scale each grid around the expected order of magnitude, including 1.2 for cells.
ANCHOR = dict(
    direct=4.0, rc=1.2, relay=0.3, ladder=0.3, four=1.2, single=1.2, filtered=0.12
)
GRID = 2.0 ** (np.arange(-6, 7) / 2)
STRESSES = [
    "nominal",
    "friction",
    "rough",
    "delay",
    "noisy",
    "drift",
    "finer",
    "fast",
    "slowMotor",
    "lowBias",
]


def cases(test=True):
    draws = placements(61033, 1024) if test else placements(61031, 128)
    for c in draws:
        c["id"] += 60000 if test else 40000
    return draws


def calibrate(case):
    config = {
        f"{key}{i}": dict(mode=m, gain=ANCHOR[key] * scale)
        for key, m in MODES.items()
        for i, scale in enumerate(GRID)
    }
    rows = []
    for name, z, ref, _ in episode(
        case, methods=["passive", "ei", *config], overrides=config
    ):
        if name == "passive":
            baseline = metrics(z, ref)
        else:
            v = metrics(z, ref)
            method = (
                "ei" if name == "ei" else next(k for k in MODES if name.startswith(k))
            )
            rows.append(
                dict(
                    id=case["id"],
                    method=method,
                    gain=config.get(name, {}).get("gain", 1.2),
                    relief=lower(v["peak"], baseline["peak"]),
                    tv=-lower(v["tv"], baseline["tv"]),
                    rms=v["rms"] - baseline["rms"],
                    passed=v["passed"],
                )
            )
    return rows


def match(verbose=False, dataset="calibration"):
    data = read(dataset)
    target = np.median(data.relief[data.method == "ei"])
    config = {}
    for key, mode in MODES.items():
        a = data[data.method == key]
        gains = np.unique(a.gain)
        relief = [np.median(a.relief[a.gain == g]) for g in gains]
        # Inverse on the first rising crossing, even when high gains chatter.
        cross = np.flatnonzero(np.array(relief) >= target)
        i = int(cross[0]) if len(cross) else np.argmax(relief)
        gain = gains[i]
        if len(cross) and i:
            frac = (target - relief[i - 1]) / (relief[i] - relief[i - 1])
            gain = gains[i - 1] * (gains[i] / gains[i - 1]) ** frac
        config[key] = dict(mode=mode, gain=float(gain))
        if verbose:
            print(
                key,
                "target",
                round(target, 2),
                "gain",
                gain,
                "relief",
                round(relief[i], 2),
                "all",
                np.round(relief, 1),
            )
    return config


def score(case, config, stress="nominal", empty=False, disturbance=None):
    T = 400 if stress == "fast" else 600
    h = 10 / (16 if stress == "finer" else 4)
    trace = np.zeros((T, 64))
    ledger = np.zeros((T, 4))
    rows = []
    methods = ["passive", "guard", "ei", *config]
    for name, z, ref, _ in episode(
        case, stress, methods, empty, trace, ledger, config, disturbance
    ):
        v = metrics(z, ref)
        if name == "passive":
            onset = v["onset"]
            force_start = 10 * onset + h * ledger[onset, 2] if onset >= 0 else -1
            peak_index = z[:, 73].argmax()
            peak_time = (
                10 * peak_index + h * ledger[peak_index, 3] if onset >= 0 else -1
            )
        count = -1
        if name == "ei":
            count = int(trace[:, :32].sum())
        if name in ("four", "fixed"):
            count = int(abs(trace[:, :4]).sum())
        if name in ("single", "guard"):
            count = int(v["spikes"])

        def first(mm):
            ticks = np.flatnonzero(abs(z[:, 75]) >= mm)
            return int(10 * ticks[0]) if len(ticks) else -1

        rows.append(
            dict(
                case,
                method=name,
                stress=stress if not empty else "clear_" + stress,
                **{
                    k: v[k]
                    for k in [
                        "peak",
                        "impulse",
                        "rms",
                        "tv",
                        "passed",
                        "speed",
                        "release",
                        "payout_tv",
                        "active",
                        "update",
                    ]
                },
                cells=count,
                work=ledger[:, 0].sum(),
                dose=ledger[:, 1].sum(),
                contact=force_start,
                passive_peak=peak_time,
                small=first(0.05),
                action=first(0.1),
                large=first(0.2),
            )
        )
    return rows


def evaluate(config):
    write("fitted", cases(False), lambda c: score(c, config))
    draws = cases()
    config = {k: v for k, v in config.items() if k != "filtered"}
    write("matched", draws, lambda c: score(c, config))

    def subset(c):
        rows = []
        for st in STRESSES[1:]:
            rows.extend(score(c, config, st))
        for st in ["nominal", "noisy", "drift"]:
            rows.extend(score(c, config, st, True))
        return rows

    write("challenge", draws[:128], subset)


def followup(config):
    controls = {key: config[key] for key in ("rc", "four", "filtered")}
    controls["fixed"] = dict(mode=22)
    draws = placements(61034, 256)
    for c in draws:
        c["id"] += 70000

    def battery(c):
        rows = []
        for tag, sigma, corr in [
            ("nominal", 0.04, 0.0),
            ("noisy", 0.20, 0.0),
            ("colored", 0.20, 0.8),
        ]:
            for empty in [False, True]:
                rows.extend(
                    score(c, controls, tag, empty, dict(sigma=sigma, corr=corr))
                )
        for sigma in [0.08, 0.12, 0.16, 0.24, 0.28]:
            rows.extend(
                score(c, controls, str(round(sigma * 100)), True, dict(sigma=sigma))
            )
        return rows

    write("noise", draws, battery)


def noise_report():
    p = read("noise")
    for stress in np.unique(p.stress):
        b = select(p, "passive", stress)
        print(stress, len(b), flush=True)
        for m in ["guard", "ei", "rc", "four", "filtered", "fixed"]:
            a = select(p, m, stress)
            if stress.startswith("clear"):
                print(m, sum(a.action >= 0), end="  ")
            else:
                valid = a.action >= a.contact
                print(
                    m,
                    np.round(
                        [
                            np.median(lower(a.peak, b.peak)),
                            np.median(lower(a.impulse, b.impulse)),
                            np.median(a.rms - b.rms),
                            np.median(-lower(a.tv, b.tv)),
                            sum(a.peak > 1.01 * b.peak),
                            sum(a.passed),
                            sum((~valid) & (a.action >= 0)),
                            sum(a.action < 0),
                            np.median((a.action - b.contact)[valid])
                            if valid.any()
                            else -1,
                            np.median(a.cells),
                        ],
                        3,
                    ),
                )
        print()


def describe():
    p = read("matched")
    b = select(p, "passive")
    ei = select(p, "ei")
    print("N, last proposal", len(b), max(b.id))
    print(
        "controller, relief, impulse relief, dRMS, dTV%, adverse, passes, early, missing, pre-peak, delay(ms), work(mJ), dwork%, ddose%, spikes, active ticks"
    )
    for name in np.unique(p.method):
        a = select(p, name)
        assert np.array_equal(a.id, b.id)
        hit = a.action >= 0
        timely = (a.action >= a.contact) & (a.action < a.passive_peak)
        valid = a.action >= a.contact
        print(
            name,
            " ".join(
                "%.3f" % v
                for v in [
                    np.median(lower(a.peak, b.peak)),
                    np.median(lower(a.impulse, b.impulse)),
                    np.median(a.rms - b.rms),
                    np.median(-lower(a.tv, b.tv)),
                    sum(a.peak > 1.01 * b.peak),
                    sum(a.passed),
                    sum(hit & ~valid),
                    sum(~hit),
                    sum(timely),
                    np.median((a.action - a.contact)[valid]) if valid.any() else -1,
                    np.median(a.work),
                    np.median(-lower(a.work, b.work)),
                    np.median(-lower(a.dose, b.dose)),
                    np.median(a.cells),
                    np.median(a.active),
                ]
            ),
        )
        if name in ["passive", "guard", "ei"]:
            continue
        print(
            "  vs EI: relief pp, V pp, work mJ, action ms (both)",
            bootstrap((ei.peak - a.peak) / b.peak * 100),
            bootstrap((a.tv - ei.tv) / b.tv * 100),
            bootstrap(a.work - ei.work),
            bootstrap((a.action - ei.action)[valid & (ei.action >= ei.contact)]),
        )
    d = read("challenge")
    for stress in np.unique(d.stress):
        b = select(d, "passive", stress)
        print(stress, "N", len(b), "  relief / adverse / failures or clear responses")
        for m in np.unique(p.method):
            a = select(d, m, stress)
            if stress.startswith("clear"):
                print(m, sum(a.action >= 0), end="  ")
            else:
                print(
                    m,
                    round(np.median(lower(a.peak, b.peak)), 1),
                    sum(a.peak > 1.01 * b.peak),
                    sum(a.passed == 0),
                    end="  ",
                )
        print()


if __name__ == "__main__":
    write("calibration", cases(False), calibrate)
    evaluate(match(True))
    followup(match())
    noise_report()
    describe()
