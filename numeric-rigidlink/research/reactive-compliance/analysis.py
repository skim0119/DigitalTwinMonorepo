"""Paired summaries with a placement-level bootstrap."""

import numpy as np
from experiments import METHODS, STRESS, DATA


def read(name):
    return np.genfromtxt(
        DATA / (name + ".csv"), delimiter=",", names=True, dtype=None, encoding="utf8"
    ).view(np.recarray)


def select(a, m="lif", stress="nominal"):
    return a[(a.method == m) & (a.stress == stress)]


def lower(a, b):
    return 100 * (1 - a / b)


def bootstrap(x, stat=np.median):
    g = np.random.default_rng(343)
    means = stat(g.choice(x, size=(10000, len(x))), axis=1)
    return np.round([stat(x), *np.percentile(means, [2.5, 97.5])], 4)


def report():
    p = read("paired")
    b = select(p, "passive")
    a = select(p)
    print(
        "N, last, smallest force, gap, start",
        len(a),
        max(a.id),
        min(b.peak),
        min(p.gap),
        min(p.start),
    )
    print(
        "method, med F, reduced peak % & impulse %, RMS & change, speed & change %, improved >1%, worse >1%, pass, events, release, tension, max increase %"
    )
    for m in METHODS:
        z = select(p, m)
        assert np.array_equal(z.id, b.id)
        h = lower(z.peak, b.peak)
        print(
            m,
            " ".join(
                f"{v:.3f}"
                for v in [
                    np.median(z.peak),
                    np.median(h),
                    np.median(lower(z.impulse, b.impulse)),
                    np.median(z.rms),
                    np.median(z.rms - b.rms),
                    np.median(z.speed),
                    np.median(lower(z.speed, b.speed)),
                    sum(h > 1),
                    sum(h < -1),
                    sum(z.passed),
                    np.median(z.active),
                    np.median(z.release),
                    np.max(z.tension),
                    -min(h),
                ]
            ),
        )
    for k in ["peak", "impulse", "rms", "speed", "lag", "duration", "tension"]:
        print(
            k,
            "before,after,change,relief%,mean change",
            np.median(b[k]),
            np.median(a[k]),
            bootstrap(a[k] - b[k]),
            bootstrap(lower(a[k], b[k])),
            bootstrap(a[k] - b[k], np.mean),
        )
    h = lower(a.peak, b.peak)
    print("by station: n, med peak, reduction% and impulse%, rms delta, worse,pass")
    for lo in [0.4, 0.6, 0.8]:
        ix = (a.s >= lo) & (a.s < lo + 0.2)
        print(
            lo,
            sum(ix),
            np.round(
                [
                    np.median(b.peak[ix]),
                    np.median(h[ix]),
                    np.median(lower(a.impulse[ix], b.impulse[ix])),
                    np.median(a.rms[ix] - b.rms[ix]),
                    sum(h[ix] < -1),
                    sum(a.passed[ix]),
                ],
                3,
            ),
        )
    print("worst", a[h.argmin()], b[h.argmin()])
    print(
        "max rise",
        np.max(a.peak - b.peak),
        "events min/max",
        min(a.active),
        max(a.active),
        "false early",
        sum((a.first >= 0) & (a.first <= a.onset)),
        "max slack",
        max(a.slack),
    )
    p = read("stress")
    print(
        "stress N peak% impulse% rms delta, worse, pass, min gap, med spikes, prop peak%, max rise"
    )
    for st in STRESS:
        a, b, c = [select(p, m, st) for m in ["lif", "passive", "prop12"]]
        h = lower(a.peak, b.peak)
        print(
            st,
            len(a),
            np.round(
                [
                    np.median(h),
                    np.median(lower(a.impulse, b.impulse)),
                    np.median(a.rms - b.rms),
                    sum(h < -1),
                    sum(a.passed),
                    min(a.gap),
                    np.median(a.active),
                    np.median(lower(c.peak, b.peak)),
                    max(a.peak - b.peak),
                ],
                3,
            ),
        )
    p = read("clear")
    for m in ["lif", "prop12"]:
        for st in ["nominal", "noisy", "drift"]:
            a = select(p, m, st)
            print(
                "clear",
                m,
                st,
                sum(a.release > 0),
                np.median(a.active),
                np.median(a.rms),
                max(a.rms),
            )


def followup():
    for name, methods in [
        ("confirm", ["lif", "smooth", "rate"]),
        (
            "guard",
            [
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
    ]:
        p = read(name)
        b = select(p, "passive")
        print(
            name,
            len(b),
            b.id.max(),
            "median peak, relief, impulse relief, RMS change, speed relief, variation change %, increased >1%, improved >1%, passes, events, worst relief",
        )
        for m in methods:
            a = select(p, m)
            h = lower(a.peak, b.peak)
            print(
                m,
                " ".join(
                    "%.3f" % v
                    for v in (
                        np.median(a.peak),
                        np.median(h),
                        np.median(lower(a.impulse, b.impulse)),
                        np.median(a.rms - b.rms),
                        np.median(lower(a.speed, b.speed)),
                        -np.median(lower(a.tv, b.tv)),
                        sum(h < -1),
                        sum(h > 1),
                        sum(a.passed),
                        np.median(a.active),
                        min(h),
                    )
                ),
            )
    a = select(p, "guard")
    for key in ["peak", "impulse", "speed", "tv", "rms"]:
        print(key, bootstrap(lower(a[key], b[key])), bootstrap(a[key] - b[key]))
    print(
        "nominal guard early events",
        sum((a.first >= 0) & (a.first <= a.onset)),
        "gap",
        min(a.gap),
        min(b.gap),
        "payout",
        np.median(a.release),
        max(a.release),
        "active ticks",
        np.median(a["update"]),
    )
    p = read("transfer")
    print(
        "transfer: N, relief, impulse relief, RMS change, adverse peaks, passive and gated passes, worst rise N"
    )
    for st in STRESS:
        a, b = [select(p, m, st) for m in ["guard", "passive"]]
        h = lower(a.peak, b.peak)
        print(
            st,
            len(a),
            " ".join(
                "%.3f" % v
                for v in (
                    np.median(h),
                    np.median(lower(a.impulse, b.impulse)),
                    np.median(a.rms - b.rms),
                    sum(h < -1),
                    sum(b.passed),
                    sum(a.passed),
                    max(a.peak - b.peak),
                )
            ),
        )
    for m in ["passive", "guard"]:
        a, b = select(p, m), select(p, m, "finer")
        print("refinement", m, np.percentile(abs(lower(a.peak, b.peak)), [50, 95, 100]))

    blank = read("blank")
    for m in ["rate", "guard"]:
        for st in ["nominal", "noisy", "drift", "recalibrated"]:
            z = select(blank, m, st)
            print(st, m, sum(z.release > 0), np.median(z.rms), max(z.rms))


def geometry():
    p = read("guard")
    a, b = select(p, "guard"), select(p, "passive")
    h = lower(a.peak, b.peak)
    print("C: unchanged peaks, event percentiles, max RMS, maximum overlap")
    print(
        sum(h == 0),
        np.percentile(a.active, [5, 50, 95]),
        max(a.rms),
        -min(min(a.gap), min(b.gap)),
    )
    print("group, n, median peak relief, paired RMS change")
    for name, mask in [
        ("proximal", a.s < 0.6),
        ("middle", (a.s >= 0.6) & (a.s < 0.8)),
        ("distal", a.s >= 0.8),
        ("inside", a.f < -0.25),
        ("center", abs(a.f) <= 0.25),
        ("outside", a.f > 0.25),
        ("small", a.R < 12),
        ("large", a.R >= 18),
    ]:
        print(name, sum(mask), np.median(h[mask]), np.median((a.rms - b.rms)[mask]))
    p = read("paired")
    a = select(p)
    d = read("diagnostic")
    print("A: station, median coefficient norm, median first-event delay in ms")
    for lo in [0.4, 0.6, 0.8]:
        ix = (a.s >= lo) & (a.s < lo + 0.2) & (a.active > 0)
        print(
            lo,
            np.median(d.trigger_coupling[ix]),
            np.median(a.first[ix] - a.onset[ix]) * 10,
        )
    p = read("transfer")
    for st in ["friction", "rough"]:
        a, b = select(p, "guard", st), select(p, "passive", st)
        print(st, "rescued/lost", sum(a.passed > b.passed), sum(a.passed < b.passed))
        for i in np.flatnonzero((a.passed != b.passed) | (a.peak > 1.01 * b.peak)):
            print(
                "id,s,R,min radius,before,after",
                a.id[i],
                a.s[i],
                a.R[i],
                a.rmin[i],
                b.peak[i],
                a.peak[i],
            )


if __name__ == "__main__":
    report()
    followup()
    geometry()
