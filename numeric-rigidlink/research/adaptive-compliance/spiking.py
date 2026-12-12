"""Paired rate and spike trials with common world coordinates and sensor draws."""

import numpy as np
from experiments import episode, write, placements
from compare import cases
from study import metrics, sim
from analysis import read, select, lower, bootstrap


def trial(case):
    rows = []
    for order in (0, 4, 3):
        spiking = bool(order)
        trace = np.zeros((600, 64))
        work = np.zeros((600, 4))
        ring = np.empty((2400, 120), np.uint8) if spiking else None
        for m, z, ref, center in episode(
            case,
            methods=["passive", "ei"],
            spiking=spiking,
            poles=order or 4,
            events=ring,
            trace=trace,
            account=work,
        ):
            if not spiking:
                baseline = ref
                position = center
            else:
                np.testing.assert_array_equal(position, center)
                ticks, cells = np.nonzero(ring)
                np.testing.assert_array_equal(ticks, np.arange(0, 2400, 20))
                np.testing.assert_array_equal(cells, np.arange(120))
            if m == "passive":
                i = np.flatnonzero(z[:, 73] > 0)[0]
                contact = 10 * i + 2.5 * work[i, 2]
            hit = np.flatnonzero(abs(z[:, 75]) >= 0.10)
            tip = np.linalg.norm(ref[:, 66:69] - baseline[:, 66:69], axis=1)
            rows.append(
                dict(
                    id=case["id"],
                    method=m,
                    stress={0: "rate", 4: "lif", 3: "three"}[order],
                    **metrics(z, baseline),
                    free_max=tip.max(),
                    free_rms=np.mean(tip**2) ** 0.5,
                    free_tv=metrics(ref, baseline)["tv"],
                    work=work[:, 0].sum(),
                    contact=contact,
                    action=hit[0] * 10 if hit.size else -1,
                    cells=int(trace[:, :32].sum()),
                    ring=int(ring.sum()) if spiking else 0,
                )
            )
    return rows


def report():
    p = read("spiking")
    h = []
    print("three-stage free TV", np.median(select(p, "ei", "three").free_tv))
    for key in ["rate", "lif"]:
        a, b = select(p, "ei", key), select(p, "passive", key)
        assert len(a) == 1024 and np.array_equal(a.id, b.id)
        h.append(lower(a.peak, b.peak))
        print(
            key,
            "max free error, median free RMS, free TV",
            max(a.free_max),
            np.median(a.free_rms),
            np.median(a.free_tv),
        )
        print(
            "relief impulse RMS TV delay missed adverse pass spikes work",
            np.median(h[-1]),
            np.median(lower(a.impulse, b.impulse)),
            np.median(a.rms),
            np.median(-lower(a.tv, b.tv)),
            np.median(a.action - a.contact),
            sum(a.action < 0),
            sum(h[-1] < -1),
            a.passed.sum(),
            b.passed.sum(),
            np.median(a.cells),
            np.median(a.work),
        )
    print("relief difference pp", bootstrap(h[1] - h[0]))
    print(
        "abs peak diff N",
        np.percentile(abs(select(p, "ei", "rate").peak - a.peak), [50, 95, 100]),
    )
    print(
        "free TV change", np.median(-lower(a.free_tv, select(p, "ei", "rate").free_tv))
    )


def verify():
    rates = np.empty((600, 8))
    ring = np.empty((2400, 120), np.uint8)
    sim(spiking=True, events=ring, rhythm=rates)
    # Independent reconstruction from emissions, no oscillator phase input.
    seq = np.tile(ring, (2, 1))
    h = 1 + 63 * (1 - np.exp(-2j * np.pi / 2400))
    d = seq @ (20 * h**4 * np.exp(1j * (np.arange(120) * np.pi / 60 - 3 * np.pi)))
    for _ in range(4):
        z = 0j
        for i, val in enumerate(d):
            z += (val - z) / 64
            d[i] = z
    np.testing.assert_allclose(
        rates[:, 0] + 1j * rates[:, 1], d[2403::4], atol=1e-12, rtol=0
    )
    assert ring.sum() == 120 and np.all(ring[::20].diagonal())
    report()
    hold = read("spike_holdout")
    relief = []
    for key in ["rate", "lif"]:
        a, b = select(hold, "ei", key), select(hold, "passive", key)
        assert len(a) == 256 and np.all(a.passed) and np.all(b.passed)
        np.testing.assert_array_equal(a.id, b.id)
        relief.append(lower(a.peak, b.peak))
        print(
            "New placements",
            key,
            np.median(relief[-1]),
            max(a.free_max),
            np.median(a.free_tv),
        )
    print("Held out relief difference", bootstrap(relief[1] - relief[0]))


if __name__ == "__main__":
    write("spiking", cases(), trial)
    hold = placements(61035, 256)
    for c in hold:
        c["id"] += 80000
    write("spike_holdout", hold, trial)
    verify()
