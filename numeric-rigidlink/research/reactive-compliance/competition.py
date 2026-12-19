"""When can reciprocal inhibition reach the other pool?

Replay the ablation and follow-up ensembles closed-loop. A potential interaction
is an inhibitory volley followed by a positive pre-reset voltage in at least one
opposing E cell of the disconnected circuit. The previous-tick convention
matches network.h. Actual effects are tested on spikes, commands and forces.
"""

import numpy as np
from experiments import episode, placements, write
from analysis import read


def test(case, name, empty=False, options=None):
    traces = np.zeros((600, 64))
    z = {}
    pools = {}
    for m, traj, _, _ in episode(
        case, name, ["ei", "noI"], empty, trace=traces, disturbance=options
    ):
        z[m] = traj
        pools[m] = traces.copy()
    a = pools["ei"]
    b = pools["noI"]

    def cross(side):
        i = 24 + 4 * side
        e = 32 + 12 * (1 - side)
        return (b[:-1, i : i + 4] > 0).any(1) & (b[1:, e : e + 12] > 0).any(1)

    possible = cross(0) | cross(1)
    diff = (a[:, :24] != b[:, :24]).any(1)
    if diff.any():
        # With no positive disconnected voltage under an inhibitory pulse,
        # rectification guarantees identical updates, starting at zero.
        assert np.any(possible[: np.flatnonzero(diff)[0]])
    pos = a[:, :12].sum()
    neg = a[:, 12:24].sum()
    return dict(
        id=case["id"],
        stress=("clear_" if empty else "") + name,
        eplus=int(pos),
        eminus=int(neg),
        inhibitory=int(a[:, 24:32].sum()),
        overlap=possible.sum(),
        changed_spike_ticks=diff.sum(),
        changed_commands=np.count_nonzero(z["ei"][:, 75] != z["noI"][:, 75]),
        max_payout_difference=np.max(abs(z["ei"][:, 75] - z["noI"][:, 75])),
        peak_full=max(z["ei"][:, 73]),
        peak_cut=max(z["noI"][:, 73]),
        release_full=max(abs(z["ei"][:, 75])),
        release_cut=max(abs(z["noI"][:, 75])),
    )


def run(c):
    if c["id"] < 70000:
        return [test(c, "nominal")]
    return [
        test(c, tag, empty, dict(sigma=0.20, corr=corr))
        for tag, corr in [("noisy", 0.0), ("colored", 0.8)]
        for empty in [False, True]
    ]


def summary():
    p = read("competition")
    for st in np.unique(p.stress):
        x = p[p.stress == st]
        print(
            st,
            len(x),
            "I active / both E signs / potential overlap / E train differs / command differs / peak differs / max payout change / clear triggers full, cut",
        )
        print(
            sum(x.inhibitory > 0),
            sum((x.eplus > 0) & (x.eminus > 0)),
            sum(x.overlap > 0),
            sum(x.changed_spike_ticks > 0),
            sum(x.changed_commands > 0),
            sum(x.peak_full != x.peak_cut),
            np.max(x.max_payout_difference),
            sum(x.release_full >= 0.1),
            sum(x.release_cut >= 0.1),
        )


if __name__ == "__main__":
    cases = []
    for seed, n, offset in [(72061, 1024, 30000), (61034, 256, 70000)]:
        for case in placements(seed, n):
            case["id"] += offset
            cases.append(case)
    write("competition", cases, run)
    summary()
