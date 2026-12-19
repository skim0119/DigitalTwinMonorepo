"""Paired fast sensory LIF study. Run with make sensory from this directory."""

import numpy as np

from compare import cases
from experiments import episode, write
from primary import MAIN, REFERENCE, SHAPES, compound_cases, ensemble, obstacle
from study import metrics

FAST = dict(MAIN, mode=23, strength=3.0)
PAIR = dict(ei=MAIN, fast=FAST)
VARIANTS = dict(ei=MAIN, single_input=dict(FAST, mode=24), fast=FAST)
CONTROLS = dict(original=REFERENCE["original"], **VARIANTS)


def first(x, dt):
    hit = np.flatnonzero(x)
    return float(hit[0] * dt) if hit.size else -1.0


def trial(
    case, controls=CONTROLS, tag="nominal", shape="sphere", clear=False, sigma=0.04
):
    trace = np.empty((600, 64))
    sensory = np.empty((600, 12))
    samples = np.empty((2400, 2))
    balls = None if shape == "sphere" else obstacle(case, shape)
    rows = []
    for method, z, ref, _ in episode(
        case,
        methods=["passive", *controls],
        overrides=controls,
        empty=clear,
        disturbance=dict(sigma=sigma),
        spiking=True,
        trace=trace,
        sensory=sensory,
        samples=samples,
        balls=balls,
    ):
        v = metrics(z, ref)
        force, payout = samples.T
        if method == "passive":
            contact = first(force > 0, 2.5)
        assert np.isfinite(samples).all() and np.isfinite(sensory).all()
        assert force.max() == v["peak"]
        rows.append(
            dict(
                case,
                method=method,
                stress=tag,
                contact=contact,
                sense=first(sensory[:, :6].any(axis=1), 10),
                excite=first(trace[:, :24].any(axis=1), 10),
                action=first(abs(payout) >= 0.1, 2.5),
                afferent=int(sensory[:, :6].sum()),
                reflex=int(trace[:, :32].sum()),
                peak=v["peak"],
                impulse=v["impulse"],
                passed=v["passed"],
                rms=v["rms"],
                travel=abs(np.diff(payout)).sum(),
                variation=400 * abs(np.diff(force, 2)).sum(),
            )
        )
    return rows


def pilot(c):
    return trial(
        c, dict(ei=MAIN, **{f"g{g}": dict(FAST, strength=g) for g in [0.5, 1, 2, 3]})
    )


def catch(c):
    return [
        r
        for sigma in [0.04, 0.08, 0.20]
        for r in trial(
            c, VARIANTS, f"clear{round(100 * sigma)}", clear=True, sigma=sigma
        )
    ]


def shapes(c):
    return [
        r for shape in ("sphere", *SHAPES) for r in trial(c, VARIANTS, shape, shape)
    ]


if __name__ == "__main__":
    write("sensory_dev", cases(False), pilot)
    write("sensory_test", cases(), trial)
    write("sensory_new", ensemble(91673, 1024, 201000), trial)
    write("sensory_clear", ensemble(82551, 128, 180000), catch)
    write("sensory_catch", ensemble(91674, 256, 205000), catch)
    write("sensory_shapes", compound_cases(), shapes)
