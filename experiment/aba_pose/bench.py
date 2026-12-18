"""Processor-in-the-loop test and passive four-body replay. No motor driver imported."""

import argparse, json, time
from pathlib import Path
import numpy as np
from controller import BASE, COUNT, DT, Loop, NAMES, YAW, history, phase, world_to_model
from mechanics import Twin, markers, rotate, mul, angle


def to_world(m):
    return np.vstack(
        [[0, 0, 0, 0, 0, 0, 1], np.c_[rotate(YAW, m[:, :3]) / 1000, mul(YAW, m[:, 3:])]]
    )


def bench(path, steps, pace):
    plant = Twin("VFP", 0.60)
    plant.m[743:800] *= 1.03
    # Plant-only priming. The policy is created independently and sees none of these loads.
    history(plant, 0, 1.10)
    history(plant, 2, 0.95)
    rng = np.random.default_rng(55)
    loop = Loop()
    last = BASE.copy()
    state = []
    output = []
    zlist = []
    timing = []
    origins = []
    start = time.monotonic()
    for j in range(steps):
        if pace:
            time.sleep(max(0, start + j * DT - time.monotonic()))
        now = time.monotonic()
        y = plant.y.copy()
        m = markers(y)
        m[:, :3] += rng.normal(size=(3, 3)) * 0.25
        m[:, 3:] += rng.normal(size=(3, 4)) * 0.00225
        m[:, 3:] /= np.linalg.norm(m[:, 3:], axis=1)[:, None]
        stamp = now - start if pace else j * DT
        u, goal, index, z = loop.tick(to_world(m), y[-7:-1], last, stamp, stamp, stamp)
        duration = time.monotonic() - now
        output.append(np.r_[u, goal, index])
        state.append(y)
        zlist.append(z)
        timing.append(duration)
        origins.append(stamp)
        if j in [0, 40, 328, 424, 856, 1144, 1432] or j % 144 == 0:
            print(
                "tick",
                j,
                phase(j)[:2],
                "selected",
                index,
                "max ms",
                round(max(timing) * 1000, 1),
                flush=True,
            )
        plant.update(u, DT)
        last = u
    arr = np.stack(output)
    timing = np.array(timing)
    assert np.isfinite(arr[:, :6]).all()
    if steps == COUNT:
        assert all(
            sum(phase(j)[1] == n for j in range(steps)) == 144 for n in range(1, 10)
        )
        assert abs(plant.y[-7:-1] - 0.1).max() < 0.01
    np.savez(
        path,
        state=state,
        output=arr,
        z=zlist,
        timing=timing,
        origins=origins,
        final=plant.y,
    )
    print(
        "timing ms median/p95/p99/max",
        np.percentile(timing * 1000, [50, 95, 99, 100]),
        "over 235ms",
        sum(timing >= 0.235),
        "final loads",
        plant.y[-7:-1],
        flush=True,
    )


def replay(file):
    loop = Loop()
    origin = None
    last = None
    count = 0
    commands = []
    with open(file) as f:
        for line in f:
            e = json.loads(line)
            if e["kind"] == "arm_poses":
                bodies = {b["name"]: b for b in e["bodies"]}
                frame = np.array(
                    [
                        bodies[n]["position_m"] + bodies[n]["quaternion_xyzw"]
                        for n in NAMES
                    ]
                )
                received = e["received_monotonic_s"]
                stamp = e["stamp"] * 1e-9
            if e["kind"] == "sample":
                t = e["received_monotonic_s"]
                if origin is None:
                    origin = t
                if last is None or t >= origin + count * DT:
                    u, _, _, _ = loop.tick(
                        frame, e["load"], e["command"], stamp, received, t
                    )
                    count += 1
                    last = t
                    commands.append(u)
            if e["kind"] == "abort":
                if "stalled" not in e["reason"]:
                    raise RuntimeError(e["reason"])
                try:
                    loop.tick(frame, BASE, BASE, stamp, received, e["t"])
                except RuntimeError as err:
                    print(
                        "recorded stop",
                        err,
                        "age",
                        e["t"] - received,
                        "ticks",
                        count,
                        "peak proposed",
                        np.max(commands),
                    )
                    assert loop.failed and e["t"] - received > 0.235
                    return
                raise AssertionError("missed stall")
    raise AssertionError("incomplete fault fixture")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--replay")
    parser.add_argument("--pace", action="store_true")
    parser.add_argument("--steps", type=int, default=COUNT)
    args = parser.parse_args()
    if args.replay:
        replay(args.replay)
    bench(args.output, args.steps, args.pace)
