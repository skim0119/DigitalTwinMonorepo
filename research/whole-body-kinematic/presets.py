"""Editable feedforward profiles in motor order, with times on the controller clock."""

import math
import sys

from trajectories import MAX_KNOTS, MAX_SLEW, PEAK, RATE, REST, rig, table

sys.path.insert(0, str(rig.ROOT))
from experiment.calibration import RUNS, program


def staircase(pair, peak, cycles, step, dwell):
    """Exp 1 and 2. The last increment of each leg lands exactly on the endpoint."""
    if type(cycles) is not int or not 1 <= cycles <= 30:
        raise ValueError("Use 1–30 cycles.")
    if not .01 <= step <= PEAK or not .1 <= dwell <= 30:
        raise ValueError("Check step size and dwell.")
    corners = [(0, 0), (peak, 0)]
    if pair:
        corners.extend([(peak, peak), (0, peak)])
    corners.append((0, 0))
    levels = [corners[0]]
    for start, end in zip(corners, corners[1:]):
        for i in range(1, math.ceil(peak / step - 1e-9) + 1):
            progress = min(i * step / peak, 1)
            levels.append(tuple(round(a + (b-a)*progress, 8) for a, b in zip(start, end)))
    for _ in range(cycles):
        for values in levels:
            yield dwell, values


def long_creep(peak):
    """Exp 3 midpoint steps over two 10 s legs with 180 s at peak."""
    base = rig.PRELOAD
    levels = [base + (peak-base)*(i+.5)/25 for i in range(25)]
    yield 30, (base,)
    for value in levels:
        yield .4, (value,)
    yield 180, (peak,)
    for value in reversed(levels):
        yield .4, (value,)
    yield 300, (base,)


def build(options):
    kind = options["kind"]
    ticks, values = [0], [REST.tolist()]

    def add(seconds, row):
        if len(ticks) >= MAX_KNOTS:
            raise ValueError(f"Use fewer cycles or larger steps to fit {MAX_KNOTS} points.")
        ticks.append(ticks[-1] + round(seconds * RATE))
        values.append(row.tolist())

    if kind in RUNS:
        for _, seconds, row in program(kind):
            add(seconds, row)
    else:
        motors, peak = options["motors"], options["peak"]
        if (not 1 <= len(motors) <= 2 or any(type(m) is not int or not 0 <= m < 6 for m in motors)
                or len(set(motors)) != len(motors)):
            raise ValueError("Choose distinct motors.")
        if not rig.PRELOAD < peak <= PEAK:
            raise ValueError(f"Peak must exceed preload and stay within {PEAK} kgf.")
        if kind == "sweep":
            ramp = options["ramp"]
            row = REST.copy()
            row[motors] = peak
            add(2, REST)
            add(ramp, row)
            add(5, row)
            add(ramp, REST)
            add(30, REST)
        else:
            if kind == "staircase":
                levels = staircase(len(motors) == 2, peak, options["cycles"],
                                   options["step"], options["dwell"])
            elif kind == "long_creep" and len(motors) == 1:
                levels = long_creep(peak)
            else:
                raise ValueError("Unknown preset or motor combination.")
            # Replace instantaneous jumps with the shortest permitted linear edge.
            # Charge each edge to its own dwell, preserving level onset times.
            for dwell, targets in levels:
                row = REST.copy()
                row[motors] = targets[:len(motors)]
                edge = math.ceil(max(abs(row - values[-1])) * RATE / MAX_SLEW - 1e-9)
                remaining = round(dwell * RATE) - edge
                if remaining < 0:
                    raise ValueError("Increase dwell or reduce step size to respect the ramp limit.")
                if edge:
                    add(edge / RATE, row)
                if remaining:
                    add(remaining / RATE, row)
            if kind == "staircase":
                add(math.ceil(rig.PRELOAD * RATE / MAX_SLEW) / RATE, REST)
    profile = dict(ticks=ticks, values=values, preset=options)
    table(profile)
    return profile
