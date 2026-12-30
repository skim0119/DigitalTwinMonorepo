"""Editable feedforward profiles in motor order, with times on the controller clock."""

import math
import sys

from trajectories import MAPPING, MAX_KNOTS, MAX_SLEW, PAIRS, PEAK, RATE, REST, rig, table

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


def characterization(kind, peak, ramp):
    """Piecewise linear legs as (seconds, primary target, partner target)."""
    low = rig.PRELOAD
    if kind == "triangle":
        return [(ramp, peak, low), (ramp, low, low)]
    if kind == "conditioning":
        return [(3, value, low) for _ in range(30) for value in (2.5, low)]
    if kind == "progressive":
        return [(3, value, low) for level in (1, 2, 3, 2, 1)
                for _ in range(5) for value in (level, low)]
    if kind == "nested":
        return [(5, value, low) for value in (3, 1, 2.5, 1.5, 2, low)]
    if kind == "history":
        return [(5, 1.5, low), (10, 1.5, low), (5, 3, low),
                (5, 1.5, low), (10, 1.5, low), (5, low, low)]
    if kind == "order":
        return [(4, 1.5, low), (4, 1.5, 1.5), (5, 1.5, 1.5), (4, low, low),
                (10, low, low), (4, low, 1.5), (4, 1.5, 1.5), (5, 1.5, 1.5), (4, low, low)]
    if kind == "reversal":
        return [(3, peak, low), (5, low, peak), (3, low, low)]
    if kind == "coactivation":
        return [(3, peak, peak), (5, peak, peak), (3, low, low)]
    raise ValueError("Unknown characterization pattern.")


def suite():
    """A single ordered catalog supplies both editable previews and fixed batches."""
    for i in MAPPING[:2]:
        for ramp in (60, 30, 10, 3):
            yield "Figure 2", f"Triangle · {ramp} s per leg", dict(kind="triangle", motors=[i], peak=3.5, ramp=ramp)
        yield "Figure 2", "Breakaway · 60 s per leg", dict(kind="triangle", motors=[i], peak=1, ramp=60)
        for peak in (.5, 1.5, 3):
            yield "Figure 2", "Creep", dict(kind="long_creep", motors=[i], peak=peak)
        for kind, title in [("nested", "Nested loops"), ("history", "Loading history"),
                            ("conditioning", "Shakedown · 30 cycles"), ("progressive", "Progressive · 25 cycles")]:
            yield "Figure 2", title, dict(kind=kind, motors=[i])
        yield "Figure 2", "Loading order", dict(kind="order", motors=[i, MAPPING[2]])
    for i in MAPPING:
        for peak in (.5, 1.5, 3):
            yield "Canonical", "Ramp and hold", dict(kind="sweep", motors=[i], peak=peak, ramp=5)
        yield "Canonical", "Staircase", dict(kind="staircase", motors=[i], peak=2.5, step=.25, dwell=2, cycles=1)
        if i not in MAPPING[:2]:
            for ramp in (3, 60):
                yield "Canonical", f"Triangle · {ramp} s per leg", dict(kind="triangle", motors=[i], peak=3.5, ramp=ramp)
            yield "Canonical", "Creep", dict(kind="long_creep", motors=[i], peak=1.5)
    for i, j in PAIRS:
        for motors in ([i, j], [j, i]):
            yield "Canonical", "Reversal", dict(kind="reversal", motors=motors, peak=2.5)
        for peak in (1, 2):
            yield "Canonical", "Co-contraction", dict(kind="coactivation", motors=[i, j], peak=peak)
    for direction in (1, -1):
        for period in (12, 24):
            for peak in (1, 2.5):
                title = "Forward" if direction == 1 else "Reverse"
                yield "Canonical", f"{title} rotation · {period} s", dict(
                    kind="rotation", direction=direction, period=period, peak=peak)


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
    elif kind == "rotation":
        period, direction = options["period"], options["direction"]
        if period not in (12, 24) or direction not in (-1, 1):
            raise ValueError("Invalid rotation speed or direction.")
        add(2, REST)
        for step in range(73):
            row = REST.copy()
            for k, motor in enumerate(MAPPING):
                angle = math.tau * (k / 6 - direction * step / 24)
                row[motor] += (options["peak"] - rig.PRELOAD) * max(0, math.cos(angle))
            add(period / 24 if step else 3, row)
        add(3, REST)
        add(30, REST)
    else:
        motors, peak = options["motors"], options.get("peak", PEAK)
        if (not 1 <= len(motors) <= 2 or any(type(m) is not int or not 0 <= m < 6 for m in motors)
                or len(set(motors)) != len(motors)):
            raise ValueError("Choose distinct motors.")
        if not rig.PRELOAD < peak <= PEAK:
            raise ValueError(f"Peak must exceed preload and stay within {PEAK} kgf.")
        if kind not in ("sweep", "staircase", "long_creep"):
            paired = kind in ("order", "coactivation", "reversal")
            if len(motors) != 1 + paired:
                raise ValueError("Check the number of active motors.")
            add(2, REST)
            for seconds, a, b in characterization(kind, peak, options.get("ramp")):
                row = REST.copy()
                row[motors] = (a, b)[:len(motors)]
                add(seconds, row)
            add(30, REST)
        elif kind == "sweep":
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


def catalog():
    cases = {}
    for group, title, options in suite():
        profile = build(options)
        joiner = {"order": " ↔ ", "reversal": " → "}.get(options["kind"], " + ")
        motors = joiner.join(f"M{i+1}" for i in options.get("motors", []))
        peak = max(map(max, profile["values"]))
        name = " · ".join(filter(None, (title, motors, f"{peak:g} kgf")))
        cases[name] = dict(group=group, seconds=profile["ticks"][-1] / RATE, peak=peak, options=options)
    return cases
