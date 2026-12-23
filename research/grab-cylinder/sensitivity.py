"""Perturb the target while holding the seed 47 dynamic commands fixed."""

from dataclasses import replace

import numpy as np
from target import sample
from policy import DEMO, passed, run, summary


def probes(o, step):
    for sign in (-1, 1):
        d = sign * step
        for i, offset in enumerate(np.eye(3) * d):
            yield (
                f"{'XYZ'[i]} {d:+g} mm",
                replace(o, position_mm=(o.position_mm + offset).tolist()),
            )
        # Tilt and azimuth are the two independent orientation parameters.
        for i in (0, 2):
            rot = np.asarray(o.rotation_deg) + d * np.eye(3)[i]
            yield f"R{'XYZ'[i]} {d:+g} deg", replace(o, rotation_deg=rot.tolist())
        yield f"Radius {d:+g} mm", replace(o, radius_mm=o.radius_mm + d)


def main():
    o = sample(47)
    cases = [
        (f"Friction {mu:g}", replace(o, friction=mu))
        for mu in (0.0, 0.2, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.8)
    ]
    for size in (0.5, 1.0, 2.0, 3.0):
        cases.extend(probes(o, size))
    for name, case in cases:
        result = summary(run(case, DEMO))
        print(
            f"{name:18s}  {'pass' if passed(result) else 'fail'}  "
            f"{result['min_span_deg']:6.1f} deg min  "
            f"{result['release_gap_mm']:5.1f} mm clear"
        )


if __name__ == "__main__":
    main()
