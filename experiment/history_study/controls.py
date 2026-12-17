"""Secondary checks for starting bias, sampling, state components and repeatability.

These checks were designed after seeing the main comparison. None refits Case 13.
"""

from pathlib import Path
from collections import defaultdict
from itertools import combinations
import numpy as np

from analyze import write, score
from recordings import read, trials, GRID, rms, rotgap, interp
from forecast import (
    initial,
    register,
    next_input,
    rows,
    measured,
    tip,
    markers,
    forecast,
)
from observer import predict, correct


def check():
    z = np.load("predictions.npz")
    extras = []
    quality = []
    matches = []
    controls = {}
    bank = defaultdict(dict)
    all_cases = []
    for path in sorted(Path("raw").glob("transfer-collect*.jsonl")):
        d = read(path)
        k, x0 = initial(d)
        cases = list(trials(d))
        predictions = forecast(d)
        last = None
        for a in cases:
            f = next(predictions)
            assert a.key == f.key
            a.previous = last
            last = a.cond
            all_cases.append(a)
            a.balanced = sum(b.block == a.block for b in cases) == 4
            y0 = a.s.p[2]
            x = register(a.s.p, a.s.q, x0[76:90].reshape(2, 7))
            u = next_input(d, a.key, a.j)
            horizon = rows(GRID, u)
            # Geometry-only with prior static equilibration and translation.
            steady = predict(x, rows(np.array([0.0, 60.0]), np.tile(a.s.f, (2, 1))))
            settled = tip(predict(x, horizon, steady.state))
            tracks = dict(settled=y0 + (settled - settled[0]))
            # Use only the last half-second geometry with the same mechanical
            # history and force input. No previous measurement corrections.
            carry = predict(x0, measured(d, k, a.i))
            obs, w = markers(d, a.i, a.j)
            recent = d.t[a.i : a.j + 1] > a.end - 0.5
            fit, _ = correct(
                x0, measured(d, a.i, a.j), carry.state, obs, w * recent[:, None]
            )
            tracks["snapshot"] = tip(predict(x0, horizon, fit.state))
            fit, _ = correct(x0, measured(d, a.i, a.j), carry.state, obs, w)
            tracks["local_window"] = tip(predict(x0, horizon, fit.state))
            # Controlled state deletions at forecast origin, holding q and ref fixed.
            for name, sl in [
                ("without_Maxwell_state", slice(11, 17)),
                ("without_friction_state", slice(17, 23)),
                ("without_both", slice(11, 23)),
            ]:
                state = f.incoming["observer"].copy()
                state[:, sl] = 0
                tracks[name] = tip(predict(x0, horizon, state))
            if a.block > 1:
                candidates = [
                    b for b in bank[a.block - 1].values() if b.cond[1] == a.cond[1]
                ]
                assert len(candidates) == 2
                b = min(candidates, key=lambda v: np.linalg.norm(y0 - v.s.p[2]))
                tracks["nearest"] = y0 + (b.path - b.s.p[2])
                quality_same = int(b.cond == a.cond)
            else:
                quality_same = ""
            if a.balanced:
                bank[a.block][a.cond] = a
            for name, val in tracks.items():
                controls[a.name + "_" + name] = val
            extras.extend(score(a, tracks))
            idx = (d.t > a.end) & (d.t <= a.end + GRID[-1])
            step = np.diff(np.r_[0, a.t, GRID[-1]])
            force = interp(GRID, d.load, d.t - a.end)
            quality.append(
                dict(
                    trial=a.name,
                    nearest_same=quality_same,
                    max_gap_s=step.max(),
                    frame_count=len(a.t),
                    max_angle_step_deg=max(
                        np.max(rotgap(a.q[:-1, j], a.q[1:, j])) for j in range(3)
                    ),
                    min_scale=d.scale[idx].min(),
                    max_command_kgf=d.cmd[idx].max(),
                    max_force_kgf=d.load[idx].max(),
                    lag_error_kgf=np.sqrt(np.mean((u - force) ** 2)),
                    **{
                        name + "_uniform_mm": rms(v - a.path)
                        for name, v in f.tracks.items()
                    },
                )
            )
            print(a.name, flush=True)
    for a, b in combinations(all_cases, 2):
        if a.cond != b.cond:
            continue
        pos = max(np.linalg.norm(a.s.p - b.s.p, axis=-1))
        ang = max(rotgap(a.s.q, b.s.q))
        vel = max(np.linalg.norm(a.s.v - b.s.v, axis=-1))
        tension = max(abs(a.s.f - b.s.f))
        match = pos <= 2 and ang <= 2 and vel <= 1 and tension <= 0.02
        previous = (
            "unknown"
            if not a.previous or not b.previous or a.run != b.run
            else ("same" if a.previous[0] == b.previous[0] else "different")
        )
        matches.append(
            dict(
                a=a.name,
                b=b.name,
                matched=match,
                prior_prep=previous,
                pos_mm=pos,
                ang_deg=ang,
                vel_mm_s=vel,
                tension_kgf=tension,
                delta_mm=rms(a.path - a.s.p[2] - b.path + b.s.p[2]),
            )
        )
    write("controls.csv", extras)
    write("quality.csv", quality)
    write("within.csv", matches)
    np.savez_compressed("controls.npz", **controls)
    for name in dict.fromkeys(x["method"] for x in extras):
        for label, pick in (
            ("all", lambda x: True),
            ("later", lambda x: x["complete_block"] and x["block"] > 1),
        ):
            sub = [x for x in extras if x["method"] == name and pick(x)]
            print(name, label, len(sub), np.mean([r["rms_mm"] for r in sub]))
    print(
        "Nearest tip picked same condition",
        sum(x["nearest_same"] or 0 for x in quality),
    )
    for x in quality:
        if x["nearest_same"] == 1:
            np.testing.assert_allclose(
                z[x["trial"] + "_same_prep"],
                controls[x["trial"] + "_nearest"],
                atol=1e-9,
            )


if __name__ == "__main__":
    check()
