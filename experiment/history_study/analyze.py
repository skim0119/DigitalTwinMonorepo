"""Run in a directory with raw/ containing the original JSONL files."""

import csv
from pathlib import Path
import numpy as np
from recordings import read, pairs, trials, interp, rms, GRID
from forecast import forecast, tip, measured, initial
from observer import predict, verify


def write(path, entries):
    with Path(path).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(entries[0]))
        w.writeheader()
        w.writerows(entries)


def score(a, tracks):
    for name, y in tracks.items():
        e = interp(a.t, y, GRID) - a.tip
        yield dict(
            trial=a.name,
            run=a.run,
            block=a.block,
            condition=a.cond,
            complete_block=a.balanced,
            method=name,
            rms_mm=rms(e),
            last2_mm=rms(e[a.t >= 11.7]),
            active_mm=rms(e[a.t < 7.7]),
            offset_mm=np.linalg.norm(y[0] - a.s.p[2]),
            motion_mm=rms(e - y[0] + a.s.p[2]),
        )


def main():
    episodes = []
    metrics = []
    estimates = []
    arrays = dict(grid=GRID)
    prev = {}
    pairs_same = []
    for path in sorted(Path("raw").glob("transfer-collect*.jsonl")):
        d = read(path)
        k, x0 = initial(d)
        print(
            path.name,
            len(d.pt),
            "frames",
            d.omitted,
            "dropped",
            np.diff(d.pt).max(),
            "max gap",
        )
        print("State carry vs stock", verify(x0, measured(d, k, k + 500)), flush=True)
        full = list(trials(d))
        bykey = {a.key: a for a in full}
        for a in full:
            a.balanced = sum(b.block == a.block for b in full) == 4
        for f in forecast(d):
            if f.key not in bykey:
                continue
            a = bykey[f.key]
            print(a.name, flush=True)
            estimates.append(dict(trial=a.name, n=len(a.t), age_s=a.s.age, **f.stats))
            tracks = f.tracks
            if (a.block - 1, a.cond) in prev:
                p = prev[a.block - 1, a.cond]
                b = prev[a.block - 1, ("R" if a.cond[0] == "L" else "L") + a.cond[1]]
                tracks["same_prep"] = a.s.p[2] + p
                tracks["pooled"] = a.s.p[2] + 0.5 * (p + b)
                tracks["opposite_prep"] = a.s.p[2] + b
            if a.balanced:
                prev[a.block, a.cond] = a.path - a.s.p[2]
            # Replay is explicitly post-hoc. It cannot influence any prediction.
            stop = d.t.searchsorted(a.end + GRID[-1])
            realized = measured(d, a.j, stop)
            for name in ("fixed", "observer", "visible"):
                r = (
                    predict(f.visible, realized)
                    if name == "visible"
                    else predict(f.x0, realized, f.incoming[name])
                )
                tracks["replay_" + name] = interp(GRID, tip(r), realized[:, 0])
            for key, x in dict(
                **tracks,
                truth=a.path,
                start=a.s.p,
                velocity=a.s.v,
                load=f.load,
                recorded=interp(GRID, d.load[a.j : stop + 1], realized[:, 0]),
                sample_s=a.t,
                tip=a.tip,
            ).items():
                arrays[a.name + "_" + key] = x
            metrics.extend(score(a, tracks))
            for b in episodes:
                if a.cond == b.cond:
                    pairs_same.append(
                        dict(
                            a=a.name,
                            b=b.name,
                            balanced=a.balanced and b.balanced,
                            raw_mm=rms(a.path - b.path),
                            relative_mm=rms(a.path - a.s.p[2] - b.path + b.s.p[2]),
                        )
                    )
            episodes.append(a)
    write("scores.csv", metrics)
    write("states.csv", estimates)
    write("pairs.csv", list(pairs(episodes)))
    write("repeat.csv", pairs_same)
    np.savez_compressed("predictions.npz", **arrays)
    for label, pick in (
        ("all", lambda x: True),
        ("balanced", lambda x: x["complete_block"]),
        ("later", lambda x: x["complete_block"] and x["block"] > 1),
    ):
        print(label)
        for name in dict.fromkeys(x["method"] for x in metrics):
            sub = [x for x in metrics if x["method"] == name and pick(x)]
            print(
                f"{name:19} {len(sub):2}",
                np.mean(
                    [
                        [r[k] for k in ("rms_mm", "last2_mm", "active_mm", "offset_mm")]
                        for r in sub
                    ],
                    axis=0,
                ).round(3),
            )


if __name__ == "__main__":
    main()
