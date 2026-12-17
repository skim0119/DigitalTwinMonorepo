"""Read the four-body experiment using the controller receipt clock."""

import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
from scipy.spatial.transform import Rotation as R

MARKS = ("arm_base", "arm_L1", "arm_L3", "arm_tip")
HORIZON = 13.7
GRID = np.linspace(0, HORIZON, 686)


def read(path, until=np.inf):
    samples, poses = [], []
    with path.open() as stream:
        for line in stream:
            x = json.loads(line)
            if x.get("received_monotonic_s", -np.inf) > until:
                break
            if x["kind"] == "schedule":
                plan = x["steps"]
            if x["kind"] == "sample":
                samples.append(x)
            if x["kind"] == "arm_poses":
                poses.append(x)

    def col(data, key):
        return np.asarray([x[key] for x in data])

    def frame(x):
        d = {b["name"]: b for b in x["bodies"]}
        return [d[m]["position_m"] + d[m]["quaternion_xyzw"] for m in MARKS]

    a = np.asarray([frame(x) for x in poses])
    assert np.isfinite(a).all()
    assert (np.diff(col(poses, "stamp")) > 0).all()
    fresh = np.r_[True, (np.diff(a, axis=0) != 0).any(axis=2).all(axis=1)]
    base = R.from_quat(a[:, 0, 3:]).inv()
    p = np.stack(
        [base.apply((a[:, j, :3] - a[:, 0, :3]) * 1000) for j in range(1, 4)], axis=1
    )
    q = np.stack(
        [(base * R.from_quat(a[:, j, 3:])).as_quat() for j in range(1, 4)], axis=1
    )
    clock = "received_monotonic_s"
    out = NS(
        path=path,
        run=int(path.name.split("-")[2]),
        t=col(samples, clock),
        load=col(samples, "load"),
        cmd=col(samples, "command"),
        phase=col(samples, "sequence_phase"),
        scale=col(samples, "scale"),
        pt=col(poses, clock)[fresh],
        p=p[fresh],
        q=q[fresh],
        omitted=int((~fresh).sum()),
        plan=plan,
    )
    assert (np.diff(out.pt) > 0).all() and (np.diff(out.t) > 0).all()
    out.windows = {}
    for name, _, _ in plan:
        if not name.endswith("_observe"):
            continue
        key = name[:-8]
        prep = np.flatnonzero(out.phase == key + "_prepare")
        hold = np.flatnonzero(out.phase == name)
        if not len(hold):
            continue
        out.windows[key] = (prep[0] - 1, hold[-1])
    return out


def interp(t, x, u):
    return np.stack([np.interp(t, u, v) for v in x.T], axis=-1)


def rotgap(q, r):
    return np.rad2deg((R.from_quat(q).inv() * R.from_quat(r)).magnitude())


def start(d, j):
    t = d.t[j]
    end = (d.pt <= t) & (d.pt > t - 0.5)
    window = (d.pt <= t) & (d.pt > t - 1)
    assert end.sum() >= 6 and window.sum() >= 15
    # Align signs at the most recent sample before taking a componentwise median.
    q = d.q[end].copy()
    q[(q * q[-1]).sum(-1) < 0] *= -1
    return NS(
        p=np.median(d.p[end], axis=0),
        q=R.from_quat(np.median(q, axis=0)).as_quat(),
        v=np.polyfit(d.pt[window] - t, d.p[window].reshape(-1, 9), 1)[0].reshape(3, 3),
        f=np.median(d.load[(d.t > t - 0.5) & (d.t <= t)], axis=0),
        age=t - d.pt[end][-1],
    )


def trials(d):
    for key, (i, j) in d.windows.items():
        end = d.t[j]
        rec = np.flatnonzero(d.phase == key + "_recover")
        if not len(rec) or d.t[rec[-1]] - end < HORIZON:
            continue
        sel = (d.pt > end) & (d.pt <= end + HORIZON)
        tip = d.p[sel, 2]
        t = d.pt[sel] - end
        s = start(d, j)
        yield NS(
            name=f"{d.run}_{key}",
            run=d.run,
            key=key,
            block=int(key[1]),
            cond=key[-2:],
            i=i,
            j=j,
            end=end,
            s=s,
            t=t,
            tip=tip,
            xyz=d.p[sel],
            q=d.q[sel],
            path=interp(GRID, np.vstack([s.p[2], tip]), np.r_[0, t]),
        )


def rms(x):
    return np.sqrt(np.mean(np.sum(np.square(x), axis=-1)))


def pairs(episodes):
    for a in episodes:
        if a.cond[0] != "R":
            continue
        for b in episodes:
            if (a.run, a.block, "L" + a.cond[1]) != (b.run, b.block, b.cond):
                continue

            def norm(x):
                return np.linalg.norm(x, axis=-1)

            dp = norm(a.s.p - b.s.p)
            dv = norm(a.s.v - b.s.v)
            angle = rotgap(a.s.q, b.s.q)
            df = max(abs(a.s.f - b.s.f))
            matched = (
                dp.max() <= 2 and angle.max() <= 2 and dv.max() <= 1 and df <= 0.02
            )
            out = dict(
                right=a.name,
                left=b.name,
                matched=bool(matched),
                force_kgf=df,
                raw_mm=rms(a.path - b.path),
                relative_mm=rms(a.path - a.s.p[2] - b.path + b.s.p[2]),
            )
            for key, values in (("mm", dp), ("deg", angle), ("mm_s", dv)):
                out.update(
                    {
                        label + "_" + key: v
                        for label, v in zip(("L1", "L3", "tip"), values)
                    }
                )
            yield out


if __name__ == "__main__":
    trials_all = []
    for f in sorted(Path("raw").glob("transfer-collect*.jsonl")):
        d = read(f)
        print(
            d.run,
            len(d.pt),
            d.omitted,
            np.diff(d.pt).max(),
            d.load.max(),
            d.scale.min(),
        )
        for a in trials(d):
            print(
                a.name,
                np.round(a.s.p[-1], 2),
                round(a.s.age, 3),
                np.ptp(a.path, axis=0).round(2),
                np.round(a.s.v[-1], 2),
            )
            trials_all.append(a)
    for row in pairs(trials_all):
        print(*[x if isinstance(x, str) else round(float(x), 3) for x in row.values()])
