"""Convenience arrays and conservative reuse masks, separate from the fixed analysis."""

import json
from pathlib import Path
import numpy as np
from recordings import read, rotgap, trials, MARKS


def export(path):
    d = read(path)
    # Index the last available frame at each control sample. Never fill from the future.
    idx = np.searchsorted(d.pt, d.t, side="right") - 1
    assert (idx >= 0).all()
    age = d.t - d.pt[idx]
    assert (age >= 0).all()
    new = np.r_[True, np.diff(idx) > 0]
    dt = np.diff(d.pt, prepend=d.pt[0])
    jumps = np.vstack(
        [
            np.zeros(3),
            np.stack([rotgap(d.q[:-1, j], d.q[1:, j]) for j in range(3)], axis=-1),
        ]
    )
    # Antipodal quaternions describe the same orientation. A physical flip
    # cannot be fixed this way. Require inspection if a large jump is seen.
    if jumps.max() > 45:
        raise ValueError("Review orientation discontinuity before exporting")
    q = d.q.copy()
    minus = (q[1:] * q[:-1]).sum(-1) < 0
    q[1:] *= np.cumprod(np.where(minus, -1, 1), axis=0)[..., None]
    assert ((q[1:] * q[:-1]).sum(-1) >= 0).all()
    lost = age > 0.1
    uncertain = (~lost) & ((age > 0.05) | ((dt[idx] > 0.10) & new))
    w = np.where(~new | lost, 0.0, np.where(uncertain, 0.25, 1.0))
    finished = [a.key for a in trials(d)]
    kept = np.isin([ph[:5] for ph in d.phase], finished)
    t0 = d.t[0]
    content = dict(
        marker=np.array(MARKS[1:]),
        t_s=d.t - t0,
        phase=d.phase,
        completed_trial=kept,
        command_kgf=d.cmd,
        force_kgf=d.load,
        command_scale=d.scale,
        pose_t_s=d.pt - t0,
        xyz_mm=d.p,
        xyzw=q,
        angle_step_deg=jumps,
        pose_index=idx,
        age_s=age,
        fresh=new,
        lost=lost,
        uncertain=uncertain,
        weight=w,
        forecast_onsets_s=np.array([d.t[d.windows[k][1]] - t0 for k in finished]),
        completed_keys=np.array(finished),
    )
    np.savez_compressed(f"run{d.run}.npz", **content)
    return dict(
        source=path.name,
        samples=len(idx),
        poses=len(q),
        valid_trials=len(finished),
        fresh=int(new.sum()),
        max_angle_step_deg=float(jumps.max()),
        sign_transitions=int(minus.sum()),
        lost=int(lost.sum()),
        uncertain=int(uncertain.sum()),
        max_force_kgf=float(d.load.max()),
        max_gap_s=float(dt.max()),
        last_load_kgf=d.load[-1].tolist(),
    )


if __name__ == "__main__":
    records = [export(f) for f in sorted(Path("raw").glob("transfer-collect*.jsonl"))]
    Path("export.json").write_text(json.dumps(records, indent=2) + "\n")
    print(json.dumps(records, indent=2))
