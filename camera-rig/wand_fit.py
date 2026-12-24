"""CW500-A correspondence and camera registration. Positive lag means earlier mocap."""

import cv2 as cv
import numpy as np
from register import solve
from rig import pose


def triplet(cloud):
    p = np.asarray(cloud, float).reshape(-1, 3)
    d = np.linalg.norm(p[:, None] - p, axis=2)
    matches = []
    for i, k in zip(*np.where(abs(d - 500) < 5)):
        for j in np.flatnonzero((abs(d[i] - 175) < 5) & (abs(d[k] - 325) < 5)):
            if np.linalg.norm(p[j] - (0.65 * p[i] + 0.35 * p[k])) < 5:
                matches.append(p[[i, j, k]])
    if len(matches) != 1:
        raise ValueError("Show all three CW500-A spheres to mocap")
    return matches[0]


def history(tracking, stamp, sweep):
    poses = list(tracking.poses)
    rows = {}
    for t, cloud in list(tracking.clouds):
        dt = (stamp - t) * 1e-6
        if not (-30 <= dt <= (280 if sweep else 30)) or not poses:
            continue
        at, body = min(poses, key=lambda item: abs(item[0] - t))
        if abs(at - t) > 20_000_000:
            continue
        try:
            p, R = pose(body)
            rows[dt] = (triplet(cloud) - p) @ R
        except ValueError:
            continue
    ts = sorted(rows)
    if not ts or (not sweep and min(map(abs, ts)) > 25):
        raise ValueError("Missing webcam pose or CW500 at frame time")
    if not sweep:
        return rows[min(ts, key=abs)][None]
    if ts[0] > 0 or ts[-1] < 240 or np.max(np.diff(ts)) > 35:
        raise ValueError("Tracking gap · keep all spheres visible")
    times = np.arange(0, 241, 10)
    idx = np.clip(np.searchsorted(ts, times), 1, len(ts) - 1)
    a, b = np.array(ts)[idx - 1], np.array(ts)[idx]
    w = ((times - a) / (b - a))[:, None, None]
    v = np.array([rows[t] for t in ts])
    return v[idx - 1] * (1 - w) + v[idx] * w


def project(lens, M, xyz):
    q = xyz.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
    if np.any(q[:, 2] <= 0):
        raise ValueError("Check seed marker order")
    uv = cv.projectPoints(
        q,
        np.zeros(3),
        np.zeros(3),
        np.array(lens["camera_matrix"], float),
        np.array(lens["distortion"], float),
    )[0]
    return uv.reshape(*xyz.shape[:-1], 2), q[:, 2].reshape(xyz.shape[:-1])


def candidates(gray, path, radius):
    # Vote along both gradient directions so light and dark backgrounds work.
    r = int(round(np.clip(radius, 4, 22)))
    low = np.maximum(0, np.floor(path.min(0) - r - 18).astype(int))
    high = np.minimum(gray.shape[::-1], np.ceil(path.max(0) + r + 18).astype(int))
    if np.any(high - low < 2 * r):
        return []
    roi = gray[low[1] : high[1], low[0] : high[0]]
    blur = cv.GaussianBlur(roi, (3, 3), 0.8)
    y, x = np.where(cv.Canny(blur, 22, 55))
    if len(x) < 10:
        return []
    xy = np.c_[x, y].astype(float)
    grad = np.column_stack([cv.Sobel(blur, cv.CV_32F, i, 1 - i)[y, x] for i in (1, 0)])
    grad /= np.maximum(np.linalg.norm(grad, axis=1, keepdims=True), 1)
    votes = np.zeros(roi.shape, np.float32)
    for rad in range(max(3, r - 2), r + 3):
        for sign in (-1, 1):
            ix, iy = np.rint(xy + sign * rad * grad).astype(int).T
            ok = (ix >= 0) & (ix < roi.shape[1]) & (iy >= 0) & (iy < roi.shape[0])
            np.add.at(votes, (iy[ok], ix[ok]), 1)
    votes = cv.GaussianBlur(votes, (5, 5), 1)
    out = []
    for _ in range(12):
        _, peak, _, loc = cv.minMaxLoc(votes)
        if peak < 1.2:
            break
        cv.circle(votes, loc, 4, 0, -1)
        delta = xy - loc
        dist = np.linalg.norm(delta, axis=1)
        keep = (abs(dist - r) <= 3) & (abs((delta * grad).sum(1)) > 0.78 * dist)
        if keep.sum() < 8:
            continue
        angles = np.arctan2(*delta[keep].T[::-1])
        coverage = len(np.unique(np.floor((angles + np.pi) * 6 / np.pi) % 12))
        if coverage < 6:
            continue
        pts = delta[keep]
        fit = np.linalg.lstsq(
            np.c_[2 * pts, np.ones(len(pts))], (pts**2).sum(1), rcond=None
        )[0]
        if np.linalg.norm(fit[:2]) > 3:
            continue
        out.append((low + loc + fit[:2], coverage + min(peak, 8)))
    return out


def detect(gray, lens, M, track):
    paths, z = project(lens, M, track)
    found = []
    for path, depth in zip(paths.transpose(1, 0, 2), z.T):
        opts = candidates(
            gray, path, 8 * lens["camera_matrix"][0][0] / np.median(depth)
        )
        if not opts:
            return None
        xy, quality = map(np.array, zip(*opts))
        errors = np.linalg.norm(path[:, None] - xy, axis=2)
        cost = errors - 0.45 * quality
        ids = cost.argmin(1)
        found.append((xy[ids], cost.min(1)))
    lag = np.argmin(sum(f[1] for f in found))
    pixels = np.array([f[0][lag] for f in found])
    if (
        np.max(np.linalg.norm(pixels - paths[lag], axis=1)) > 12
        or np.min(np.linalg.norm(np.diff(pixels, axis=0), axis=1)) < 12
    ):
        return None
    return pixels.tolist()


def seed(lens, rows):
    manual = [s for s in rows if len(s["track"]) == 1 and s["use"]]
    if len(manual) < 3:
        raise ValueError(
            "Capture three stationary views at different angles and depths"
        )
    pts = np.array([s["track"][0] for s in manual]).reshape(-1, 3)
    if np.linalg.svd(pts - pts.mean(0), compute_uv=False)[-1] < 20:
        raise ValueError("Add a view at a different depth")
    return solve(lens, pts, np.array([s["pixels"] for s in manual]).reshape(-1, 2))


def fit(lens, rows):
    initial = seed(lens, rows)
    M = np.array(initial["body_to_optical_mm"])
    moving = [s for s in rows if len(s["track"]) > 1 and s["use"]]
    if len(moving) < 15:
        raise ValueError("Collect at least 15 tracked sweep frames")
    tracks = np.array([s["track"] for s in moving])
    pix = np.array([s["pixels"] for s in moving])
    n = len(moving) * 4 // 5
    proj, _ = project(lens, M, tracks[:n])
    costs = np.linalg.norm(proj - pix[:n, None], axis=3).mean(2)
    lag = int(np.median(costs, axis=0).argmin())
    if np.median(np.linalg.norm(proj[:, 0] - proj[:, -1], axis=2)) < 14:
        raise ValueError("Too little motion to measure delay")
    K = np.array(lens["camera_matrix"], float)
    D = np.array(lens["distortion"], float)

    def at(ms):
        j = min(ms // 10, 23)
        return tracks[:, j] + (ms / 10 - j) * (tracks[:, j + 1] - tracks[:, j])

    def trial(ms, keep):
        x = at(ms)[:n]
        r, t = cv.solvePnPRefineLM(
            x[keep].reshape(-1, 3),
            pix[:n][keep].reshape(-1, 2),
            K,
            D,
            cv.Rodrigues(M[:3, :3])[0],
            M[:3, 3:].copy(),
        )
        uv = cv.projectPoints(x.reshape(-1, 3), r, t, K, D)[0].reshape(-1, 3, 2)
        errors = np.linalg.norm(uv - pix[:n], axis=2)
        return np.mean(np.minimum(errors[keep], 6) ** 2), ms, errors

    keep = costs[:, lag] < 8
    if keep.sum() < 9:
        raise ValueError("Poor agreement · review sphere centers and seed views")
    ms = lag * 10
    for grid in (range(0, 241, 10), None):
        if grid is None:
            grid = range(max(0, ms - 10), min(240, ms + 10) + 1)
        trials = [trial(i, keep) for i in grid]
        _, ms, errors = min(trials, key=lambda item: item[0])
        keep = errors.max(1) < 5
        if keep.sum() < max(9, 0.6 * n):
            raise ValueError("Too many mismatches · review or repeat the sweep")
    if ms in (0, 240):
        raise ValueError(
            "Timing fit hit search boundary · repeat with slower reversals"
        )
    # Refitting pose at nearby delays detects sweeps where translation alone
    # can explain the timing error (e.g. constant velocity).
    best = trial(ms, keep)[0]
    alternatives = [trial(i, keep)[0] for i in range(0, 241, 10) if abs(i - ms) >= 20]
    if min(alternatives) - best < 0.25:
        raise ValueError("Delay ambiguous · reverse direction and vary sweep speed")
    x = at(ms)
    result = solve(lens, x[:n][keep].reshape(-1, 3), pix[:n][keep].reshape(-1, 2))
    pred, _ = project(lens, np.array(result["body_to_optical_mm"]), x)
    residual = np.linalg.norm(pred - pix, axis=2)
    for row, err, uv in zip(moving, residual, pred):
        row["projected"] = uv.tolist()
        row["rms_px"] = float(np.sqrt(np.mean(err**2)))
    val = float(np.sqrt(np.mean(residual[n:] ** 2)))
    if val > 3:
        raise ValueError(
            f"Held-out RMS {val:.2f} px exceeds 3 px · review last sweep frames"
        )
    result.update(
        validation_px=val,
        arrival_lag_ms=ms,
        training_frames=int(keep.sum()),
        validation_frames=len(moving) - n,
        excluded_stamps=[s["stamp"] for s, k in zip(moving, keep) if not k],
        validation_errors_px=residual[n:].tolist(),
    )
    return result
