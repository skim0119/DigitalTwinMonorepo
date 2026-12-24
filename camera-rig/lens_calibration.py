"""Offline calibration in native camera coordinates from a lossless MJPEG stream."""
from collections import Counter
import json

import cv2 as cv
import numpy as np

SQUARE_MM = 25
MIN_VIEWS = 12
MIN_BOARD_FRACTION = 0.01


def frames(path):
    with path.open("rb") as video:
        pending = b""
        while chunk := video.read(256 * 1024):
            pending += chunk
            # C920 packets can include padding after the JPEG end marker.
            while (start := pending.find(b"\xff\xd8\xff")) >= 0:
                end = pending.find(b"\xff\xd9", start + 2)
                if end < 0:
                    pending = pending[start:]
                    break
                yield pending[start:end + 2]
                pending = pending[end + 2:]
            else:
                pending = pending[-2:]  # A start marker may straddle reads.
        if pending.startswith(b"\xff\xd8\xff"):
            raise ValueError("Incomplete video. Please record again.")


def detect(gray, pattern):
    flags = cv.CALIB_CB_ADAPTIVE_THRESH | cv.CALIB_CB_NORMALIZE_IMAGE | cv.CALIB_CB_FAST_CHECK
    found, corners = cv.findChessboardCorners(gray, pattern, flags)
    if not found:
        # The fast detector can miss smaller squares in the full frame.
        found, corners = cv.findChessboardCornersSB(gray, pattern, cv.CALIB_CB_NORMALIZE_IMAGE)
        if not found:
            return "Board missing or incomplete", None
    cv.cornerSubPix(gray, corners, (4, 4), (-1, -1),
                    (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 30, 0.01))
    grid = corners.reshape(pattern[1], pattern[0], 2)
    outline = grid[[0, 0, -1, -1], [0, -1, -1, 0]]
    if cv.contourArea(outline) < gray.size * MIN_BOARD_FRACTION:
        return "Board too small", None
    if np.any(outline < 10) or np.any(outline > np.array(gray.shape[::-1]) - 10):
        return "Board clipped", None
    widths = []
    for vertical in (False, True):
        stats, _ = cv.estimateChessboardSharpness(gray, pattern, corners, vertical=vertical)
        if not np.isfinite(stats[0]) or stats[2] - stats[1] < 45:
            return "Low contrast", None
        widths.append(stats[0])
    if max(widths) > 3.5:
        return "Blurred", None
    return None, (max(widths), outline, corners)


def fit(views, pattern, size):
    obj = np.zeros((np.prod(pattern), 3), np.float32)
    obj[:, :2] = np.mgrid[:pattern[0], :pattern[1]].T.reshape(-1, 2) * SQUARE_MM
    while len(views) >= MIN_VIEWS:
        points = [v[2] for v in views]
        rms, K, dist, rvecs, tvecs = cv.calibrateCamera(
            [obj] * len(points), points, size, None, None)
        errors = np.array([cv.norm(p, cv.projectPoints(obj, r, t, K, dist)[0],
                                   cv.NORM_L2) / np.sqrt(len(obj))
                           for p, r, t in zip(points, rvecs, tvecs)])
        if errors.max() <= max(.65, 2 * np.median(errors)):
            break
        views.pop(int(errors.argmax()))
    if len(views) < MIN_VIEWS:
        raise ValueError("Too few consistent views. Hold the board steady at more angles.")
    normals = np.array([cv.Rodrigues(r)[0][:, 2] for r in rvecs])
    centers = np.array([v[1].mean(axis=0) for v in views])
    if (np.any(np.ptp(centers, axis=0) < np.array(size) * .25)
            or np.linalg.svd(normals, compute_uv=False)[1] < .3):
        raise ValueError("Move the board across the frame and tilt it in both directions.")
    if not (rms < .8 and np.isfinite(dist).all() and
            .9 < K[0, 0] / K[1, 1] < 1.1 and
            np.all(np.abs(K[:2, 2] / size - .5) < .2)):
        raise ValueError("Unreliable fit. Try sharper views with more tilt and edge coverage.")
    return dict(camera_matrix=K.tolist(), distortion=dist.ravel().tolist(),
                coefficient_order=["k1", "k2", "p1", "p2", "k3"],
                image_size=list(size), inner_corners=list(pattern), square_mm=SQUARE_MM,
                rms_px=rms, frame_indices=[v[3] for v in views], view_rms_px=errors.tolist())


def calibrate(folder, pattern, progress):
    rejected = Counter()
    candidates = []
    for index, jpeg in enumerate(frames(folder / "video.mjpg")):
        gray = cv.imdecode(np.frombuffer(jpeg, np.uint8), cv.IMREAD_GRAYSCALE)
        if gray is None or gray.shape != (720, 1280):
            rejected["Invalid image"] += 1
        else:
            reason, view = detect(gray, pattern)
            if reason:
                rejected[reason] += 1
            else:
                candidates.append((*view, index))
        if index % 5 == 0:
            progress(index + 1)
    views = []
    for view in sorted(candidates, key=lambda v: v[0]):
        if all(min(np.linalg.norm(view[1] - o, axis=1).mean()
                   for o in (old[1], np.roll(old[1], 2, axis=0))) > 35 for old in views):
            views.append(view)
        if len(views) == 40:
            break
    rejected["Similar or excess views"] = len(candidates) - len(views)
    (folder / "selection.json").write_text(json.dumps(dict(rejected), indent=2))
    if len(views) < MIN_VIEWS:
        reason = rejected.most_common(1)[0][0]
        raise ValueError(f"{len(views)}/{MIN_VIEWS} distinct views. {reason}. Check board size and try again.")
    result = fit(views, pattern, (1280, 720))
    (folder / "calibration.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    return result
