"""Calibrate a camera locally using archived MJPEG and tracked reference points."""

import argparse
import csv
import json
from pathlib import Path
import sys
import tempfile

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "control_core"), str(ROOT / "research/grab-cylinder")]
from lens_calibration import calibrate  # noqa: E402
from camera_rig import check  # noqa: E402
from rig import pose, vector  # noqa: E402


def calibration(folder, output, pattern):
    # Derived files must never change the verified recording.
    with tempfile.TemporaryDirectory() as temp:
        tmp = Path(temp)
        (tmp / "video.mjpg").symlink_to((folder / "video.mjpg").resolve())
        result = calibrate(
            tmp,
            tuple(pattern),
            lambda i: print(f"\rInspected {i} frames", end="", flush=True),
        )
        result["selection"] = json.loads((tmp / "selection.json").read_text())
    cam = json.loads((folder / "camera.json").read_text())
    result.update(name=cam["name"], device=cam["device"])
    output.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(f"\nLens RMS {result['rms_px']:.2f} px. Saved {output}")


def reference_points(bodies, camera, anchors):
    center, R = pose(bodies[camera])
    points = []
    for a in anchors:
        p, r = pose(bodies[a["body"]])
        points.append(R.T @ (p + r @ vector(a["offset_mm"], 3) - center))
    return np.array(points)


def solve(lens, points, pixels):
    points = np.asarray(points, dtype=np.float64)
    pixels = np.asarray(pixels, dtype=np.float64)
    if (
        len(points) < 6
        or points.shape != (len(points), 3)
        or pixels.shape != (len(points), 2)
        or not np.isfinite(points).all()
        or not np.isfinite(pixels).all()
        or np.linalg.matrix_rank(points - points.mean(0), tol=1) < 2
    ):
        raise ValueError("Use at least six well-spaced, non-collinear reference points")
    K = np.array(lens["camera_matrix"], float)
    D = np.array(lens["distortion"], float)
    ok, r, t = cv.solvePnP(points, pixels, K, D, flags=cv.SOLVEPNP_SQPNP)
    if not ok:
        raise ValueError("Camera registration failed")
    r, t = cv.solvePnPRefineLM(points, pixels, K, D, r, t)
    R = cv.Rodrigues(r)[0]
    if np.min((points @ R.T + t.ravel())[:, 2]) <= 0:
        raise ValueError("Some reference points lie behind the camera")
    pred = cv.projectPoints(points, r, t, K, D)[0].reshape(-1, 2)
    residual = np.linalg.norm(pred - pixels, axis=1)
    rms = float(np.sqrt(np.mean(residual**2)))
    if not rms <= 3:
        raise ValueError(
            f"Registration RMS {rms:.2f} px exceeds 3 px. Check clicks and marker offsets."
        )
    transform = np.eye(4)
    transform[:3, :3] = R
    transform[:3, 3] = t.ravel()
    return dict(
        body_to_optical_mm=transform.tolist(),
        registration_rms_px=rms,
        errors_px=residual.tolist(),
        points_body_mm=points.tolist(),
        pixels=pixels.tolist(),
    )


def click(image, labels):
    points = []
    win = "Camera registration"

    def mouse(event, x, y, flags, param):
        if event == cv.EVENT_LBUTTONDOWN and len(points) < len(labels):
            points.append([x, y])
        elif event == cv.EVENT_RBUTTONDOWN and points:
            points.pop()

    cv.namedWindow(win, cv.WINDOW_AUTOSIZE)
    cv.setMouseCallback(win, mouse)
    try:
        while True:
            view = image.copy()
            for i, p in enumerate(points):
                cv.drawMarker(view, p, (40, 240, 180), cv.MARKER_CROSS, 15, 2)
                cv.putText(
                    view,
                    str(i + 1),
                    (p[0] + 6, p[1] - 6),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (40, 240, 180),
                    2,
                )
            msg = (
                f"Click {labels[len(points)]}"
                if len(points) < len(labels)
                else "Press Enter to accept"
            )
            cv.rectangle(view, (0, 0), (1280, 36), (16, 16, 16), -1)
            cv.putText(
                view,
                msg + "     Right click undoes    Esc cancels",
                (12, 25),
                cv.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                1,
                cv.LINE_AA,
            )
            cv.imshow(win, view)
            key = cv.waitKey(25)
            if key in (10, 13) and len(points) == len(labels):
                return points
            if key == 27 or cv.getWindowProperty(win, cv.WND_PROP_VISIBLE) < 1:
                raise SystemExit("Calibration canceled")
    finally:
        cv.destroyAllWindows()


def mount(args):
    folder = args.camera
    cam = json.loads((folder / "camera.json").read_text())
    lens = json.loads(args.lens.read_text())
    anchors = json.loads(args.anchors.read_text())
    with (folder / "frames.csv").open() as f:
        frames = list(csv.DictReader(f))
    with (folder.parent / "mocap.jsonl").open() as f:
        mocap = [json.loads(line) for line in f]
    views = []
    pixels = []
    points = []
    manual = json.loads(args.pixels.read_text()) if args.pixels else None
    for idx in args.frames:
        entry = frames[idx]
        when = int(entry["monotonic_ns"])
        match = min(mocap, key=lambda x: abs(x["monotonic_ns"] - when))
        dt = (match["monotonic_ns"] - when) / 1e6
        if abs(dt) > 30:
            raise ValueError(f"Frame {idx} lacks mocap within 30 ms")
        views.append(dict(index=idx, mocap_minus_video_ms=dt))
        points.extend(reference_points(match["bodies"], cam["name"], anchors))
        if manual is None:
            with (folder / "video.mjpg").open("rb") as f:
                f.seek(int(entry["offset"]))
                image = cv.imdecode(
                    np.frombuffer(f.read(int(entry["bytes"])), np.uint8),
                    cv.IMREAD_COLOR,
                )
            if image is None or image.shape[:2] != (720, 1280):
                raise ValueError("Invalid indexed frame")
            view = click(image, [a["label"] for a in anchors])
        else:
            view = manual[str(idx)]
        if len(view) != len(anchors):
            raise ValueError("Need one pixel per anchor per view")
        pixels.extend(view)
    data = dict(lens, **solve(lens, points, pixels), views=views, anchors=anchors)
    check([dict(cam, calibration=data)])
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False))
    print(f"Registration RMS {data['registration_rms_px']:.2f} px. Saved {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for name in ("lens", "mount"):
        p = sub.add_parser(name)
        p.add_argument("camera", type=Path, help="Archived camera folder")
        p.add_argument("output", type=Path)
        if name == "lens":
            p.add_argument("--pattern", type=int, nargs=2, default=[9, 6])
        else:
            p.add_argument("--lens", type=Path, required=True)
            p.add_argument("--anchors", type=Path, required=True)
            p.add_argument("--frames", type=int, nargs="+", required=True)
            p.add_argument("--pixels", type=Path)
    args = parser.parse_args()
    if (ROOT / "data/archives").resolve() in args.output.resolve().parents:
        parser.error("Choose an output outside the recording archive")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.mode == "lens":
        calibration(args.camera, args.output, args.pattern)
    else:
        mount(args)


if __name__ == "__main__":
    main()
