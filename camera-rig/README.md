# Tracked USB cameras

Work in progress. The [cylinder collector](../research/grab-cylinder/RIG.md)
starts these cameras on the Pi and archives their recordings. The
[control core](../control_core/README.md) provides the checkerboard lens
fit. [Stream-mocap](../stream-mocap/README.md) supplies the tracked bodies.

Each camera needs a fixed mount, an `arm_webcam_*` tracked body, a stable
V4L2 device path and MJPEG support at 1280 × 720. Use FFmpeg on the Pi and
OpenCV with NumPy on the workstation. Interactive registration needs a
GUI-enabled OpenCV build. Headless registration accepts a pixel file. Keep focus and zoom fixed after
calibration. A changed lens setting requires a new lens fit. A change in
the camera's mounting to its marker requires a new rigid transform.

## Collect calibration footage

From the repository root on the workstation, start with `--scan` and
put the device and body names in the `cameras` list in
`data/grab-cylinder/setup.json`. Use the device aliases from your scan,
preferably by ID or physical port. Include one row per camera.

~~~json
[
  {"name":"arm_webcam_left","device":"/dev/video0","fps":15,"calibration_file":"left.json"},
  {"name":"arm_webcam_right","device":"/dev/video2","fps":15,"calibration_file":"right.json"}
]
~~~

The following command records only cameras and mocap. Other setup fields
may be incomplete. Close any existing camera preview first. Cover the
center, corners and edges at multiple tilts with a 9 × 6 inner-corner
checkerboard with 25 mm squares. Use at least 12 distinct sharp views in
each camera. For the 5 × 8 board, pass `--pattern 5 8` to the lens command. For registration, include stationary views of visible tracked
reference points. A separate capture for the references also works.

~~~sh
.venv/bin/python research/grab-cylinder/collect_rig.py --capture 30
~~~

Use the printed session folder for the following steps. This directory
contains `mocap.jsonl` and one subfolder per camera. Use a separate output
path under `data/grab-cylinder/` for each calibration.

~~~sh
session=PATH_TO_ARCHIVED_GRAB_FOLDER
camera="$session/arm_webcam_left"
out=data/grab-cylinder
.venv-webcam/bin/python camera-rig/register.py lens "$camera" "$out/left-lens.json"
~~~

## Register the camera body

Make `data/grab-cylinder/anchors.json` a JSON list with one entry per
identifiable point. An example entry is
`{"label":"top left","body":"board","offset_mm":[0,0,0]}`. Supply the
actual measured board coordinates relative to its tracked body origin in
the body's local axes. Label each point so it is easy to find in the image.
Use at least six well-spread correspondences in total. Multiple stationary
views at different board positions and depths improve conditioning.

Inspect the MJPEG stream and pick zero-based frame indices in `frames.csv`.
Use the same reference points in each selected view. The registration
tool looks up the closest tracked sample, transforms each reference point
into the camera marker frame, and fits the transform into OpenCV optical
coordinates with PnP and reprojection refinement. Its workflow follows the
tracked-camera calibration approach in [XRKineScope](https://github.com/UIUC-Robotics/XRKineScope).

~~~sh
.venv-webcam/bin/python camera-rig/register.py mount "$camera" "$out/left.json" \
  --lens "$out/left-lens.json" --anchors "$out/anchors.json" --frames 45 120 215
~~~

Click the named points in order. Right-click undoes a point. Press Enter
to accept a view. For headless use, `--pixels FILE` accepts a JSON object
mapping frame index strings to lists of [u,v] pixel coordinates in the same
order. Check the reported residuals and verify a held-out pose before
collecting. Repeat for the other cameras. Live preflight checks calibration
identity, image size, matrix shapes and a 3 pixel RMS ceiling for both fits.

## Timing and files

`camera_rig.Recorder(cameras, folder)` takes configurations with the parsed
calibration under `calibration`. Call `start()`, `verify_timing(mocap_frames)`
and `ready()`. Always call `stop()` in a finally block, including after a
partial start. The collector supplies all four calls and the hardware lock.

Each video folder contains the untouched MJPEG packets in `video.mjpg`,
capture settings in `camera.json`, FFmpeg diagnostics and a `frames.csv`
index with byte offsets, sizes, checksums, original PTS, time base and
monotonic timestamps. The recorder uses the device's
[V4L2 buffer timestamps](https://docs.kernel.org/userspace-api/media/v4l/buffer.html)
through FFmpeg, mapping realtime to the Pi monotonic clock when needed.
Mocap uses the Pi packet timestamp on that same time base. Startup checks
three frames against tracked samples within 30 ms. Review reported frame
gaps and byte counts in the session summary.

This is software alignment. The cameras are free-running. The 30 ms
check establishes timestamp overlap only. It cannot establish simultaneous
exposures or remove NatNet transport and camera pipeline delay. For
contact-onset measurements, record a visible tracked motion and check its
timing in each camera before the experiment. Retain the raw timestamps.

Run the offline tests on the workstation with

~~~sh
.venv-webcam/bin/python -m unittest discover -s camera-rig -v
~~~
