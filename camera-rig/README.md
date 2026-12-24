# Tracked USB cameras · Work in progress

[Stream-mocap](../stream-mocap/README.md) supplies webcam body poses and
marker clouds. [Control core](../control_core/README.md) handles arm motion.
The [cylinder collector](../research/grab-cylinder/RIG.md) uses the
saved laptop or Pi profiles during recording.

## Laptop experiment recorder

Calibrate each camera once with the [lens panel](#hands-free-lens-calibration-on-a-mac)
and [wand panel](#cw-500-registration-on-the-mac). In **Crop**, choose **Draw
region** and drag across the preview, or keep the full frame. The saved
rectangle uses left, top, width and height in 1280 × 720 pixels. The export
applies those coordinates after distortion correction. Recheck framing after
export near the edges. Calibration complete means the current lens and mount
profiles match. Close both calibration servers before starting capture.

Run from the laptop checkout with an existing writable output directory.
Use only camera names with a completed Mac registration.

~~~sh
.venv-webcam/bin/python camera-rig/mac_record.py serve /Volumes/Experiments arm_webcam_left arm_webcam_right
~~~

Wait for **Ready**. The service opens cameras by USB serial and logs connections,
requests, frame counts, frame rate and errors. Leave it running. No browser is
needed. Use the [collector](../research/grab-cylinder/RIG.md) with
`--mac-cameras` and an empty Pi cameras list, or test directly in a second terminal.

~~~sh
session=$(uuidgen)
.venv-webcam/bin/python camera-rig/mac_record.py status
.venv-webcam/bin/python camera-rig/mac_record.py start "$session"
.venv-webcam/bin/python camera-rig/mac_record.py stop "$session"
~~~

Local scripts can call `mac_control.request("start", session)` and
`request("stop", session)` over the user-only socket. Ctrl+C closes the service.
Each `grab-UUID/NAME/` contains full-frame `video.mjpeg`, `frames.csv` and a
`camera.json` calibration and ROI snapshot. AVFoundation delivers UYVY,
encoded once as high-quality MJPEG at the requested 30 fps. Capture writes
these JPEGs unchanged. Use arrival timestamps for timing, including gaps.
The **Test recording** panel is separate and still creates a playback copy.

After the session, batch export all finished runs under the specified directory.

~~~sh
.venv-webcam/bin/python camera-rig/mac_record.py export /Volumes/Experiments
~~~

This writes undistorted, cropped PNGs under each camera's `corrected/` folder,
preserves original files, and skips completed exports. Frame numbers match
`frames.csv`. Allow space for the image sequences.

## Webcam timing on a Mac

Open the [lens panel](http://127.0.0.1:8770/) after starting the server below.
Press **Record**, then **Stop**. Each clip gets its own directory under
`data/camera-rig/<camera>/timing/`. The panel shows the full video path.
Play `video.mp4` (H.264) at approximately the average rate. The original
MJPEG stream is preserved in `video.mov`. Use `frames.csv` for
actual JPEG arrival intervals, including gaps. The browser preview updates
more slowly. For a rough delay estimate, film a millisecond stopwatch and
photograph the live preview beside the current stopwatch reading. This includes
browser delay. Frame rate alone cannot measure exposure latency.

## Hands-free lens calibration on a Mac

For a webcam attached directly to the laptop, run the following from the
checkout with FFmpeg and the OpenCV environment described below. Replace
the body name and USB serial for a different camera. This mode uses
AVFoundation with 1280 × 720 UYVY input at 30 fps.

~~~sh
.venv-webcam/bin/python camera-rig/mac_lens.py arm_webcam_right 6C52BA6E
~~~

Open [the laptop panel](http://127.0.0.1:8770/), choose the inner corner
count for a 25 mm board, and press **Space** to start or pause. Keep the
tab visible. A green outline means that the board is detected. Hold each
pose still until the counter advances. Vary tilt and distance as well as
position. The position map shows the centers of accepted boards.
**Fit now** is available from 12 views. Automatic fitting begins at 18.
If the fit needs more coverage, keep moving the board to new poses.

**Add more views** reopens a completed set for automatic capture. Collect
any number of additional poses, then choose **Refit & save**. The previous
fit stays active until the combined fit succeeds. Undo affects new views
only. The previous fit is preserved in the session as `previous-*.json`.
Restarting the server restores the last successfully fitted set for this
camera name and serial. Choose **Start a new set** if the optics changed.

Accepted views stay under `data/camera-rig/NAME/`. A successful fit saves
a session copy and updates `data/camera-rig/intrinsics/NAME.json`.
Click **Stop camera** to release the webcam. Ctrl+C exits the server.

## CW-500 registration on the Mac

Keep the lens server running with the selected webcam open and its fit saved.
In a second terminal run the following command from the repository root.

~~~sh
.venv-webcam/bin/python camera-rig/mac_wand.py
~~~

Open [CW-500 registration](http://127.0.0.1:8771/). Send NatNet unicast to
`spirob`. The Mac opens a read-only SSH session to the Pi's mocap service
and requests the selected webcam body and marker cloud. It estimates the
clock offset using recent round trips.
The relay does not open motor devices or write files on the Pi.
For direct unicast to the Mac use `--host MOTIVE_IP`.
For multicast, launch with `--multicast`. The default group is
`239.255.42.99` on UDP 1511. Use `--multicast GROUP --port PORT --interface LOCAL_IP`
to choose the group, data port and laptop adapter. The listener requests
rigid body names from the frame sender on UDP 1510. For unicast use
`--host IP` for a temporary override. Stream the tracked webcam body
and labeled markers. Use configuration A as described below.

1. Hold the CW500-A steady for each of 3–5 views at different angles and
   depths. Press **Space**, then click the sphere at the short end, the
   interior sphere, and the remaining end. The short end is 175 mm from
   the interior sphere. The long end is 325 mm away. Avoid pointing the
   wand straight into the lens.
2. Press **Start sweep**. Move across the frame for 15–30 seconds, varying
   speed and depth and reversing direction. The panel samples the latest
   JPEG, projects all three mocap markers over a 0–240 ms delay window,
   and searches for circular edges around those paths. It assumes roughly
   16 mm diameter spheres. Green rings show candidate centers. Keep the
   panel visible. **Stop sweep** ends sampling early.
3. Scrub **Review frame**. Click near an existing center to replace it,
   use **Undo click** to redo the order, or mark all three on a skipped
   image. **Exclude frame** keeps the original JPEG but omits it from fitting.
4. **Verify fit** requires 15 selected sweep frames. It fits a shared delay
   and camera pose using the first 80%, rejects mismatched training frames,
   and checks the last 20% without trimming. Both RMS limits are 3 px.
   Review frame errors after fitting. Green rings mark the observed centers
   and gold crosses show projected mocap centers. A flat timing minimum needs more varied
   motion. Any edit requires another fit before **Save registration**.

The Mac saves sampled images and interpolated camera-relative marker histories
under `data/camera-rig/NAME/wand-*/` and the verified profile under
`data/camera-rig/mac-profiles/`. Positive `arrival_lag_ms` means subtract
that many milliseconds from laptop JPEG arrival time to estimate the matching
mocap instant. It includes capture and transport delays under this setup.
The 1 ms search step does not imply 1 ms accuracy. This panel does not change
experiment timestamps or Pi profiles.
Restart the wand server if the lens server or camera changes.

## Where things run

| Machine | Responsibility |
|---|---|
| Motive computer | Stream calibrated rigid bodies and labeled markers over NatNet. Enable the three passive wand markers in the streamed point cloud. |
| spirob | Open USB devices, serve the calibration page, associate mocap, fit the lens and mount, save profiles and record the experiment. |
| Browser computer | Forward the Pi page over SSH, view images and make selections. No local Python or OpenCV required. |
| Experiment workstation | Plan the arm motion, select cameras by name, path and fps, and archive closed sessions. |

## Start the headless page

On the idle Pi, pull main first. Check the system Python. On Raspberry Pi OS
the packages are python3-opencv, python3-numpy, ffmpeg and optionally v4l-utils.
The camera user needs video device access. Close any other camera viewers.

~~~sh
cd ~/spirob_py_code
/usr/bin/python3 -c 'import cv2, numpy; print(cv2.__version__); assert hasattr(cv2, "estimateChessboardSharpness")'
command -v ffmpeg
~~~

On the computer with the browser run the following command. Use your Pi SSH
login in place of `spirob` if needed. Keep this terminal open.

~~~sh
ssh -t -o ExitOnForwardFailure=yes -L 127.0.0.1:8769:127.0.0.1:8769 spirob 'cd ~/spirob_py_code && /usr/bin/python3 camera-rig/calibrate_pi.py'
~~~

Open [Camera calibration](http://127.0.0.1:8769/) in a browser on that
computer. The Pi listens only on loopback. SSH carries the page, images
and clicks across the network. The server holds the experiment hardware
lock while open. No motor interface is opened.

## Reuse the left C920 lens fit

On the workstation with the original calibration, open the Pi page through
the tunnel above. Select `arm_webcam_left` and the corresponding physical
C920 at 1280 × 720. Confirm that its focus and zoom match the original setup.
Before taking any checkerboard samples, choose **Import lens JSON** and
select `data/camera-rig/intrinsics/arm_webcam_left.json`. This private file
stays outside Git. The page sends the lens parameters and fit metadata to
the Pi, which stores them at the same relative path. **Use saved lens**
reloads that Pi copy on subsequent visits.

Skip to step 4 for CW-500 registration. The previous checkerboard session
measured lens intrinsics only. The Pi creates the full recording profile
after the wand check and **Save on Pi**. The original calibration footage
and fit remain under `data/archives/` on the workstation.

## Calibrate each webcam

1. Attach its marker cluster firmly. Set up a tracked body such as
   `arm_webcam_left` in Motive. Pick that exact name on the page and the
   corresponding Pi device. Prefer `by-id` or `by-path`. Confirm the view
   at 1280 × 720 MJPEG and the recording frame rate.
2. Let the webcam focus at the working distance. **Try focus lock** requests
   autofocus off if the V4L2 driver supports it. Skip unsupported controls.
   The Pi logs available focus and zoom values. If the lens changes freely,
   check image sharpness and repeat validation at the actual working distance.
3. Choose the 25 mm board by **inner corners**. Use 6 × 9 for 7 × 10
   squares, or 5 × 8 for 6 × 9 squares. Click **Keep view** for 15–25
   sharp poses covering the center, edges and different tilts. Click
   **Fit lens**. The fit needs 12 retained views and RMS below 0.8 px.
4. Use the [OptiTrack CW-500 in configuration A](https://docs.optitrack.com/motive/calibration).
   This is a webcam registration step after Motive calibration. Leave Motive
   streaming normally. The Pi finds the unique near-collinear triplet with
   an outer span of 500 ± 5 mm and interior marker within 4 mm of the line.
   Remove other wands or reflections if ambiguous. No wand rigid body or
   measured tip offset is required.
5. Hold the wand still for half a second with all three markers tracked and
   the interior sphere visible in the webcam. Click **Freeze wand**, then
   click the center of the **interior sphere** in the image. Its measured
   position comes directly from the cloud. Repeat for 10–15 placements
   spanning the image and several depths, separated by at least 20 mm.
   The Pi uses one correspondence per placement. A single line of three
   markers cannot constrain a full camera pose.
6. **Verify fit** uses at least eight placements to solve PnP and reserves
   the last placement as a separate check. Both fit RMS and the held-out
   pixel error must be at most 3 px. **Save on Pi** replaces the active
   profile for that name. Copy the displayed camera entry into the
   workstation setup. **Close camera** ends the recording. Repeat for
   each webcam. If the whole unit moves with the tracked body, mocap
   follows it. Recalibrate after changing the mount or optics.
7. Stop the server with **Ctrl+C** in the SSH terminal before collection.
   Archive each closed session from the workstation with the printed
   `python3 scripts/archive_staging.py webcam-UUID` command. Closing just
   the browser tab leaves the server running.

## Choose a region for post-processing

Open a webcam and drag a rectangle on the live preview. The page shows
its size and top-left corner in native pixels. Each drag saves the new
region immediately. **Use full frame** clears it. This also works before
a recording with no lens or wand steps. Close the camera and stop the
server before starting the experiment. Frozen wand frames use clicks
only for registration.

The camera host stores defaults under `data/camera-rig/regions/` by
tracked name and checks the device path. Each recording snapshots
`roi_px` in `job.json` and each camera's `camera.json`. The value is
`[left, top, width, height]` on the original 1280 × 720 image, with the
origin at the upper left. Missing or null means full frame. For example,
`[160, 90, 960, 540]` selects `frame[90:630, 160:1120]` after decoding.
The MJPEG packets and calibration stay in full-frame coordinates.
Changing a default leaves earlier recordings unchanged.

In the [experiment menu](../research/grab-cylinder/RIG.md), **o** overrides
a saved region for the current setup. An explicit `roi_px` in a camera's
setup entry also overrides the saved setting. Refresh reloads the setup.

## Persistent profiles and recordings

The active calibration lives at `data/camera-rig/profiles/arm_webcam_NAME.json`
on **spirob**. Raw video, timestamp index, sampled tracking data and fit
results stage separately in `data/staging/webcam-UUID/`. Archiving these
recordings preserves the active profile. The workstation camera list in
`data/grab-cylinder/setup.json` only specifies the device selection.

~~~json
[
  {"name":"arm_webcam_left","device":"/dev/video0","fps":15},
  {"name":"arm_webcam_right","device":"/dev/video2","fps":15}
]
~~~

Use the exact paths shown by the page. During experiment preflight the Pi
loads the current profiles, checks identity, capture mode and available
lens controls, and includes a copy with the run. No calibration files need
to be carried to the workstation. The legacy offline register.py utility is
optional for archived data.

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

## Legacy single-camera viewer

Use this optional viewer for a single C920. The Pi calibration page above is the primary workflow for tracked cameras. Existing user services keep their old path through a compatibility link. After pulling, run the following on the idle Pi if the viewer was already enabled.

~~~sh
systemctl --user daemon-reload
systemctl --user restart spirob-webcam.service
~~~

With FFmpeg installed and the Pi account in the video group, run these commands
on the Pi from the checkout root to install the [user service](spirob-webcam.service).

```sh
systemctl --user enable --now "$PWD/camera-rig/spirob-webcam.service"
```

On the viewing computer, keep this SSH tunnel open while monitoring.

```sh
ssh -N -L 127.0.0.1:8766:127.0.0.1:8766 spirob
```

Open [Spirob camera](http://127.0.0.1:8766/) and choose **Start camera**.
One viewer at a time can use /dev/video0. Stop the feed before recording with
another tool. The viewer requests 720p MJPEG at 15 fps and saves nothing.
The service runs with the Pi user session and listens only on loopback.

### Calibrate the C920 on a Mac

Use the following setup **instead of** the direct forward above. Close the
old forward on port 8766 first. From the repository root, prepare OpenCV once.

```sh
uv venv --python 3.11 .venv-webcam
uv pip install --python .venv-webcam/bin/python 'opencv-python-headless>=4.10,<5'
```

Forward the Pi viewer to port 8768 and run the local viewer on port 8766.

```sh
ssh -fN -o ExitOnForwardFailure=yes -L 127.0.0.1:8768:127.0.0.1:8766 spirob
.venv-webcam/bin/python camera-rig/webcam_local.py
```

In [Spirob camera](http://127.0.0.1:8766/), choose the 25 mm layout.
6 × 9 inner corners means 7 × 10 squares. A board with 6 × 9 squares
has 5 × 8 inner corners. Click **Start calibration** and pause at 15–25
different positions, including the edges. Tilt the flat board about both
axes and keep it in focus. Click **Stop & calibrate**. Disconnecting or
reaching 180 seconds also ends capture. Leave the Mac viewer running until
analysis finishes. Close the stream to release the camera.

The Mac writes original MJPEG frames directly to a new ignored
`data/archives/c920-calibration-*/video.mjpg` alongside capture metadata
and rejection counts. A successful fit adds `calibration.json` with
zero-based selected frame indices, camera matrix, OpenCV distortion
coefficients and pixel reprojection errors. Use it on native 1280 × 720
frames before rotating for display, with the same focus and zoom.
The viewer does not apply the correction automatically.

Run the synthetic checks with
`.venv-webcam/bin/python camera-rig/test_lens_calibration.py`.
