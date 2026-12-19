# SpiRob digital twin implementation

See the [digital twin README](README.md) for installation and operation.
The twin joins [numeric-rigidlink](../numeric-rigidlink/README.md), the
[experiment runner](../experiment-runner/README.md),
[control_core](../control_core/README.md), the
[debug board](../debug-board/README.md) and
[motion board](../motion-board/README.md).

One simulation owns the arm state. Motor commands use the existing native PID
with synthetic load samples. The virtual plant applies motor delay, backlash
and scale, then advances the selected numeric model. Independent synthetic
load-cell and mocap measurements add sampling, delay and noise. The runner
records those measurements using its existing interfaces. Viser renders the
same arm, and the monitor publishes the same virtual sensor state directly.

The implementation uses Python 3.11, Newton and Warp, Viser, the existing
C++ control_core extension, standard-library HTTP servers and Docker Compose.
The simulation runs on CPU or a supported CUDA device. The service uses a
wall clock to match existing experiment clients and records its settings
alongside every run.

The setup provides the experiment upload and observation endpoints, synthetic
mocap poses and point clouds, the PID, continuous, visual winding and homing
debug controls, a 3D
viewer and direct monitoring. Debug control and experiment playback share a
motor lock; the viewer displays the state without commanding tendons. A
six-tendon model is required for the Pi-compatible experiment and debug
interfaces.

Remaining work is to calibrate the behavioral profile, marker frame and
actuator model from recordings and validate the numeric solver's accuracy and
real-time performance. The current four-substep default prioritizes CPU
responsiveness and has not been validated against higher substep counts.
The force model uses an approximate force-per-step relationship, and routed
cable models use their configured stiffness and pull limits. The synthetic
cloud uses body positions and does not reproduce physical marker layouts.
The Xbox controller tool and ROS mocap topics are not provided by the twin.

For comparison, replay the same commands on the rig and twin, align their
recordings by elapsed time, and measure force response, motor step counts,
pose error, latency and noise against repeated physical trials. Output schemas
can be compared exactly. Independent physical and simulated measurements
cannot be expected to have identical noise samples.
