# Stream MoCAP

This on-demand C++ receiver shares the [ROS 2 bridge](../ros2/README.md)'s
pinned motion capture library. The [timing benchmark](../benchmark/README.md) uses its
frame encoder and Python decoder alongside ROS 2. The existing
[experiment runner](../experiment-runner/README.md) continues to use ROS 2.

Build both executables with `make setup-ros2` from the repository root.
The standalone executable runs without a ROS node. It provides named VRPN rigid bodies by default. Pass the local Pi IP as
`natnet_interface` to `publisher` for NatNet rigid bodies. NatNet marker
clouds remain in the ROS overlay.

To read a single frame from the Pi checkout with Motive streaming, run

```bash
PYTHONPATH=stream-mocap python3 - <<'PY'
import yaml
from stream_mocap import PACKAGE, decode, publisher

config = PACKAGE / "share/motion_capture_tracking/config/cfg.yaml"
host = yaml.safe_load(config.read_text())["/motion_capture_tracking"]["ros__parameters"]["hostname"]
with publisher(host) as (reader, process):
    reader.settimeout(10)
    sequence, stamp_ns, bodies = decode(reader.recv(262144))
    print(sequence, stamp_ns, bodies)
PY
```

Each reader owns a receiver process that stops on context exit. The private
Unix datagram socket carries a sequence number, Pi wall-clock timestamp in
nanoseconds and named poses (XYZ in metres followed by quaternion XYZW).
A full socket drops incoming frames to keep acquisition moving. Check sequence
gaps and timestamp age before using poses in feedback control.
