# Stream MoCAP

The [Pi service](../systemd/README.md) shares VRPN rigid-body poses with
the [experiment runner](../experiment-runner/README.md), [debug board](../debug-board/README.md)
and research controllers. NatNet provides individual XYZ markers only when requested.
The [ROS 2 overlay](../ros2/README.md) is optional.

## Setup

Follow the [Pi installation guide](../README.md#install-on-the-raspberry-pi).
Set `mocap.host` to the Motive computer and `mocap.interface_ip` to the
Pi address on the multicast network in [pins.json](../pins.json).
Enable VRPN and NatNet multicast in Motive. Restart the mocap service
after changing addresses. To build only the standalone C++ receiver,
run `make setup-mocap`. The first build fetches pinned dependencies.

## Check live poses

From the Pi checkout, run

```sh
.venv/bin/python debug/check_mocap.py --bodies arm_base arm_L2 arm_tip --duration 10
```

The broker opens a receiver when the first local reader connects and
closes it when the last reader leaves. Board status and HTTP observation
requests keep pose delivery active for ten seconds after the latest request.
Trial recording keeps it active throughout motion. The broker retries stalled
receivers. Each channel uses a Linux Unix-domain socket restricted to the Pi user.

```python
from stream_mocap import Reader

def show(frame):
    for body in frame.poses:
        print(body.name, body.pose.position)

with Reader(poses=show) as reader:
    while True:
        reader.poll(0.1)
```

Set `cloud=` to a callback for packed XYZ float32 markers in metres.
Pose coordinates are metres and quaternion order is XYZW. Header stamps
use the Pi wall clock after receiver polling. Readers default to the latest
frame. The recorder uses `latest=False` to consume queued frames in order.
Readers discard packets older than 100 ms. A stalled consumer reconnects
rather than blocking other clients. Keep controller freshness limits enabled.

See [timing benchmarks](../benchmark/README.md) for the independent
protocol comparison. The service keeps VRPN as its pose source.
