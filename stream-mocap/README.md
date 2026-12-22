# Stream MoCAP

The [Pi service](../systemd/README.md) shares NatNet rigid-body poses and marker positions with
the [experiment runner](../experiment-runner/README.md), [debug board](../debug-board/README.md)
and research controllers. Both outputs come from the same unicast frame.
The [ROS 2 overlay](../ros2/README.md) is optional.

## Setup

Follow the [Pi installation guide](../README.md#install-on-the-raspberry-pi).
Set `mocap.host` in [pins.json](../pins.json) to the Motive computer.
In Motive, enable NatNet 4.2 streaming, select **Unicast**, turn off
**Broadcast**, and enable rigid bodies and labeled markers. The service
discovers Pi addresses automatically. It prefers Ethernet (`eth0`) and
uses Wi-Fi (`wlan0`) if Ethernet is down or stops delivering frames.
It switches back after receiving fresh Ethernet frames. Handover can
interrupt delivery and trip controller freshness limits.

Restart the service after changing the host. The native C++ receiver
and `mocap.interface_ip` remain available for legacy benchmarks only.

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
use the Pi kernel receive time shared by both outputs. Readers default to the latest
frame. The recorder uses `latest=False` to consume queued frames in order.
Readers discard packets older than 100 ms. A stalled consumer reconnects
rather than blocking other clients. Keep controller freshness limits enabled.

See [timing benchmarks](../benchmark/README.md) for the independent
protocol comparison.
