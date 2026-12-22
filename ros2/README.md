# Legacy ROS 2 motion capture

The Pi uses [stream-mocap](../stream-mocap/README.md) for normal operation.
This optional overlay supports external clients and the [legacy benchmark](../benchmark/README.md).
It is excluded from `make setup-pi`.

Install ROS 2 Jazzy in `/opt/ros/jazzy` on Ubuntu 24.04 arm64, the
[Pi build dependencies](../README.md#install-on-the-raspberry-pi), and
`python3-colcon-common-extensions ros-jazzy-ros-base ros-jazzy-tf2-ros ros-jazzy-sensor-msgs ros-jazzy-rosidl-default-generators`.
Run in a dedicated shell from the repository root.

```bash
make setup-ros2
source ros2/install/setup.bash
ros2 run motion_capture_tracking motion_capture_tracking_node --ros-args --params-file "$(ros2 pkg prefix --share motion_capture_tracking)/config/cfg.yaml"
```

The archived overlay has its own [VRPN](src/motion_capture_tracking/config/cfg.yaml)
and [NatNet](src/motion_capture_tracking/config/natnet.yaml) parameter files.
Rebuild after editing them. The active Pi services read the root `pins.json`.

The messages and publisher are adapted from
[UIUC-Robotics/motion_capture_tracking](https://github.com/UIUC-Robotics/motion_capture_tracking/tree/f0e357b222cca0cd4ca552654c96aac8a8afd943)
under the [MIT license](src/LICENSE). CMake fetches the Pi's pinned
libmotioncapture revision and its VRPN dependency into the ignored build tree.
