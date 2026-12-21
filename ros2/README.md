# Pi motion capture

The [mocap service](../systemd/README.md) publishes VRPN rigid bodies on
`/poses` and TF in the world frame. The [experiment runner](../experiment-runner/README.md)
starts the NatNet receiver on demand for `/spirob_natnet/pointCloud`.
Both entry points use the same binary with different ROS parameters.

Follow the [Pi prerequisites](../README.md#install-on-the-raspberry-pi).
To build just the overlay without restarting services, use a fresh shell with
the system Python and run from the repository root.

```bash
make setup-ros2
source ros2/install/setup.bash
ros2 pkg executables motion_capture_tracking
ros2 interface show motion_capture_tracking_interfaces/msg/NamedPoseArray
```

Set the Motive server in [cfg.yaml](src/motion_capture_tracking/config/cfg.yaml)
and [natnet.yaml](src/motion_capture_tracking/config/natnet.yaml). Set
`interface_ip` to the Pi address on the multicast network. Rebuild after
changes. Run `make setup-pi` while idle to switch existing services to this
overlay. Check [pose delivery](../debug/README.md#motion-capture-delivery)
with Motive streaming before retiring the previous workspace.

The messages and publisher are adapted from
[UIUC-Robotics/motion_capture_tracking](https://github.com/UIUC-Robotics/motion_capture_tracking/tree/f0e357b222cca0cd4ca552654c96aac8a8afd943)
under the [MIT license](src/LICENSE). CMake fetches the Pi's pinned
libmotioncapture revision and its VRPN dependency into the ignored build tree.
