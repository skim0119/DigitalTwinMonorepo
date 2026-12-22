# SpiRob Pi services

Systemd runs the [GPIO streamer](../stream-gpio/README.md),
[stream-mocap](../stream-mocap/README.md), [experiment server](../experiment-runner/README.md)
and [debug board](../debug-board/README.md). Use the Pi account that owns
`~/spirob_py_code`. No service sources a ROS workspace.

## Upgrade an existing Pi

Enable NatNet unicast for rigid bodies and labeled markers in Motive.
While idle, run these commands from the checkout after pulling the new code.
The last command requires sudo and refreshes the three mocap-related units
without restarting GPIO or installing firmware.

```sh
.venv/bin/python -m pip install -e ./stream-mocap
make activate-mocap
```

Remove any old shell commands that start extra publishers. You can also
comment out the ROS and workspace setup lines in `~/.bashrc` and source them
only in shells used for legacy work. Check delivery with
`.venv/bin/python debug/check_mocap.py --duration 10` while Motive is streaming.

## Full installation

If upgrading an older HTTP deployment, review any systemd overrides for
`spirob-experiment@$USER.service` before setup. Existing overrides still apply.

```sh
cd ~/spirob_py_code
make setup-pi
systemctl status "spirob-gpio@$USER.service" "spirob-mocap@$USER.service" "spirob-experiment@$USER.service" "spirob-debug-board@$USER.service"
```

Setup installs the Python packages into `.venv`, builds the streamer, and
uses `sudo` to install and enable all four units. Setup also enables the six-sensor HX711 overlay for the Pi 4 pin map. It uses
GPIO7 and GPIO11 and disables SPI0. Reboot when idle for first activation.
Run setup again while the
rig is idle to reinstall the units and restart the services.

The GPIO streamer serves load-cell samples on loopback port 5050. The
experiment server listens on all IPv4 interfaces on TCP port 8000. Clients on
the lab LAN can submit to `http://<pi-lan-ip>:8000/run`. The endpoint accepts
actuation uploads without authentication, so keep port 8000 on the trusted lab LAN.

The experiment server, debug board, and foreground collector share the motor
lock. Wait for the current tool or trial to finish before starting another.
The experiment service accepts runs again as soon as the lock is released.

See [the experiment commands](../experiment/README.md) for parameters and
output locations.

## Remove the Pi services

When the rig is idle, run `make remove-pi` as the same account used for setup.
It stops and disables the four services and removes their unit templates.
The built streamer, Python environment, motion capture build, and experiment
recordings stay on disk.
