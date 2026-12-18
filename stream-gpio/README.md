# Spirob GPIO stream

On the Raspberry Pi 4 Model B, build with a C++17 compiler, make, and
Boost.Beast headers. The streamer and sensor test need read access to
`/dev/gpiomem` and the kernel HX711 devices.

## Setup with systemd

Install the [Raspberry Pi dependencies](../README.md#install-on-the-raspberry-pi).
From the repository root, run:

```sh
make setup-pi
```

This builds the streamer, installs the HX711 overlay and udev rule, and enables
the repository's Pi services. After the first install, reboot when the rig is
idle to activate the overlay. Then check the streamer:

```sh
systemctl status "spirob-gpio@$USER.service"
journalctl -u "spirob-gpio@$USER.service" -f
```

## Standalone setup

Use this setup to run the streamer in a terminal. Install the same Raspberry Pi
dependencies and use an account in the `gpio` group. From the repository root,
build the streamer and overlay, then install the overlay and udev rule:

```sh
make -C stream-gpio stream-gpio spirob-hx711.dtbo
sudo install -m 0644 stream-gpio/spirob-hx711.dtbo /boot/firmware/overlays/
sudo install -m 0644 stream-gpio/80-spirob-hx711.rules /etc/udev/rules.d/
sudo python3 scripts/enable_hx711_overlay.py /boot/firmware/config.txt
```

The udev rule gives the `gpio` group permission to select HX711 gain 64.
Reboot when the rig is idle to load the overlay and apply the rule.

If the systemd streamer is running, stop it while the rig is idle with
`sudo systemctl stop "spirob-gpio@$USER.service"`. Then start the streamer
from the repository root:

```sh
cd stream-gpio
./stream-gpio
```

Press Ctrl+C to stop. Use `-p 5051` for a custom port,
`--debug-sensor` for the sensor table, or `--dry-run` to print JSON locally.

With `--debug-sensor`, stdout shows a per-motor table about once per second.
The dt columns measure elapsed time between accepted conversions, including gaps
across report windows. The fail Hz column shows failed conversions per second over the last 1,000 seconds
(or elapsed monitoring time during startup), rounded to three decimal places.
Global fail Hz counts each poll pass with one or more failed conversions once, using the same window.
Waiting for data and the discarded gain-selection conversion are excluded.
Spikes count single-sample peaks or dips with a change of at least 0.1 kgf on
both sides. The last column shows the largest absolute change between successive
valid readings. A real tension transient can also meet the spike threshold.

To observe the table under PID load, leave the streamer running and, from the
repo root in a second terminal, run `.venv/bin/python debug/PID_multi.py --step-test`.
The test repeats until Ctrl+C or a controller stop condition. Each motor alternates
between 0.1 and 0.5 kgf at 1 Hz. Motor 0 starts high and each successive motor's
rising edge follows by one-sixth of a second (60 degrees).

With `--dry-run`, the streamer prints one JSON frame per line to stdout at
about 20 Hz. It opens no TCP or UDP sockets.

The server listens on IPv4 loopback (port 5050 by default). To leave it
running after SSH logout, start it from this directory.

```sh
nohup ./stream-gpio >stream.log 2>&1 </dev/null &
echo "$!" >stream.pid
```

Stop that process with `kill "$(cat stream.pid)"` while it is still running.
This launch method does not restart the service after a Pi reboot.

Each WebSocket text frame contains a snapshot, for example
`{"unix_ms":1730000000000,"levels":262144}`. Bit N is the sampled level
of BCM GPIO N (0–27). The streamer samples the Pi 4’s GPIO level
register at about 20 Hz.
Short motor and HX711 pulses may fall between snapshots.

The kernel HX711 driver clocks the sensors. The streamer selects channel A at
gain 64 and applies the per-motor calibration to each conversion and
five-conversion average.
At startup it reads `dout`, `sck`, `hx711.offset_counts`, and `hx711.counts_per_kg`
from the repository's [pins.json](../pins.json). Restart after editing calibration.
Changes to kernel-driven sensor wiring also require updating the device-tree
overlay. Stop other HX711 readers before starting the streamer, including in
dry-run mode. The dashboard
works with the PID stopped.

For force control, install [control_core](../control_core/README.md) and run
`python3 debug/PID_multi.py --motor 0` from the repo root.
To run every motor except motor 2, use `python3 debug/PID_multi.py --skip-motor 2`.
The WebSocket `hx711` array is indexed by motor (0–5). Each entry contains
`raw` and `kg`, or is `null` when no reading is available or the last one
is over two seconds old.

### Read the stream from Python

Run this on the Pi with the streamer running. In your Python environment,
install the client with `python3 -m pip install websocket-client`.

```python
import json

from websocket import create_connection

socket = create_connection("ws://127.0.0.1:5050", timeout=5)
try:
    frame = json.loads(socket.recv())
    gpio18 = (frame["levels"] >> 18) & 1
    motor0 = frame["hx711"][0]
    print("BCM GPIO 18:", gpio18)
    print("Motor 0 load (kgf):", motor0["kg"] if motor0 is not None else "unavailable")
finally:
    socket.close()
```

Call `socket.recv()` in a loop on the same connection to read continuously.
To run the example from your workstation, first open an SSH tunnel with
`ssh -N -L 5050:127.0.0.1:5050 spirob` in a separate terminal.

### Read PID feedback from Python with control_core

Run the local examples on the Pi as the same user as the streamer. The Unix
socket has one receiver slot. Use either example while the rig is idle and
the PID controller is stopped. A new receiver replaces the current one.

For the Python example, run from the repository root using the environment
created by `make install`. This uses the same feedback path as
[`PID_multi.py`](../debug/PID_multi.py), with simulated motor GPIO and live
HX711 feedback. It reads motor 0's filtered load without sending a motion
command.

```python
from time import monotonic, sleep

from control_core import open_controller

controller = open_controller("pins.json", [(0, 0)] * 6, motor=0, simulate=True)
try:
    deadline = monotonic() + 5
    while not controller.ready():
        if monotonic() >= deadline:
            raise TimeoutError("No fresh reading for motor 0")
        sleep(0.02)
    load_kgf, steps, step_rate = controller.status()[0]
    print(f"Motor 0 load: {load_kgf:.3f} kgf")
finally:
    controller.stop()
```

### Read one conversion directly from C++ on Linux

This example uses the same local socket as
[`Controller::receive()`](../control_core/src/controller.cpp). The streamer
pushes one binary frame per conversion, before the dashboard averaging. Each
frame contains a motor index, a monotonic timestamp in nanoseconds, and the
calibrated load in kgf. These examples use the default streamer port, `5050`.

Save as `read_hx711.cpp`, then build with
`c++ -std=c++17 read_hx711.cpp -o read_hx711` and run `./read_hx711`.

```cpp
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

// Binary frame sent by the GPIO streamer.
struct Hx711Frame {
    std::uint64_t motor_index;
    std::int64_t timestamp_ns;
    double force_kgf;
};

static_assert(sizeof(Hx711Frame) == 24);

int main() {
    const int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) {
        std::perror("socket");
        return 1;
    }

    sockaddr_un address{};
    address.sun_family = AF_UNIX;
    const auto name = "spirob-hx711-" + std::to_string(geteuid()) + "-5050";
    // The leading zero identifies a Linux abstract Unix socket.
    std::memcpy(address.sun_path + 1, name.data(), name.size());
    const auto address_length = offsetof(sockaddr_un, sun_path) + 1 + name.size();
    if (connect(fd, reinterpret_cast<sockaddr*>(&address), address_length) < 0) {
        std::perror("connect");
        close(fd);
        return 1;
    }

    Hx711Frame frame{};
    const auto bytes_read = recv(fd, &frame, sizeof(frame), MSG_WAITALL);
    close(fd);
    if (bytes_read != sizeof(frame)) {
        std::cerr << "Could not read a complete HX711 frame\n";
        return 1;
    }
    if (frame.timestamp_ns == 0) {
        std::cout << "Motor " << frame.motor_index << ": reading unavailable\n";
    } else {
        std::cout << "Motor " << frame.motor_index << ": " << frame.force_kgf
                  << " kgf at " << frame.timestamp_ns << " ns\n";
    }
}
```

### HX711 frequency histogram

Stop the streamer before running this standalone test on the Pi so only one
process clocks the sensors. From this directory, run `make testsuite`, then
`./hx711-test 10` for a ten-second capture. Use `./hx711-test 10 --exclude 1 --exclude 2`
to clock and display only sensors 0, 3, 4 and 5. Each row shows one sensor. The horizontal axis gives
the lower edge of each frequency bin in Hz (the last bin is 125 Hz and above).
Frequency is the reciprocal of the interval between successive accepted conversions,
including gaps after a failed read. Bar height shows the interval count on a
shared scale across all six sensors. The terminal refreshes
four times per second and keeps the final histogram. Redirecting stdout writes
just the final histogram.

The dashboard gets **Readout Hz** directly
from the streamer's count of successful conversions per sensor.

### HX711 setup on the Pi 4

The `spirob-hx711` Device Tree overlay gives the six clock pins to Linux's HX711
IIO driver. The kernel masks local interrupts during each high pulse. The
streamer still polls the same DOUT pins, selects channel A at gain 64,
timestamps accepted conversions, and applies the existing calibration.
The overlay uses the six pin pairs in this repository, references the Pi's 3.3 V
regulator for IIO scale metadata, and disables SPI0 because sensor 2 uses GPIO7
and GPIO11. Use this configuration on rigs where those pins are dedicated to
the load cells.

Commit `72fae0c` (December 10, 2026) moved the clock pulses from the C++
streamer to the kernel driver. The original userspace code drove the GPIOs
directly. If Linux paused the process during a high pulse, the HX711 could
interpret the extended pulse as a power-down signal. With the kernel driver,
the streamer reads raw counts through Linux IIO and converts them to loads.

[`spirob-hx711.dts`](spirob-hx711.dts) is the editable Device Tree Source.
It declares six `avia,hx711` devices and their GPIO wiring so Linux can bind
the driver at boot. The streamer reads [`pins.json`](../pins.json) for its
GPIO mapping and load calibration. Calibration changes only require editing
`pins.json` and restarting the streamer. Wiring changes require updating both
files, rebuilding and installing the overlay, and rebooting when the rig is idle.

The Device Tree Compiler (`dtc`) builds the overlay with this command:

```sh
dtc -@ -I dts -O dtb -o spirob-hx711.dtbo spirob-hx711.dts
```

`-I dts` reads the text source, and `-O dtb` writes the binary Device Tree
format to the file named by `-o`. The `.dtbo` extension identifies a compiled
overlay. `-@` enables symbol metadata. At boot, the Pi firmware resolves
references such as `&gpio` and `&spi0` against the base Device Tree and passes
the merged tree to Linux.
[Raspberry Pi Device Tree documentation](https://www.raspberrypi.com/documentation/computers/configuration.html)

Both the streamer and the sensor test require the active overlay.

After the streamer starts, verify that all six channels selected gain 64:

```sh
grep -H . /sys/bus/platform/devices/spirob-hx711-*/iio:device*/in_voltage_scale
```

On this rig, expect six entries showing `0.000003072`. If the paths are missing,
check for `dtoverlay=spirob-hx711` in the boot config and reboot. If the streamer
reports a gain permission error, check that the udev rule is installed and the account running the streamer
belongs to the `gpio` group.

### Known issue: occasional ~100 ms gaps at 80 samples/s

A failed read followed by a ~10 Hz histogram entry can indicate a reset.
If Linux delays a userspace clock pulse while `PD_SCK` is high for over 60 µs,
the HX711 powers down. Recovery can leave about 100 ms between accepted reads.
Use the kernel-timed setup above to protect the high pulse.
[Upstream kernel fix](https://github.com/torvalds/linux/commit/4043ecfb5fc4355a090111e14faf7945ff0fdbd5) · [Pi library timing discussion](https://github.com/tatobari/hx711py#warning-possible-random-values)

In matched three-minute runs on `spirob` with all six sensors, switching from
userspace to kernel clocking reduced failed reads from 50 to 0. The longest
interval between accepted reads fell from 100.12 ms to 16.33 ms.
