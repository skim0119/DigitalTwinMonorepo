# GPIO Stream for HX711 and Motor Pulses

![Service](https://img.shields.io/badge/Service-1D4ED8?style=flat-square) ![Stable](https://img.shields.io/badge/Stable-15803D?style=flat-square) ![C++](https://img.shields.io/badge/C++-475569?style=flat-square) ![Raspberry Pi](https://img.shields.io/badge/Raspberry_Pi-475569?style=flat-square) ![systemd optional](https://img.shields.io/badge/systemd_optional-475569?style=flat-square)

**Used by** [`stream-gpio-monitor`](../stream-gpio-monitor/README.md) · [`control_core`](../control_core/README.md)

The streamer publishes GPIO levels and HX711 loads from the Pi.
[`stream-gpio-monitor`](../stream-gpio-monitor/README.md) displays the WebSocket
feed in a browser, and [`control_core`](../control_core/README.md) receives
individual HX711 conversions over a local Unix socket for PID feedback.

The Linux HX711 driver clocks the sensors and reads DOUT. The streamer reads
the resulting counts and uses [`pins.json`](../pins.json) for each motor's
HX711 clock and data pins (`sck`, `dout`) and load calibration.
`control_core` drives the motor STEP and DIR pins. The streamer samples
those pin levels for monitoring.

On the Raspberry Pi 4 Model B, build with a C++17 compiler, make, and
Boost.Beast headers. The streamer and sensor test need read access to
`/dev/gpiomem` and the kernel HX711 devices.

## Setup (systemd, recommended)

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

## Setup (Standalone)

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

With `--dry-run`, the streamer prints one JSON frame per line to stdout at
about 20 Hz. It opens no TCP or UDP sockets.

## What it does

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
dry-run mode. The dashboard works with the PID stopped.

The WebSocket `hx711` array is indexed by motor (0–5). Each entry contains
`raw` and `kg`, or is `null` when no reading is available or the last one
is over two seconds old.

## How to fetch data

With the streamer running, use WebSocket for GPIO snapshots and averaged
loads, or the local Unix socket for HX711 feedback. The examples use port
`5050`. Run the Unix socket examples on the Pi as the streamer user, with
the rig idle and PID stopped. Each new receiver replaces the current one.

### Python + WebSocket

Install the client with `python3 -m pip install websocket-client`.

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

### Python + control_core (monorepo)

Run from the repo root after `make install`. This opens motor 0's GPIO and
reads filtered feedback without sending a motion command. See
[control_core](../control_core/README.md).

```python
from time import monotonic, sleep

from control_core import open_controller

controller = open_controller(motor=0)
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

### C++ + direct Unix socket

On Linux, each binary frame carries one HX711 conversion, with the motor
index, monotonic timestamp, raw and validated loads, and disposition.
Rebuild and restart both ends together. The v2 socket prevents older
24-byte readers from interpreting 40-byte frames.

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
    double raw_kgf;
    double force_kgf;
    std::uint64_t disposition;
};

static_assert(sizeof(Hx711Frame) == 40);

int main() {
    const int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) {
        std::perror("socket");
        return 1;
    }

    sockaddr_un address{};
    address.sun_family = AF_UNIX;
    const auto name = "spirob-hx711-v2-" + std::to_string(geteuid()) + "-5050";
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

### HX711 setup on the Pi 4

The `spirob-hx711` Device Tree overlay gives the seven clock pins to Linux's HX711
IIO driver. The kernel masks local interrupts during each high pulse. The
streamer still polls the same DOUT pins, selects channel A at gain 64,
timestamps accepted conversions, and applies the existing calibration.
The overlay uses the seven pin pairs in this repository, references the Pi's 3.3 V
regulator for IIO scale metadata, and disables SPI0 because sensor 2 uses GPIO7
and GPIO11. Use this configuration on rigs where those pins are dedicated to
the load cells.

[`spirob-hx711.dts`](spirob-hx711.dts) is the editable Device Tree Source.
It declares seven `avia,hx711` devices and their GPIO wiring so Linux can bind
the driver at boot. The streamer reads [`pins.json`](../pins.json) for its
GPIO mapping and load calibration. Calibration changes only require editing
`pins.json` and restarting the streamer. Wiring changes require updating both
files, rebuilding and installing the overlay, and rebooting when the rig is idle.

The read-only auxiliary cell uses BCM 15 for DOUT and BCM 8 for SCK.
Keep UART RX and SPI0 off these pins. WebSocket snapshots expose the latest
conversion in `aux_loadcell` as `raw` counts and uncalibrated `kg`, or `null`
when unavailable or older than two seconds. Motor arrays, UDP replies and PID
feedback retain six channels.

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

After the streamer starts, verify that all six channels selected gain 64:

```sh
grep -H . /sys/bus/platform/devices/spirob-hx711-*/iio:device*/in_voltage_scale
```

On this rig, expect six entries showing `0.000003072`. If the paths are missing,
check for `dtoverlay=spirob-hx711` in the boot config and reboot. If the streamer
reports a gain permission error, check that the udev rule is installed and the account running the streamer belongs to the `gpio` group.

### (Debug Tool) HX711 frequency histogram

Stop the streamer before running this standalone test on the Pi so only one
process clocks the sensors. From this directory, run `make hx711-test`, then
`./hx711-test 10` for a ten-second capture. Use `./hx711-test 10 --exclude 1 --exclude 2`
to clock and display only sensors 0, 3, 4 and 5. Each row shows one sensor.

### (Resolved) Known issue: occasional ~100 ms gaps at 80 samples/s

A failed read followed by a ~10 Hz histogram entry can indicate a reset.
If Linux delays a userspace clock pulse while `PD_SCK` is high for over 60 µs,
the HX711 powers down. Recovery can leave about 100 ms between accepted reads.
Use the kernel-timed setup above to protect the high pulse.
[Upstream kernel fix](https://github.com/torvalds/linux/commit/4043ecfb5fc4355a090111e14faf7945ff0fdbd5) · [Pi library timing discussion](https://github.com/tatobari/hx711py#warning-possible-random-values)

In matched three-minute runs on `spirob` with all six sensors, switching from
userspace to kernel clocking reduced failed reads from 50 to 0. The longest
interval between accepted reads fell from 100.12 ms to 16.33 ms.

## HX711 spike validation

Each tendon compares the magnitude of each conversion to four times the
median of the previous five magnitudes. The first five conversions after
startup, a read failure or a gap of at least 250 ms pass through unchanged.
Every valid conversion updates the history, including flagged values.

| Unix disposition | Validated load |
| --- | --- |
| 0, normal or warming up | Current conversion |
| 1, first nonzero excursion at or above the threshold | Previous validated load |
| 2, successive excursion with the same sign within 30 ms | Current conversion |

The local socket delivers each conversion immediately. WebSocket `kg` and
`estimated_kg` average five validated loads. `raw_kg` preserves the original
calibrated mean and `raw` the mean ADC count. `flagged` counts dispositions
1 and 2 in that batch. UDP recording requests retain unmodified loads.

A short physical transient can also trigger a hold. See the
[controller overload policy](../control_core/README.md#pid-settings).
Run the synthetic cases with `make test-spikes`.
