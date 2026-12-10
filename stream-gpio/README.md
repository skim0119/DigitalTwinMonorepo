# Spirob GPIO stream

On the Raspberry Pi 4 Model B, build with a C++17 compiler, make, and
Boost.Beast headers. The default mode needs read and write access to
`/dev/gpiomem`. GPIO-only mode needs read access.

```sh
make
./stream-gpio
./stream-gpio --debug-sensor
./stream-gpio -p 5051
./stream-gpio --dry-run
./stream-gpio --gpio-only
./stream-gpio --gpio-only --dry-run
```

Plain `make` from the repository root or this directory builds `stream-gpio`,
`hx711-test`, and the passive probe `debugging/observe-clocks`.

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

With `--gpio-only`, the streamer reads GPIO levels without configuring or
driving any pins. Frames contain only `unix_ms` and `levels`, and the HX711
UDP endpoint is disabled. Combine this flag with `--dry-run` to print those
frames to stdout.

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

The streamer drives all six HX711 clocks, selects channel A at gain 64, and applies
the per-motor calibration to each conversion and five-conversion average.
At startup it reads `dout`, `sck`, `hx711.offset_counts`, and `hx711.counts_per_kg`
from the repository's [pins.json](../pins.json). Restart after editing calibration.
Pass `--config PATH` to the streamer to select another rig file. Changes to
kernel-driven sensor wiring also require updating the device-tree overlay. Stop other HX711 readers before starting
the streamer with HX711 enabled, including in dry-run mode. The dashboard
works with the PID stopped.

For force control, install [control_core](../control_core/README.md) and run
`python3 debug/PID_multi.py --motor 0` from the repo root.
To run every motor except motor 2, use `python3 debug/PID_multi.py --skip-motor 2`.
The controller ignores that motor’s HX711 readings and leaves its STEP and DIR pins alone.
The launcher uses root `pins.json` by default. Pass `--config trial-pins.json`
to try a different configuration. The native controller receives each conversion directly from the streamer over a Unix stream socket and stops on stale data. For a custom port,
set `SPIROB_MONITOR_PORT=5051` to match `./stream-gpio -p 5051`.

The WebSocket `hx711` array is indexed by motor (0–5). Each entry contains
`raw` and `kg`, or is `null` when no reading is available or the last one
is over two seconds old.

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

### Observing HX711 clock pulses

Use `debugging/observe-clocks` to inspect the pulses the Pi sends to the six
HX711s during readout. It samples the clock pins with read-only access to
`/dev/gpiomem`. Leave the streamer running so there are pulses to observe.
From the `stream-gpio` directory on the Pi 4, run a five-second capture:

```sh
make
./debugging/observe-clocks 5
```

The argument is the capture duration in seconds (1–300). When the capture ends,
the tool prints one CSV row per observed burst. Each row gives the motor index,
the first and last observed edge times in nanoseconds since capture began, the
number of rising edges, the longest observed high pulse, and the largest gap
between GPIO samples during the burst. A sampling gap can hide a short pulse.

The probe runs only when invoked. The dashboard gets **Readout Hz** directly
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

Run `make setup-pi` from the repository root on the Pi. It builds the streamer
and overlay, installs the overlay and udev rule, and enables the overlay in
`/boot/firmware/config.txt`. After the first setup, reboot when the rig is idle.
Both the streamer and the standalone sensor test detect the active overlay.
To return to userspace clocking, remove the overlay line and reboot.

After the streamer starts, verify that all six channels selected gain 64:

```sh
grep -H . /sys/bus/platform/devices/spirob-hx711-*/iio:device*/in_voltage_scale
```

On this rig, expect six entries showing `0.000003072`. If the paths are missing,
check for `dtoverlay=spirob-hx711` in the boot config and reboot. If the streamer
reports a gain permission error, rerun `make setup-pi` to install the udev rule
and confirm its service account belongs to the `gpio` group.

### Known issue: occasional ~100 ms gaps at 80 samples/s

A failed read followed by a ~10 Hz histogram entry can indicate a reset.
If Linux delays a userspace clock pulse while `PD_SCK` is high for over 60 µs,
the HX711 powers down. Recovery can leave about 100 ms between accepted reads.
Use the kernel-timed setup above to protect the high pulse.
[Upstream kernel fix](https://github.com/torvalds/linux/commit/4043ecfb5fc4355a090111e14faf7945ff0fdbd5) · [Pi library timing discussion](https://github.com/tatobari/hx711py#warning-possible-random-values)

In matched three-minute runs on `spirob` with all six sensors, failed reads
fell from 50 to 0 and the longest interval fell from 100.12 ms to 16.33 ms.
[Per-sensor measurements](debugging/clock-comparison.json)

#### Reproducing the comparison

For a temporary 180-second comparison, build the baseline and candidate in
separate directories on the Pi. With the baseline service running and its
controller socket idle, run `python3 debugging/measure-stream.py 180` to
record per-motor failures and maximum accepted-read intervals. Then run
`sudo bash debugging/kernel-trial.sh /absolute/path/to/candidate`. The candidate
directory must contain its built streamer, overlay and udev rule. The trial
restores the previous service and SPI0 configuration on exit.
