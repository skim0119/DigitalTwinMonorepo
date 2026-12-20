# Spirob GPIO monitor

![Dashboard](https://img.shields.io/badge/Dashboard-7C3AED?style=flat-square) ![Stable](https://img.shields.io/badge/Stable-15803D?style=flat-square) ![Rust](https://img.shields.io/badge/Rust-475569?style=flat-square) ![Web UI](https://img.shields.io/badge/Web_UI-475569?style=flat-square)

**Reads telemetry from** [`stream-gpio`](../stream-gpio/README.md) on the Pi
or the [digital twin](../digital-twin/README.md) running locally or remotely.
The monitor is a separate program; neither device needs to run its dashboard.

## How it connects to stream-gpio

The Rust monitor normally opens a WebSocket to [`stream-gpio`](../stream-gpio/README.md)
on the Pi through an SSH tunnel. It receives JSON snapshots about 20 times per
second, with a timestamp, sampled GPIO levels, and averaged HX711 raw counts and
calibrated loads. Snapshots can also include sensor readout and failure
statistics and recent motor step rates.

The browser polls the Rust monitor's HTTP endpoint for dashboard updates. For
the digital twin, the monitor reads its status endpoint directly and displays
simulated sensor loads and motor rates. The twin does not produce GPIO levels,
raw ADC counts, or HX711 failure statistics, so those fields show a dash.

## Setup

Install the WebAssembly target and the matching binding generator once:

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.130 --locked
```

From this directory, build the Dioxus dashboard and start the monitor:

```sh
make dashboard
cargo run
```

The Rust monitor opens the dashboard at [127.0.0.1:8080](http://127.0.0.1:8080)
and connects to `spirob:5050` over SSH automatically. SSH must already work
without prompts. The dashboard still starts if the Pi is unavailable. If port
8080 is occupied, for example by the twin's viewer, it uses the next available
port through 8180 and prints the actual address. Set `SPIROB_DASHBOARD_PORT`
to require a particular port. Press Ctrl+C in the terminal to stop the monitor.

From another machine on the LAN, open `http://<monitor-machine-ip>:<dashboard-port>`
using the IPv4 address of the machine running `cargo run` and the printed port.
The dashboard listens on all IPv4 interfaces, and any client that can reach the
port can view readings, change the target, and adjust GPIO smoothing. All
clients of the same monitor share its selected target.

### Choose a target

Enter a **Host or IP** and **Port** in the header, then select **Connect**.
The monitor checks for twin telemetry directly, then tries an SSH tunnel
to the same port on the remote loopback address. Inside the tunnel it checks
for twin telemetry before trying the Pi WebSocket. Enter any alias from
`~/.ssh/config` that supports noninteractive login and port forwarding.
ControlMaster is optional. The default is `spirob:5050`. Switching clears
the previous target's graph history.

Select **Local** to fill in `127.0.0.1` and the configured digital-twin monitor
port, then select **Connect**. The port comes from the resolved twin settings
when available, or from [`digital-twin/settings.json`](../digital-twin/settings.json).
Restart the monitor after changing the twin's port so **Local** uses the new value.
For a remote twin, use its SSH alias to keep the published monitor port
bound to loopback, or enter a reachable IP for a direct connection.

The browser polls every 50 ms by default. Change `dashboard_poll_ms` in
[pins.json](../pins.json), then rerun `make dashboard` and restart the monitor.
If Homebrew's Rust comes first on your PATH, run `RUSTC="$(rustup which rustc)" make dashboard`
to build with the toolchain that has the WebAssembly target.

Use `cargo run -- spirob:5051` to choose an initial SSH target. A numeric
address such as `127.0.0.1:5051` initially connects directly, for example to a
manual tunnel. The header can change the target afterward.

## Try the dashboard without the Pi

From this directory, run the simulator and monitor in separate terminals
after building the dashboard:

```sh
cargo run --example mock_pi
```

```sh
SPIROB_DASHBOARD_PORT=8081 cargo run -- 127.0.0.1:5051
```

Open [the simulated dashboard](http://127.0.0.1:8081). The simulator sends
six HX711 loads and changing motor and HX711 pin levels about 20 times a
second. The simulator binds to IPv4 loopback. Press Ctrl+C in each terminal
to stop both processes.

## Dashboard readings

- **HX711** displays raw counts and calibrated load in kg for each motor
  while the Pi GPIO streamer is running.
  It plots the last 10 seconds of load in kg alongside an EMA that defaults
  to alpha 0.20. Each load graph has a scroll-adjustable EMA slider.
  Each motor has its own vertical scale. Missing readings leave gaps.
  **Noise (g)** is the RMS difference between measured load and a fixed 0.20 EMA over
  the same window, in grams. Rapid changes in load also raise this value.
  **Readout Hz** shows accepted HX711 conversions per second for each motor over
  the latest one-second reporting interval. Older streamers show a dash.
  **Failed polls** counts a poll once even if several motors failed in that poll.
  **Fail Hz** shows each motor’s failed conversions per second over the last 1,000
  seconds (elapsed time during startup). The global rate counts a poll with any
  failures once. Both update about once per second. A dash means the streamer
  has not supplied the rate.
  The tab also displays DOUT and SCK pin levels.
- **Motor outputs** displays PUL and DIR pin levels and the native controller’s signed command in steps/s. Zero means idle. A dash means no recent controller telemetry (250 ms timeout). Rebuild the native controller and Pi streamer as well as the dashboard to enable this column.
- Scroll over a signal's slider or use the slider's arrow keys to adjust
  EMA alpha from 0.01 to 1.00.

The load sliders redraw the visible EMA. The GPIO sliders change smoothing
for incoming samples. GPIO graphs show the last 10 seconds of sampled
levels and the EMA. RTT is the stream's WebSocket ping/pong round-trip time.
EMA high is a smoothed share of sampled HIGH levels, with 0.20 as the default alpha.
Fast pulses can be missed between samples.
