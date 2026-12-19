# Reactive compliance presentation

[Play the comparison](reactive.mp4). Two deliberately quantization-sensitive
trials from [the hardware tests](QUANT.md) show distal 93 and middle 42 at
half simulation speed, with a 2.4 s summary hold after each. The orthographic top view looks from the mount along +Z.
The origin O is the fixed base, +X points right and +Y points down.
Axis ticks mark 50 mm from O. The arrows on the oblique view show the
same model axes projected at the mount. The colored line traces the actual
tip and the dashed ring shows a separate obstacle-free run with the same
command. XY offset is the planar distance between the two tips at the
same instant. Above 5 mm the hollow marker shows the reference position.
The orange disk is the projected sphere. Overlap in this projection can
occur at different heights, so use the force trace to identify contact.
The shadow backdrop is visual only. Each panel's sensory raster has one row per tendon sensor.

The bottom raster is shared across all three panels. It replays the
host's 120-cell LIF central pattern generator (CPG) from a copy of the
warmed-up state, recording all four 400 Hz ticks per 100 Hz command.
The vertical axis is cell index. Each cell emits once per six-second cycle.
The replay checks every tendon command against the decoded CPG and the
corresponding payout to within 1e-12 mm.

A single pulse starts the ring. No tip position or target error enters
the CPG. The separate reflex uses measured minus unobstructed tendon
tension at matching phase, with simulated gauge noise and 20 ms delay.
Directional projection determines the reflex drive and sensory coincidence
can boost its response. Payout modifies the command without resetting the
ring. The XY offset and contact force are displayed for evaluation only.
The force plot uses the maximum contact force in each 10 ms simulation bin.
The passive arm receives the same circular command without reactive payout.
Percent reductions use the passive peak for the same obstacle. These are
individual examples, not averages. The hardware panel replays the actual
Loihi 1 sensory trial. All motion is simulated. Host processing includes
the coincidence gate, directional E–I circuit, CPG and motor filters.

## Rebuild

From deployment_loihi use the folder printed by quant.py --challenge --chip
containing the original paired records. The replay checks all 17 output
columns against both recorded runs before rendering. Use Python with
NumPy and Pillow for present.py, with ffmpeg on PATH and Times New Roman
in the macOS supplemental fonts directory.

```sh
make build/plant.so
c++ -DPRESENTATION_LIGHT -O3 -std=c++17 -shared -fPIC ../../../numeric-rigidlink/research/reactive-compliance/render.cpp -o build/render.so
.venv/bin/python movie_data.py build/server/trial-izbn3jip
/usr/bin/python3 present.py
```

## Where time went

The two HDF5 recordings named in quant_standard.json and quant_challenge.json
each contain 1848 requests. For each sample subtract received_us from
completed_us on the same host. For each adjacent pair subtract this service
duration from the interval between client timestamp_us values. This remainder
includes both directions of transport, scheduling, logging after completion
and local simulation. Neither calculation requires synchronized clocks.

| Milliseconds | Standard median | Standard p95 | Challenge median | Challenge p95 |
|---|---:|---:|---:|---:|
| Server receipt to completion | 3.51 | 6.50 | 3.47 | 7.30 |
| Whole request cycle | 12.21 | 152.35 | 11.86 | 148.75 |
| Outside server interval | 8.39 | 148.53 | 8.05 | 144.40 |

Quantiles are calculated independently. The actual client step medians
excluding inter-step work were 11.95 and 11.50 ms. A separate 600-step
server diagnostic measured a median 3.27 ms for board exchange including
I/O and 0.083 ms for decoding and bookkeeping. Client packet encoding
plus decoding took about 1.45 microseconds per pair locally. The server
converts six inputs directly to integer drives with one board tick per
request, so there is no multi-tick spike encoding window.

A separate persistent SSH echo to the same host (80 bytes, 100 measured
round trips after warm-up) had median 7.32 ms and p95 91.45 ms. With
40 ms pauses these were 39.24 and 148.88 ms. ICMP to the same hostname
ranged from 4 to 148 ms over 25 requests. These probes include no board
work. They do not isolate Wi-Fi, routing, SSH or OS scheduling. Test a
wired local path first, then compare persistent secure WebSockets against
the tunnel on that path. For quasi-static experiments measure the age of
each applied response and validate behavior during stale or missing replies.
Simulation time paused during communication in this video.
