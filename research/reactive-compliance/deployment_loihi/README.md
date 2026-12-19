# SpiRob on Loihi 1

See the [project guide](../README.md) and [numerical study](../../../numeric-rigidlink/research/reactive-compliance/README.md). Restore private fixtures via `python3 ../link_inputs.py` after copying the dataset. The replay described below is separate from [physical trials](PHYSICAL_LAPS.md). Live tools can move the arm.

![Numerical](https://img.shields.io/badge/Numerical-BE185D?style=flat-square) ![Work in progress](https://img.shields.io/badge/Work_in_progress-64748B?style=flat-square) ![Python](https://img.shields.io/badge/Python-475569?style=flat-square) ![Loihi 1 optional](https://img.shields.io/badge/Loihi_1_optional-475569?style=flat-square)

**Related experiment tooling** [`experiment-runner`](../../../experiment-runner/README.md)

This package runs a one-chip **offline replay** of the spiking circle generator and adaptive E–I tendon reflex. The same integer NengoLoihi model drives the emulator and the NxSDK hardware path. A board run reads probes and compares them with the emulator before accepting any result. No motor driver, serial port, or live gauge interface is opened.

## First run

Run from this directory. The portable tests need only the Python files, dependencies and local `fixtures.npz`. For a fresh emulator environment, use Python 3.11 as tested here.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python replay.py --preflight
python -m unittest -v
python replay.py
```

### On the Loihi 1 host

Use a copy of the lab's working NxSDK environment with the site's normal board reservation settings. Keep its Python and NxSDK installation. [NengoLoihi 1.1.0](https://www.nengo.ai/nengo-loihi/v1.1.0/index.html) lists Nengo 3.1–3.2 and NxSDK 0.9.0–1.0.0 as compatible. This package uses the low-level block API and pins NengoLoihi 1.1.0 and Nengo 3.2.0. NxSDK is supplied by the lab. For a host with existing scientific packages, install the two Nengo packages in that environment and check dependency resolution.

```sh
python -m pip install nengo==3.2.0 nengo-loihi==1.1.0
python -m pip check
python replay.py --target hardware --preflight
python -m unittest -v
python replay.py --target hardware --case clear
python replay.py --target hardware
```

Preflight checks SDK import and version, register formats, resource limits and allocation. It does not connect to the board. The clear run checks startup and two autonomous laps with quiet sensory input. The last command reinitializes the board for each of five traces. Hardware mode requires NxSDK and never falls back to emulation. Avoid Python's `-O` flag because NengoLoihi uses assertions in its validators.

Hardware output goes to a fresh `build/hardware/run-*/` directory. Each `*_capture.npz` contains both the board raster and the local integer reference. Every one of the 1,205 × 184 entries must agree. A mismatch stops the run and reports the first zero-based row and cell. Check input transport timing, probe alignment and signed weight formats before changing the circuit. No alignment shift is fitted. Only successful comparisons get a JSON report with `board_matched_emulator` set to true. Emulator output goes to `build/emulator/`. Use `--out DIR` to change the output root.

## What runs where

| Component | Execution | Design |
|---|---|---|
| CPG | 120 compartments, core 1 | Single seed, excitatory ring, self-inhibition after firing |
| Reflex | 24 E and 8 I compartments, cores 2–3 | Two opponent pools, recurrent excitation, cross-inhibition and slow self-adaptation |
| Relays | 24 E and 8 I copies, cores 4–5 | Cancel fast synaptic tails after one tick |
| Input | Host before replay | Six measured-minus-clear errors, phase projection, sign gate, 0.08 N deadband and signed binary spike encoding |
| Readout | Host after replay | Four-pole filter of observed CPG spikes, signed E count, payout limiter and six shortening signals |

The model uses **184 compartments across five logical cores**. The original 152 neurons carry the circuit state. The extra 32 relay neurons implement two timescales using one current trace per E cell. No trained weights or software E–I recurrence are used.

A logical tick is 10 ms. The CPG is retimed from the study's 400 Hz implementation. It crosses threshold on the fifth tick after excitation and cancels the remaining current with a negative self-connection. The original ring clears both state variables at threshold. The two implementations are compared at their spike outputs. Each 50 ms event occupies the first of four 2.5 ms readout bins per tick. The first CPG spike is at probe row 5. One lap warms the decoder, then rows 605–1204 cover the scored six seconds. No periodic host pulse drives the ring. A 20-lap emulator test checks for drift or extra waves. Logical time gives no wall-clock latency guarantee.

The signed sensor drive uses 6,656 mantissa units per N. The host rectifies each polarity separately and subtracts the rounded residual of its previous input with retention 3,809/4,096. The resulting signed word uses two groups of seven magnitude bits. Inputs beyond 16,383 units are rejected. The E population retains a negative self-current after each spike. Delayed weights −93 and +848 cancel most of the remaining +100 recurrent and −912 inhibitory currents. These are approximations to the study's real-valued coefficients. The mapping checks weight quantization by round trip before allocating the model.

## Replaying a recording

```sh
python replay.py --gauges errors.csv --phase 0.0
python replay.py --target hardware --gauges errors.csv --phase 0.0
```

Supply exactly 600 headerless CSV rows. Each contains a consecutive sample index from 0 through 599 and six finite signed measured-minus-clear errors in N, ordered by tendon azimuth 0°, 60°, …, 300°. Align the clear template and recording to the same six-second cycle. Phase is the study parameter in radians, with the encounter direction at mid-cycle. The first sample corresponds to the last readout bin of the first tick after warm-up. Do not advance or delay the input. The host pairs each sample with its nominal measurement phase and applies the study's two-sample delay. The last two samples therefore have no effect inside this lap.

The host preloads sensor spikes using the expected phase because the replay uses NxSDK's batch spike generator. Observed CPG spikes must match that phase sequence exactly. The decoded commands always use the observed spikes. A custom recording has no simulated ground truth, so only the timing checks and board-to-emulator comparison apply.

### Output arrays

Open each case file with `numpy.load(path, allow_pickle=False)`.

| Field | Shape | Meaning |
|---|---|---|
| `raw` | 1205 × 184 | Binary probes, columns 0–119 CPG, 120–143 E, 144–151 I, 152–183 relays |
| `drive`, `release_mm` | 600 each | Signed excess in N and decoded payout in mm |
| `rhythm` | 2400 × 8 | Filtered x, y and six tendon projections |
| `shortening_mm` | 2400 × 6 | Simulated tendon commands at 400 Hz |
| `study_reflex`, `study_shortening_mm` | 600 × 32, 600 × 6 | Bundled cases only, compared at 100 Hz against every fourth output starting at index 3 |

## Emulator validation

The four development traces (clear, 60% station, 90% station and inward offset) reproduced every CPG and E–I event. The fifth fixture, `worst`, was selected after the independent sweep for its largest command error. It checks the known integer raster for placement 80206, including 53 differing reflex bins relative to the study. The hardware acceptance criterion remains exact agreement with the integer emulator for every case.

| Metric across 256 held-out study placements | Emulator result |
|---|---:|
| Exact CPG rasters | 256/256 |
| Exact E–I rasters | 191/256 |
| All six commands within 10⁻⁹ mm at every scored sample | 194/256 |
| Pooled command RMS error | 0.00261 mm |
| 95th percentile of per-trial maximum absolute command error | 0.06584 mm |
| Largest absolute command error | 0.14587 mm |

These results compare the same recorded inputs. In a physical loop, changes in tendon commands would change the next measurement. Board timing, power, contact relief and live control remain unverified. A live implementation would need synchronized sensor transfer and decoding, measured deadlines, calibrated motor limits and independent shutdown handling.

### Reproduce the numerical inputs

In the full repository, the exporter compiles the adjacent reactive-compliance solver with C++17 in a temporary directory. The reference is the spiking E–I study at commit `73d2927`. The first command regenerates the five fixtures. The second replays the 256 placements from seed 61035, verifies the reference event counts against `results/spike_holdout.csv`, and writes per-case metrics to `build/holdout.json`.

```sh
python export_fixtures.py
python export_fixtures.py --holdout
```
