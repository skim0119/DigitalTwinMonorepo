# SpiRob retuning data, 13 December 2026

The five training runs and one held-out run are separate recordings of the changed arm. The hardware collector was introduced in commit `34a6c63`. Raw JSONL names and SHA-256 hashes are in each companion JSON. The raw logs remain under `~/retune-recordings` on the Pi. Only completed runs are included. A probe attempt stopped mid-pull and two starts stopped at preload on the timing guard. The arm was not reset between runs.

| File | Protocol | Duration |
| --- | --- | ---: |
| run1 | Individual 0.45 kgf probes | 86 s |
| run2 | Steps to 0.8, 1.5, 2.4, then 1.2 kgf | 284 s |
| run3 | Adjacent transfers with overlap and reversal, up to 1.6 kgf | 200 s |
| run4 | Three cycles per tendon through 2.5, 0.6, 1.9 and 0.1 kgf | 320 s |
| run5 | 2.0 kgf for 35 s per tendon followed by 35 s recovery | 524 s |
| validation/run6 | Unseen single and adjacent pulls with partial release and a 7 s hold | 260 s |

All commands are native motor order. The sweep order is 1, 0, 2, 3, 5, 4, reversed for runs 4 and 6. There is a 12 s initial and 20 s final preload at 0.10 kgf. At most two channels rise above preload. The existing 3 kgf cutoff was retained. This dataset does not characterize loads up to 3.5 kgf. Use the measured tensions for dynamics. Full piecewise-linear schedules are in `experiment/retune.py`.

## Measurements and fitting

The CSV header matches arm-v2 spiral-and-load. Positions are world metres and quaternions are XYZW. The tracked bodies are arm_base, arm_L2 and arm_tip. L1, L3 and reference positions are blank. Circle progress fields are placeholders. Phase suffixes are zero-based segment numbers for the indicated native motor. Timestamps are integer nanoseconds. Preserve controller time and tension history even when multiple samples share a frame.

The fitter transforms poses into the base frame using the previous yaw and motor mapping. It uses case12 geometry unless supplied a replacement. L2 is assigned by preload radius and tip is assigned to the penultimate model station (zero-based index 18 of 20), with the marker offset fitted at preload. Verify geometry, yaw and tendon routing if those changed. The final short geometry entry is named Tip. No new link lengths were measured.

Each trajectory starts with its own reconstructed bend, marker offsets and relaxed material state. The arm retained curvature between trials, especially after run2. The estimated initial plastic reference and mount transforms can absorb part of that history. Compare validation errors before interpreting fitted material parameters. The validation split tests new commands on this same arm and loading history.

Only the first controller row per mocap stamp contributes a pose. The loader also excludes exact consecutive pose repeats per body, including an L2 freeze around 212–215 s in run2. Orientation changes above 8 degrees in at most 30 ms receive 0.25 weight within 150 ms on either side of the jump. This heuristic can also flag real rapid motion. The CSV retains the observations. JSON contains mask windows, load feedback events and quality statistics. Coverage measures finite values before masking.

## GPU run

From the repository root in a fresh Python environment on a compatible CUDA 12 machine, run

```sh
python -m pip install 'jax[cuda12]==0.10.2' scipy cma
bash numeric-rigidlink/retune_gpu.sh
```

The launcher uses GPU 0. Append `--devices 0 1` for two visible GPUs. The default population is 16 with up to 100 generations. The search fits elastic modulus, two Maxwell branch ratios and times, plastic rate, bend yield scale and six tendon gains. The loss averages runs equally and normalizes each phase before masking. Results under `numeric-rigidlink/output/retune-*` include settings, history, best-config.json and held-out validation.json. Compare with baseline.json, the original case12 phase-weighted RMS errors on run6. The validation file is outside the training glob.
