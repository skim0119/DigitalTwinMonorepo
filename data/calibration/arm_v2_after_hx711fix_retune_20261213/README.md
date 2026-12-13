# SpiRob retuning data, 13 December 2026

Use the five training CSV/JSON pairs under [mean](mean/) and the independent [validation replay](mean/validation/run6.csv). The GPU launcher selects these by default. [Repeat quality](mean/quality.png) shows how much each time window contributes.

There are 28 completed recordings with 604,069 controller samples and 469,271 distinct frames. The root CSVs are the original six recordings. The repeats directory contains additional unmodified controller exports. The collector was introduced in commit `34a6c63`. From round 3 onward, `d5a43fc` added a starting feedback check and stricter load checks. Raw JSONL names and SHA-256 hashes are in each companion JSON. The raw logs remain under `~/retune-recordings` on the Pi. Only completed runs are included. A probe attempt stopped mid-pull and two starts stopped at preload on the timing guard. A second-round transfer attempt stopped on invalid load feedback. Channel 0 later exhibited intermittent spikes while stationary. Tension was released before round 3. The interrupted recording is excluded. No feedback samples were clipped to pass a force check.

| File | Protocol | Duration |
| --- | --- | ---: |
| run1 | Individual 0.45 kgf probes | 86 s |
| run2 | Steps to 0.8, 1.5, 2.4, then 1.2 kgf | 284 s |
| run3 | Adjacent transfers with overlap and reversal, up to 1.6 kgf | 200 s |
| run4 | Three cycles per tendon through 2.5, 0.6, 1.9 and 0.1 kgf | 320 s |
| run5 | 2.0 kgf for 35 s per tendon followed by 35 s recovery | 524 s |
| validation/run6 | Unseen single and adjacent pulls with partial release and a 7 s hold | 260 s |

All commands are native motor order. The sweep order is 1, 0, 2, 3, 5, 4, reversed for runs 4 and 6. There is a 12 s initial and 20 s final preload at 0.10 kgf. At most two channels rise above preload. The existing 3 kgf cutoff was retained. This dataset does not characterize loads up to 3.5 kgf. Use the measured tensions for dynamics. Full piecewise-linear schedules are in `experiment/retune.py`.

## Selecting repeats

Each mean uses three repetitions. For the probe and levels, rounds 4, 5 and 6 followed complete validation sequences. Other protocols use rounds 3, 4 and 5 after the stepped sweep. The first recording began nearly straight, the second round was interrupted and the third started after tension release. Those different starting conditions matter. The other recordings remain available for history sensitivity checks. Each protocol was recorded independently, so the mean is a representative trajectory and does not reconstruct plastic memory across file boundaries.

The source schedule is identical across repeats. To regenerate the masks, audits, means and overview from the repository root with NumPy, SciPy and Matplotlib installed, run

```sh
d=data/calibration/arm_v2_after_hx711fix_retune_20261213
python -m experiment.average_retune "$d"
python -m experiment.plot_retune "$d"
```

Align the observed end of each segment to the programmed end with a piecewise linear time map. Sample the six load and target traces by linear interpolation at 30 Hz, then average them. Each distinct mocap stamp contributes to its nearest grid bin. Transform poses to the measured base frame before averaging. Positions use weighted means. Orientations use the leading eigenvector of the mean quaternion outer product with sign continuity. Average within each repeat first to prevent high frame rates from dominating. The synthetic base is identity and synthetic stamps are elapsed integer nanoseconds.

Each field has a contributor count and support equal to the sum of eligible repeat weights divided by three. Missing poses stay blank. A single repeat can fill a missing region at most at one-third weight. Spread columns report weighted RMS deviations across repeat means when at least two contribute. Spread above 5 mm or 8° for L2 and 12 mm or 20° for tip reduces the respective field support by a further factor of 0.25. Spread over three times the threshold sets support to zero. These are screening heuristics. The mean fitter uses this support once. Rebuild means to change the source downweight.

## Measurements and fitting

The CSV header matches arm-v2 spiral-and-load. Positions are world metres and quaternions are XYZW. The tracked bodies are arm_base, arm_L2 and arm_tip. L1, L3 and reference positions are blank. Circle progress fields are placeholders. Phase suffixes are zero-based segment numbers for the indicated native motor. Timestamps are integer nanoseconds. Preserve controller time and tension history even when multiple samples share a frame.

The fitter transforms poses into the base frame using the previous yaw and motor mapping. It uses case12 geometry unless supplied a replacement. L2 is assigned by preload radius and tip is assigned to the penultimate model station (zero-based index 18 of 20), with the marker offset fitted at preload. Verify geometry, yaw and tendon routing if those changed. The final short geometry entry is named Tip. No new link lengths were measured.

Each trajectory starts with its own reconstructed bend, marker offsets and relaxed material state. The arm retained curvature between trials, especially after run2. The estimated initial plastic reference and mount transforms can absorb part of that history. Compare validation errors before interpreting fitted material parameters. The validation split tests new commands on this same arm and loading history.

### Tracking quality

For raw replays, the companion JSON observation_masks take precedence over older fitting_masks. Intervals include both endpoints in integer mocap nanoseconds. Each field has independent exclude (0) and downweight (default 0.25) windows. Apply masks to the observation loss only. Always integrate the measured load history. The fitter ignores repeated frame stamps and frozen bodies. It excludes missing or invalid samples, the edges of losses and gaps over 120 ms, and isolated excursions over 6 mm or 15° when flanking observations agree. A 50 ms margin around loss boundaries and 150 ms around jumps over 4 mm or 8° within 30 ms are downweighted. Base invalidity propagates to dependent measurements.

The rotation audit compares tip orientation relative to L2 against the nearest independent training posture, excluding the recording itself. Match on L2-local displacement to the tip and L2 position in mm, and the L2 rotation matrix scaled by 25. Use Euclidean distance below 5. Validation never supplies reference postures. Residuals above 20° reduce orientation weight within 100 ms. A residual over 120° or tip step over 90° stops preprocessing for review. No interval justified a local 180° transform. The physical quaternions remain unchanged. Lack of a close reference is not proof of correctness. The audit records match counts and residuals in each source JSON.

## GPU run

From the repository root in a fresh Python environment on a compatible CUDA 12 machine, run

```sh
python -m pip install 'jax[cuda12]==0.10.2' scipy cma
bash numeric-rigidlink/retune_gpu.sh
```

The launcher uses GPU 0. Append `--devices 0 1` for two visible GPUs. The default population is 16 with up to 100 generations. The search fits elastic modulus, two Maxwell branch ratios and times, plastic rate, bend yield scale and six tendon gains. The loss averages runs equally and normalizes each phase before masking. Results under `numeric-rigidlink/output/retune-*` include settings, history, best-config.json and held-out validation.json. Compare with mean/baseline.json, the original case12 phase-weighted RMS errors on the averaged run6. The validation file is outside the training glob. To study individual histories, pass the dataset root to fit_arm_v2.py with --include-repeats in a separate output directory. Each trajectory then has its own initialization and equal weight, including all original training recordings.
