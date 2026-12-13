# Single-marker pilot · 13 December 2026

The physical arm followed a 35 mm circle using position feedback only. The obstacle and holder were removed. Each lap begins at acquisition and ends at the first completion flag. RMS is radial error about the base in world XY across controller samples, including repeated poses. Peak load is the maximum single tendon reading across full-rate samples.

| UTC start | Seconds | Turns | RMS mm | Peak kgf | Longest pose gap ms |
|---|---:|---:|---:|---:|---:|
| 19:32:06 | 51.876 | 1.0035 | 1.185 | 1.271 | 175 |
| 19:33:34 | 44.574 | 0.9969 | 1.217 | 1.260 | 137 |

Two further attempts at 19:34:47 and 19:35:51 stopped on marker loss before completing acquisition. The first recorded no control samples. The second reached 2.02 s. The original logs cannot distinguish dropout, ambiguity and rejection by the jump gate. The wrapper now logs cumulative rejection counts and base orientation. Keep the 250 ms timeout. Verify continuous tracking during acquisition before obstacle trials.

## Reproduce the non-actuating comparison

From deployment_loihi run `.venv/bin/python marker_replay.py marker_pilot/*.npz`. With an idle Loihi 1, configured SSH tunnel and credentials, add `--chip` for a new recording. The two files contain full-rate XY and time, 20 Hz causal samples of loads and commands, and paired sensory outputs. Both files contain the same session timing vector. The original logs lacked orientation so the directional analysis uses a subsequent static base reading (xyzw 0.010745, −0.000805, −0.073150, 0.997263). Future JSONL input requires logged base orientation and build/marker/progress-base-gain.npy.

Phase-only compensation produced a spurious 8.04 mm virtual release in the second clear lap using the first as reference. We fitted a 300 ms first-order command follower initialized from measured load, with sensory and directional deadbands of 0.45 and 0.35 N. Both laps informed tuning. Each yielded 13 sensory spikes, with zero and three coincidence events respectively, no excitatory output and zero virtual payout. These are training observations. Sensitivity to real contact remains unknown. The virtual displacement has no calibrated conversion to the physical tension setpoints.

Software ran first. Loihi 1 ran the six sensory neurons only with host blanking and downstream E–I processing. Across 1,038 and 892 input ticks all 26 spikes matched, with zero differing bits of 11,580. The unpaced session included 24 zero ticks between laps. Median, p99 and maximum round trips were 11.29, 154.30 and 189.48 ms. 302 of 1,954 exceeded 50 ms. Server counters showed 67 deadline misses and zero missing requests (experiment_c76297ec8f4042f8827594bb0e125f56.h5). This measures replay fidelity, not closed-loop performance. Use asynchronous responses with stale-output rejection before live deployment.
