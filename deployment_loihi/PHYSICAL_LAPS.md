# Physical SpiRob learning demo

The test asks whether tendon feedback on one pass can reduce load and command roughness and shorten the next passes without cutting the circle. No obstacle position, contact force, reward, or training dataset enters the controller. Use an independent contact switch or video to label encounters for analysis when available. Gauge readings alone cannot establish contact force.

**Hold physical motion until the buffered relay passes the full no-motion check on the Pi and Loihi.** The unbuffered relay stopped after 199 requests on its last check. The new laptop queue starts with 250 ms of teaching history to absorb short network gaps. The 1.5 s age limit and immediate reflex are unchanged. Offline tests passed with 200 synthetic replies and injected 400 ms interruptions. The buffered version still needs hardware validation.

## Deployment choice

Use **--teacher** for all runs below. Plain SSH latency spikes exceeded the direct reflex deadline in preparation. The Pi executes the validated integer dual LIF immediate reflex. The laptop pipelines the same six drives to Loihi 1. Only returned hardware spikes can teach the 120 by 6 phase weights. Every response carries its source index. It affects subsequent visits to that phase and cannot launch a delayed relief pulse. Reject missing, malformed, misordered or over-1.5-second-old teaching frames and unload on a stream fault. A synthetic two-event preflight checks chip equivalence. Keep the same split for the fixed comparison, with phase learning disabled. Do not switch modes within a pair.

## Signal path

1. On the Pi a 120-cell spiking ring advances at up to 60 ticks/s. Opponent LIF populations encode Cartesian feedback and tendon rates around a bounded allocation. A local PID tracks six tension setpoints. The reference starts at −Y, radius 55 mm. A filtered lag or load signal can slow the ring by up to 4% on **every** lap. Nominal reference periods span 40–41.67 s. No scheduled speed increase.
2. At most 20 times/s the Pi sends six quantized absolute tension prediction errors to a laptop over SSH stdio. The laptop uses the existing authenticated tunnel and the resident Loihi 1 network `spirob_dual_add_v1`. Each accepted external tick returns six somatic bits from six soma–dendrite pairs. Motor control never waits for a reply. In the alternate direct mode only (omit --teacher), late answers past 100 ms are ignored. A malformed reply or 350 ms without a fresh reply triggers unloading. No software spike fallback.
3. On the Pi, spikes on two tendons within two updates plus a 1 N summed increase over ten updates in the preceding 2.5 s trigger brief proportional relief with a six-second lockout. Active tendons receive more relief. Unsupervised plasticity credits the preceding six phase intervals (about 2 s), exponentially weighted with a three-cell time constant. At the next visit each supported weight takes 98% of its prior value plus the rounded credit, bounded to 0–120. Unsupported rows halve. Memory resets for each trial. This is a host eligibility rule driven by physical spikes. The chip weights are fixed.
4. The larger of learned and immediate relief is slew limited and capped at 0.018 kgf per tendon, respecting the 0.10 kgf floor. The damped 0.95 kgf target ceiling and 0.24 kgf/s active motion limit remain. Normal unloading uses the existing return rate. Keep all configured load, tracking, loop and motion limits active.

## Operator sequence

From this directory use the existing laptop environment, local client files, token in .env, SSH aliases and tunnel on 18765. Verify the checkout and Pi match the deployed revision. Use an empty board in external one-tick mode with 100 ms age limit. No server edits.

```sh
REV=$(git rev-parse origin/main)
.venv/bin/python lap_bridge.py check --teacher --revision "$REV"
```

This no-motion test requires two synthetic events and all 200 matching teaching replies. It opens neither ROS nor the controller. Resolve failures before motion. Once the operator confirms readiness, verify the stop control, clearance, tracking and preload. Keep hands out throughout motion. Run these individually, reviewing the printed checks between recordings.

* **Clear** — `.venv/bin/python lap_bridge.py clear --teacher --revision "$REV"` with no obstacle. One lap with shadow detection, no relief. Check for background triggers. After stop and preload, secure a soft, yielding breakaway obstacle for a shallow encounter on the observed distal sweep away from acquisition and the timing gate. The previous median tip radius was about 39 mm. Avoid occluding markers. Leave the obstacle unchanged for both runs.
* **Fixed** — `.venv/bin/python lap_bridge.py fixed --teacher --revision "$REV"`. Three consecutive laps with immediate Pi reflex and shadow Loihi responses.
* **Adaptive** — `.venv/bin/python lap_bridge.py adaptive --teacher --revision "$REV"`. Three consecutive laps starting from zero memory. First encounter teaches, subsequent passes can anticipate. Budget one recording per condition, at most 150 s each including approach and unload after preflight. No tuning sweep.

Preflight requires fresh base, L1, L3 and isolated tip, plausible geometry and six ready gauges near preload. Use the established rig stop on unsafe motion or snagging. After any stop verify actual loads and controller state. Return to preload only when safe. Preserve partial logs. Retry only after identifying and correcting a fault. End on recurrence. Verify all gauges at 0.10 ± 0.065 kgf, controller stopped and lock free before releasing the rig.

## Readout

Each trial saves board.jsonl locally plus a hash-verified Pi recording under build/server/trial-*/. Pi originals are under ~/marker-pilot/. After releasing the rig run the following with the three recording paths.

```sh
.venv/bin/python ../research/circle-control/lap_metrics.py "$CLEAR" "$FIXED" "$ADAPTIVE"
```

Time positive tip crossings of a fixed ray 12° after −Y using mocap timestamps. A 0.1-turn tail permits the last crossing. Exclude approach and unloading. Compare RMS first differences at 10 Hz in N/s across six gauge and command channels. Also report peak tendon force, summed tension integral, radius and planar error. Require all crossings, no fault or load pause, verified preload, at least 90% valid teaching responses with exact agreement on every returned six-bit pattern and median radius at least 35 mm each lap.

A positive paired demonstration requires no clear triggers, events in both obstacle runs, learned activity, and lower lap 3 time and both slew metrics than lap 1. These changes must also outperform the fixed run's changes. Allow at most 2 mm additional tracking RMS or median radius loss both directly and relative to fixed. Inspect lap 2 separately for monotonicity. These are proposed demo criteria. A single pair cannot establish repeatability or rule out order effects.
