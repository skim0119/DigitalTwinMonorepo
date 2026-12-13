# Single-ball pilot with unknown placement

**Question.** With the same mocap circle tracker, does a tension-driven reflex help the tip complete a useful orbit when an unmodeled ball obstructs the arm? This pilot estimates feasibility and variability. It cannot measure obstacle force, prove gentler contact or establish safety.

## Operator card

1. Use the existing base-relative 35 mm horizontal circle, nominal 40 s per lap, one scored lap per launch. Keep mount, calibration, direction, preload, tracking gains, approach and reset procedure identical. Record actual ball diameter once. No particular size or location is assumed.
2. With the arm stopped, secure the ball in a stationary holder at an arbitrary plausible encounter along the swept body or tip. Keep the starting posture, approach and holder clear. Keep hands outside the moving workspace. Use a photo or mark the holder for repeatability. No coordinates, encounter sector, timing or trial label enter the reflex. Do not move the ball during a block.
3. Run the assigned three conditions at that placement. Return to the same unloaded state between launches and use the same settling interval established in clear runs. Record starting pose and six loads. If the ball moves, flag the block, preserve the original records and repeat the entire block after securing it. Do not reposition just because a trial missed.
4. Change placement between blocks. Vary side and height, including body and distal encounters where practical. Keep placement identity hidden from the controller. Have an observer record visible interaction, no visible interaction or uncertain separately for each trial, preferably from video reviewed without controller labels. Optional video never enters the loop.
5. Retain failures, operator stops, missed encounters and quiet trials. If the holder interferes, the arm snags, tracking drops out or an existing protection fires, stop per lab procedure. Do not increase commands to finish a blocked lap.

## Conditions and allocation

- **A** uses the existing progress-governed mocap tracker and native force PID. Compute the same neural signals in shadow if possible, with output disabled.
- **B** adds the shared sensory and directional E–I reflex in software.
- **C** replaces only the six sensory cells in B with Loihi 1. Keep preprocessing, coincidence, direction, motor filtering and tracker on the host. Compare B and C as an implementation check. Use A versus B for the primary effect. A versus C tests the deployed system.

First capture four clear A laps for calibration, then two independent clear A laps for drift and false-trigger checks. After the readiness checks below, use this preassigned schedule. Each row is three independent launches. Commit to each ball position before revealing the order.

| Block | Setup | Order |
|---|---|---|
| 0 | Clear | B C A |
| 1 | Ball placement 1 | B A C |
| 2 | Ball placement 2 | C B A |
| 3 | Ball placement 3 | A C B |
| 4 | Clear | C A B |
| 5 | Ball placement 4 | C A B |
| 6 | Ball placement 5 | A B C |
| 7 | Ball placement 6 | B C A |
| 8 | Clear | A B C |

This gives 18 obstacle and nine clear evaluation laps plus six preparatory laps. Each condition occupies each position twice in ball blocks. Allow 22 minutes of nominal motion plus acquisition, resets, slower laps and placement changes. Use new placements for any later confirmatory study. If the board is unavailable, an explicitly separate software pilot can use A/B in alternating order. Do not label it hardware data.

## Before enabling feedback

The physical tracker commands forces in kgf. The numerical reflex releases lengths in mm. They cannot be directly connected. The following are implementation prerequisites, not currently enabled by this plan.

- Verify latest motor order, signs, units and gauge timestamps. Compute phase-indexed expected tensions from clear A laps, interpolating along the controller's unwrapped reference phase. Convert measured loads to N before subtracting the template. Never update it during obstacle runs. Check residuals against the actual force commands and their lag. A tight force loop may hide disturbance or the tracker itself may create residuals.
- On recorded clear data and separate ball-present A commissioning runs, replay software and chip in shadow on identical samples. Check timing, stale inputs, dropouts, spike agreement and candidate releases. Require no meaningful false release on both independent clear laps and demonstrable response on a visibly disturbed commissioning lap before proceeding. Define meaningful release as a proposed correction exceeding the measured force command resolution for two consecutive tracker updates. If the signal cannot distinguish disturbance, report that result and revise before collecting evaluation data. Keep commissioning placements out of scoring.
- Bench-check a bounded, release-only reduction of nominal force targets, using measured actuator response and the physical tendon map. Verify which channels actually unload. Apply the same mapping, limits and slew control in B and C. Freeze parameters before block 0. Keep the mocap tracker identical. Log whether tracking feedback cancels release. Test tracking attenuation separately only in a subsequent study.
- Keep the local motor loop independent of network waits. Check real sample cadence and a common sustainable neural update rate before enabling hardware. Previous median client times exceeded 10 ms. Do not assume 100 Hz or synthesize new readings by repeating old samples. Match B and C timing and record deviations. Validate local timeout and controlled stop behavior with disconnected outputs. Retain existing hardware lock, watchdog, load and pose protections and independent stop. No automatic switch from chip to simulation.
- Log run and block IDs, condition, ball flag, acquisition, monotonic time, fresh mocap stamp, base-relative world XYZ, reference phase, measured loads, nominal and applied force targets, residuals, spikes, requested and applied reductions, clipping, sequence numbers, round-trip and sample age, interventions and stop reason. Use the [existing tracker](../../../research/circle-control/progress_pi.py) for the common signals. Additional reflex logging and the deadline are required before launch.

## Scoring without contact times

**Primary outcome** is successful lap completion within 80 s after acquisition. Require one forward winding from fresh measured base-relative XY, return within 5 mm of the initial XY for 0.5 s, and no intervention or fault. Use at least 0.98 turns to allow closure tolerance. Start at the first acquired pose. If acquisition fails within 60 s of launch, count a failed attempt. Stop at the deadline. Implement this same scoring hold for all conditions before commanding return. Also report the native tracker's stricter closure and acquisition times separately.

Compute signed angular increments by atan2 of successive XY cross and dot products. Subtract backwards motion. Never credit angle across a missing pose interval over 0.25 s or a radius below 17.5 mm. Flag these events and withhold automatic success credit unless a valid full winding is observed. Retain the failed attempt in operational counts. Report technical failures separately. Never infer progress from reference phase, which slows under tracking error.

**Secondary outcomes** use elapsed time from acquisition and fresh poses only.

- Progress at 40 s is net measured turns clipped to [0,1]. Give completed laps one and stopped failures zero, also report observed progress at stop. Plot turns against elapsed time and compare with each condition's clear laps. Report completion times on joint successes alongside failure counts.
- Compute geometric circle error as absolute horizontal radius error from 35 mm. Report time-weighted RMS and 95th percentile plus vertical excursion from the median clear height. Report minimum radius to expose shortcuts. Show clear and ball trials side by side.
- Define an excursion as radial error above the larger of 5 mm and the pooled clear calibration 95th percentile for 0.5 s. Measure recovery from excursion onset until error stays inside that band for one second with forward motion. Report worst duration, unresolved episodes and trials with no excursion separately. This is tracking recovery, without an assumed contact onset or exit.
- Report stall seconds in trailing two-second windows advancing less than 4.5 degrees, one quarter of nominal speed. Integrate the time satisfying this condition, excluding the initial two seconds and terminal closure hold.
- Report total absolute change in six applied force targets and time at limits. Gauge residuals, spike counts and active release fraction describe mechanism only. No conversion to external force, impulse, work or electrical energy is justified by these logs.

## Decision and reporting

Publish a row per attempt and a paired plot per placement. Count A-to-B rescues, regressions, joint successes and joint failures. Repeat for A-to-C and B-to-C. Show paired 40 s progress differences, clear-run penalties, off-circle deviations and unresolved recovery. Keep all six placements in the primary comparison, including misses. Never select only trials where the reflex fired. A separate descriptive subset can use visible disturbance in A. Do not treat time samples as independent trials.

Advance to a larger study if more placements are rescued than lost, clear performance is retained and progress gains do not come from shortcuts or more interventions. If all conditions complete, report a ceiling effect and use progress and recovery to design the next study. If the ball rarely interacts, report inadequate exposure. Six placements cannot establish equivalence or general superiority.
