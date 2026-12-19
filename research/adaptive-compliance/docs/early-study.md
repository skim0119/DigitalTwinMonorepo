# Physical SpiRob and Loihi 1 • 16 December 2026

## Outcome

13 measured laps passed. The first three used an unobstructed sweep with relief disabled. Ten adaptive laps followed in four recordings, each resuming the 120 × 6 phase memory. The operator selected a single sequence, so there is no matched nonlearning series. Placement was requested before lap 4. There is no independent record of actual obstacle position or contact. No relocation or removal laps were attempted after the rig window elapsed. The Pi stopped, the lock was released and a fresh dashboard check showed 0.072–0.124 kgf.

The first and last three adaptive laps averaged 9.10 and 8.46 N s in positive excess tendon tension. This is a 7.0% decrease. Lap 12 was particularly low at 7.54 N s, followed by 9.14 on lap 13. Excluding lap 12 as an exploratory sensitivity check leaves a 1.9% reduction. Lap time changed by −0.06 s. Command roughness fell 2.0% but tension roughness rose 1.1%. Tracking RMS rose 0.39 mm and median radius fell 0.30 mm. The radius and tracking changes were within the proposed 2 mm allowances. These ten laps do not establish a steady improvement.

All clear laps triggered the shadow detector near 124–141 degrees. The adaptive triggers clustered near 121–127 degrees. A phase-dependent load change from the arm itself could teach the same response without an obstacle. The clear reference also includes a high-variation lap. The excess integral is positive even in free motion because negative deviations are discarded. It measures excess above a phase-specific reference, not obstacle force. Do not infer contact reduction.

There are additional restart effects. The first lap in each adaptive recording averaged 0.616 N/s command roughness, versus 0.712 N/s for other laps. That difference exceeds the early-to-late change of 0.014 N/s. This is descriptive only. For a new trial, characterize free-motion residuals by phase and match recording lengths between comparisons. Use an independent obstacle contact indicator for evaluation.

## Network and recordings

The same 40 s oscillator, 55 mm target and 4% lag/load pacing rule were used throughout. The Pi provided the immediate dual-LIF reflex. Loihi 1 supplied the sensory spikes for synaptic updates. A two-channel coincidence modulates recent phase eligibility according to the positive summed-load rise over ten updates. The peak rise decays with a 3 s time constant and the phase trace with a three-cell time constant. Updates are distributed by active tendon command with a maximum increment of 48. Each weight is bounded between 0 and 120. After reading each row the Pi retains 80% for the next visit. The last 0.1 turn for measuring gate crossings does not train. Peak relief is capped at 0.018 kgf per tendon. The hardware weights themselves are fixed.

The 150 s recording limit required stops at preload. Short-term state restarted but weights were carried forward. The first visit to every phase in each resumed recording matched the preceding rounded checkpoint exactly. CPG cycles and measured laps have distinct boundaries. The latter are timed from real tip crossings 12 degrees past the starting ray.

All 9,394 logged board patterns matched their six-channel inputs and local spike predictions. Of those, 9,368 returned within the logged update windows. Final replies can remain in flight when scoring ends. A failed startup before lap 7, trial-tojt2txc, unloaded before any completed lap. The board had faulted while sending silent ticks. The revised laptop relay immediately resends rejected idle ticks without altering the watchdog. A silent hardware check passed, then the valid series resumed from lap 6. The first two completed files used revision d85297e and the remaining three used 25a3c06. Both use the same controller and learning rule.

## Data

- study.pdf and study.png show all scored laps and active weights.
- physical-laps.csv has individual measures. comparison.csv has the early and late averages and exploratory sensitivity. The extra sensitivity column always omits the lowest final value of that particular metric.
- chip.csv has source-aligned spikes and relief requests. Blank reply fields mark trailing frames. synapses.csv has the rounded phase rows. last-checkpoint.json contains the saved unrounded state.
- checks.json records file hashes, validation and measurement results. protocol.md records the original plan.
The five selected trial directories are listed in blocks.txt. Use the parent project Makefile target early to regenerate the analysis.
