# Single physical adaptation series

SpiRob with Loihi 1, revision d85297e. One operator-supervised sequence, no simultaneous fixed comparison. Use 40 s nominal laps and 55 mm target with the existing 4% lag/load governor. Keep every 150 s trial timeout and all motion, load, feedback and communication checks. The relay passed 2600/2600 hardware teaching frames before use.

1–3 clear with shadow detection only. 4–13 first placement, recorded as 3+3+2+2. 14–17 relocation in 2+2. 18–20 removal in one block. Stop and verify preload between blocks. Preserve phase weights, restart each acquisition and short-term state. One attempt per block. Resolve a specific fault and verify safety before any retry. End on recurring fault. No retuning.

Use the mean of the three clear six-channel profiles interpolated against commanded phase as reference. Integrate the positive excess separately for each tendon and sum, in N s. Use fixed physical gate crossings for whole laps. Primary comparison is mean of laps 11–13 versus 4–6, with lower values preferred. Report command and tension RMS rates, peak load, lap time, trajectory error and radius in parallel. Flag a radius loss or error increase above 2 mm. Inspect relocation and removal descriptively. This is one sequence. The gauges measure tendon tension, not contact force. Mark incomplete laps and preserve failures.
