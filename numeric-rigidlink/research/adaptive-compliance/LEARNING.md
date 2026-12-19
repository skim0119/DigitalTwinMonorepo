# Learning when to yield from tendon spikes

13 December 2026 • Simulation study

[Watch two encounters](../../../data/adaptive-compliance/simulation/reference/learning.mp4) · [Figure](../../../data/adaptive-compliance/simulation/reference/learning.pdf) · [Main trials](../../../data/adaptive-compliance/simulation/reference/trials.csv) · [Stiffness test](../../../data/adaptive-compliance/simulation/reference/calibration.csv)

**Does the arm learn across encounters?** At 128 random sites the mean
normal impulse fell on every lap, from 0.335 to 0.168 N·s over eight laps.
Every site improved overall, 96 improved strictly on all seven transitions.
The biggest single rebound was 0.00309 N·s. The arm continued circling.
The price was departure from its free trajectory, and in some cases the
arm pulled harder to pass on the outside of the sphere.

![Impulse, location, and example mechanism](../../../data/adaptive-compliance/simulation/reference/learning.png)

## Protocol

Use the original 20-link linear elastic tapered body, six unilateral
tendons and frictionless normal penalty of 5 N/mm. The 120-cell LIF ring
generates a six-second circular motor target. Its filtered quadrature
readout sets the direction of bending. This is feedforward tracking with
a tension feedback correction. No measured Cartesian position enters
control. The reference for scoring is the free tip trajectory (about
90 mm radius). Execute two unloaded revolutions for settling and reference,
then insert one stationary sphere without initial overlap. Carry all
mechanical and neural state across eight laps. Reset between placements.

Draw phase indices 100–500 inclusive at 100 Hz and nodes 10–20 uniformly
on the free body. Draw sphere radius uniformly from 9 to 19 mm, then
offset the node radially by a uniform signed fraction within ±0.85 of the
sum of radii. Reject nonpositive radial scale, initial overlap, passive
first-lap impulse below 0.01 N·s or passive contact at the lap boundary.
This deliberately samples reachable encounters away from insertion.
It does not cover the proximal ten nodes, moving obstacles or random
repositioning between laps. One noise draw per site is shared across
controllers, independent Gaussian 0.04 N SD per gauge sample, 20 ms delay.
Development used seed 142. The main run used 63017 and noise seeds
73000–73127. Video sites 1 and 3 are the first accepted placement and
first tip-height placement. CSV indices start at zero.

Integrate normal force magnitude every 2.5 ms. The plotted instantaneous
force is the maximum within each 10 ms control bin. Only the simulator,
placement screen and scorer have access to contact. No contact label,
impulse reward, obstacle position, supervised target action, backpropagation
or training set enters a synaptic update.

## Learning rule

1. Predict unloaded gauge tensions from commanded tendon lengths with a
   two-state bend estimate. With tendon direction u and command c, compute
   T = 2 max(0, c − u·z) and relax z toward 1.42 times the vector sum of
   u T with factor 0.0025/0.0825 per substep. Replaying the current command
   prevents the arm's own learned correction from looking like an obstacle.
   This model assumes known tendon stiffness and relaxation time.
2. Feed the six delayed measured-minus-predicted residuals to the existing
   sensory LIF coincidence circuit. Project signed residuals onto the delayed
   CPG direction and apply a 0.045 N deadband. Sensory coincidence boosts
   this drive into the two opponent E–I populations. Their difference in
   principal spike fractions is s. Each population has 12 principal cells
   and four interneurons.
3. A CPG spike at phase j sets the corresponding presynaptic eligibility
   trace to one. Every gauge tick accumulate 0.45 s times each trace in a
   pending signed update, then multiply traces by 0.95 (195 ms time
   constant). When the phase cell next fires, commit its accumulated update
   and clear the accumulator. In integer units the new weight is
   clip(round(0.98 w + 24 pending), −120, 120). The output w/24 is in mm.
   This local timing rule associates a recent phase with a later reflex
   burst. It is unsupervised associative learning with engineered direction
   and gain, not optimization of the contact integral. Rounding can preserve
   small weights indefinitely.
4. A fast contribution follows 0.965 fast + 0.65 s at 100 Hz. A slower
   contribution filters the latest phase weight with coefficient 0.04 at
   400 Hz. Limit their sum to ±5 mm, pass it through two motor filters and
   apply the result d to each command as 2 + (13 − d) u·CPG in mm.
   Either inward or outward yield is possible. The phase clock never stops.
   At site 1 on lap eight the learned drive crossed 0.05 mm about 470 ms
   before the first passive contact. The arm still touched the sphere.

## Paired evidence

Entries are placement means. XY error averages each site's planar RMS
distance to the free tip at matched time. Impulses are N·s, peak is N.

| Controller | Lap 1 | Lap 8 | Eight-lap total | Peak lap 8 | XY error lap 8 (mm) |
|---|---:|---:|---:|---:|---:|
| Passive | .470 | .470 | 3.758 | .808 | 5.84 |
| Previous directional reflex, mode 23 | .342 | .341 | 2.732 | .547 | 5.23 |
| New reflex, frozen weights | .335 | .335 | 2.680 | .616 | 6.14 |
| New reflex with plasticity | .335 | .168 | 1.749 | .230 | 6.17 |
| Memory played half a turn late | .335 | .333 | 2.669 | .616 | 9.14 |
| Plasticity without immediate motor reflex | .470 | .162 | 1.895 | .219 | 6.36 |
| Continuous residual learning | .266 | .102 | 1.177 | .153 | 6.71 |

- The cleanest comparison is frozen versus plastic. First-lap trajectories
  are identical by assertion. Lap-eight reduction in mean impulse was
  49.7% (95% paired bootstrap 44.7–55.5%) versus frozen and 64.2%
  (59.6–69.1%) versus passive. Resample entire sites 10,000 times.
  Mean impulses over laps were .335, .265, .229, .206, .191, .180, .174,
  .168. Improving transitions numbered 128, 128, 127, 126, 121, 111, 106.
- The shifted control reads the opposite phase weight. Correct timing
  matters. Memory alone nearly matched the final result but lacked immediate
  relief. Mode 23 retains its own free tension template and payout decoder,
  so it is a system comparison.
- The continuous baseline replaces s with the signed deadbanded drive
  clipped to ±1, retaining the CPG and phase memory. It achieved lower
  impulse and larger tracking error. Spiking superiority is unsupported.
- The arm completed at least 0.998 turns per sampled lap. Lap-eight mean
  radius was 90.40 mm with learning. Worst site XY RMS was 21.29 mm.
  Total variation of 3D tip velocity (sum of successive velocity-change
  norms, mm/s) fell from 1246 passive to 911 learned on average, improving
  at 94/128 sites. This is a smoothness proxy. For depths below 200 mm
  (44 sites), passive to learned mean impulse went from .759 to .379.
  At greater depth (84 sites) it went from .319 to .058.
- Nominal clear trials showed zero modulation. Removing the obstacle after
  lap five left 4.02 mm mean XY RMS error on lap eight. Persistent memory
  needs an extinction mechanism for changing environments. A ±10% error
  in the unloaded compliance parameter caused substantial false corrections
  even in clear runs. Low impulse alone can reward missing the trajectory.

## Follow-up calibration

On 64 fresh placements (94321), change actual joint stiffness by factors
0.9, 1 and 1.1. Use a noisy free cycle for a single scalar estimate.
With q the average magnitude of the vector sum of u T divided by three,
estimate unloaded compliance as (13/q − 0.5)/3 under approximately
quasi-static, taut conditions. Compare to each stiffness's own free path.
The calibration and trial noise seeds start at 94000 and 78000 respectively.

| Stiffness | Passive impulse | Calibrated LIF impulse | XY RMS before → after calibration (mm) |
|---|---:|---:|---:|
| 0.9 | .482 | .197 | 21.71 → 6.82 |
| 1.0 | .524 | .208 | 7.00 → 6.96 |
| 1.1 | .579 | .219 | 20.82 → 7.09 |

Calibrated clear runs had no measurable departure from the free path.
Halving the continuous baseline's gains roughly matched first-lap impulse
at nominal stiffness (.374 vs .381). Its final impulse was still lower
(.161 vs .208) with larger error (7.39 vs 6.96 mm).

## Scope and reproduction

This is a software SNN experiment. Only the phase weights are constrained
to signed eight-bit range here. Eligibility, pending updates, force observer,
E–I dynamics and motor filters use floating point. The ring uses the prior
integer recurrence. The current Loihi server cannot run this whole learning
experiment. A staged port could keep the observer and weight commits on
the host and compare spike and command replay before moving plasticity.
Previous hardware results cover only the earlier sensory mapping.

See [the numerical guide](README.md) for the standalone build and reproduction targets.

In the main CSV, abs_events sums unsigned normalized opponent output for
the new controllers. In analog mode it sums drive magnitude. In passive
and original modes that diagnostic is unused. speed_variation is the
velocity variation defined above. The clear controls have zero sphere radius.

[Follow-up study on relocation, forgetting and multiple obstacles](RELOCATION.md)
