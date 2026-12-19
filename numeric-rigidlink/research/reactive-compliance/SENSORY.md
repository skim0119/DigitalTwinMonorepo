# Fast sensory feedback during obstacle contact

[Six-scene video](sensory.mp4) · [Comparison figure](figures/sensory.pdf) · [Independent trials](results/sensory_new.csv) · [Clear sweeps](results/sensory_catch.csv)

## Does faster sensing lead to faster unloading?

The six new sensory cells accelerated directional firing and cable release. In 1,024 fresh sphere placements, the median **paired** advance to 0.10 mm payout was **77.5 ms** (95% bootstrap interval 70–83.75 ms). Peak normal force fell by **3.86%** (3.55–4.07%) relative to smooth E–I. Normal impulse fell by 1.92% (1.76–2.16%). These are numerical closed-loop comparisons. The circuit has no access to the obstacle or the contact force.

| Controller | First sensory spike | First excitatory spike | 0.10 mm payout | Peak load | Impulse |
|---|---:|---:|---:|---:|---:|
| Earlier held E–I | — | 302.5 ms | 327.5 ms | 0.710 N | 0.462 N s |
| Current smooth E–I | — | 257.5 ms | 310 ms | 0.685 N | 0.450 N s |
| Single-trigger sensory + E–I | 75 ms | 132.5 ms | 187.5 ms | 0.649 N | 0.439 N s |
| Two-tendon sensory + E–I | 75 ms | 150 ms | 205 ms | 0.649 N | 0.437 N s |

Each column gives marginal medians. For paired estimates we take the difference or percentage change within each placement first. The table's 310 and 205 ms medians therefore give a different contrast than the 77.5 ms paired estimate. The earlier held controller also uses a different motor follower, so the smooth comparison isolates the sensory addition.

All 1,024 smooth and two-tendon trials passed the sweep and return criterion. Payout was earlier in 1,022 and tied in two. Peak load decreased in 940, tied in one and increased in 83. Of the increases, 28 exceeded 1% and the largest was 23.15%. Relative to smooth E–I, median paired increases were 0.076 mm in tip tracking RMS error and 9.78% in total signed payout travel. Faster response does not guarantee lower contact force.

## Reading the animation

Both arms use the same 120-cell spiking CPG, placement, noise and smooth motor follower. The right arm adds six sensory cells to the 32 directional cells. The blue S, green E and purple I traces show the **maximum pre-reset membrane potential divided by the cell's own threshold** in each group at each 10 ms update. The display caps the ratio at one. Dashed lines mark threshold. A group's maximum can switch cells from one update to the next. Individual spikes appear in the 38-row raster. Lamps persist for 50 ms. The load and payout curves retain all 400 Hz mechanical samples.

| Video start | Obstacle | First sensory spike | Smooth → fast payout delay | Smooth → fast peak |
|---|---|---:|---:|---:|
| 00:00.0 | 90% sphere | 35 ms | 175 → 100 ms | 0.551 → 0.519 N |
| 00:14.3 | 60% sphere | 185 ms | 1,052.5 → 397.5 ms | 1.936 → 1.927 N |
| 00:28.6 | Inward sphere | 47.5 ms | 290 → 235 ms | 0.621 → 0.592 N |
| 00:42.9 | Star | 125 ms | 552.5 → 225 ms | 2.249 → 2.231 N |
| 00:57.2 | Crescent | 80 ms | 237.5 → 162.5 ms | 1.396 → 1.426 N |
| 01:11.5 | Twisted S | 70 ms | 202.5 → 155 ms | 1.245 → 1.219 N |

The second scene explains the original concern. Its first sensory spike arrives 185 ms after contact and its first E spike at 255 ms. Payout reaches 0.10 mm 655 ms sooner than with smooth E–I. The peak changes by only about 0.009 N. The crescent illustrates an increase despite earlier payout.

## Circuit

1. At each 100 Hz decision use the six measured-minus-template tensions from two samples earlier. Each sensory LIF integrates the magnitude of one error in N with the recurrence `v = 0.6 v + max(|error| − 0.09, 0)`. Fire at 0.16 and reset to zero. Ignore the following four samples in that cell.
2. When a new spike and a spike from a different tendon occur within the current and previous two bins, set facilitation to one. Otherwise multiply it by 0.8. The single-trigger variant allows any spike and removes the refractory interval. It changes both features.
3. Decay suppression by 0.95. Multiply the existing signed, gated, deadbanded drive by `1 + 3 × facilitation × (1 − suppression)`. Evaluate the unchanged E–I recurrence. Any E spike sets suppression to one for the next update. This limits amplification during sustained firing. Sensory events alone cannot select a release direction or cause a motor pulse when the directional state and input are zero.
4. Keep the smooth motor interface fixed at a 0.04 N directional deadband, gain 1.8, target decay time 380 ms, two 50 ms filters and a 60 mm/s rate limit.

Afferent integration precedes directional integration **within the same 10 ms tick**. The multiplicative gain and coincidence rule run in the numerical simulator. A hardware mapping must account for any transport and inter-layer delay. No chip or motor experiment was performed.

## Noise and shape controls

| Gauge noise SD | Smooth E–I | Single trigger | Two tendons |
|---|---:|---:|---:|
| 0.04 N | 0/256 | 0/256 | 0/256 |
| 0.08 N | 0/256 | 84/256 | 13/256 |
| 0.20 N | 207/256 | 256/256 | 256/256 |

A false payout is a clear turn reaching 0.10 mm in either direction. At 0.08 N every clear turn produced at least one sensory spike. The two-tendon criterion limits transfer of isolated spikes to motor release. The sensitivity to gauge noise warrants measuring the physical noise floor before deploying this controller.

| Shape | Paired delay saved | Peak reduction | Peak increases over 1% | Smooth → fast passes |
|---|---:|---:|---:|---:|
| Sphere | 76.25 ms | 3.90% | 3/128 | 128 → 128 |
| Star | 105 ms | 0.99% | 25/128 | 95 → 95 |
| Crescent | 77.5 ms | 1.88% | 26/128 | 121 → 121 |
| Twisted S | 47.5 ms | 2.01% | 32/128 | 123 → 124 |

The [shape tests](results/sensory_shapes.csv) reuse 128 common placements per shape. One crescent trial missed the smooth payout criterion, leaving 127 paired responses for that delay. Load sums the simultaneous normal forces on the obstacle lobes.

## Reproduction and data splits

- The 128 [development placements](results/sensory_dev.csv) support gain comparisons. Initial single-trigger tests on the [existing sphere cohort](results/sensory_test.csv) and [128 clear turns](results/sensory_clear.csv) motivated the coincidence and refractory revision. These data are exploratory.
- The final comparison uses 1,024 new placements at seed 91673 and 256 new clear turns per noise level at seed 91674. All controllers share each placement and noise realization, including four-turn calibration noise. Each arm evolves under its own measured tensions. Bootstrap intervals resample paired placements 10,000 times.
- Contact onset uses the first positive 2.5 ms passive load sample. Latencies are relative to this shared time. The first absolute signed payout reaching 0.10 mm defines the response. The recorded columns `contact`, `sense`, `excite` and `action` are timestamps in ms since obstacle insertion. A missing event is −1. No first sensory, excitatory or payout event preceded contact in the independent nominal set.
- Run `make sensory-check` to verify the traces and saved comparisons, `make sensory-movie` to render the movie, or `make sensory` to regenerate the full extension. `make movie` retains the previous study animation. Raw pre-reset potentials are available through the `sensory[:, 6:]` and `trace[:, 32:]` buffers.
