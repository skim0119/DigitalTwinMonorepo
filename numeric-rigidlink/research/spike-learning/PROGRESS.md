# Simulation log · December 13, 2026

1. Tested a signed bend correction from six gauges on 20 development
   placements. A two-state force predictor compensates for self-generated
   changes in tension. Phase-specific timing updates produced a downward
   trend with occasional plateaus.
2. Compared retention and gain on 40 development sites. Aggressive
   learning reached lower final average impulse sooner but lost strict
   lap-to-lap improvements. Chose gain 0.45 and retention 0.98 to emphasize
   sustained improvement. Fixed the old reflex reference to use a settled
   free cycle. An equality test caught warm-up traces leaking into the first
   scored lap. Cleared learning state before insertion and restarted the
   entire paired evaluation with all sites retained.
3. Compared eight consecutive laps on 128 placements. Frozen and learning
   runs must match exactly on lap one. Included phase shift, memory only,
   continuous response, clear path, parameter mismatch and removal.
   Continuous learning won on normal impulse. The event-driven version
   stayed closer to the circular target.
4. Tested a scalar gauge calibration on 64 new sites at three stiffnesses
   after observing large bias in the mismatched predictor. This helps for
   constant stiffness error. The tests do not address drift or hysteresis.
5. Replayed two placements, checked the per-lap integrals against the
   main dataset and generated the video and plots. No physical arm or
   Loihi server was used in this study.

## Relocation and simultaneous contacts

Compared an unchanged learning rule with local decay after an unsupported
phase. Added a B-only history control so that loss of A could be distinguished
from merely learning B. Tested 64 layouts each for relocation, three spaced
spheres and a pair selected for simultaneous loading. The original memory
survived the move. Local decay removed nearly all history dependence, with
a cost in stationary impulse. Coupled pair 59 increased impulse even though
peak force declined. See [relocation report](RELOCATION.md) for both videos,
the failed example, checks and reproduction instructions.
