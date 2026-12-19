# Forgetting and relearning on a circular reach

[Synaptic animation, 57 seconds](../../../data/adaptive-compliance/simulation/reference/synapses.mp4) · [Failure case, 16.5 seconds](../../../data/adaptive-compliance/simulation/reference/failure.mp4) · [Figure](../../../data/adaptive-compliance/simulation/reference/relocation.pdf)

The original network learned the second site but continued to bend at the
empty first site. A local forgetting rule made the final motion almost
indistinguishable from that of an arm that had encountered only the second
site. This cost some contact relief at the current site.

![Mean impulse and weight evolution](../../../data/adaptive-compliance/simulation/reference/relocation.png)

## Test for genuine forgetting

Place A for six continuous laps and relocate the same radius sphere to B
between laps 6 and 7. Leave B in place for eight laps. Keep all states,
including pending updates, intact. For each controller replay the same
noise and timing with an empty first six laps followed by the same B.
The gap in final weights is the sum of absolute differences over all 120
integer synapses at lap end. The trajectory gap is the planar RMS distance
between the two tip histories within a lap. This measures the influence
of A while controlling for B. It differs from error relative to a free lap.

The original rule retains 98% of a weight before adding the new evidence
and rounding. Small integers can survive indefinitely. In mode 7 each
synapse also records one bit of support. Any nonzero signed population
response while its eligibility is at least 0.05 sets the bit (about
0.59 s after the phase spike). At the next presynaptic spike, commit the
original update. If unsupported, divide the integer by two toward zero.
Clear the bit and start another eligibility trace. The most recent lap at
A can still reinforce the first lap after relocation. Neither the location
nor the change time is supplied to the controller. Successful avoidance
can also silence the reflex and induce forgetting. This explains why
a static task can favor the original rule.

| Across 64 relocations | Original | Local forgetting |
|---|---:|---:|
| Last lap at A, mean impulse (N·s) | .0569 | .0602 |
| First lap at B | .2111 | .2110 |
| Eighth lap at B | .0437 | .0481 |
| Mean final weight gap (counts) | 640.39 | .0625 |
| Exact match of all weights to B-only control | 0/64 | 63/64 |
| Mean final trajectory gap to B-only control (mm) | 3.178 | .00018 |
| Mean final XY RMS error vs. free circle (mm) | 5.67 | 4.32 |

With forgetting the largest final history-dependent XY RMS gap was 0.0118 mm.
All 64 placements reduced impulse between first and last B encounters,
36 strictly decreased on every transition. Final B impulse was 84.8% lower
than passive and 77.3% lower than a fixed reflex. These are reductions
of means. Forgetting raised final B impulse by 10% relative to the original learning
rule. The benefit of forgetting is restored tracking at A.

## Multiple obstacles

All obstacles stay in place for ten laps. The solver computes coupled
unilateral forces across spheres at each 2.5 ms step. Scores integrate
the sum of normal force magnitudes. Peak means the maximum of this sum.
No contact value is used in a weight update. Each of the following rows
summarizes 64 layouts. Units are N·s and entries are mean impulse.

| Layout | Passive final | Fixed reflex final | Original learning final | Forgetting first → final | Final below passive |
|---|---:|---:|---:|---:|---:|
| Three spaced spheres | .9871 | .6747 | .1337 | .6705 → .1503 | 64/64 |
| Two spheres with overlapping contact | .9672 | .5505 | .3983 | .5499 → .4000 | 63/64 |

The three spheres were present together but touched sequentially.
The pair test required simultaneous force at both spheres in at least
one passive substep. Mean simultaneous loading time dropped from 296 ms
passive to 55 ms with forgetting on lap 10. The arm completed at least
0.998 turns per sampled lap in both learning conditions (rounded).
Final XY RMS errors with forgetting were 8.12 and 9.78 mm respectively.
Strictly decreasing impulse occurred in 25/64 triples and 54/64 pairs.

**Failure, pair index 59.** From lap 1 to 10 the peak dropped from
5.83 to 3.75 N but the number of 10 ms bins containing contact rose
from 152 to 273. Impulse rose from 2.84 to 7.27 N·s, exceeding passive
3.07 N·s. XY RMS error reached 52.9 mm. Both learning rules saturated
many neighboring synapses. A phase-only memory can issue just one signed
radial correction when two contact sites require different responses.
The data do not establish that this is the only cause. Total impulse
also conceals load redistribution. Two pair layouts increased the first
sphere's final load integral over passive, one increased the second's.

## Sampling, files and animation

Same numerical body, noise, delay and observer as [the first study](README.md).
All runs are simulations. The extra bit and integer shift are candidate
host operations for Loihi deployment. The plastic circuit has not been
tested on hardware. Obstacle relocation is instantaneous while clear.
Continuous obstacle motion and closely spaced relocation remain untested.

- [Sites](../../../data/adaptive-compliance/simulation/reference/sites.csv) and [scores](../../../data/adaptive-compliance/simulation/reference/relocation.csv) use seed 38601, with
  sites drawn near free phase indices 108, 300 and 492 (±23 samples),
  nodes 14–20, common radius 10–16 mm, signed radial displacement up to
  65% of summed radii. Randomly permute A/B/C. Require nonoverlap and
  individually reachable sites with passive impulse above .015 N·s
  and no boundary contact. The same triples supply the move and three
  tests. Noise seed 81000 plus layout index.
- [Pairs](../../../data/adaptive-compliance/simulation/reference/pairs.csv) and [scores](../../../data/adaptive-compliance/simulation/reference/cluster.csv) use seed 44372. Two
  depths at nodes 11–13 and 18–20, phase index 170–429 with independent
  ±15 offsets, radii 10–17 mm, same radial jitter. Require separated
  spheres and simultaneous passive contact. Noise seed 91000 plus index.
  joint_steps counts simultaneous 2.5 ms substeps. Indices start at zero.
- The main clip uses the first accepted layout of each protocol. The
  separate clip deliberately shows the failing pair. The left view follows
  mode 7. Top and bottom weight strips are the original and new controller
  in independent closed loops. Positive weights reduce the bend amplitude,
  negative weights increase it. The cursor follows the CPG. Each bar
  accumulates impulse until its lap ends. At 4× playback the video samples
  every 200 ms of simulation. All weights were probed at 10 ms intervals.

See [the numerical guide](README.md) for reproduction targets.
