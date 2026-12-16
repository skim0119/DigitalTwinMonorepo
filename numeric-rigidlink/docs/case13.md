# Case 13 — low-load presliding

Use `configs/case13.json` with the 20-link overdamped solver for the December 2026 arm. The JSON opts into a new friction law through `mechanics.presliding`. Earlier configs keep their existing friction law. The high-load law is unchanged in form, although the fit adjusts both material and mechanical parameters. The previous tip-focused fit was `tip-20261215T003732Z`.

## Interpretation

Near preload the two bending axes share a friction limit. Each joint stores a two-component resisting moment in the local bending frame. With net bending moment M before friction, local compliance C and contact stiffness K, compute the trial moment componentwise as

    a = C * K
    trial = (previous + a * M) / (1 + a)
    limit = breakaway_gain * radius * distal_ratio ** station_fraction
            * hypot(max(0, compression), preload_n)

Project that trial onto the disk of radius `limit`. K is the local bending stiffness multiplied by `stiffness_ratio`. This permits small recoverable displacements before slip and retains load history on reversal.

A cubic smoothstep of the largest measured tendon force in newtons interpolates between this law and the two independent static/sliding thresholds. The stored moment is the blended resistance. The same weight blends the two vectors of tendon gains before computing guide forces. For this fit the transition spans 4.54 to 6.15 N per peak channel. This empirical range is a model parameter. It was weakly sampled in the gentle recordings. It does not prescribe an actuation range.

## Replay

From the repository root with NumPy, SciPy and JAX installed, evaluate the historical validation run with

```sh
python numeric-rigidlink/evaluate_retune.py \
  data/calibration/arm_v2_after_hx711fix_retune_20261213/mean/validation \
  numeric-rigidlink/configs/case13.json
```

The reference result is 45.08 mm tip position RMSE and 108.41 degrees tip orientation RMSE, compared with 46.29 mm and 104.42 degrees for the prior fit. Large-motion orientation remains unreliable. The historical validation was monitored during development.

For new gentle trials use measured native loads in order [0, 2, 1, 3, 4, 5] times 9.80665 to obtain model newtons. Estimate the starting shape from preload only. In the December study we used the final 0.85 s of an 18 s preload, base-relative L3 and tip positions, and a smooth three-knot bend in each of two axes. The marker indices are 10 and 18, zero based. The tip sits one cylinder above the last. Hold marker offsets fixed through each rollout. Start with relaxed material at the reconstructed shape and zero contact moment. This approximation cannot recover unknown internal stresses from the two marker poses.

In custom JAX rollouts pass the constants into `initial_state(initial, c)` to allocate the two contact moments. The standard `simulate` function already does this. Compare measured and predicted marker positions at the recorded timestamps. Gentle tests support measuring small-motion response and recovery. Permanent strain and the source of hysteresis remain uncertain.
