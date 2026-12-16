# A local neural material law for SpiRob

This experiment asks whether the remaining tip error in the calibrated 20-link Case 13 solver can be reduced by changing the material response alone. It runs offline from measured tension histories. It leaves the default simulator and robot controller unchanged.

## Comparison

1. **Frozen** uses the archived Case 13 JSON directly.
2. **Affine** adds a state-dependent correction with affine logits, followed by a shared bounded output transform.
3. **Neural** uses the same parameterization with a hidden tanh activation.

All versions use the same geometry, gravity, contact, damping, fold mechanics, friction, tendon gains, Maxwell time constants, initialization, timestamps and observation weights. Neither learned version sees marker targets during simulation. The neural model shares one 6 → 3 → 3 network across 19 joints and across time. Both learned models optimize 33 scalar coordinates with the same initial values and search budget. The affine factorization can collapse to 21 effective coefficients. The shared bounds and input transforms make the affine control nonlinear in the original physical variables.

## Constitutive update

At the start of a substep, let e be the two local bending strains, r their norm, z the mean of the two Maxwell bending states, s the normalized distance along the joints, and C the nonnegative axial guide force in newtons. The only additional state is the running maximum R of r, reset for each recording. Define b(x) = x / sqrt(1 + x²). The six features are

    2s − 1
    b((C − 6) / 12)
    b(r / 0.12)
    b(R / 0.12)
    b((e · z) / ((r + 0.01) × 0.04))
    b(||z|| / 0.04)

Strain scales are in radians. The signed projection helps distinguish loading from unloading. The features are invariant to an in-plane rotation of the bending axes. Compression and station let the model represent effective joint behavior, which can include errors in other mechanics. It cannot identify intrinsic material properties from tip poses alone.

For either fitted law,

    h = activation(W₁ x + a₁)
    v = W₂ h + a₂
    (gE, gM, gY) = 1 + (0.60, 0.80, 0.65) ⊙ b(v)

Activation is identity or tanh. In the radial plastic flow rule, multiply the local bend yield threshold by gY before applying the existing yield spread. Multiply the softened equilibrium bending term by gE and the Maxwell bending term by gM, with the same changes in the local implicit tangent. Freeze the gains over the substep. Twist and contact spring coefficients retain Case 13 values. The gains remain positive, which does not prove passivity or thermodynamic consistency.

The serialized weights contain the three rows of [W₁, a₁] followed by the three rows of [W₂, a₂]. Each output row has four entries. A zero output layer exactly recovers Case 13. The JAX implementation in `law.py` calls the original Case 13 integrator. It compensates for scaling of the dashpot and branch coefficients when changing equilibrium stiffness. The C++17 implementation in `material.cpp` computes the same moments directly and supports CPU-parallel search.

## Protocol split

The original Case 13 calibration determines the training set. Do not split overlapping time windows or feed observed post-preload poses back into the trajectory. Each simulation starts at its packed preload pose and uses the entire measured force history with linear interpolation and a maximum step of 1/240 s.

| Group | Training | Primary validation | Secondary checks |
|---|---|---|---|
| Historical | Mean runs 1–5 including the 0.45 kgf probe | Mean run 6 | Four individual run 6 recordings |
| Gentle | Nine trials of probes, sweeps, holds and partial unloads | Three transfer, two opposed and one nested-cycle recording | Three later repetitions of trained protocols |

Historical trials track L2 and the penultimate tip. Gentle trials track L3 and that same tip. For the gentle set the final 0.85 s of the 18 s preload determined the starting bend and marker offsets. Initial material states are relaxed. A curved pose cannot reveal all stored stress. The legacy reconstruction uses 2–10 s of preload. Historical scores use inherited phase weights and masks. Gentle scores use each fresh pose once. A sensitivity analysis also reduces weights near gaps and jumps.

Primary validation excludes all repetitions of held-out protocols from training. The secondary historical trials overlap the mean. The historical validation was inspected during earlier Case 13 development. Neither the arm nor the recording session is independent of calibration. These data support a comparison on existing protocols, with limited evidence for transfer to other arms or new starting states.

## Optimization and metrics

Each regime contributes half of the training objective. Within a regime weight protocols equally, and within a protocol weight trials equally. For each trial, take the weighted sum of squared RMSEs divided by squared fixed scales. Each scale is the larger of the frozen training error and the floor below. Add 0.003 times mean squared parameters. Only the best training checkpoint per seed is evaluated. Select the visualization checkpoint by minimum training loss across seeds.

| Metric | Weight | Historical floor | Gentle floor |
|---|---:|---:|---:|
| L2 or L3 position (mm) | 0.10 | 4 | 1 |
| L2 or L3 orientation (degrees) | 0.03 | 5 | 1 |
| Tip position (mm) | 0.55 | 20 | 2 |
| Tip orientation (degrees) | 0.04 | 50 | 1 |
| Tip displacement change over 2 s (mm) | 0.15 | 8 | 0.5 |
| Tip position during the final 10 s (mm) | 0.13 | 20 | 2 |

CMA-ES uses the full training trajectories for every candidate. Both fits use seeds 113, 271 and 439, population 12, 48 generations and initial step 0.16. The hidden weights and biases start from a Gaussian with standard deviation 0.48. The output layer starts at zero. These are equal-budget experiments. Training need not have converged at the final generation.

The primary endpoint is 3D tip position RMSE, averaged over trials within a protocol and then over protocols. Report the mean and sample standard deviation over training seeds. The standard deviation measures optimizer variability. It is not a confidence interval over experiments. Orientation uses the shortest quaternion angle. Deep bends use measured tip excursions of at least 150 mm from the initial position. The tail metric scores vector error throughout the final ten seconds. The two-second metric compares displacement vectors at pairs of weighted observations and cancels a constant offset. Output-removal diagnostics restore one coefficient at a time without retraining. Interactions preclude additive causal attribution.

## Replay

Use the archived `output/case13-20261215/study` replay files and the sibling `processed` folder. The portable study bundle includes these inputs. The working directory below is `numeric-rigidlink/research/neural_material`. Use Python 3.12 and a C++17 compiler on Linux. The JAX verification and plotting tools run on CPU. No robot connection is required.

```sh
python -m pip install -r requirements.txt
export PYTHONPATH=../..
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=../../../output/case13-20261215/study
r=../../../output/neural-material
bash build.sh
python -m unittest test_law
python evaluate.py "$d" "$r/fits" "$r/replay"
python plot.py "$d" "$r/fits" "$r/replay"
python verify.py "$d" "$r"/fits/*.json --names run6 gentle-rates-20261216T022829.657077Z
```

To train a new set of paired fits, choose a new output directory. The training script refuses to overwrite existing coefficients.

```sh
python train.py "$d" "$r/new-fits" --workers 40
python evaluate.py "$d" "$r/new-fits" "$r/new-scores"
python plot.py "$d" "$r/new-fits" "$r/new-scores"
```

`summary.csv` contains protocol-balanced means. `by_seed.csv`, `by_protocol.csv` and `trials.csv` retain the corresponding breakdowns. `all_gentle_checks.csv` gives the nine-trial average used in the earlier Case 13 report, which includes the three later repeats. `split.csv` provides input hashes. The coefficient files are additions to the frozen Case 13 solver and cannot be loaded as stand-alone solver configurations.
