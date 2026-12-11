# Rest-strain estimation during repeated physical spirals

The physical arm repeated a fast spiral with submillimeter next-cycle tip RMS under a previous-cycle baseline. The inferred effective rest bend met the 0.10°/joint repeatability tolerance by 72 s. Distal drift persisted and the fitted constitutive law predicted zero new plastic flow.

## Experiment

The runner played six identical 24 s cycles with a 6 s prefix and a 12 s final dwell. For 20 s of each cycle the loading direction turned once every 10 s, four times the nominal angular frequency in [circle.py](../../circle-control/circle.py). A squared sine envelope took the radial amplitude from zero to maximum and back to zero. The last 4 s of each cycle used a common 0.10 kgf preload. The script projects the rotating direction onto the six calibrated motor directions with the circle controller's positive-cosine-cubed law. Maximum commanded load was 0.599 kgf per channel and maximum command slew was 0.368 kgf/s. This was an open-loop spiral in the force command. Mocap recorded the actual path independently.

## Strain observation and model

The four synchronized bodies were base, L1, L3 and tip. The BR2 reconstruction uses full 3D positions and orientations, the existing five-capture position median, quaternion flip handling, and the actual nonuniform link lengths. It fits the three moving markers at links 3, 11 and 20. Rod calibration uses **synthetic straight marker positions and parallel directors**, so the nominal bending reference is zero, including when the first measured posture is curved. No physical reset or zero-plasticity claim follows from this convention. The centerline is fitted at 2 Hz, with full-rate observations preprocessed before subsampling. The observation vector consists of average local transverse joint angles in the three intervals (two, eight and nine moving joints). Each component is an angle in degrees per joint, obtained by multiplying reconstructed curvature by joint spacing before averaging.

The arm-v2 twin starts straight with zero plastic reference and replays the six measured loads at its fitted 240 Hz integration rate. Measured loads are held between load-cell updates, including the first sample backfilled over startup. We rotate elastic bending and plastic reference rotations into the reconstruction's material axes, using the arm-v2 fitter's base yaw. Section angles use a small-angle additive approximation. Twist, shear, and unresolved variation within a section are excluded from the reduced observer.

We calibrate the recoverable response using only cycles 1–2. For each section, a two-axis regression maps predicted elastic bending and a two-second first-order lag of elastic bending (minus the current value) to reconstructed bending. Centering within each cycle removes constant offsets before fitting. The ridge prior has unit weight on an identity instantaneous gain and zero lag correction. All gains then stay frozen. At the end of each cycle, the mean residual between observed total bending and predicted recoverable plus plastic bending estimates an additive correction to the reference field. An exponential update retains 30% of the previous correction. The estimator starts at zero and predicts each complete holdout cycle before assimilating that cycle. It operates on the recorded measurements in time order. The centered position median introduces roughly two capture frames of lookahead in the reconstruction.

A constant marker-mount offset, gravity/preload mismatch, a slowly relaxing Maxwell mode, or slow force-response error can appear as a rest offset. The method estimates an *effective* rest bend conditional on this model. The sparse measurements do not identify plastic strain at every joint.

## Stabilization and forecast checks

We assess the **independently estimated** offset on each cycle, before temporal filtering. The operational stability criterion requires two consecutive cycle-to-cycle transitions with both an RMS change below 0.10° per joint across the six coefficients and a mean end-preload tip shift below 2 mm. The tip endpoint averages the final four samples of each cycle. These are study tolerances. Time resolution is one 24 s cycle. The observer's own 0.70 update gain alone attenuates an initial discrepancy to 9% after two updates with identical observations, so a flat filtered trace alone provides little evidence for material stabilization.

Cycles 3–6 test prediction under measured loads. The zero-initial-reference twin, the calibrated response with the cycle-2 correction held fixed, and the cycle-updated estimator all predict the same four cycles. A fourth baseline repeats the preceding measured cycle at matching phases. To express angle errors in physical space, a common forward-kinematics decoder imposes each section's two average angles at all its joints. It omits twist and shear. All methods use the same marker-position offset fitted by decoding the reconstructed angles on cycles 1–2. Decoding the observed BR2 section angles themselves quantifies the decoder's approximation. The repeat-cycle tip baseline uses the preceding measured tip trajectory directly.

A second observer learns a 48-sample, zero-mean correction to the repeating forced response from cycles 1–2. During holdout it updates the six rest-bend corrections after each sample, with gain 1 − 0.3^(1/48). This gives the same prior retention per complete cycle. It reports both predictions made with the correction frozen over the whole next cycle and one-step predictions that use preceding observations within that cycle. The periodic correction is specific to this input waveform. The physical arm received the predetermined force table throughout; the observers ran on the recording.

## Physical result

![Recorded spiral cycles and estimated rest bend](spiral-results.png)

All 9,199 captures contained all four poses. Reconstruction used 323 snapshots. RMS position residuals at L1, L3 and the tip were 0.178, 0.030 and 0.016 mm, respectively. Orientation RMS residuals were 4.65°, 3.26° and 1.80°. These residuals measure agreement with the marker inputs. They do not validate the intervening joint strains. The tip's horizontal span ranged from 42.0 to 44.4 mm in base x and from 39.4 to 40.8 mm in base y. The highest full-rate measured tension was 0.570 kgf.

| Transition | Change in inferred rest bend, RMS degrees/joint | Change in end-preload tip position, mm |
|---|---:|---:|
| 1 → 2 | 0.062 | 1.32 |
| 2 → 3 | 0.055 | 0.92 |
| 3 → 4 | 0.052 | 0.91 |
| 4 → 5 | 0.041 | 0.35 |
| 5 → 6 | 0.031 | 0.88 |

The first confirmation under the stated tolerances came at the end of cycle 3, **72 s after spiral onset** (78 s after recording start). This is the earliest confirmation the two-transition rule allows. Restricting the calculation to transitions entirely within held-out cycles gives confirmation at 120 s. A stricter 0.05°/joint and 1 mm criterion gives confirmation at 144 s. The timing is tolerance-dependent and does not estimate a material time constant. Drift persisted in the distal section. Its inferred bend magnitude fell from 0.70° to 0.25°/joint, while the proximal magnitude rose from 0.94° to 1.04°/joint. The rest proxy calculated in the last four seconds of the final preload dwell differed from the final cycle mean by 0.052°/joint RMS.

The fitted twin predicted **zero plastic flow** throughout this particular load history. In the distal x component, the reconstructed cycle mean rose by 0.128°/joint from cycle 1 to cycle 6, while the calibrated recoverable component rose by 0.562°/joint. Subtraction therefore produced a negative drift of 0.434°/joint in the inferred rest component. This illustrates why the data can establish repeatability but cannot assign that drift uniquely to plasticity. Changing the additional fitted lag from 2 s to 1 or 4 s changed the last cycle's inferred rest by 0.021 or 0.015°/joint RMS, respectively.

| Prediction on cycles 3–6 | Bend component RMS, degrees/joint | Tip 3D RMS, mm |
|---|---:|---:|
| Fitted twin, section-angle decoder | 0.553 | 19.18 |
| Calibrated reversible response, frozen cycle-2 offset | 0.167 | 7.21 |
| Calibrated response, offset updated between cycles | 0.125 | 6.88 |
| Learned phase correction, whole-cycle forecast | 0.077 | 4.87 |
| Learned phase correction, next 0.5 s sample | 0.061 | 4.66 |
| Repeat the preceding measured cycle | 0.024 | 0.95 |

The constant-curvature decoder applied to the reconstructed section angles themselves yielded 3.44 mm tip RMS. Updating rest improved the calibrated predictor modestly. Learning the repeatable phase discrepancy contributed more. The strongest predictor on this particular input was simply repeating the last measured trajectory. The test uses one loading waveform, one physical run and one initial condition.

### Direct transfer to the nonlinear twin

[transfer.py](transfer.py) separately tests whether the inferred offsets can be inserted as physical plastic reference rotations into the original 240 Hz plant. Each branch starts straight and carries all mechanical histories. After the second cycle the transfer branches apply the inferred section means in the twin's material frame, preserve twist and within-section variation, and recompute the consistent elastic strain at the existing posture. The fixed branch applies the estimate once. The adaptive branch updates it again at each completed cycle. Both preserve Maxwell history, which is an assumption about the latent-state correction. Each new forecast is anchored to the actual starting tip and driven by measured tensions, without a further pose correction within the cycle. Thus these tip scores use a different registration and decoder from the preceding table.

| Mechanical replay | Tip 3D RMS on cycles 3–6 |
|---|---:|
| Zero initial plastic reference | 8.10 mm |
| One reference insertion after cycle 2 | 9.73 mm |
| Repeated reference insertion | 9.72 mm |

Most of the penalty occurred on the first cycle after insertion (13.41 vs 8.02 mm). Transferring the effective strain estimate alone failed to synchronize the mechanical state. A discriminating follow-up would apply a different direction or tempo after estimating the state, with an extended low-load dwell. That breaks the same-phase prediction shortcut and tests whether an identified residual survives viscoelastic relaxation.

## Reproduction

From this directory, the commands below regenerate the protocol, reconstruction, twin replay, estimates, figure, and mechanical transfer check. The raw synchronized recording and intermediate arrays are included. The physical run used the experiment runner's kgf upload interface.

```sh
python protocol.py
python reconstruct_spiral.py recording.csv.gz reconstruction.npz
python twin.py
python filter_spiral.py
python transfer.py
```

The reconstruction requires the [existing BR2 reconstruction environment](../../smoothing-measured-data/README.md), including PyElastica. The BR2 checkout used for this run was `06e2e691819d3d4836da4eae28e8f998a6982fc0`. Other scripts use the repository's NumPy/SciPy/Matplotlib environment. To inspect the frozen results, `cycle-estimates.csv` contains the six independent and filtered coefficients per cycle and end-preload tip positions. `online-rest.npz` contains the 2 Hz inferred offsets, predictions and learned phase correction on the held-out cycles. Replaying code from these files issues no hardware commands.
