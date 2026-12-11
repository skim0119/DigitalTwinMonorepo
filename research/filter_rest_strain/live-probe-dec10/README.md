# Physical two-pull rest-strain test, December 10

The frozen rest-strain estimator worsened held-out tip prediction on this pair of physical pulls. On tendon 3, both twins overpredicted the magnitude of the lateral response and retained too much x displacement after release.

| Predictor | L1 RMS mm | L3 RMS mm | Tip RMS mm | Tip RMS after return to preload, mm |
|---|---:|---:|---:|---:|
| Hold initial position | 0.25 | 4.62 | 10.67 | 7.70 |
| Zero initial reference | 0.41 | 6.79 | 15.09 | 18.48 |
| Filtered initial reference | 0.41 | 6.77 | 16.39 | 20.26 |

![Measured and predicted displacement on the held-out pull](held-out.png)

Both 22 s probes used one active upload channel, 0.10 kgf preload, a 3 s ramp starting at 3 s, a 5 s hold at 0.60 kgf, a 3 s return and an 8 s preload dwell. Peak measured loads were 0.610 and 0.609 kgf. Base-relative peak tip excursions sampled at 2 Hz were 8.41 mm on tendon 1 and 15.21 mm on tendon 3. At 21 s the tip was still 2.45 and 7.63 mm respectively from its own starting position.

The first trial alone supplied L1, L3 and tip positions for the four-coefficient fit. The estimate was saved in frozen.json before sending the second command. One distal coefficient retained essentially the full 4° prior SD. The other reached 6.97°. These are conditional model estimates. The experiment provides no ground truth for joint plasticity.

Scoring uses six measured loads in upload order, remapped to model order and converted from kgf to N. Both twins replayed the first pull. For the 58.96 s between the end of its modeled window and the start of the next window, the last six first-trial loads were held constant. Loads during the idle interval were unobserved. All predictors register to the second recording's 0.5–1 s median marker positions before the active pull. The score covers 40 future samples from 1.5 through 21 s. The release score covers 14.5–21 s. The frozen-state predictions are conditional on measured input and use no later marker corrections.

From this directory, run `python analyze.py score` in the repository environment to regenerate the plot and scores from the compressed runner exports. The original fit used `python analyze.py fit` before the second trial and protects its frozen output from overwriting. The two pull tables record the commands in kgf.
